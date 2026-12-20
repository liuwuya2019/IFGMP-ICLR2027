"""I-FGMP with a single FGMP operator shared across directions and iterations.

Derived in part from CrossMPT by Seong-Joon Park, POSTECH IIL.
"""

import copy

import torch
from torch import nn
from torch.nn import functional as F

from Codes import sign_to_bin


def clones(module, count):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(count)])


class InputEmbedding(nn.Module):
    def __init__(self, d_model, code):
        super().__init__()
        self.src_embed_VN = nn.Parameter(torch.empty(code.n, d_model))
        self.src_embed_CN = nn.Parameter(torch.empty(code.pc_matrix.size(0), d_model))
        nn.init.xavier_uniform_(self.src_embed_VN)
        nn.init.xavier_uniform_(self.src_embed_CN)

    def forward(self, magnitude, syndrome):
        vn = magnitude.unsqueeze(-1) * self.src_embed_VN.unsqueeze(0)
        cn = syndrome.unsqueeze(-1) * self.src_embed_CN.unsqueeze(0)
        return (vn, cn, cn), (cn, vn, vn)


class FGMP(nn.Module):
    """Source emission, fixed graph averaging, and destination acceptance."""

    def __init__(self, d_model):
        super().__init__()
        self.LN = nn.LayerNorm(d_model)
        self.linears = clones(nn.Linear(d_model, d_model, bias=False), 4)

    def forward(self, query, value, evidence_gate, evidence_emission, evidence_message, mask):
        connections = (~mask.squeeze(0).squeeze(0)).float()
        aggregation = connections / (connections.sum(dim=-1, keepdim=True) + 1e-9)
        emission = F.softplus(self.linears[0](value) + evidence_emission)
        acceptance = torch.sigmoid(self.linears[1](query) + evidence_gate)
        message = self.linears[2](value) + evidence_message
        aggregate = aggregation @ (emission * message)
        return self.LN(self.linears[3](acceptance * aggregate))


class FGMPIteration(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layers = clones(layer, 1)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, vn, cn, to_vn, to_cn, mask_vn, mask_cn):
        vn = self.layers[0](vn, cn, *to_vn, mask_vn)
        cn = self.layers[0](cn, vn, *to_cn, mask_cn)
        return vn, cn


class ReadoutHead(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.linears = clones(nn.Linear(d_model, 1, bias=False), 2)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)

    def forward(self, vn, cn, mask_vn):
        connections = (~mask_vn.squeeze(0).squeeze(0)).float()
        aggregation = connections / (connections.sum(dim=-1, keepdim=True) + 1e-9)
        prediction = self.linears[0](vn) + self.linears[1](aggregation @ cn)
        return prediction.squeeze(-1)


class IFGMP(nn.Module):
    def __init__(self, code, d_model=128):
        super().__init__()
        connections = code.pc_matrix > 0
        self.register_buffer('src_mask_VN', ~connections.t().unsqueeze(0).unsqueeze(0))
        self.register_buffer('src_mask_CN', ~connections.unsqueeze(0).unsqueeze(0))
        self.inputemb = InputEmbedding(d_model, code)
        self.iteration = FGMPIteration(FGMP(d_model))
        self.readouthead = ReadoutHead(d_model)

    def forward(self, magnitude, syndrome, iterations):
        if iterations <= 0:
            raise ValueError('iterations must be positive')
        to_vn, to_cn = self.inputemb(magnitude, syndrome)
        vn, cn = torch.zeros_like(to_vn[0]), torch.zeros_like(to_cn[0])
        predictions = []
        for _ in range(iterations):
            vn, cn = self.iteration(
                vn, cn, to_vn, to_cn, self.src_mask_VN, self.src_mask_CN,
            )
            predictions.append(self.readouthead(vn, cn, self.src_mask_VN))
        return predictions

    @staticmethod
    def loss(predictions, multiplicative_noise):
        """Average supervision over all iterations; logits support noise bit 0."""
        target = sign_to_bin(torch.sign(multiplicative_noise))
        losses = [F.binary_cross_entropy_with_logits(-prediction, target)
                  for prediction in predictions]
        return torch.stack(losses).mean()

    @staticmethod
    def decode(predictions, y):
        # Retain the training implementation's hard-decision convention.
        return sign_to_bin(torch.sign(predictions[-1] * torch.sign(y)))
