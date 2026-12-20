"""Code matrices and BPSK/AWGN utilities, adapted from CrossMPT."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


CODE_NAMES = (
    'LDPC_N49_K24',
    'MACKAY_N96_K48',
    'LDPC_N121_K60',
    'LDPC_N121_K70',
    'LDPC_N121_K80',
    'CCSDS_N128_K64',
    'MACKAY_N408_K204',
    'CCSDS_N512_K256',
    'LDPC_N529_K440',
    'LDPC_N648_K540',
    'LDPC_N1056_K880',
)


def read_pc_matrix_alist(path):
    with open(path, encoding='utf-8') as stream:
        lines = stream.readlines()
    n, m = np.fromstring(lines[0], dtype=int, sep=' ')
    parity = np.zeros((m, n), dtype=np.int64)
    for column in range(4, 4 + n):
        for row in np.fromstring(lines[column], dtype=int, sep=' '):
            if row > 0:
                parity[row - 1, column - 4] = 1
    return parity


def row_reduce(matrix, ncols=None):
    ncols = matrix.shape[1] if ncols is None else ncols
    reduced = matrix.copy()
    pivot = 0
    for column in range(ncols):
        rows = pivot + np.nonzero(reduced[pivot:, column])[0]
        if rows.size == 0:
            continue
        reduced[[pivot, rows[0]], :] = reduced[[rows[0], pivot], :]
        rows = np.nonzero(reduced[:, column])[0].tolist()
        rows.remove(pivot)
        reduced[rows, :] = reduced[rows, :] ^ reduced[pivot, :]
        pivot += 1
        if pivot == reduced.shape[0]:
            break
    return reduced, pivot


def get_generator(parity):
    transposed = parity.copy().astype(bool).transpose()
    augmented = np.concatenate(
        (transposed, np.eye(transposed.shape[0], dtype=bool)), axis=-1,
    )
    reduced, rank = row_reduce(augmented, ncols=transposed.shape[1])
    return row_reduce(reduced[rank:, transposed.shape[1]:])[0]


def load_code(name):
    if name not in CODE_NAMES:
        raise ValueError(f'Unknown code: {name}')
    path = Path(__file__).resolve().parent / 'Codes_DB' / f'{name}.alist'
    parity = read_pc_matrix_alist(path)
    generator = get_generator(parity).astype(np.int64)
    family, n_label, k_label = name.split('_')
    n, k = int(n_label[1:]), int(k_label[1:])
    if parity.shape[1] != n or generator.shape != (k, n):
        raise ValueError(f'Invalid code dimensions: {name}')
    if np.any((generator @ parity.T) % 2) or not np.any(generator):
        raise ValueError(f'Invalid generator matrix: {name}')
    return SimpleNamespace(
        name=name, code_type=family, n=n, k=k,
        pc_matrix=torch.from_numpy(parity),
        generator_matrix=torch.from_numpy(generator.T.copy()),
    )


def sign_to_bin(value):
    return 0.5 * (1 - value)


def bin_to_sign(value):
    return 1 - 2 * value


def EbN0_to_std(ebn0, rate):
    snr = ebn0 + 10.0 * np.log10(2 * rate)
    return np.sqrt(1.0 / (10.0 ** (snr / 10.0)))


def BER(prediction, target):
    return torch.mean((prediction != target).float()).item()


def FER(prediction, target):
    return torch.mean(torch.any(prediction != target, dim=1).float()).item()
