"""Single-device training and testing for I-FGMP.

Data generation and training utilities are adapted from CrossMPT.
"""

import argparse
import csv
import hashlib
import json
import logging
import math
import random
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from Codes import CODE_NAMES, BER, FER, EbN0_to_std, bin_to_sign, load_code, sign_to_bin
from Model import IFGMP


# Edit these settings to run Main.py directly in an editor. CLI arguments override them.
RUN_SETTINGS = {
    'mode': 'train',
    'variant': 'ifgmp12',
    'code': 'LDPC_N121_K60',
    'checkpoint': None,
}

PRESETS = {
    'ifgmp12': {'train_steps': 12, 'train_ebn0': [3, 4, 5, 6, 7], 'test_steps': 12},
    'scale': {'train_steps': 30, 'train_ebn0': [2, 3, 4, 5, 6, 7, 8], 'test_steps': 60},
}
ROOT = Path(__file__).resolve().parent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ECCDataset(Dataset):
    """Generate deterministic AWGN samples by index, independent of workers."""

    def __init__(self, code, sigma, length, zero_cw=True, sampling_sigma=None,
                 seed=42, stream='train'):
        self.code, self.sigma, self.length = code, sigma, length
        self.sampling_sigma, self.seed, self.stream = sampling_sigma, seed, stream
        self.generator_matrix = code.generator_matrix.transpose(0, 1)
        self.pc_matrix = code.pc_matrix.transpose(0, 1)
        self.zero_cw = torch.zeros(code.n).long() if zero_cw else None
        self.set_epoch(0)

    def set_epoch(self, epoch):
        key = f'{self.seed}:{self.stream}:{epoch}'.encode('utf-8')
        self.epoch_seed = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), 'little')

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        generator = torch.Generator()
        generator.manual_seed((self.epoch_seed + index) % (2**63))
        if self.zero_cw is None:
            message = torch.randint(0, 2, (self.code.k,), generator=generator)
            x = torch.matmul(message, self.generator_matrix) % 2
        else:
            x = self.zero_cw
        sigma_index = torch.randint(len(self.sigma), (1,), generator=generator).item()
        sigma = self.sigma[sigma_index] if self.sampling_sigma is None else self.sampling_sigma
        noise = torch.randn(self.code.n, generator=generator) * sigma
        y = bin_to_sign(x) + noise
        syndrome = torch.matmul(sign_to_bin(torch.sign(y)).long(), self.pc_matrix) % 2
        return tuple(value.float() for value in
                     (x, noise, y, torch.abs(y), bin_to_sign(syndrome)))


def make_loader(dataset, batch_size, workers):
    generator = torch.Generator().manual_seed(dataset.epoch_seed % (2**63))
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=workers,
        generator=generator,
        multiprocessing_context='spawn' if workers > 0 and torch.cuda.is_initialized() else None,
    )


def importance_weights(noise, target_sigma, proposal_sigma):
    noise = noise.double()
    log_weights = noise.shape[1] * np.log(proposal_sigma / target_sigma) - (
        0.5 * noise.square().sum(dim=1)
        * (1.0 / target_sigma**2 - 1.0 / proposal_sigma**2)
    )
    weights = log_weights.exp()
    if not bool(((weights > 0) & torch.isfinite(weights)).all()):
        raise FloatingPointError('Invalid importance weights; use --no_importance_sampling.')
    return weights


def codeword_llr(prediction, y):
    return prediction * torch.where(y < 0, -torch.ones_like(y), torch.ones_like(y))


def decode_llr(llr):
    return (llr < 0).to(llr.dtype)


class ErrorMetrics:
    def __init__(self, use_is=False):
        self.use_is = use_is
        self.samples = self.bit_errors = self.frame_errors = 0
        self.weighted_ber = self.weighted_fer = 0.0
        self.step_sum = self.step_squared_sum = 0.0

    def update(self, prediction, target, weights=None, iterations=None):
        errors = prediction != target
        self.samples += target.shape[0]
        self.bit_errors += int(errors.sum().item())
        self.frame_errors += int(errors.any(dim=1).sum().item())
        if self.use_is or iterations is not None:
            factors = weights if self.use_is else torch.ones(
                target.shape[0], dtype=torch.float64, device=target.device,
            )
            self.weighted_ber += (factors * errors.float().mean(dim=1).double()).sum().item()
            self.weighted_fer += (factors * errors.any(dim=1).double()).sum().item()
        if iterations is not None:
            counts = iterations.double()
            self.step_sum += (factors * counts).sum().item()
            self.step_squared_sum += (factors * counts.square()).sum().item()

    def reached_stop(self, args):
        enough_errors = (args.test_min_frame_errors > 0
                         and self.frame_errors > args.test_min_frame_errors
                         and self.samples > args.test_min_samples)
        return enough_errors or self.samples >= args.test_max_samples

    def result(self, n, include_steps=False):
        ber = (self.weighted_ber / self.samples if self.use_is or include_steps
               else self.bit_errors / (self.samples * n))
        fer = (self.weighted_fer / self.samples if self.use_is or include_steps
               else self.frame_errors / self.samples)
        row = dict(samples=self.samples, frame_errors=self.frame_errors, ber=ber, fer=fer,
                   negative_log_ber=-math.log(ber) if ber > 0 else float('inf'))
        if include_steps:
            mean = self.step_sum / self.samples
            row.update(mean_iterations=mean,
                       std_iterations=max(self.step_squared_sum / self.samples - mean**2, 0.0)**0.5)
        return row


def train(model, code, device, args, run_dir):
    preset = PRESETS[args.variant]
    dataset = ECCDataset(
        code, [EbN0_to_std(value, code.k / code.n) for value in preset['train_ebn0']],
        args.batch_size * args.train_batches_per_epoch, seed=args.seed,
    )
    loader = make_loader(dataset, args.batch_size, args.workers)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
    config = {key: getattr(args, key) for key in
              ('code', 'variant', 'd_model', 'seed', 'epochs', 'batch_size',
               'train_batches_per_epoch', 'lr', 'eta_min')}
    best_score = float('inf')
    for epoch in range(1, args.epochs + 1):
        model.train()
        dataset.set_epoch(epoch)
        loss_sum = ber_sum = fer_sum = samples = 0
        score_sum = score_samples = 0
        start = time.monotonic()
        for batch_index, (x, _noise, y, magnitude, syndrome) in enumerate(loader):
            x, y = x.to(device), y.to(device)
            predictions = model(magnitude.to(device), syndrome.to(device), preset['train_steps'])
            loss = model.loss(predictions, y * bin_to_sign(x))
            prediction = model.decode(predictions, y)
            model.zero_grad()
            loss.backward()
            optimizer.step()
            batch_size = x.shape[0]
            samples += batch_size
            loss_sum += loss.item() * batch_size
            ber_sum += BER(prediction, x) * batch_size
            fer_sum += FER(prediction, x) * batch_size
            if batch_index >= max(0, len(loader) - 100):
                score_sum += loss.item() * batch_size
                score_samples += batch_size
            if (batch_index + 1) % 500 == 0 or batch_index == len(loader) - 1:
                logging.info('Epoch %d, batch %d/%d: LR=%.5e Loss=%.5e BER=%.5e FER=%.5e',
                             epoch, batch_index + 1, len(loader), optimizer.param_groups[0]['lr'],
                             loss_sum / samples, ber_sum / samples, fer_sum / samples)
        scheduler.step()
        score = score_sum / score_samples
        checkpoint = {'model_state': model.state_dict(), 'config': config}
        if score < best_score:
            best_score = score
            torch.save(checkpoint, run_dir / 'best_model.pth')
        torch.save(checkpoint, run_dir / 'last_model.pth')
        logging.info('Epoch %d: checkpoint loss=%.5e best=%.5e time=%.2fs',
                     epoch, score, best_score, time.monotonic() - start)


@torch.no_grad()
def evaluate(model, code, device, args):
    model.eval()
    steps = sorted(set(args.steps or [PRESETS[args.variant]['test_steps']]))
    max_steps = max(steps)
    report_syndrome = args.variant == 'scale'
    parity = code.pc_matrix.to(device=device, dtype=torch.float32)
    results = []
    for ebn0 in args.test_ebn0:
        use_is = args.importance_sampling and ebn0 > 5.0
        proposal_ebn0 = ebn0 - 0.5 if use_is else ebn0
        target_sigma = EbN0_to_std(ebn0, code.k / code.n)
        proposal_sigma = EbN0_to_std(proposal_ebn0, code.k / code.n)
        length = math.ceil(args.test_max_samples / args.test_batch_size) * args.test_batch_size
        dataset = ECCDataset(
            code, [target_sigma], length, zero_cw=False,
            sampling_sigma=proposal_sigma if use_is else None,
            seed=args.seed, stream=f'test:{ebn0:.17g}',
        )
        fixed = {step: ErrorMetrics(use_is) for step in steps}
        capped = {step: ErrorMetrics(use_is) for step in steps} if report_syndrome else {}
        last_progress = time.monotonic()
        for x, noise, y, magnitude, syndrome in make_loader(dataset, args.test_batch_size, args.workers):
            x, y = x.to(device), y.to(device)
            weights = importance_weights(noise, target_sigma, proposal_sigma).to(device) if use_is else None
            predictions = model(magnitude.to(device), syndrome.to(device), max_steps)
            if report_syndrome:
                first_hit = torch.full((x.shape[0],), max_steps + 1, dtype=torch.long, device=device)
                first_llr = torch.zeros_like(y)
            for step, prediction in enumerate(predictions, 1):
                llr = codeword_llr(prediction, y)
                decisions = decode_llr(llr)
                if report_syndrome:
                    syndrome_value = torch.remainder(decisions.to(parity.dtype) @ parity.t(), 2)
                    new_hit = (first_hit > max_steps) & syndrome_value.eq(0).all(dim=1)
                    first_hit = torch.where(new_hit, torch.full_like(first_hit, step), first_hit)
                    first_llr = torch.where(new_hit.unsqueeze(1), llr, first_llr)
                if step not in fixed or fixed[step].reached_stop(args):
                    continue
                fixed[step].update(decisions, x, weights)
                if report_syndrome:
                    selected = torch.where((first_hit <= step).unsqueeze(1), first_llr, llr)
                    capped[step].update(decode_llr(selected), x, weights, first_hit.clamp(max=step))
            if all(metric.reached_stop(args) for metric in fixed.values()):
                break
            if time.monotonic() - last_progress >= 1800:
                logging.info('Testing EbN0=%g dB: %s', ebn0,
                             {step: metric.samples for step, metric in fixed.items()})
                last_progress = time.monotonic()
        for step in steps:
            for mode, metric in [('fixed', fixed[step])] + (
                    [('capped', capped[step])] if report_syndrome else []):
                row = dict(mode=mode, ebn0=ebn0, proposal_ebn0=proposal_ebn0, iterations=step)
                row.update(metric.result(code.n, include_steps=mode == 'capped'))
                results.append(row)
                logging.info('%s', json.dumps(row))
    return results


def build_parser():
    parser = argparse.ArgumentParser(description='Single-device I-FGMP training and testing')
    parser.add_argument('--mode', choices=('train', 'test'), default=RUN_SETTINGS['mode'])
    parser.add_argument('--variant', choices=PRESETS, default=RUN_SETTINGS['variant'])
    parser.add_argument('--code', choices=CODE_NAMES, default=RUN_SETTINGS['code'])
    parser.add_argument('--checkpoint', default=RUN_SETTINGS['checkpoint'])
    parser.add_argument('--device', default='auto', help='auto, cpu, or a single CUDA device, e.g. cuda:0')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--d_model', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=1000)
    parser.add_argument('--train_batches_per_epoch', type=int, default=1000)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--eta_min', type=float, default=5e-7)
    parser.add_argument('--test_batch_size', type=int, default=1024)
    parser.add_argument('--test_ebn0', type=float, nargs='+', default=[4, 5, 6])
    parser.add_argument('--steps', type=int, nargs='+', help='test iteration budgets; defaults to 12 or 60')
    parser.add_argument('--test_min_frame_errors', type=int, default=100)
    parser.add_argument('--test_min_samples', type=int, default=100000)
    parser.add_argument('--test_max_samples', type=int, default=1000000000)
    parser.add_argument('--no_importance_sampling', dest='importance_sampling', action='store_false',
                        help='disable testing importance sampling above 5 dB')
    parser.add_argument('--output_dir', default='outputs')
    return parser


def validate_args(args, parser):
    for name in ('d_model', 'epochs', 'train_batches_per_epoch', 'batch_size',
                 'test_batch_size', 'test_max_samples'):
        if getattr(args, name) <= 0:
            parser.error(f'--{name} must be positive')
    if args.workers < 0 or args.test_min_samples < 0 or args.test_min_frame_errors < 0:
        parser.error('workers and testing thresholds must be nonnegative')
    if not 0 <= args.seed < 2**32:
        parser.error('--seed must be between 0 and 2**32 - 1')
    if not math.isfinite(args.lr) or not math.isfinite(args.eta_min) or not 0 <= args.eta_min <= args.lr or args.lr <= 0:
        parser.error('learning rates must satisfy 0 <= eta_min <= lr and lr > 0')
    if not all(math.isfinite(value) for value in args.test_ebn0):
        parser.error('--test_ebn0 must contain finite values')
    if args.steps is not None and any(step <= 0 for step in args.steps):
        parser.error('--steps must contain positive integers')
    if args.mode == 'train' and (args.checkpoint or args.steps is not None):
        parser.error('--checkpoint and --steps are for --mode test')
    if args.mode == 'test' and not args.checkpoint:
        parser.error('--mode test requires --checkpoint')


def main():
    parser = build_parser()
    args = parser.parse_args()
    validate_args(args, parser)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else torch.device(args.device)
    if device.type not in ('cpu', 'cuda'):
        parser.error('--device must select cpu or a single CUDA device')
    if device.type == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; install a CUDA-enabled PyTorch or use --device cpu')
    checkpoint = None
    if args.mode == 'test':
        checkpoint_path = Path(args.checkpoint).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = ROOT / checkpoint_path
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        config = checkpoint['config']
        args.code, args.variant, args.d_model = config['code'], config['variant'], config['d_model']
        if args.variant not in PRESETS or not isinstance(args.d_model, int) or args.d_model <= 0:
            parser.error('Invalid model configuration in checkpoint')
    set_seed(args.seed)
    code = load_code(args.code)
    model = IFGMP(code, args.d_model)
    if checkpoint is not None:
        for name in ('src_mask_VN', 'src_mask_CN'):
            if not torch.equal(checkpoint['model_state'][name], getattr(model, name)):
                raise ValueError('Checkpoint graph differs from the supplied parity-check matrix')
        model.load_state_dict(checkpoint['model_state'], strict=True)
    model.to(device)
    output_root = Path(args.output_dir).expanduser()
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    run_dir = output_root / f'{args.code}_{args.variant}_{args.mode}_{datetime.now():%Y%m%d-%H%M%S-%f}'
    run_dir.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format='%(message)s', force=True,
                        handlers=[logging.FileHandler(run_dir / 'logging.txt', encoding='utf-8'),
                                  logging.StreamHandler()])
    logging.info('Run directory: %s', run_dir)
    logging.info('Device=%s Code=%s Variant=%s Parameters=%d',
                 device, args.code, args.variant, sum(parameter.numel() for parameter in model.parameters()))
    if args.mode == 'train':
        logging.info('Training preset: %s', PRESETS[args.variant])
        train(model, code, device, args, run_dir)
    else:
        results = evaluate(model, code, device, args)
        columns = list(dict.fromkeys(key for row in results for key in row))
        with (run_dir / 'results.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(results)


if __name__ == '__main__':
    main()
