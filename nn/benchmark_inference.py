"""Measures how long a forward pass takes, for the real-time claim.

Every framing of this work as a real-time diagnostic rests on the model being
fast enough to run inside the plasma control system's cycle, and nothing in the
validation output establishes that. This measures it.

Two numbers matter and they are not the same:

  - **Single-slice latency.** What a control system would see: one time-slice
    arrives, one Zeff comes out. Batch size 1, single thread, and the *tail*
    (p99) rather than the mean, because a real-time system is bounded by its
    worst case, not its average.
  - **Batch throughput.** What reprocessing an archive looks like. Much faster
    per sample, and irrelevant to the control argument.

Single-threaded by default: a PCS process is typically pinned, and on a network
this small the multi-threaded path spends more time in thread handoff than in
arithmetic. Both are reported so the difference is visible rather than assumed.

    python benchmark_inference.py
    python benchmark_inference.py --model trained_models/run_... --repeats 20000
"""

import argparse
import json
import os
import time

import numpy as np
import torch

import evaluate
import validate_real as vr

DEFAULT_MODEL = os.path.join('trained_models', 'run_20260811_155931')
DEFAULT_REAL = os.path.join('..', 'dataAcquisition', 'databaseBuilding',
                            'real_validation_rawvb_ts', 'run_20260812_114743')

# DIII-D context for the comparison. The slice spacing is this pipeline's own
# (shotStatsV2.FLATTOP_DELTA_T); the control-cycle figure is the order of
# magnitude a PCS runs at and is quoted as such, not measured here.
SLICE_SPACING_MS = 100.0
PCS_CYCLE_MS = 1.0


def _percentiles(times_us):
    return {f'p{p}': float(np.percentile(times_us, p)) for p in (50, 90, 99, 99.9)}


def benchmark(model_run=DEFAULT_MODEL, real_run=DEFAULT_REAL, data_dir='prepared_data',
              repeats=5000, warmup=500, threads=1):
    torch.set_num_threads(threads)

    run = evaluate._load_trained_run(model_run, data_dir)
    stats = vr._load_frozen_stats(run['data_dir_path'])
    real = vr._load_real_run(real_run)
    real, _ = vr._filter_complete_channels(real, stats['selected_vb_channels'])
    # Real inputs rather than random ones: a dense forward pass is
    # value-independent, but this removes the question entirely.
    X = torch.tensor(vr._transform_real_data(real, stats)).float()

    model = run['model']
    model.eval()
    n_params = sum(p.numel() for p in model.parameters())

    single = X[:1]
    with torch.no_grad():
        for _ in range(warmup):
            model(single)

        times_us = np.empty(repeats)
        for i in range(repeats):
            row = X[i % len(X):i % len(X) + 1]
            t0 = time.perf_counter()
            model(row)
            times_us[i] = (time.perf_counter() - t0) * 1e6

        # Batch: time the whole validation set at once
        t0 = time.perf_counter()
        model(X)
        batch_s = time.perf_counter() - t0

    return {
        'model_run': model_run,
        'n_parameters': int(n_params),
        'input_dim': int(X.shape[1]),
        'hidden_dims': run['metadata']['model_kwargs'].get('hidden_dims'),
        'threads': threads,
        'repeats': repeats,
        'single_slice_us': _percentiles(times_us),
        'single_slice_mean_us': float(times_us.mean()),
        'batch_rows': int(len(X)),
        'batch_total_ms': batch_s * 1e3,
        'batch_per_row_us': batch_s * 1e6 / len(X),
        'torch_version': torch.__version__,
    }


def main():
    p = argparse.ArgumentParser(description='Inference latency for the real-time claim')
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--real-run', default=DEFAULT_REAL)
    p.add_argument('--repeats', type=int, default=5000)
    p.add_argument('--threads', type=int, default=1)
    p.add_argument('-o', '--out', default=None, help='write results json here')
    args = p.parse_args()

    res = benchmark(args.model, args.real_run, repeats=args.repeats, threads=args.threads)

    print(f"{res['n_parameters']:,} parameters  ({res['input_dim']} inputs -> "
          f"{res['hidden_dims']} -> 2)   torch {res['torch_version']}, "
          f"{res['threads']} thread(s)")
    print(f"\nsingle slice (batch=1), {res['repeats']:,} calls:")
    for k, v in res['single_slice_us'].items():
        print(f"  {k:6s} {v:8.1f} us")
    print(f"  mean   {res['single_slice_mean_us']:8.1f} us")
    print(f"\nbatch of {res['batch_rows']:,}: {res['batch_total_ms']:.1f} ms total, "
          f"{res['batch_per_row_us']:.2f} us/row")

    p99_ms = res['single_slice_us']['p99'] / 1e3
    print(f"\nheadroom at p99 ({p99_ms:.3f} ms):")
    print(f"  vs {PCS_CYCLE_MS:g} ms control cycle   {PCS_CYCLE_MS / p99_ms:8.0f}x")
    print(f"  vs {SLICE_SPACING_MS:g} ms slice spacing  {SLICE_SPACING_MS / p99_ms:8.0f}x")

    if args.out:
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=2)
        print(f'\nwrote {args.out}')


if __name__ == '__main__':
    main()
