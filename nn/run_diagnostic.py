"""Joint-distribution diagnostic: does training on data with the *real*
p(Te, ne, Zeff) close the synthetic-to-real gap?

dataMaker.py samples Zeff from its own marginal KDE, independent of the Te/ne
profiles it pairs it with, so the synthetic training set has zero correlation
between Zeff and density -- while real plasmas have a strong one. A model
trained on that data is structurally unable to use the Zeff information that
lives in the Te/ne profiles.

This script tests that explanation before any effort goes into fixing the
sampler, by training the same model on three training sets and scoring all
three the same way:

    A_synthetic  dataMaker.py samples          (independent Zeff -- the status quo)
    B_real       realDataMaker.py samples      (real triples, so the joint is exact)
    C_both       both concatenated             (does synthetic coverage add anything?)

Everything except the training data is held fixed. Equilibrium features are
off in all three arms because realDataMaker.py runs don't carry them, and a
like-for-like comparison matters more here than absolute accuracy -- so arm A
will not reproduce the best equilibrium-enabled model's numbers, and isn't
meant to.

Each arm is prepared once and trained at several seeds, because per-shot MAE
varies by ~0.01 across seeds alone; single runs can't distinguish a real
effect from that.

Scoring is always validate_real against a held-out *val-shot* run with
measured (not forward-modelled) VB. The synthetic test-split loss is
deliberately not reported: each arm's test split is drawn from a different
distribution, so those numbers aren't comparable across arms, and in arms B
and C they're inflated anyway -- the real runs carry ~36 time slices per
shot and _split_samples shuffles rows, so near-duplicate slices land in both
train and test.

Usage:
    python run_diagnostic.py            # full run, ~30-60 min
    python run_diagnostic.py --smoke    # 1 seed, 2 epochs, just proves the plumbing
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np

import prepare_dataset
import train
import validate_real


# --------------------------------------------------------------------------
# Config -- the only section that should need editing between runs.
# --------------------------------------------------------------------------
DB = os.path.join('..', 'dataAcquisition', 'databaseBuilding')

# All four of these post-date the emissions.py LCFS fix; don't mix in older
# runs, whose VB was computed with the out-of-plasma emission bug.
SYNTHETIC_RUN = os.path.join(DB, 'synthetic_testing_data', 'run_20260730_101925')
REAL_RUN = os.path.join(DB, 'real_validation', 'run_20260730_103035')
VB_NOISE_MODEL = os.path.join(DB, 'vb_noise_model', 'run_20260730_111351')

# Held-out val shots, measured VB. Not the test-shot run -- that stays unused
# until there's a final number to report.
REAL_VAL_RAWVB = os.path.join(DB, 'real_validation_rawvb', 'run_20260723_151230')

REAL_TE_PATH = os.path.join('..', 'dataAcquisition', 'Te_profiles.npy')
REAL_NE_PATH = os.path.join('..', 'dataAcquisition', 'ne_profiles.npy')

# Real train-shot rows carrying *measured* VB rather than forward-modelled VB.
# Training on this has zero forward-model scatter by construction, so it bounds
# what eliminating that scatter could ever be worth.
REAL_MEASURED_RUN = os.path.join(DB, 'real_validation_rawvb', 'run_20260728_175404')

# Each arm is {'run_dirs': [...], 'prepare': {overrides merged onto PREPARE_KWARGS}}.
ARMS = {
    'A_synthetic': {'run_dirs': [SYNTHETIC_RUN]},
    # vb10's residual scatter is roughly double its neighbours' (between-shot
    # sigma 0.74 vs ~0.38), so it may be costing more than it contributes.
    'A_no_vb10': {'run_dirs': [SYNTHETIC_RUN],
                  'prepare': {'vb_channels': [7, 8, 9, 11, 12]}},
    'D_measured_vb': {'run_dirs': [REAL_MEASURED_RUN]},
    'D_measured_no_vb10': {'run_dirs': [REAL_MEASURED_RUN],
                           'prepare': {'vb_channels': [7, 8, 9, 11, 12]}},
}

SEEDS = [5, 60, 3000]

PREPARE_KWARGS = {
    'vb_channels': list(range(7, 13)),
    'use_gradient_features': True,
    # Must stay False: realDataMaker.py runs have no equilibrium array, so
    # arms B and C would raise, and arm A would be scored on a wider feature
    # set than the other two.
    'use_equilibrium_features': False,
    'zeff_bounds': (1, 10),
    'ne_percentiles': (0.0001, 99.9),
    'seed': 1000,
}

TRAIN_KWARGS = {
    'model_name': 'mlp',
    'model_kwargs': {'hidden_dims': (256, 128), 'dropout': 0.01},
    'batch_size': 32,
    'lr': 1e-3,
    'weight_decay': 1e-4,
    'epoch_count': 75,
    'patience': 20,
    'vb_noise_model_dir': VB_NOISE_MODEL,
}

OUT_ROOT = 'diagnostics'
MAKE_PLOTS = False  # 9 runs' worth of figures nobody reads; metrics json is still written


# --------------------------------------------------------------------------

def _normalized_run(run_dir, cache_dir):
    """Returns a run directory that satisfies _load_runs' schema, materializing
    a patched copy if the original is missing 'rho' or 'vb_channels'.

    realVBMaker.py runs predating the schema fix don't save either -- they were
    only ever consumed by validate_real, which doesn't need them. Using one as
    *training* data goes through _load_runs, which does. Rather than refetch
    from MDSplus (hours) this writes a copy with the two fields filled in;
    rho is the standard 0..1 profile grid every other stage assumes, and the
    channel names are positional.

    Returns run_dir unchanged when nothing is missing, so runs written by the
    fixed realVBMaker.py skip the copy entirely.
    """
    data = np.load(os.path.join(run_dir, 'data.npz'))
    with open(os.path.join(run_dir, 'metadata.json')) as f:
        metadata = json.load(f)
    if 'rho' in data and 'vb_channels' in metadata:
        return run_dir

    out = os.path.join(cache_dir, os.path.basename(run_dir) + '_normalized')
    if os.path.exists(os.path.join(out, 'data.npz')):
        return out
    os.makedirs(out, exist_ok=True)
    arrays = {k: data[k] for k in data.files}
    arrays.setdefault('rho', np.linspace(0, 1, data['Te'].shape[1]))
    metadata.setdefault('vb_channels', [f'vb{i + 1}' for i in range(data['vb'].shape[1])])
    metadata['normalized_from'] = run_dir
    np.savez(os.path.join(out, 'data.npz'), **arrays)
    with open(os.path.join(out, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"  normalized {run_dir} -> {out} (added rho / vb_channels)")
    return out


def _run_arm(arm_name, arm_spec, prepared_dir, models_dir, seeds, train_kwargs):
    """Prepares one arm's dataset once, then trains and scores it at each seed.

    The dataset is prepared once rather than per seed: prepare_dataset is
    deterministic given its own seed, so re-running it per training seed would
    burn minutes to produce identical arrays.

    Returns:
        (rows, prep_metadata): rows is one dict per seed with that seed's
        per-row and per-shot metrics; prep_metadata is the arm's prepared-data
        metadata, for sample counts and provenance.
    """
    cache_dir = os.path.join(os.path.dirname(prepared_dir), 'normalized_runs')
    run_dirs = [_normalized_run(d, cache_dir) for d in arm_spec['run_dirs']]
    prepare_kwargs = {**PREPARE_KWARGS, **arm_spec.get('prepare', {})}
    print(f"\n{'=' * 70}\n{arm_name}: preparing from {len(run_dirs)} run(s), "
          f"vb_channels={prepare_kwargs['vb_channels']}\n{'=' * 70}")
    prep = prepare_dataset.prepare_dataset(
        run_dirs, REAL_TE_PATH, REAL_NE_PATH, out_dir=prepared_dir, **prepare_kwargs
    )
    # train_model takes a bare run name and joins it onto data_dir itself,
    # while prepare_dataset hands back a full path.
    data_run = os.path.basename(prep['save_dir'])
    with open(os.path.join(prep['save_dir'], 'metadata.json')) as f:
        prep_metadata = json.load(f)

    rows = []
    for seed in seeds:
        print(f"\n--- {arm_name} | seed {seed}")
        trained = train.train_model(
            data_run, data_dir=prepared_dir, out_dir=models_dir, seed=seed, **train_kwargs
        )
        # data_dir must match what prepare_dataset wrote to: validate_real
        # resolves the model's frozen normalization stats through it, and a
        # mismatch silently transforms real data with the wrong stats.
        result = validate_real.validate_real(
            trained['run_dir'], REAL_VAL_RAWVB, data_dir=prepared_dir, make_plots=MAKE_PLOTS
        )
        rows.append({
            'arm': arm_name,
            'seed': seed,
            'model_run_dir': trained['run_dir'],
            'per_row': result['metrics'],
            'per_shot': result['shot_metrics'],
            'epochs_run': len(trained['train_losses']),
        })

    return rows, prep_metadata


def _summarize(rows_by_arm):
    """Aggregates per-seed metrics into mean +/- std per arm and prints a table."""
    summary = {}
    for arm, rows in rows_by_arm.items():
        summary[arm] = {}
        for scope in ('per_row', 'per_shot'):
            for metric in ('mae', 'rmse', 'r2'):
                vals = np.array([r[scope][metric] for r in rows])
                summary[arm][f'{scope}_{metric}_mean'] = float(vals.mean())
                summary[arm][f'{scope}_{metric}_std'] = float(vals.std())
        summary[arm]['n_seeds'] = len(rows)

    print(f"\n{'=' * 70}\nDIAGNOSTIC SUMMARY (held-out val shots, measured VB)\n{'=' * 70}")
    print(f"{'arm':<14} {'per-shot MAE':>18} {'per-shot R2':>18} {'per-row MAE':>18}")
    print('-' * 70)
    for arm, s in summary.items():
        print(f"{arm:<14} "
              f"{s['per_shot_mae_mean']:>10.4f} +/- {s['per_shot_mae_std']:<5.4f} "
              f"{s['per_shot_r2_mean']:>10.4f} +/- {s['per_shot_r2_std']:<5.4f} "
              f"{s['per_row_mae_mean']:>10.4f} +/- {s['per_row_mae_std']:<5.4f}")

    print("\nHow to read this:")
    print("  D vs A       -> D trains on measured VB, so it has no forward-model scatter.")
    print("                  The gap is the total prize available from reducing that scatter.")
    print("  no_vb10 arms -> whether dropping the noisiest channel helps. If it helps in A but")
    print("                  not in D, the problem is vb10's *forward model*, not the channel.")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true',
                        help='1 seed, 2 epochs -- checks the plumbing without the full runtime')
    args = parser.parse_args()

    seeds = SEEDS[:1] if args.smoke else SEEDS
    train_kwargs = dict(TRAIN_KWARGS)
    if args.smoke:
        train_kwargs.update({'epoch_count': 2, 'patience': None})

    now = datetime.now()
    run_root = os.path.join(OUT_ROOT, f"run_{now.strftime('%Y%m%d_%H%M%S')}"
                                      + ('_smoke' if args.smoke else ''))
    prepared_dir = os.path.join(run_root, 'prepared_data')
    models_dir = os.path.join(run_root, 'trained_models')
    os.makedirs(run_root, exist_ok=True)

    rows_by_arm = {}
    prep_by_arm = {}
    for arm_name, arm_spec in ARMS.items():
        rows_by_arm[arm_name], prep_by_arm[arm_name] = _run_arm(
            arm_name, arm_spec, prepared_dir, models_dir, seeds, train_kwargs
        )

    summary = _summarize(rows_by_arm)

    out = {
        'timestamp': now.isoformat(),
        'smoke': args.smoke,
        'arms': {k: v for k, v in ARMS.items()},
        'seeds': seeds,
        'prepare_kwargs': {k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in PREPARE_KWARGS.items()},
        'train_kwargs': train_kwargs,
        'real_validation_run': REAL_VAL_RAWVB,
        'n_samples': {arm: {'train': m['n_train'], 'val': m['n_val'], 'test': m['n_test']}
                      for arm, m in prep_by_arm.items()},
        'summary': summary,
        'runs': [r for rows in rows_by_arm.values() for r in rows],
    }
    out_path = os.path.join(run_root, 'diagnostic_results.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == '__main__':
    main()
