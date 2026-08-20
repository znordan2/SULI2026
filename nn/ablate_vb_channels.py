"""Which inputs does the trained model actually lean on, across a whole run?

`investigate_shot.py --ablate-sweep` answers this for one discharge, which is an
anecdote: the chords weight differently depending on where the emission sits, so
a channel that dominates one shot need not dominate generally. This runs the
same ablation over every row of a validation run.

Each input is set to its training-set mean (normalized value 0) with everything
else left alone, and two different things are measured, because they answer
different questions:

  - **RMS shift** in the prediction: how much the model *leans* on that input.
  - **Delta MAE** against the reference Zeff: how much accuracy actually depends
    on it. An input can move the prediction a lot and make it no worse, which
    means the model is using it to express something the other inputs already
    carry.

This is inference-time ablation on a fixed network. It is not the same
experiment as retraining without an input (RESULTS.md section 3.2), where the
network can re-learn the same information through the remaining channels.
Expect larger effects here, and do not read these as "what would happen if we
removed this diagnostic".

    python ablate_vb_channels.py
    python ablate_vb_channels.py --all-inputs -o vb_ablation.json
"""

import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

import evaluate
import validate_real as vr

DEFAULT_MODEL = os.path.join('trained_models', 'run_20260811_155931')
DEFAULT_RUN = os.path.join('..', 'dataAcquisition', 'databaseBuilding',
                           'real_validation_rawvb_ts', 'run_20260812_114743')


def _predict(model, X, scale):
    mu, sigma = evaluate._predict(model, torch.tensor(X).float())
    return mu


def input_labels(stats):
    """Human-readable name per input column, in _normalize_splits' order."""
    rho = np.linspace(0, 1, 100)[stats['subsample_idx']]
    labels = [f'Te(rho={r:.2f})' for r in rho]
    labels += [f'ne(rho={r:.2f})' for r in rho]
    labels += [f'vb{c + 1}' for c in stats['selected_vb_channels']]
    return labels


def ablate(model_run=DEFAULT_MODEL, real_run=DEFAULT_RUN, data_dir='prepared_data',
           all_inputs=False):
    run = evaluate._load_trained_run(model_run, data_dir)
    stats = vr._load_frozen_stats(run['data_dir_path'])
    real = vr._load_real_run(real_run)
    real, n_dropped = vr._filter_complete_channels(real, stats['selected_vb_channels'])

    X = vr._transform_real_data(real, stats)
    y = real['Zeff']
    labels = input_labels(stats)
    if len(labels) != X.shape[1]:
        raise SystemExit(f'{len(labels)} labels for {X.shape[1]} columns -- this model '
                         f'uses feature groups this script does not name')

    scale = float(run['metadata'].get('sigma_scale', 1.0) or 1.0)
    base = _predict(run['model'], X, scale)
    base_mae = float(np.abs(base - y).mean())
    base_r2 = float(1 - ((base - y) ** 2).sum() / ((y - y.mean()) ** 2).sum())

    n_vb = len(stats['selected_vb_channels'])
    cols = range(X.shape[1]) if all_inputs else range(X.shape[1] - n_vb, X.shape[1])

    rows = []
    for col in cols:
        Xa = X.copy()
        Xa[:, col] = 0.0
        pred = _predict(run['model'], Xa, scale)
        d = pred - base
        rows.append({
            'input': labels[col], 'column': int(col),
            'mean_shift': float(d.mean()),
            'rms_shift': float(np.sqrt((d ** 2).mean())),
            'max_abs_shift': float(np.abs(d).max()),
            'mae': float(np.abs(pred - y).mean()),
            'r2': float(1 - ((pred - y) ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        })
        rows[-1]['delta_mae'] = rows[-1]['mae'] - base_mae

    rows.sort(key=lambda r: -r['rms_shift'])
    return {
        'model_run': model_run, 'real_run': real_run,
        'n_rows': int(len(y)), 'n_shots': int(len(np.unique(real['shot_nums']))),
        'split_composition': vr._split_composition(real['shot_nums']),
        'baseline': {'mae': base_mae, 'r2': base_r2},
        'ablations': rows,
    }


def plot(res, out_path, figsize=(13, 5.5), dpi=200):
    rows = res['ablations'][::-1]          # most influential ends up on top
    names = [r['input'] for r in rows]
    rms = [r['rms_shift'] for r in rows]
    dmae = [r['delta_mae'] for r in rows]
    # One colour per input, shared across both panels, so a bar can be tracked
    # from the "leans on it" panel to the "accuracy depends on it" panel.
    colors = plt.get_cmap('viridis')(np.linspace(0.15, 0.9, len(rows)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=True)
    ax1.barh(names, rms, color=colors)
    ax1.set_xlabel(r'RMS shift in predicted $Z_{eff}$')
    ax1.set_title('how much the model leans on it', fontsize=11)

    ax2.barh(names, dmae, color=colors)
    ax2.axvline(0, color='0.3', lw=1.2)
    ax2.set_xlabel(r'$\Delta$MAE when removed')
    ax2.set_title('how much accuracy depends on it', fontsize=11)

    for ax in (ax1, ax2):
        ax.grid(alpha=0.15, axis='x')
        ax.set_axisbelow(True)

    fig.suptitle(f"input ablation — {res['n_rows']:,} rows / {res['n_shots']} shots, "
                 f"baseline MAE {res['baseline']['mae']:.4f}", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'saved {out_path}')


def main():
    p = argparse.ArgumentParser(description='Input ablation over a validation run')
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--real-run', default=DEFAULT_RUN)
    p.add_argument('--all-inputs', action='store_true',
                   help='ablate every input, not just the VB channels')
    p.add_argument('-o', '--out', default=None, help='write results json here')
    p.add_argument('--fig', default=None)
    args = p.parse_args()

    res = ablate(args.model, args.real_run, all_inputs=args.all_inputs)
    b = res['baseline']
    print(f"{res['n_rows']:,} rows / {res['n_shots']} shots  "
          f"split={res['split_composition']}")
    print(f"baseline: MAE {b['mae']:.4f}, R2 {b['r2']:.4f}\n")
    print(f"  {'input':>16}{'mean shift':>12}{'RMS shift':>11}"
          f"{'MAE':>9}{'dMAE':>9}{'R2':>9}")
    for r in res['ablations']:
        print(f"  {r['input']:>16}{r['mean_shift']:+12.4f}{r['rms_shift']:11.4f}"
              f"{r['mae']:9.4f}{r['delta_mae']:+9.4f}{r['r2']:9.4f}")

    tag = 'all_inputs' if args.all_inputs else 'vb'
    fig = args.fig or os.path.join('poster_figures', f'ablation_{tag}_val.png')
    os.makedirs(os.path.dirname(fig), exist_ok=True)
    plot(res, fig)
    if args.out:
        with open(args.out, 'w') as f:
            json.dump(res, f, indent=2)
        print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
