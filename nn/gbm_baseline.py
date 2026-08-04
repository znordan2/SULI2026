"""Gradient-boosted-tree baseline, for comparison against the MLP.

Reads a prepare_dataset.py run and fits sklearn's HistGradientBoostingRegressor
to exactly the same feature matrix train.py's MLP sees -- same rows, same
columns, same normalization -- then scores it against real shots the same way
validate_real.py does. So any difference in the reported metrics is
attributable to the model class alone.

Why bother: the feature matrix here is ~30 columns of tabular data (log Te at
a handful of rho points, log ne likewise, log vb per channel, plus engineered
gradient features). Boosted trees are usually strong in that regime, and two
properties matter for this problem specifically:

  - Trees split on rank, so monotone transforms are no-ops. The log/z-score
    step in _normalize_splits -- whose statistics are fitted on *synthetic*
    train data and then applied to *real* data at validation time -- simply
    doesn't affect a tree. (This removes the normalization as an error source;
    it does NOT make trees immune to distribution shift itself, since split
    thresholds still land where the training distribution put them.)
  - A split only asks which side of a threshold a value falls on, so extreme
    inputs don't propagate the way they do through linear layers. The
    GRAD_NORM_CLIP guard in compute_gradients.py exists because z-scored
    gradient features can land tens of sigma out; a tree needs no such guard.

What this does not replace: the heteroscedastic head and deep-ensemble
aleatoric/epistemic decomposition. The tree analogue is quantile regression
(--quantiles), which yields prediction intervals directly and is reported here
with the same nominal-vs-empirical coverage table validate_real prints, so it
can be compared against the Gaussian-NLL ensemble's calibration.

Usage:
    python gbm_baseline.py --data-run run_20260803_101648
    python gbm_baseline.py --data-run <run> --data-dir <dir> --quantiles
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np

import evaluate
import validate_real


DEFAULT_REAL_RUN = os.path.join('..', 'dataAcquisition', 'databaseBuilding',
                                'real_validation_rawvb', 'run_20260723_151230')

# Deliberately close to sklearn's defaults. The point of a baseline is what an
# untuned model of this class achieves, not what it reaches after the same
# tuning effort the MLP has already had.
GBM_KWARGS = {
    'max_iter': 500,
    'learning_rate': 0.08,
    'max_leaf_nodes': 31,
    'l2_regularization': 1.0,
    'early_stopping': True,
    # The MLP early-stops on the explicit X_val split. HistGradientBoosting
    # can't take an eval set, so it carves its own validation slice out of
    # X_train at the same fraction. X_val is left untouched rather than folded
    # into training, which would hand the GBM more data than the MLP had.
    'validation_fraction': 0.15,
    'n_iter_no_change': 20,
}


def _load_prepared(data_run, data_dir):
    """Loads a prepare_dataset.py run's splits and the path it lives at."""
    data_dir_path = os.path.join(data_dir, data_run)
    npz = np.load(os.path.join(data_dir_path, 'data.npz'))
    with open(os.path.join(data_dir_path, 'metadata.json')) as f:
        metadata = json.load(f)
    splits = {k: npz[k] for k in ('X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test')}
    return splits, metadata, data_dir_path


def _fit(X_train, y_train, seed, **overrides):
    from sklearn.ensemble import HistGradientBoostingRegressor
    kwargs = {**GBM_KWARGS, **overrides}
    model = HistGradientBoostingRegressor(random_state=seed, **kwargs)
    model.fit(X_train, y_train)
    return model


def _real_inputs(data_dir_path, real_run_dir):
    """Builds the real-shot feature matrix exactly as validate_real does.

    Reuses validate_real's own helpers rather than reimplementing the
    transform, so the GBM cannot accidentally be scored on differently-prepared
    inputs than the MLP it's being compared against.
    """
    stats = validate_real._load_frozen_stats(data_dir_path)
    real_data = validate_real._load_real_run(real_run_dir)
    real_data, n_dropped = validate_real._filter_complete_channels(
        real_data, stats['selected_vb_channels']
    )
    X_real = validate_real._transform_real_data(real_data, stats)
    return X_real, real_data['Zeff'], real_data['shot_nums'], n_dropped


def _coverage(y_true, lower, upper, nominal):
    return {'nominal': nominal, 'empirical': float(((y_true >= lower) & (y_true <= upper)).mean())}


def run(data_run, data_dir='prepared_data', real_run_dir=DEFAULT_REAL_RUN,
        seeds=(5, 60, 3000), quantiles=False):
    splits, metadata, data_dir_path = _load_prepared(data_run, data_dir)
    X_real, y_real, shot_nums, n_dropped = _real_inputs(data_dir_path, real_run_dir)

    print(f"data_run           : {data_run}")
    print(f"  vb channels      : {metadata['selected_vb_channels']}")
    print(f"  equilibrium feats: {'ON' if metadata.get('equilibrium_features') else 'OFF'}")
    print(f"  gradient feats   : {'ON' if metadata.get('gradient_features') else 'OFF'}")
    print(f"  X columns        : {splits['X_train'].shape[1]}")
    print(f"  n_train          : {len(splits['y_train'])}")
    print(f"real validation    : {real_run_dir}")
    print(f"  rows             : {len(y_real)} ({n_dropped} dropped for bad vb channels)\n")

    rows = []
    for seed in seeds:
        model = _fit(splits['X_train'], splits['y_train'], seed)
        pred_test = model.predict(splits['X_test'])
        _, synth_metrics = evaluate._compute_metrics(pred_test, splits['y_test'])

        pred_real = model.predict(X_real)
        _, row_metrics = evaluate._compute_metrics(pred_real, y_real)
        shot_metrics, n_shots = validate_real._shot_grouped_metrics(shot_nums, y_real, pred_real)

        rows.append({'seed': seed, 'n_trees': int(model.n_iter_),
                     'synthetic_test': synth_metrics, 'per_row': row_metrics,
                     'per_shot': shot_metrics, 'n_shots': n_shots})
        print(f"seed {seed:>5}  trees {model.n_iter_:>4}  "
              f"per-shot MAE {shot_metrics['mae']:.4f}  R2 {shot_metrics['r2']:.4f}  "
              f"bias {shot_metrics['bias']:+.4f}  | per-row MAE {row_metrics['mae']:.4f}")

    summary = {}
    for scope in ('per_row', 'per_shot'):
        for metric in ('mae', 'rmse', 'r2', 'bias'):
            vals = np.array([r[scope][metric] for r in rows])
            summary[f'{scope}_{metric}_mean'] = float(vals.mean())
            summary[f'{scope}_{metric}_std'] = float(vals.std())
    print(f"\nmean over {len(seeds)} seeds: per-shot MAE "
          f"{summary['per_shot_mae_mean']:.4f} +/- {summary['per_shot_mae_std']:.4f}   "
          f"R2 {summary['per_shot_r2_mean']:.4f} +/- {summary['per_shot_r2_std']:.4f}")

    calibration = None
    if quantiles:
        print("\nQuantile regression (tree analogue of the heteroscedastic head):")
        calibration = []
        for nominal, (lo_q, hi_q) in {0.5: (0.25, 0.75), 0.68: (0.16, 0.84),
                                       0.8: (0.10, 0.90), 0.95: (0.025, 0.975)}.items():
            lower = _fit(splits['X_train'], splits['y_train'], seeds[0],
                         loss='quantile', quantile=lo_q).predict(X_real)
            upper = _fit(splits['X_train'], splits['y_train'], seeds[0],
                         loss='quantile', quantile=hi_q).predict(X_real)
            cov = _coverage(y_real, lower, upper, nominal)
            calibration.append(cov)
            print(f"  {nominal*100:>4.0f}% -> {cov['empirical']*100:>5.1f}%")

    out = {'timestamp': datetime.now().isoformat(), 'data_run': data_run,
           'data_dir': data_dir, 'real_run_dir': real_run_dir, 'seeds': list(seeds),
           'gbm_kwargs': GBM_KWARGS, 'selected_vb_channels': metadata['selected_vb_channels'],
           'n_features': int(splits['X_train'].shape[1]), 'runs': rows,
           'summary': summary, 'calibration': calibration}
    out_dir = os.path.join('gbm_baseline', data_run)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, 'gbm_metrics.json')
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nSaved to {out_path}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--data-run', required=True, help='prepare_dataset.py run name')
    parser.add_argument('--data-dir', default='prepared_data', help='parent dir of --data-run')
    parser.add_argument('--real-run', default=DEFAULT_REAL_RUN, help='real_validation_rawvb run to score against')
    parser.add_argument('--seeds', type=int, nargs='+', default=[5, 60, 3000])
    parser.add_argument('--quantiles', action='store_true',
                        help='also fit quantile models and report interval coverage')
    args = parser.parse_args()
    run(args.data_run, args.data_dir, args.real_run, tuple(args.seeds), args.quantiles)


if __name__ == '__main__':
    main()
