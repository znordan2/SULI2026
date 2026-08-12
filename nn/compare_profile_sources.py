"""Scores one trained model against ZIPFIT profiles and raw-TS profiles, paired.

The two validation runs (see databaseBuilding/ts_profile_variant.py) carry
byte-identical vb, Zeff and rows, so the profile source is the only thing that
differs. That makes the comparison paired rather than two independent samples:
every row has a ZIPFIT residual and a TS residual for the same shot, the same
time, the same measured brightness and the same label. A paired test over
thousands of matched rows resolves differences an aggregate MAE comparison
would bury, and -- more usefully -- it lets the difference be attributed:

    python compare_profile_sources.py trained_models/run_X \\
        ../dataAcquisition/databaseBuilding/real_validation_rawvb/run_A \\
        ../dataAcquisition/databaseBuilding/real_validation_rawvb_ts/run_B

What to read out of it: if the per-row residuals track each other tightly, the
model is reading the same physics from both sources and any gap is noise
sensitivity. If they scatter, the profile source is changing what the model
sees. The breakdown by TS max rho-gap is the one that says whether degradation
follows interpolation strain -- which is what decides how much a spline would
buy, and where.

Caveat worth carrying into any conclusion: the model was trained on synthetic
profiles sampled from KDEs fit to ZIPFIT, so its training distribution is
smooth by construction. TS underperforming here reads as "a model trained on
smooth profiles dislikes jagged ones", not "TS is worse for control".
"""

import argparse
import json
import os
import sys
from datetime import datetime

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import validate_real as vr

# the (shot, snapshot_time_ms) -> _v3 row lookup, so TS quality columns can be
# attached to whichever rows survived _filter_complete_channels
sys.path.insert(0, os.path.join('..', 'dataAcquisition', 'databaseBuilding'))
from ts_profile_variant import _v3_row_index

TOKSEARCH_DIR = os.path.join('..', 'toksearch')
TS_QUALITY = 'ts_quality_v3.npz'

ZIPFIT_COLOR = '#eb6834'
TS_COLOR = '#2a78d6'
METRIC_KEYS = ('mae', 'rmse', 'bias', 'sigma', 'r2')


def _check_paired(zipfit, ts):
    """Fails loudly if the two runs did not survive filtering identically.

    vb is identical across the runs and _filter_complete_channels keys off vb
    alone, so the same rows should drop from both. Everything downstream is
    meaningless if that is not true, so it is checked rather than assumed.
    Note vb itself is full of NaN and would need equal_nan to compare -- the
    row keys and labels are the honest thing to check, and they have no NaN.
    """
    n_z, n_t = len(zipfit['y_real']), len(ts['y_real'])
    if n_z != n_t:
        raise SystemExit(
            f'runs are not paired: {n_z} ZIPFIT rows vs {n_t} TS rows survived the '
            f'VB channel filter. They must be derived from one another via '
            f'ts_profile_variant.py, not built by two separate realVBMaker runs.')
    for key in ('shot_nums', 'snapshot_time_ms', 'y_real'):
        if not np.array_equal(zipfit[key], ts[key]):
            raise SystemExit(f'runs are not paired: {key} differs between them')


def _attach_ts_quality(shot_nums, snapshot_time_ms, toksearch_dir=TOKSEARCH_DIR):
    """Per-row TS quality columns for the rows that made it through filtering."""
    rows = _v3_row_index(shot_nums, snapshot_time_ms, toksearch_dir)
    q = np.load(os.path.join(toksearch_dir, TS_QUALITY))
    return pd.DataFrame({k: q[k][rows] for k in q.files})


def _binned(frame, column, value, bins, labels=None):
    """Mean of `value` within quantile bins of `column`, plus bin edges."""
    edges = np.unique(np.nanquantile(frame[column], np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    cut = pd.cut(frame[column], edges, include_lowest=True, labels=labels)
    grouped = frame.groupby(cut, observed=True)[value].agg(['mean', 'count'])
    grouped.index = [f'{iv.left:.4g}–{iv.right:.4g}' for iv in grouped.index]
    return grouped


def compare(model_run, zipfit_run, ts_run, data_dir='prepared_data',
            toksearch_dir=TOKSEARCH_DIR, out_dir=None, make_plots=True):
    """Runs both validations and writes the paired comparison."""
    # Each arm gets its own directory under out_dir. Both used to land on
    # validate_real's default path, so the TS run overwrote the ZIPFIT run's
    # metrics json and predictions csv -- and whichever ran last overwrote any
    # earlier scoring of this model against a different shot split.
    out_dir = out_dir or os.path.join(model_run, 'profile_source_comparison')
    print(f'--- ZIPFIT: {zipfit_run}')
    zipfit = vr.validate_real(model_run, zipfit_run, data_dir=data_dir, make_plots=False,
                              save_dir=os.path.join(out_dir, 'zipfit'))
    print(f'--- TS:     {ts_run}')
    ts = vr.validate_real(model_run, ts_run, data_dir=data_dir, make_plots=False,
                          save_dir=os.path.join(out_dir, 'ts'))
    _check_paired(zipfit, ts)

    n = len(zipfit['y_real'])
    abs_z, abs_t = np.abs(zipfit['residuals']), np.abs(ts['residuals'])
    delta = abs_t - abs_z              # negative => TS closer on that row
    ts_wins = float((delta < 0).mean())

    # Wilcoxon rather than a paired t-test: Zeff residuals are heavy-tailed, and
    # the question is whether TS is typically closer, not whether the mean gap
    # is nonzero.
    try:
        w_stat, w_p = stats.wilcoxon(abs_t, abs_z)
    except ValueError:
        w_stat, w_p = float('nan'), float('nan')

    frame = _attach_ts_quality(zipfit['shot_nums'], zipfit['snapshot_time_ms'], toksearch_dir)
    frame['delta'] = delta
    frame['abs_zipfit'] = abs_z
    frame['abs_ts'] = abs_t
    frame['zeff_true'] = zipfit['y_real']

    summary = {
        'n_rows': int(n),
        'n_shots': int(len(np.unique(zipfit['shot_nums']))),
        'model_run': model_run,
        'zipfit_run': zipfit_run,
        'ts_run': ts_run,
        'row_metrics': {'zipfit': zipfit['metrics'], 'ts': ts['metrics']},
        'shot_metrics': {'zipfit': zipfit['shot_metrics'], 'ts': ts['shot_metrics']},
        'paired': {
            'ts_win_rate': ts_wins,
            'mean_delta_abs_residual': float(delta.mean()),
            'median_delta_abs_residual': float(np.median(delta)),
            'residual_correlation': float(np.corrcoef(zipfit['residuals'], ts['residuals'])[0, 1]),
            'wilcoxon_stat': float(w_stat),
            'wilcoxon_p': float(w_p),
        },
        'timestamp': datetime.now().isoformat(),
    }

    # ---- report -----------------------------------------------------------
    print(f'\n{n} paired rows over {summary["n_shots"]} shots\n')
    print(f'{"":18} {"ZIPFIT":>12} {"TS":>12} {"delta":>12}')
    for scope, key in (('per row', 'row_metrics'), ('per shot', 'shot_metrics')):
        print(f'  [{scope}]')
        for m in METRIC_KEYS:
            a, b = summary[key]['zipfit'][m], summary[key]['ts'][m]
            print(f'  {m:16} {a:12.4f} {b:12.4f} {b - a:+12.4f}')
    p = summary['paired']
    print(f'\n  TS closer on            {p["ts_win_rate"]*100:.1f}% of rows')
    print(f'  median delta|residual|  {p["median_delta_abs_residual"]:+.4f}  (negative favours TS)')
    print(f'  residual correlation    {p["residual_correlation"]:.3f}')
    print(f'  Wilcoxon p              {p["wilcoxon_p"]:.3g}')

    breakdowns = {}
    for col in ('ts_max_gap', 'ts_rho_min', 'ts_n_valid'):
        table = _binned(frame, col, 'delta', bins=5)
        if table is None:
            continue
        breakdowns[col] = {'bins': list(table.index),
                           'mean_delta': table['mean'].tolist(),
                           'count': table['count'].tolist()}
        print(f'\n  mean delta|residual| by {col}:')
        for label, row in table.iterrows():
            print(f'    {label:>18}  {row["mean"]:+.4f}   (n={int(row["count"])})')
    summary['breakdowns'] = breakdowns

    # ---- save -------------------------------------------------------------
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, 'comparison.json'), 'w') as f:
        json.dump(summary, f, indent=2)
    pd.DataFrame({
        'shot': zipfit['shot_nums'], 'snapshot_time_ms': zipfit['snapshot_time_ms'],
        'zeff_true': zipfit['y_real'],
        'pred_zipfit': zipfit['model_pred'], 'pred_ts': ts['model_pred'],
        'resid_zipfit': zipfit['residuals'], 'resid_ts': ts['residuals'],
        'delta_abs_residual': delta,
        'ts_max_gap': frame['ts_max_gap'], 'ts_n_valid': frame['ts_n_valid'],
    }).to_csv(os.path.join(out_dir, 'paired_rows.csv'), index=False)

    if make_plots:
        _plot(zipfit, ts, frame, delta, out_dir)
    print(f'\nSaved to {out_dir}')
    return summary


def _plot(zipfit, ts, frame, delta, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 10))

    ax = axes[0, 0]
    lim = np.nanpercentile(np.abs(np.r_[zipfit['residuals'], ts['residuals']]), 99.5)
    ax.scatter(zipfit['residuals'], ts['residuals'], s=5, alpha=0.15,
               color=TS_COLOR, edgecolors='none')
    ax.plot([-lim, lim], [-lim, lim], color='#898781', lw=1.5, ls='--', label='identical')
    ax.axhline(0, color='#c3c2b7', lw=1); ax.axvline(0, color='#c3c2b7', lw=1)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel('ZIPFIT residual'); ax.set_ylabel('TS residual')
    ax.set_title(f'Paired residuals (r = {np.corrcoef(zipfit["residuals"], ts["residuals"])[0,1]:.3f})')
    ax.legend(frameon=False)

    ax = axes[0, 1]
    span = np.nanpercentile(np.abs(delta), 99)
    ax.hist(delta, bins=80, range=(-span, span), color=TS_COLOR, alpha=0.85)
    ax.axvline(0, color='#898781', lw=1.5, ls='--')
    ax.set_xlabel('|TS residual| − |ZIPFIT residual|')
    ax.set_ylabel('rows')
    ax.set_title(f'TS closer on {(delta < 0).mean()*100:.1f}% of rows')

    ax = axes[1, 0]
    for label, key, color in (('ZIPFIT', 'abs_zipfit', ZIPFIT_COLOR), ('TS', 'abs_ts', TS_COLOR)):
        table = _binned(frame, 'ts_max_gap', key, bins=6)
        if table is None:
            continue
        ax.plot(range(len(table)), table['mean'], 'o-', color=color, label=label, lw=2)
        ax.set_xticks(range(len(table)))
        ax.set_xticklabels(table.index, rotation=35, ha='right', fontsize=8)
    ax.set_xlabel('TS max rho gap (quantile bins)')
    ax.set_ylabel('mean |residual|')
    ax.set_title('Does error follow interpolation strain?')
    ax.legend(frameon=False)

    ax = axes[1, 1]
    for label, pred, color in (('ZIPFIT', zipfit['model_pred'], ZIPFIT_COLOR),
                               ('TS', ts['model_pred'], TS_COLOR)):
        ax.scatter(zipfit['y_real'], pred, s=5, alpha=0.15, color=color,
                   edgecolors='none', label=label)
    lo, hi = zipfit['y_real'].min(), zipfit['y_real'].max()
    ax.plot([lo, hi], [lo, hi], color='#898781', lw=1.5, ls='--')
    ax.set_xlabel('true Zeff'); ax.set_ylabel('predicted Zeff')
    ax.set_title('Predicted vs true')
    leg = ax.legend(frameon=False)
    for handle in leg.legend_handles:
        handle.set_alpha(1)

    for ax in axes.ravel():
        ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, 'profile_source_comparison.png'), dpi=150)
    plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Paired ZIPFIT vs raw-TS validation')
    parser.add_argument('model_run', help='a train.py output run directory')
    parser.add_argument('zipfit_run', help='realVBMaker run (ZIPFIT profiles)')
    parser.add_argument('ts_run', help='ts_profile_variant run (TS profiles)')
    parser.add_argument('--data-dir', default='prepared_data')
    parser.add_argument('--out-dir', default=None)
    parser.add_argument('--no-plots', action='store_true')
    args = parser.parse_args()

    compare(args.model_run, args.zipfit_run, args.ts_run, data_dir=args.data_dir,
            out_dir=args.out_dir, make_plots=not args.no_plots)
