import os
import numpy as np
import json
import pandas as pd
import math
from datetime import datetime

vb_source = os.path.join('real_validation_rawvb', 'run_20260804_162453')
geom_source = os.path.join('..', 'vb_spatial_june_2023_jul_update.csv')

FIT_CHANNELS = np.arange(4,16)
DEFAULT_DEG = 3
DEFAULT_K = 3.0

# Beyond this many replacements in one row, the fit is the problem rather than
# the data -- a row where most channels are "outliers" is a row the cubic can't
# describe, and replacing them with a curve fitted to the survivors is pure
# fabrication. Such rows are left untouched and counted instead. Measured on
# run_20260723_151230: 61 rows (0.3%) exceed 6, worst case 11 of 12.
MAX_REPLACED = 4

def load_r_tang(geom_path = geom_source):
    return pd.read_csv(geom_path)['r_tang'].to_numpy(dtype = float) / 1000

def fit_row(vb_row, r_tang, deg = DEFAULT_DEG, exclude = None):
    y = vb_row[FIT_CHANNELS]
    x = r_tang[FIT_CHANNELS]
    usable = np.isfinite(y) & (y>0)
    if exclude is not None:
        usable &= ~exclude
    if usable.sum() < deg + 2:
        return None, usable
    coeffs = np.polyfit(x[usable], np.log(y[usable]), deg)
    return np.exp(np.polyval(coeffs, x)), usable

def robust_sigma(resid):
    """MAD-based scale estimate. One bad channel out of 12 inflates np.std
    enough to hide itself -- the median absolute deviation doesn't move."""
    return 1.4826 * np.median(np.abs(resid - np.median(resid)))

def compare_fit_to_real(vb_row, vb_fit, usable, k = DEFAULT_K, sigma_floor = None):
    y = vb_row[FIT_CHANNELS]
    resid = np.full(len(FIT_CHANNELS), np.nan)
    resid[usable] = np.log(y[usable] / vb_fit[usable])
    sigma = robust_sigma(resid=resid[usable])
    if sigma_floor is not None:
        sigma = max(sigma, sigma_floor)
    if not np.isfinite(sigma) or sigma <= 0:
        return ~usable
    return (np.abs(resid) > k * sigma) | ~usable

def fit_row_iterative(vb_row, r_tang, deg = DEFAULT_DEG, k = DEFAULT_K, max_iter = 5):
    flagged = np.zeros(len(FIT_CHANNELS), dtype = bool)
    fit = None
    for _ in range(max_iter):
        new_fit, usable = fit_row(vb_row, r_tang, deg = deg, exclude = flagged)
        if new_fit is None:
            if fit is None:
                return None, np.ones(len(FIT_CHANNELS), dtype = bool)
            break
        fit = new_fit
        new_flagged = compare_fit_to_real(vb_row, fit, usable, k=k)
        if np.array_equal(new_flagged, flagged):
            break
        flagged = new_flagged
    return fit, flagged

def modify_vb(vb_source, deg=DEFAULT_DEG, k=DEFAULT_K, max_replaced=MAX_REPLACED,
              out_dir='fitted_vb', message=''):
    """Apply the fit/flag/replace loop to every row of a rawvb run.

    Writes a new run directory with the same schema as the source (so it
    stays a drop-in for prepare_dataset.py / validate_real.py) plus a
    replaced_mask, so downstream work can re-score on untouched rows only and
    confirm any gain isn't coming from the imputation itself.

    Rows are never dropped -- data.npz keeps Te/ne/Zeff/shot_nums/
    snapshot_time_ms row-aligned with vb, so a row that can't be fitted
    (n_rows_unfittable) or that trips max_replaced (n_rows_runaway) is passed
    through untouched and counted in the metadata instead.
    """
    data = dict(np.load(os.path.join(vb_source, 'data.npz')))
    with open(os.path.join(vb_source, 'metadata.json')) as f:
        source_meta = json.load(f)

    r_tang = load_r_tang()
    vb = data['vb'].astype(float).copy()
    n_ch = vb.shape[1]

    # Missing/non-positive before we touch anything: these get imputed rather
    # than detected, and the two shouldn't be reported as the same thing.
    forced = np.zeros((len(vb), n_ch), dtype=bool)
    forced[:, FIT_CHANNELS] = ~(np.isfinite(vb[:, FIT_CHANNELS]) & (vb[:, FIT_CHANNELS] > 0))

    replaced = np.zeros((len(vb), n_ch), dtype=bool)
    n_unfittable = 0
    n_runaway = 0
    for i, row in enumerate(data['vb']):
        fit, flagged = fit_row_iterative(row, r_tang, deg=deg, k=k)
        if fit is None:
            n_unfittable += 1
            continue                                  # leave the row as-is
        if flagged.sum() > max_replaced:
            n_runaway += 1
            continue                                  # fit is wrong, not the data
        vb[i, FIT_CHANNELS] = np.where(flagged, fit, row[FIT_CHANNELS])
        replaced[i, FIT_CHANNELS] = flagged

    data['vb'] = vb
    data['replaced_mask'] = replaced

    detected = replaced & ~forced
    p_null = math.erfc(k / math.sqrt(2))              # P(|z| > k) for a Gaussian
    n_fit = len(FIT_CHANNELS)

    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    np.savez(os.path.join(run_dir, 'data.npz'), **data)

    metadata = {
        'source_run': vb_source,
        'source_metadata': source_meta,
        'fit_channels': [int(c) + 1 for c in FIT_CHANNELS],
        'degree': deg,
        'k': k,
        'max_replaced': max_replaced,
        'n_rows': int(len(vb)),
        'n_rows_unfittable': n_unfittable,
        'n_rows_runaway': n_runaway,
        'frac_points_replaced': float(replaced[:, FIT_CHANNELS].mean()),
        'frac_rows_any_replacement': float(replaced.any(axis=1).mean()),
        'frac_rows_detected_only': float(detected.any(axis=1).mean()),
        'frac_rows_null_expectation': float(1 - (1 - p_null) ** n_fit),
        'replacement_rate_per_channel': {
            f'vb{int(c) + 1}': float(replaced[:, c].mean()) for c in FIT_CHANNELS
        },
        'imputed_rate_per_channel': {
            f'vb{int(c) + 1}': float(forced[:, c].mean()) for c in FIT_CHANNELS
        },
        'message': message,
        'timestamp': now.isoformat(),
    }
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Replaced {100 * replaced[:, FIT_CHANNELS].mean():.2f}% of fitted points; "
          f"{100 * detected.any(axis=1).mean():.1f}% of rows had a genuine detection "
          f"(null expectation {100 * (1 - (1 - p_null) ** n_fit):.1f}%)")
    return run_dir


def main():
    run_dir = modify_vb(
        vb_source,
        message='Polynomial-refit VB: log(vb) vs r_tang over vb5-vb16, degree 3, '
                'k=3, iterated to convergence.',
    )
    with open(os.path.join(run_dir, 'metadata.json')) as f:
        meta = json.load(f)

    print(f"\nSaved to: {run_dir}")
    print(f"  rows total      : {meta['n_rows']}")
    print(f"  rows unfittable : {meta['n_rows_unfittable']}")
    print(f"  rows runaway    : {meta['n_rows_runaway']} (>{meta['max_replaced']} channels flagged)")

    # Per-channel rates are the diagnostic payload here: a channel replaced far
    # more often than its neighbours is a finding about the diagnostic, not
    # something to quietly paper over.
    print(f"\n  {'channel':>7} | {'replaced':>9} | {'imputed':>9}")
    print('  ' + '-' * 31)
    for ch in meta['fit_channels']:
        key = f'vb{ch}'
        print(f"  {key:>7} | {100 * meta['replacement_rate_per_channel'][key]:8.1f}% "
              f"| {100 * meta['imputed_rate_per_channel'][key]:8.1f}%")

    # If the observed rate sits at the null, the threshold is only eating
    # ordinary scatter and nothing real is being found (see module docstring).
    print(f"\n  rows with a genuine detection: {100 * meta['frac_rows_detected_only']:.1f}%")
    print(f"  null expectation at k={meta['k']}       : {100 * meta['frac_rows_null_expectation']:.1f}%")


if __name__ == '__main__':
    main()
