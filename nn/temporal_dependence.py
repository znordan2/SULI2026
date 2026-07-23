import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from validate_real import validate_real


def _shot_stat(group):
    residual = group['residual'].to_numpy()
    time = group['time'].to_numpy()
    autocorr = pd.Series(residual).autocorr(lag=1)
    slope = np.polyfit(time, residual, 1)[0]
    return pd.Series({'autocorr': autocorr, 'slope': slope, 'n': len(group)})


def _shuffle_residuals(df, rng):
    """Returns a copy of df with each shot's residuals independently
    permuted among that shot's own time-slices -- breaks any real time
    ordering while keeping the same set of residual values and the same
    time grid per shot, so it's a fair null for "does real time order
    matter more than a random within-shot reassignment."""
    shuffled = df.copy()
    shuffled['residual'] = (
        df.groupby('shot_num')['residual']
          .transform(lambda x: rng.permutation(x.to_numpy()))
    )
    return shuffled


def temporal_null_comparison(df, n_shuffles=200, seed=0, label=''):
    """Compares real per-shot autocorr/slope against a shuffled-null
    baseline, to judge whether residuals show more temporal structure than
    chance alone would produce.

    Args:
        df: DataFrame as returned by investigate_temporal_dependence
            (columns shot_num/time/residual, already restricted to shots
            with enough time-slices and sorted by time within each shot).
        n_shuffles: Number of independent per-shot-shuffled datasets pooled
            into the null distribution.
        seed: RNG seed for reproducibility.

    Returns:
        (real_stats, null_stats) -- real_stats is one row per shot (from
        _shot_stat); null_stats pools n_shuffles independent shuffles worth
        of the same per-shot stats (n_shuffles * n_shots rows total).
    """
    rng = np.random.default_rng(seed)
    real_stats = df.groupby('shot_num').apply(_shot_stat)

    null_frames = []
    for _ in range(n_shuffles):
        shuffled_df = _shuffle_residuals(df, rng)
        null_frames.append(shuffled_df.groupby('shot_num').apply(_shot_stat))
    null_stats = pd.concat(null_frames, ignore_index=True)

    prefix = f"[{label}] " if label else ""
    print(f"{prefix}Real  |autocorr| mean: {real_stats['autocorr'].abs().mean():.4f}   "
          f"|slope| mean: {real_stats['slope'].abs().mean():.4e}")
    print(f"{prefix}Null  |autocorr| mean: {null_stats['autocorr'].abs().mean():.4f}   "
          f"|slope| mean: {null_stats['slope'].abs().mean():.4e}")

    return real_stats, null_stats


def plot_null_comparison(real_stats, null_stats, save_path=None):
    """Overlaid histograms comparing real per-shot autocorr/slope against
    the shuffled-null baseline -- one subplot per statistic (never combined
    onto one dual-axis plot, since autocorr is bounded [-1, 1] and slope is
    in Zeff/ms -- not comparable scales).

    density=True on both, since null_stats has n_shuffles times as many rows
    as real_stats -- raw counts would make the null histogram swamp the real
    one regardless of whether there's an actual shape difference. Bins are
    shared (computed from both datasets together) so the two are directly
    comparable bin-for-bin.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = [(axes[0], 'autocorr', 'Lag-1 residual autocorrelation'),
              (axes[1], 'slope', 'Residual-vs-time slope (Zeff/ms)')]

    for ax, col, xlabel in panels:
        real_vals = real_stats[col].dropna()
        null_vals = null_stats[col].dropna()
        bins = np.histogram_bin_edges(np.concatenate([real_vals, null_vals]), bins=40)
        ax.hist(null_vals, bins=bins, density=True, color='gray', alpha=0.5,
                label=f'Shuffled null (n={len(null_vals)})')
        ax.hist(real_vals, bins=bins, density=True, color='red', alpha=0.6,
                label=f'Real (n={len(real_vals)})')
        ax.axvline(0, color='k', linestyle='--', linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Density')
        ax.legend()

    fig.suptitle('Real vs. shuffled-null per-shot residual temporal statistics')
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved to {save_path}")
    return fig


def investigate_temporal_dependence(model_run, real_run, min_timesteps = 3):
    real_output = validate_real(model_run, real_run)
    model_pred = real_output['model_pred']
    y_real = real_output['y_real']
    residuals = real_output['residuals']
    shot_nums = real_output['shot_nums']
    snapshot_time_ms = real_output['snapshot_time_ms']

    df = pd.DataFrame(
        {'shot_num' : shot_nums,
         'time' : snapshot_time_ms,
         'pred' : model_pred,
         'real' : y_real,
         'residual' : residuals}
    )
    counts = df.groupby('shot_num')['shot_num'].transform('size')
    n_before = df['shot_num'].nunique()
    df = df[counts >= min_timesteps]
    n_after = df['shot_num'].nunique()
    print(f"Kept {n_after}/{n_before} shots with >= {min_timesteps} time-slices "
          f"({len(df)} rows total)")
    df = df.sort_values(['shot_num', 'time']).reset_index(drop = True)
    return df

if __name__ == '__main__':
    model = os.path.join('trained_models', 'run_20260721_114055')
    real_data = os.path.join('..', 'dataAcquisition', 'databaseBuilding', 'real_validation_rawvb', 'run_20260721_122314') 
    out = investigate_temporal_dependence(model, real_data)
    real_stats, null_stats = temporal_null_comparison(out)
    plot_null_comparison(real_stats, null_stats,
                          save_path=os.path.join(model, 'temporal_dependence', 'null_comparison.png'))