import pandas as pd
import numpy as np
import os
import json
import torch
import evaluate
import matplotlib.pyplot as plt
import compute_gradients
from scipy.stats import norm
from scipy.optimize import minimize_scalar
from datetime import datetime

def _load_real_run(real_run_dir):
    """Loads a realDataMaker.py run's raw Te/ne/Zeff/vb arrays."""
    data = np.load(os.path.join(real_run_dir, 'data.npz'))
    return {
        'Te': data['Te'],
        'ne': data['ne'],
        'Zeff': data['Zeff'],
        'vb': data['vb'],
        'shot_nums': data['shot_nums'],
        'snapshot_time_ms' : data['snapshot_time_ms']
    }


def _filter_complete_channels(real_data, selected_vb_channels):
    """Drops shots with any missing or non-positive VB channel, among only
    the channels the model actually uses.

    A single missing (NaN) channel, or a channel <= 0 (baseline correction
    in filter_data can push a near-zero real signal slightly negative),
    would otherwise propagate to NaN through the log-transform in
    _norm_and_zscore and then through every layer of the model, silently
    turning an otherwise-good row's prediction into NaN instead of being
    excluded up front. Checking only selected_vb_channels (rather than every
    raw channel) avoids dropping shots over problems in channels the model
    never sees.

    Args:
        real_data: Dict as returned by _load_real_run.
        selected_vb_channels: 0-indexed column indices into real_data['vb']
            the model was trained on (stats['selected_vb_channels'] from
            _load_frozen_stats).

    Returns:
        (filtered_real_data, n_dropped).
    """
    vb = real_data['vb'][:, selected_vb_channels]
    mask = np.isfinite(vb).all(axis=1) & (vb > 0).all(axis=1)
    filtered = {key: val[mask] for key, val in real_data.items()}
    return filtered, int((~mask).sum())


def _load_frozen_stats(data_run_dir):
    """Loads a prepare_dataset.py run's frozen normalization stats and subsample_idx.

    These must come from the specific prepared_data run a trained model was
    actually trained on, not refit on new data, so real validation data gets
    transformed exactly the way the model expects.
    """
    data = np.load(os.path.join(data_run_dir, 'data.npz'))
    with open(os.path.join(data_run_dir, 'metadata.json')) as f:
        metadata = json.load(f)
    stats = {
        'subsample_idx': np.asarray(metadata['subsample_idx']),
        # dtype=int explicitly: an empty channel list (a model trained without
        # VB at all) would otherwise come back as a float array and fail as an
        # index. Identical for any non-empty list.
        'selected_vb_channels' : np.asarray(metadata['selected_vb_channels'], dtype=int) - 1,
        'Te_bounds' : metadata['filters']['Te_bounds'],
        'ne_bounds' : metadata['filters']['ne_bounds'],
        'Te_mean': data['Te_mean'], 'Te_std': data['Te_std'],
        'ne_mean': data['ne_mean'], 'ne_std': data['ne_std'],
        'vb_mean': data['vb_mean'], 'vb_std': data['vb_std'],
    }
    # gradient_features is None in run_metadata for models trained with
    # use_gradient_features=False -- skip loading grad stats entirely so
    # _transform_real_data knows not to expect them either.
    if metadata.get('gradient_features') is not None:
        stats['grad_mean'] = data['grad_mean']
        stats['grad_std'] = data['grad_std']
        stats['denom_floor_eps'] = metadata['gradient_features']['denom_floor_eps']
        stats['ratio_clip'] = metadata['gradient_features']['ratio_clip']
        stats['grad_norm_clip'] = metadata['gradient_features']['grad_norm_clip']
    # eq_mean/eq_std are only present in data.npz for models trained with
    # equilibrium features -- their presence alone is enough to gate on,
    # since prepare_dataset.py doesn't record a separate metadata flag for it.
    if 'eq_mean' in data:
        stats['eq_mean'] = data['eq_mean']
        stats['eq_std'] = data['eq_std']
    return stats


def _norm_and_zscore(x, mean, std):
    """Log-transforms and z-scores x using pre-fitted mean/std (no fitting here)."""
    return (np.log(x) - mean) / std


VB_GEOM_PATH = os.path.join('..', 'dataAcquisition', 'vb_spatial_june_2023_jul_update.csv')


def _load_r_tang(geom_path = VB_GEOM_PATH):
    """Chord tangency radius (m) per VB channel, ordered vb1..vb16.

    Sightlines are not uniformly spaced -- tangency radii step by 30 mm
    between vb3/vb4 and 146 mm between vb15/vb16 -- so plotting against
    channel index distorts the geometry by a factor of five. Radius also
    decreases with channel number, so this axis puts the core on the left and
    the outboard edge on the right, the way profiles are normally drawn.
    """
    return pd.read_csv(geom_path)['r_tang'].to_numpy(dtype=float) / 1000.0


def _load_real_equilibrium_features(shot_nums, snapshot_time_ms):
    """Looks up real per-row KAPPA/TRITOP/TRIBOT for validation rows, matched
    by (shot, snapshot_time_ms) against the shotStatsV2 equilibrium database
    -- same merge categorize_outliers already does for outlier diagnostics,
    reused here to build actual model inputs instead.
    """
    shot_nums_v2 = np.load(os.path.join('..', 'toksearch', 'shot_nums_v2.npy'))
    shot_times_v2 = np.load(os.path.join('..', 'toksearch', 'shot_times_v2.npy'))
    eq_npz = np.load(os.path.join('..', 'toksearch', 'equilibrium_features_v2.npz'))
    feature_names = list(eq_npz['feature_names'])

    eq_df = pd.DataFrame({'shot': shot_nums_v2, 'snapshot_time_ms': shot_times_v2,
                           **{name: eq_npz['features'][:, i] for i, name in enumerate(feature_names)}})
    real_df = pd.DataFrame({'shot': shot_nums, 'snapshot_time_ms': snapshot_time_ms})
    merged = real_df.merge(eq_df, on=['shot', 'snapshot_time_ms'], how='left')

    assert merged[feature_names].notna().all().all(), "Some real validation rows had no matching equilibrium features"
    return merged[feature_names].to_numpy()


def _transform_real_data(real_data, stats):
    """Subsamples and normalizes real Te/ne/vb (and gradient/equilibrium
    features, if the model was trained with them) using a trained model's
    frozen stats.

    Returns the concatenated feature matrix, in the same column order
    _normalize_splits used at training time (Te, ne, [grad], [eq], vb).
    """
    has_gradients = 'grad_mean' in stats
    has_eq = 'eq_mean' in stats

    if has_gradients:
        # Gradient features must be computed on the full-resolution profiles,
        # before the subsample_idx reduction below throws away everything
        # but the 10 (or however many) columns the model's Te/ne inputs use.
        rho_common = np.linspace(0, 1, 100)
        ped_idx, core_idx1, core_idx2 = compute_gradients.rho_indices(rho_common)
        grad_features = compute_gradients.compute_gradient_features(
            real_data['Te'], real_data['ne'], rho_common, ped_idx, core_idx1, core_idx2,
            ratio_clip=stats['ratio_clip'], denom_floor_eps=stats['denom_floor_eps'],
        )
        grad_norm = (compute_gradients.signed_log(grad_features) - stats['grad_mean']) / stats['grad_std']
        grad_norm = np.clip(grad_norm, -stats['grad_norm_clip'], stats['grad_norm_clip'])
    if has_eq:
        eq_features = _load_real_equilibrium_features(real_data['shot_nums'], real_data['snapshot_time_ms'])
        eq_norm = (eq_features - stats['eq_mean']) / stats['eq_std']

    Te = real_data['Te'][:, stats['subsample_idx']]
    ne = real_data['ne'][:, stats['subsample_idx']]
    vb = real_data['vb'][:, stats['selected_vb_channels']]

    norm_Te = _norm_and_zscore(Te, stats['Te_mean'], stats['Te_std'])
    norm_ne = _norm_and_zscore(ne, stats['ne_mean'], stats['ne_std'])
    norm_vb = _norm_and_zscore(vb, stats['vb_mean'], stats['vb_std'])
    parts = [norm_Te, norm_ne]
    if has_gradients:
        parts.append(grad_norm)
    if has_eq:
        parts.append(eq_norm)
    parts.append(norm_vb)
    return np.concatenate(parts, axis=1)


def _save_predictions_csv(shot_nums, snapshot_time_ms, y_real, model_pred, save_dir, extra_cols=None):
    """Saves every row's shot/time/true/predicted Zeff to a csv -- the
    complete counterpart to save_worst_predictions' top-n subset.

    extra_cols: optional dict of additional per-row columns (e.g. ensemble
    aleatoric/epistemic variance) merged into the output.
    """
    out = pd.DataFrame({
        'shot': shot_nums,
        'snapshot_time_ms': snapshot_time_ms,
        'true_zeff': y_real,
        'pred_zeff': model_pred,
        **(extra_cols or {}),
    })
    out_path = os.path.join(save_dir, 'all_predictions.csv')
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} predictions to {out_path}")


def _shot_grouped_metrics(shot_nums, y_real, model_pred):
    """Averages y_real/model_pred within each shot before scoring, so a shot
    with many accepted time-slices doesn't get proportionally more say in
    the aggregate metrics than a shot with only one.

    Returns:
        (shot_metrics, n_shots) -- same metrics dict shape as
        evaluate._compute_metrics returns, computed over one (mean_true,
        mean_pred) pair per unique shot instead of one pair per row.
    """
    df = pd.DataFrame({'shot': shot_nums, 'y_true': y_real, 'y_pred': model_pred})
    per_shot = df.groupby('shot').mean()
    _, shot_metrics = evaluate._compute_metrics(
        per_shot['y_pred'].to_numpy(), per_shot['y_true'].to_numpy()
    )
    return shot_metrics, len(per_shot)


def plot_best_worst_shot_traces(results, save_dir=None, min_slices=10, rank_by='mae',
                                n_each=1, sigma_level=0.95):
    """Zeff against time for the best- and worst-predicted shots, side by side.

    Every other diagnostic here scores rows or shots in aggregate, which cannot
    show whether the model *tracks* a shot. A shot is a time series: Zeff rises
    as impurities accumulate, steps when gas or heating changes, and a model
    that is right on average can still be flat against a real trend, or noisy
    against a smooth one. Plotting the two traces together is the only way to
    see which. The best/worst pairing is what makes it diagnostic rather than
    decorative -- the good panel shows what tracking looks like when it works,
    so the bad panel can be read against it instead of against an expectation.

    Args:
        results: validate_real()'s return dict. Needs 'shot_nums',
            'snapshot_time_ms', 'y_real', 'model_pred', and optionally
            'pred_sigma' (drawn as a band when present -- already multiplied
            by the frozen sigma_scale, since validate_real applies it before
            returning).
        save_dir: Output directory. Defaults to results['save_dir'].
        min_slices: Shots with fewer accepted time-slices than this are not
            eligible. A two-slice shot can top or bottom the ranking on luck
            alone, and either way it is not a time series worth plotting.
        rank_by: 'mae' ranks by mean |residual| within the shot -- how well the
            model does there. 'bias' ranks by the signed mean, which finds
            shots that are consistently off in one direction rather than
            merely scattered; those are the ones with a systematic story.
        n_each: How many best and worst shots to draw. The figure is
            2 x n_each panels, best on the top row.
        sigma_level: Confidence level for the shaded band.

    Returns:
        Dict with the chosen shots and their per-shot statistics.
    """
    save_dir = save_dir or results['save_dir']
    os.makedirs(save_dir, exist_ok=True)

    df = pd.DataFrame({
        'shot': results['shot_nums'],
        't': results['snapshot_time_ms'],
        'y_true': results['y_real'],
        'y_pred': results['model_pred'],
    })
    if results.get('pred_sigma') is not None:
        df['sigma'] = results['pred_sigma']

    df['resid'] = df['y_pred'] - df['y_true']
    per_shot = df.groupby('shot').agg(
        n=('resid', 'size'), mae=('resid', lambda r: r.abs().mean()),
        bias=('resid', 'mean'), zeff=('y_true', 'mean'),
        span=('y_true', lambda v: v.max() - v.min()),
    )
    eligible = per_shot[per_shot['n'] >= min_slices]
    if len(eligible) < 2 * n_each:
        raise ValueError(f'only {len(eligible)} shots have >= {min_slices} slices; '
                         f'need {2 * n_each}. Lower min_slices or widen the run.')

    key = eligible['mae'] if rank_by == 'mae' else eligible['bias'].abs()
    order = key.sort_values()
    best = list(order.index[:n_each])
    worst = list(order.index[-n_each:][::-1])

    z = norm.ppf((1 + sigma_level) / 2)
    fig, axes = plt.subplots(2, n_each, figsize=(7 * n_each, 8), squeeze=False)
    for row, (shots, label) in enumerate(((best, 'best'), (worst, 'worst'))):
        for col, shot in enumerate(shots):
            ax = axes[row][col]
            s = df[df['shot'] == shot].sort_values('t')
            if 'sigma' in s:
                ax.fill_between(s['t'], s['y_pred'] - z * s['sigma'],
                                s['y_pred'] + z * s['sigma'],
                                color='#c0392b', alpha=0.18, lw=0,
                                label=f'predicted {sigma_level:.0%} interval')
            ax.plot(s['t'], s['y_true'], '-o', color='#1f5fa9', lw=2, ms=4,
                    label=r'measured $Z_{eff}$')
            ax.plot(s['t'], s['y_pred'], '-o', color='#c0392b', lw=2, ms=4,
                    label=r'predicted $Z_{eff}$')
            st = per_shot.loc[shot]
            ax.set_title(f'{label}: shot {int(shot)}  '
                         f'(MAE {st["mae"]:.3f}, bias {st["bias"]:+.3f}, {int(st["n"])} slices)',
                         fontsize=11)
            ax.set_xlabel('time [ms]')
            ax.set_ylabel(r'$Z_{eff}$')
            ax.grid(alpha=0.15)
            ax.set_axisbelow(True)
            ax.legend(fontsize=9, framealpha=0.9)

    fig.tight_layout()
    out_path = os.path.join(save_dir, 'best_worst_shot_traces.png')
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f'best {best} / worst {worst} -> {out_path}')

    return {
        'best': [int(s) for s in best],
        'worst': [int(s) for s in worst],
        'ranked_by': rank_by,
        'min_slices': min_slices,
        'n_eligible_shots': int(len(eligible)),
        'per_shot': {int(s): {k: float(v) for k, v in per_shot.loc[s].items()}
                     for s in best + worst},
        'path': out_path,
    }


CALIBRATION_LEVELS = (0.5, 0.68, 0.8, 0.95)


def fit_sigma_scale(trained_model_run, real_run_dir, data_dir='prepared_data',
                    levels=CALIBRATION_LEVELS, freeze=False):
    """Fits the scalar the predicted sigma is uniformly too small by.

    The failure mode this addresses is narrow and benign: predicted sigma
    tracks the *shape* of the error well but is too small by a constant factor,
    so a single number recovers near-nominal coverage across every confidence
    level at once. Fitting it is much cheaper than retraining and does not
    touch the point predictions.

    Fit it on a run whose shots are **not** the ones the final number is
    reported on. Coverage is a property of the residual distribution, so fitting
    and reporting on the same shots makes the reported calibration a
    description of the fit rather than a prediction.

    Args:
        trained_model_run: A train.py run directory.
        real_run_dir: The run to fit on -- shots you are willing to burn.
        data_dir: Parent directory of the model's prepared_data run.
        levels: Nominal confidence levels the fit targets jointly.
        freeze: If True, writes the fitted value into the run's metadata.json
            as 'sigma_scale', where validate_real picks it up automatically on
            every subsequent scoring pass.

    Returns:
        Dict with the fitted scale, the coverage before and after, and the
        provenance of the fit.
    """
    res = validate_real(trained_model_run, real_run_dir, data_dir=data_dir,
                        make_plots=False, save_dir=os.path.join(trained_model_run, 'sigma_scale_fit'))
    if res['pred_sigma'] is None:
        raise ValueError(f'{trained_model_run} does not predict an uncertainty, '
                         f'so there is no sigma to scale')
    resid = res['y_real'] - res['model_pred']
    sigma = res['pred_sigma']

    def coverage(k):
        return [float((np.abs(resid) <= norm.ppf((1 + c) / 2) * k * sigma).mean()) for c in levels]

    # Fit against coverage across all levels jointly rather than taking the
    # std of the z-scores: the z-score estimator is pulled by the heavy tail
    # (it gives 1.45 here against 1.17), and coverage is what is being claimed.
    obj = lambda k: sum((a - c) ** 2 for a, c in zip(coverage(k), levels))
    k = float(minimize_scalar(obj, bounds=(0.25, 4.0), method='bounded').x)

    out = {
        'sigma_scale': round(k, 4),
        'fitted_on': real_run_dir,
        'fitted_on_split': _split_composition(res['shot_nums']),
        'levels': list(levels),
        'coverage_before': [round(v, 4) for v in coverage(1.0)],
        'coverage_after': [round(v, 4) for v in coverage(k)],
        'n_rows': int(len(resid)),
        'timestamp': datetime.now().isoformat(),
    }
    if freeze:
        meta_path = os.path.join(trained_model_run, 'metadata.json')
        with open(meta_path) as f:
            meta = json.load(f)
        meta['sigma_scale'] = out['sigma_scale']
        meta['sigma_scale_provenance'] = {k2: out[k2] for k2 in
                                          ('fitted_on', 'fitted_on_split', 'levels',
                                           'coverage_before', 'coverage_after', 'n_rows', 'timestamp')}
        with open(meta_path, 'w') as f:
            json.dump(meta, f, indent=2)
        print(f'froze sigma_scale = {out["sigma_scale"]} into {meta_path}')
    return out


def _split_composition(shot_nums, splits_path=os.path.join('..', 'toksearch', 'shot_splits_v2.npz')):
    """Fraction of scored rows falling in each train/val/test split.

    Recorded alongside every metrics json because a run directory's name does
    not say which shots are in it. RESULTS.md sections 10-11 reported numbers
    as validation that were measured on test shots, and nothing in the saved
    output would have caught it.

    Returns None if the splits file is not reachable from the current working
    directory -- provenance is worth recording, not worth failing a scoring
    pass over.
    """
    try:
        splits = np.load(splits_path)
    except (FileNotFoundError, OSError):
        return None
    n = len(shot_nums)
    if n == 0:
        return None
    return {k.replace('_shots', ''): round(float(np.isin(shot_nums, splits[k]).mean()), 4)
            for k in splits.files}


def validate_real(trained_model_run, real_run_dir, data_dir='prepared_data', require_all_channels=True, xlim = None, make_plots = True, save_dir = None):
    """Scores a trained model against real shot data instead of its synthetic test split.

    Args:
        trained_model_run: Path to a train.py output run directory.
        real_run_dir: Path to a realDataMaker.py run directory (real Te/ne/Zeff/vb).
        data_dir: Parent directory the model's source prepared_data run is
            looked up under.
        require_all_channels: If True, drops shots with any NaN VB channel
            before scoring (see _filter_complete_channels) instead of letting
            them silently turn into NaN predictions.
        make_plots: If False, skips evaluate._plot_predictions -- the metrics
            json is still written. Useful when validate_real is called many
            times in a loop (e.g. sweep_hyperparams ranking every combo
            against real data), where plotting hundreds of figures nobody
            will look at dominates the runtime.
        save_dir: Where to write the metrics json, predictions csv and plots.
            Defaults to trained_model_run/real_validation. Pass something
            distinct whenever the same model is scored against more than one
            real run -- the default path carries no record of *which* run
            produced it, so a second call silently overwrites the first. That
            is not hypothetical: scoring one model against both a ZIPFIT run
            and its TS twin, or against both the development and the reporting
            shot split, are exactly the comparisons this module exists for.

    Saves predicted-vs-true/residuals plots and a metrics json under save_dir
    -- alongside, but not overwriting, the model's own synthetic-test-set
    evaluation saved in trained_model_run/plots.

    Returns:
        Dict with 'metrics' (per-row), 'shot_metrics' (per-shot-averaged,
        see _shot_grouped_metrics), 'model_pred', 'y_real', 'residuals',
        'save_dir', 'shot_nums', 'snapshot_time_ms' (per-row, ms -- for
        within-shot temporal analysis), 'Te_max', 'ne_max', 'Te_bounds',
        'ne_bounds'.
    """
    run = evaluate._load_trained_run(trained_model_run, data_dir)
    stats = _load_frozen_stats(run['data_dir_path'])
    real_data = _load_real_run(real_run_dir)

    if require_all_channels:
        real_data, n_dropped = _filter_complete_channels(real_data, stats['selected_vb_channels'])
        print(f"Dropped {n_dropped} shots with missing VB channels, {len(real_data['Zeff'])} remain")

    X_real = _transform_real_data(real_data, stats)
    y_real = real_data['Zeff']

    model_pred, pred_sigma = evaluate._predict(run['model'], torch.tensor(X_real).float())
    # A frozen scalar correction on the predicted uncertainty, in the spirit of
    # temperature scaling for classifiers: the model has the right *structure*
    # of its uncertainty and under-scales it by a constant factor, so one number
    # fitted once on held-out shots buys near-nominal coverage with no
    # retraining. Written into the run's metadata by fit_sigma_scale().
    sigma_scale = float(run['metadata'].get('sigma_scale', 1.0) or 1.0)
    if pred_sigma is not None and sigma_scale != 1.0:
        pred_sigma = pred_sigma * sigma_scale
    residuals, metrics = evaluate._compute_metrics(model_pred, y_real)
    shot_metrics, n_shots = _shot_grouped_metrics(real_data['shot_nums'], y_real, model_pred)
    calibration = None
    if pred_sigma is not None:
        mu = model_pred
        confidence_levels = [0.5, 0.68, 0.8, 0.95]
        calibration = []
        for c in confidence_levels:
            z = norm.ppf((1 + c) / 2)
            lower = mu - z * pred_sigma
            upper = mu + z * pred_sigma
            covered = (y_real >= lower) & (y_real <= upper)
            empirical_coverage = float(covered.mean())
            calibration.append({'nominal' : c, 'empirical' : empirical_coverage})
        print('Calibration (nominal vs actual coverage)')
        for row in calibration:
            print(f"  {row['nominal']*100:.0f}% -> {row['empirical']*100:.1f}%")
        
    print(f"MAE:   {metrics['mae']:.4f}")
    print(f"RMSE:  {metrics['rmse']:.4f}")
    print(f"Bias:  {metrics['bias']:.4f}")
    print(f"Sigma: {metrics['sigma']:.4f}")
    print(f"R2:    {metrics['r2']:.4f}")
    print(f"\nPer-shot ({n_shots} unique shots, averaged within each):")
    print(f"MAE:   {shot_metrics['mae']:.4f}")
    print(f"RMSE:  {shot_metrics['rmse']:.4f}")
    print(f"Bias:  {shot_metrics['bias']:.4f}")
    print(f"Sigma: {shot_metrics['sigma']:.4f}")
    print(f"R2:    {shot_metrics['r2']:.4f}")

    save_dir = save_dir or os.path.join(trained_model_run, 'real_validation')
    if make_plots:
        # xlim squares both axes at (0, xlim). Left None, the scatters clip at a
        # percentile of the data, which hides exactly the rows worth seeing --
        # this model puts a handful of predictions well above the Zeff range the
        # truth occupies, and they fall off the plot entirely. The parameter had
        # been in this signature unused since it was added.
        evaluate._plot_predictions(y_real, model_pred, residuals, metrics, save_dir, ax_lim=xlim)
        if pred_sigma is not None:
            evaluate._plot_predictions_with_uncertainty(y_real, model_pred, pred_sigma, metrics, save_dir, ax_lim=xlim)
    else:
        os.makedirs(save_dir, exist_ok=True)

    _save_predictions_csv(real_data['shot_nums'], real_data['snapshot_time_ms'], y_real, model_pred, save_dir,
                           extra_cols = {'pred_sigma': pred_sigma} if pred_sigma is not None else None)

    with open(os.path.join(save_dir, 'real_metrics.json'), 'w') as f:
        # real_run_dir is recorded because the metrics alone do not say which
        # shots they are on, and that turned out to matter: the runs behind
        # RESULTS.md sections 10-11 were described as validation shots when
        # they were test shots.
        json.dump({'real_run_dir': real_run_dir, 'n_rows': int(len(y_real)),
                   'split_composition': _split_composition(real_data['shot_nums']),
                   'sigma_scale_applied': sigma_scale,
                   'per_row': metrics, 'per_shot': shot_metrics, 'n_shots': n_shots,
                   'calibration' : calibration}, f, indent=2)

    return {
        'metrics': metrics,
        'shot_metrics': shot_metrics,
        'model_pred': model_pred,
        'y_real': y_real,
        'residuals': residuals,
        'save_dir': save_dir,
        'shot_nums': real_data['shot_nums'],
        'snapshot_time_ms': real_data['snapshot_time_ms'],
        'Te_max' : real_data['Te'].max(axis = 1),
        'ne_max' : real_data['ne'].max(axis = 1),
        'Te_bounds' : stats['Te_bounds'],
        'ne_bounds' : stats['ne_bounds'],
        'vb_all_channels' : real_data['vb'],
        'selected_vb_channels' : stats['selected_vb_channels'],
        # Per-row predicted uncertainty, or None for a non-heteroscedastic
        # model. NOT metrics['sigma'], which is the scalar residual std.
        'pred_sigma' : pred_sigma,
        'calibration' : calibration
    }

def validate_ensemble(run_dirs, real_run_dir, data_dir = 'prepared_data', require_all_channels = True, make_plots = True, save_dir = None):
    run = evaluate._load_trained_run(run_dirs[0], data_dir)
    stats = _load_frozen_stats(run['data_dir_path'])
    real_data = _load_real_run(real_run_dir)

    if require_all_channels:
        real_data, n_dropped = _filter_complete_channels(real_data, stats['selected_vb_channels'])
        print(f"Dropped {n_dropped} shots with missing VB channels, {len(real_data['Zeff'])} remain")

    X_real = _transform_real_data(real_data, stats)
    y_real = real_data['Zeff']

    model_pred, pred_sigma, breakdown = evaluate.predict_ensemble(run_dirs, torch.tensor(X_real).float(), data_dir)
    residuals, metrics = evaluate._compute_metrics(model_pred, y_real)
    shot_metrics, n_shots = _shot_grouped_metrics(real_data['shot_nums'], y_real, model_pred)
    calibration = None
    if pred_sigma is not None:
        mu = model_pred
        confidence_levels = [0.5, 0.68, 0.8, 0.95]
        calibration = []
        for c in confidence_levels:
            z = norm.ppf((1 + c) / 2)
            lower = mu - z * pred_sigma
            upper = mu + z * pred_sigma
            covered = (y_real >= lower) & (y_real <= upper)
            empirical_coverage = float(covered.mean())
            calibration.append({'nominal' : c, 'empirical' : empirical_coverage})
        print('Calibration (nominal vs actual coverage)')
        for row in calibration:
            print(f"  {row['nominal']*100:.0f}% -> {row['empirical']*100:.1f}%")
        
    print(f"MAE:   {metrics['mae']:.4f}")
    print(f"RMSE:  {metrics['rmse']:.4f}")
    print(f"Bias:  {metrics['bias']:.4f}")
    print(f"Sigma: {metrics['sigma']:.4f}")
    print(f"R2:    {metrics['r2']:.4f}")
    print(f"\nPer-shot ({n_shots} unique shots, averaged within each):")
    print(f"MAE:   {shot_metrics['mae']:.4f}")
    print(f"RMSE:  {shot_metrics['rmse']:.4f}")
    print(f"Bias:  {shot_metrics['bias']:.4f}")
    print(f"Sigma: {shot_metrics['sigma']:.4f}")
    print(f"R2:    {shot_metrics['r2']:.4f}")

    save_dir = save_dir or os.path.join(run_dirs[0], 'real_validation_ensemble')
    if make_plots:
        evaluate._plot_predictions(y_real, model_pred, residuals, metrics, save_dir)
        if pred_sigma is not None:
            evaluate._plot_predictions_with_uncertainty(y_real, model_pred, pred_sigma, metrics, save_dir)
        if calibration is not None:
            evaluate._plot_calibration(calibration, pred_sigma, residuals, save_dir)
    else:
        os.makedirs(save_dir, exist_ok=True)

    breakdown_summary = {
        'mean_aleatoric_var': float(breakdown['aleatoric_var'].mean()),
        'mean_epistemic_var': float(breakdown['epistemic_var'].mean()),
    }

    _save_predictions_csv(real_data['shot_nums'], real_data['snapshot_time_ms'], y_real, model_pred, save_dir,
                           extra_cols={'aleatoric_var': breakdown['aleatoric_var'], 'epistemic_var': breakdown['epistemic_var']})

    with open(os.path.join(save_dir, 'real_metrics.json'), 'w') as f:
        json.dump({'per_row': metrics, 'per_shot': shot_metrics, 'n_shots': n_shots,
                    'calibration' : calibration,
                    'breakdown_summary' : breakdown_summary,
                    'run_dirs' : run_dirs}, f, indent=2)

    return {
        'metrics': metrics,
        'shot_metrics': shot_metrics,
        'model_pred': model_pred,
        'y_real': y_real,
        'residuals': residuals,
        'save_dir': save_dir,
        'shot_nums': real_data['shot_nums'],
        'snapshot_time_ms': real_data['snapshot_time_ms'],
        'Te_max' : real_data['Te'].max(axis = 1),
        'ne_max' : real_data['ne'].max(axis = 1),
        'Te_bounds' : stats['Te_bounds'],
        'ne_bounds' : stats['ne_bounds'],
        'vb_all_channels' : real_data['vb'],
        'selected_vb_channels' : stats['selected_vb_channels'],
        # Combined predictive sigma (aleatoric + epistemic) from
        # predict_ensemble. NOT metrics['sigma'], the scalar residual std.
        'pred_sigma' : pred_sigma,
        'calibration' : calibration,
        'breakdown' : breakdown,
        'breakdown_summary' : breakdown_summary
    }

def outlier_score(df, by = 'z'):
    """Signed score used to rank rows.

    'residual' is raw error, which mostly surfaces high-Zeff shots since error
    scales with the value. 'z' is error / pred_sigma, which isolates rows the
    model got wrong *while being confident* -- the failure mode that matters
    for a control application, and the one driving the coverage shortfall.

    Note pred_sigma (per-row, from the model) is not metrics['sigma'] (a
    scalar, the residual standard deviation). Dividing by the latter would
    just rescale the residual ranking and silently reproduce by='residual'.
    """
    if by == 'residual':
        return df['residual']
    if by == 'z':
        if 'pred_sigma' not in df:
            raise ValueError(
                "by='z' needs a 'pred_sigma' column. Two separate things can "
                "be missing: the model must be heteroscedastic (a plain 'mlp' "
                "returns no per-row sigma), and validate_real must pass "
                "pred_sigma into its results dict."
            )
        return df['residual'] / df['pred_sigma']
    raise ValueError(f"by must be 'residual' or 'z', got {by!r}")



def select_outliers(df, n = None, by = 'z', thresh = None, direction = 'both'):
    if (n is None) == (thresh is None):
        raise ValueError('pass one of either n or thresh')
    score = outlier_score(df, by)
    # A row that can't be scored is never an outlier. pred_sigma <= 0 would
    # make z infinite and dominate the ranking -- that's a bug to chase
    # separately, not the most confidently-wrong prediction.
    valid = np.isfinite(score)
    if by == 'z':
        valid &= np.isfinite(df['pred_sigma']) & (df['pred_sigma'] > 0)
    # Over- and under-prediction can have different causes, so running this
    # twice and comparing the two sets is usually more informative than
    # pooling them into 'both'.
    if direction == 'over':
        ranked = score.where(valid)
    elif direction == 'under':
        ranked = (-score).where(valid)
    elif direction == 'both':
        ranked = score.abs().where(valid)
    else:
        raise ValueError(f"direction must be 'over', 'under' or 'both', got {direction!r}")

    mask = pd.Series(False, index = df.index)
    if thresh is not None:
        mask[ranked > thresh] = True
    else:
        mask[ranked.nlargest(n).index] = True
    return mask


def outlier_shot_concentration(df, mask, n_perm = 1000, seed = 0):
    """Are the flagged rows concentrated in a few shots, or spread across many?

    This decides what to investigate next. Concentrated means a per-shot cause
    -- a dead channel, a bad \\ZEFF reconstruction, an unusual configuration --
    and a handful of shots explains many bad rows. Spread evenly means
    per-slice noise, and there may be nothing findable.

    Clumping alone isn't evidence: rows within a shot aren't independent,
    since consecutive slices have nearly identical profiles, so some clustering
    happens with no per-shot cause at all. The permutation null says how much.
    It holds the number of flagged rows fixed and reassigns which rows carry
    the flag, which preserves the shot-size distribution exactly -- an analytic
    formula would have to handle unequal slice counts by hand.

    Args:
        df: every scored row (not just the flagged ones -- the null needs each
            shot's total slice count). Requires 'shot' and 'snapshot_time_ms'.
        mask: boolean over df, which rows are flagged.
        n_perm: permutation draws.
        seed: rng seed, so the p-values are reproducible.

    Returns:
        (summary, per_shot). summary holds the observed statistics against
        their null means and p-values; per_shot lists the flagged shots with
        how many of their own slices were flagged and over what time span,
        which separates a whole-bad-shot from one bad episode inside it.
    """
    shots = df['shot'].to_numpy()
    flagged = np.asarray(mask, dtype=bool)
    n_flagged = int(flagged.sum())
    if n_flagged == 0:
        raise ValueError('no rows flagged -- nothing to test')

    # Two statistics, both larger-is-more-clustered except unique_shots which
    # is smaller-is-more-clustered.
    obs_u, obs_c = np.unique(shots[flagged], return_counts=True)
    obs_unique, obs_max = len(obs_u), int(obs_c.max())

    rng = np.random.default_rng(seed)
    null_unique = np.empty(n_perm, dtype=int)
    null_max = np.empty(n_perm, dtype=int)
    for i in range(n_perm):
        pick = rng.choice(len(shots), size=n_flagged, replace=False)
        u, c = np.unique(shots[pick], return_counts=True)
        null_unique[i] = len(u)
        null_max[i] = c.max()

    summary = {
        'n_rows': int(len(df)),
        'n_flagged': n_flagged,
        'unique_shots_observed': obs_unique,
        'unique_shots_null_mean': float(null_unique.mean()),
        # clustered -> fewer unique shots than chance
        'p_unique': float((null_unique <= obs_unique).mean()),
        'max_in_one_shot_observed': obs_max,
        'max_in_one_shot_null_mean': float(null_max.mean()),
        # clustered -> more rows piled into one shot than chance
        'p_max': float((null_max >= obs_max).mean()),
    }

    totals = df.groupby('shot').size().rename('n_total')
    hit = df[flagged].groupby('shot')
    per_shot = pd.DataFrame({
        'n_flagged': hit.size(),
        't_min': hit['snapshot_time_ms'].min(),
        't_max': hit['snapshot_time_ms'].max(),
    }).join(totals)
    # frac_flagged near 1 means the whole shot is bad; a small fraction over a
    # contiguous t_min..t_max span means one transient episode inside it.
    per_shot['frac_flagged'] = per_shot['n_flagged'] / per_shot['n_total']
    per_shot = per_shot.sort_values('n_flagged', ascending=False)
    return summary, per_shot


def plot_shot_concentration(df, mask, save_dir, n_perm = 200, seed = 0):
    """Two panels showing whether flagged rows cluster by shot.

    Left: distribution of each shot's flagged fraction, observed against the
    permutation null. Observed is bimodal when a subset of shots is entirely
    bad -- a spike at zero plus a second cluster near 1 -- while the null is a
    single bump at the overall flag rate. That contrast is the evidence; the
    observed histogram alone would only describe the data.

    Right: each shot's flagged count against its total slice count, which the
    histogram throws away. Points on y=x had every slice flagged; points on
    the null line are behaving normally. This is what separates a wholly bad
    shot from one bad episode inside a long shot -- the two sit next to each
    other in any n_flagged ranking but land far apart here.

    Every shot is included, not just the flagged ones. Dropping the zero-flag
    shots would cut off the left mode and hide the bimodality entirely.
    """
    os.makedirs(save_dir, exist_ok=True)
    shots = df['shot'].to_numpy()
    codes, uniq = pd.factorize(shots)
    n_shots = len(uniq)
    totals = np.bincount(codes, minlength=n_shots)
    flagged = np.asarray(mask, dtype=bool)
    n_flagged = int(flagged.sum())
    obs_counts = np.bincount(codes[flagged], minlength=n_shots)
    obs_frac = obs_counts / totals
    rate = flagged.mean()

    # Same null as outlier_shot_concentration -- flags reassigned at random,
    # count held fixed -- but kept per shot so it can be histogrammed.
    rng = np.random.default_rng(seed)
    null_frac = np.empty((n_perm, n_shots))
    for i in range(n_perm):
        pick = rng.choice(len(shots), size=n_flagged, replace=False)
        null_frac[i] = np.bincount(codes[pick], minlength=n_shots) / totals
    null_frac = null_frac.ravel()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    bins = np.linspace(0, 1, 41)
    # Null is n_perm times larger, so weight it back onto a per-shot scale --
    # otherwise the two are unreadable on one axis.
    ax1.hist(null_frac, bins=bins, weights=np.full(null_frac.size, 1 / n_perm),
             color=evaluate.TREND_COLOR, alpha=0.55, label=f'null ({n_perm} permutations)')
    ax1.hist(obs_frac, bins=bins, histtype='step', lw=2.2, color='#1f5fa9',
             label='observed')
    ax1.axvline(rate, color='0.25', ls='--', lw=1.4, path_effects=evaluate._HALO)
    ax1.set_yscale('log')       # the zero-flag spike is ~100x everything else
    # Floor at half a shot: the null is averaged over n_perm draws, so a single
    # occurrence anywhere shows up as 1/n_perm. On a log axis those specks read
    # as though the null reaches high fractions when they are one event in
    # n_perm * n_shots -- clipping them keeps the comparison honest.
    ax1.set_ylim(bottom=0.5)
    ax1.set_xlabel("fraction of a shot's slices flagged")
    ax1.set_ylabel('shots (log)')
    ax1.set_title(f'Per-shot flagged fraction, {n_shots} shots')
    ax1.legend(loc='upper right', framealpha=0.9, fontsize=8)
    ax1.annotate(f'overall flag rate {rate:.3f}', xy=(rate, 0.30), xycoords=('data', 'axes fraction'),
                 xytext=(6, 0), textcoords='offset points', fontsize=8, color='0.25',
                 rotation=90, va='center')

    ax2.scatter(totals, obs_counts, s=22, color='#1f5fa9', alpha=0.55, edgecolors='none')
    lim = np.array([0, totals.max() * 1.02])
    ax2.plot(lim, lim, '--', color='0.15', lw=1.5, path_effects=evaluate._HALO,
             label='every slice flagged')
    ax2.plot(lim, rate * lim, '-', color=evaluate.TREND_COLOR, lw=2.0,
             path_effects=evaluate._HALO, label=f'null rate ({rate:.3f})')
    ax2.set_xlabel('slices in shot')
    ax2.set_ylabel('slices flagged')
    ax2.set_title('Flagged count vs shot length')
    ax2.legend(loc='upper left', framealpha=0.9, fontsize=8)

    for ax in (ax1, ax2):
        ax.grid(alpha=0.15)
        ax.set_axisbelow(True)
    fig.tight_layout()
    out_path = os.path.join(save_dir, 'shot_concentration.png')
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f'Saved shot-concentration plot to {out_path}')
    return out_path


def save_worst_predictions(df, mask, save_dir):
    """Saves the flagged rows to a csv, ranked by |z| where available.

    Takes a mask rather than an n so row selection lives in one place
    (select_outliers) and this only formats and writes -- otherwise the two
    can rank by different scores and quietly disagree about which rows are
    'worst'.
    """
    out = df[mask]
    sort_col = 'z' if 'z' in out else 'residual'
    out = out.reindex(out[sort_col].abs().sort_values(ascending = False).index)
    cols = [c for c in ['shot', 'snapshot_time_ms', 'true_zeff', 'pred_zeff',
                        'pred_sigma', 'z', 'residual'] if c in out]
    out_path =  os.path.join(save_dir, 'worst_predictions.csv')
    out[cols].to_csv(out_path, index = False)
    print(f"Saved {len(out)} worst predictions to {out_path}")



def categorize_outliers(results, shot_params_path, n = 20, z_thresh = 3.0):
    residuals = results['residuals']
    y_real = results['y_real']
    shot_nums = results['shot_nums']
    model_pred = results['model_pred']
    metrics = results['metrics']
    vb_all = results['vb_all_channels']
    vb_cols = {f'vb{ch}' : vb_all[:, ch-1] for ch in range(1, vb_all.shape[1] + 1)}
    selected_vb_col_names = [f'vb{ch + 1}' for ch in results['selected_vb_channels']]
    results_df = pd.DataFrame({
        'shot' : shot_nums,
        'true_zeff': y_real,
        'pred_zeff' : model_pred,
        'residual' : residuals,
        'te_max' : results['Te_max'],
        'ne_max': results['ne_max'],
        'snapshot_time_ms' : results['snapshot_time_ms'],
        **vb_cols
    })
    shot_nums_v2 = np.load(os.path.join('..', 'toksearch', 'shot_nums_v2.npy'))
    shot_times_v2 = np.load(os.path.join('..', 'toksearch', 'shot_times_v2.npy'))

    new_equilibrium_features_path = os.path.join('..', 'toksearch', 'equilibrium_features_v2.npz')
    new_equilibrium_npz = np.load(new_equilibrium_features_path)
    new_equilibrum_keys = new_equilibrium_npz['feature_names']
    new_equilibrum_features = new_equilibrium_npz['features'] 
    eq_dict = {name : data for name, data in zip(new_equilibrum_keys, new_equilibrum_features.T)}
    new_eq_df = pd.DataFrame({'shot' : shot_nums_v2,
                              'snapshot_time_ms' : shot_times_v2,
                              **eq_dict
                              })
    

    shot_params_df = pd.read_csv(shot_params_path, index_col = 0)
    merged_df = results_df.merge(shot_params_df, on = 'shot', how = 'left')
    merged_df = merged_df.merge(new_eq_df, on = ['shot', 'snapshot_time_ms'], how = 'left')
    ref = np.load(os.path.join('..', 'toksearch', 'reference_shot_params.npz'))
    merged_df['KAPPA_dev'] = merged_df['KAPPA'] - ref['KAPPA']
    merged_df['TRITOP_dev'] = merged_df['TRITOP'] - ref['TRITOP']
    merged_df['TRIBOT_dev'] = merged_df['TRIBOT'] - ref['TRIBOT']
    if results['pred_sigma'] is None:
        raise ValueError(
            "categorize_outliers needs per-row sigma; this model is not "
            "heteroscedastic. Use by='residual' selection instead."
        )
    merged_df['pred_sigma'] = results['pred_sigma']
    merged_df['z'] = outlier_score(merged_df, 'z')
    over_mask = select_outliers(merged_df, by = 'z', n=n, direction = 'over')
    under_mask = select_outliers(merged_df, by = 'z', n=n, direction = 'under')

    concentration_mask = select_outliers(merged_df, by = 'z', thresh=z_thresh)
    conc_summary, per_shot = outlier_shot_concentration(merged_df, concentration_mask)
    for key, val in conc_summary.items():
        print(f'  {key:28} {val}')
        print('\nWorst shots by flagged-slice count:')
        print(per_shot.head(15).to_string())
        per_shot.to_csv(os.path.join(results['save_dir'], 'shot_concentration.csv'))
    plot_shot_concentration(merged_df, concentration_mask, results['save_dir'])

    save_worst_predictions(merged_df, over_mask | under_mask, results['save_dir'])
    te_bounds = results['Te_bounds'] ; ne_bounds = results['ne_bounds']
    merged_df['te_outside'] = (merged_df['te_max'] < te_bounds[0]) | (merged_df['te_max'] > te_bounds[1])
    merged_df['ne_outside'] = (merged_df['ne_max'] < ne_bounds[0]) | (merged_df['ne_max'] > ne_bounds[1])

    print(merged_df[shot_params_df.columns].isna().all(axis = 1).sum())
    baseline_df = merged_df[~(over_mask | under_mask)]
    overpred_df = merged_df[over_mask]
    underpred_df = merged_df[under_mask]

    numeric_cols = shot_params_df.select_dtypes(include='number').columns.drop('shot')

    def param_shift(outlier_df, baseline_df, cols):
        rows = []
        for col in cols:
            base_mean, base_std = baseline_df[col].mean(), baseline_df[col].std()
            outlier_mean = outlier_df[col].mean()
            if base_std > 0:
                rows.append({'param': col, 'outlier_mean': outlier_mean,
                             'baseline_mean': base_mean,
                             'shift_in_stds': (outlier_mean - base_mean) / base_std})
        return pd.DataFrame(rows).sort_values('shift_in_stds', key=abs, ascending=False)
    
    print(param_shift(overpred_df, baseline_df, numeric_cols))
    print(param_shift(underpred_df, baseline_df, numeric_cols))

    print('Te outside envelope -- overpred:', overpred_df['te_outside'].mean(),
      'underpred:', underpred_df['te_outside'].mean(),
      'baseline:', baseline_df['te_outside'].mean())
    print('ne outside envelope -- overpred:', overpred_df['ne_outside'].mean(),
        'underpred:', underpred_df['ne_outside'].mean(),
        'baseline:', baseline_df['ne_outside'].mean())

    print()
    print("Model Input VB Channels")
    print(param_shift(overpred_df, baseline_df, selected_vb_col_names))
    print(param_shift(underpred_df, baseline_df, selected_vb_col_names))

    print()

    print()
    print('Equilibrium Features')
    print(param_shift(overpred_df, baseline_df, new_equilibrum_keys))
    print(param_shift(underpred_df, baseline_df, new_equilibrum_keys))
    print()

    print('Equilibrium Features compared to Frozen')
    print(param_shift(overpred_df, baseline_df, ['KAPPA_dev', 'TRITOP_dev', 'TRIBOT_dev']))
    print(param_shift(underpred_df, baseline_df, ['KAPPA_dev', 'TRITOP_dev', 'TRIBOT_dev']))
    vb_col_names = list(vb_cols.keys())
    # One plot per flagged ROW, not per shot -- a shot can be flagged at
    # several time-slices (shot 201023 accounts for 9 of them) and each is a
    # separate event worth seeing. focus_idx makes each figure show its own
    # time-slice; without it every call for a shot would draw the same picture.
    flagged = pd.concat([overpred_df, underpred_df])
    print(f'Plotting VB diagnostics for {len(flagged)} flagged rows '
          f'across {flagged["shot"].nunique()} shots')
    for idx in flagged.index:
        investigate_VB(merged_df.loc[idx, 'shot'], merged_df, vb_col_names,
                       results['save_dir'], selected_vb_col_names, focus_idx=idx)

def investigate_VB(shot, df, vb_col_names, model_path, selected_vb_col_names=None,
                   focus_idx=None):
    """Plots one flagged time-slice's VB profile against that shot's best
    slice and its average, so a bad prediction can be traced to the channels
    that produced it.

    focus_idx: index of the row to plot. Pass it when calling per flagged row
        -- otherwise the figure is built purely from the shot's own worst
        residual and every call for the same shot draws an identical picture.
    """
    worst_best_dir = os.path.join(model_path, 'worst_best_diagnostic')
    os.makedirs(worst_best_dir, exist_ok=True)
    shot_rows = df[df['shot'] == shot]
    worst_row = (df.loc[focus_idx] if focus_idx is not None
                 else shot_rows.loc[shot_rows['residual'].abs().idxmax()])
    best_row = shot_rows.loc[shot_rows['residual'].abs().idxmin()]
    average_vb = np.array([np.average(shot_rows.loc[:, name]) for name in vb_col_names ])
    average_residual = np.median(shot_rows.loc[:, 'residual'])
    x = _load_r_tang()[:len(vb_col_names)]
    fig, ax = plt.subplots(figsize = (10,5))
    # Integer positions and x-coordinates are now different things: the index
    # picks the brightness out of vb_measurements, x[index] places it.
    selected_idx = [i for i, col in enumerate(vb_col_names) if selected_vb_col_names and col in selected_vb_col_names]
    for i, (title, row) in enumerate(zip(['Worst Row', 'Best Row'], [worst_row, best_row])):
        vb_measurements = [row[col] for col in vb_col_names]
        time_val = row['snapshot_time_ms']
        ax.plot(x, vb_measurements, marker='o', label = f'{title} ; t={time_val:.0f}ms ; res = {row["residual"]:.3f}')
        if selected_idx:
            ax.scatter(x[selected_idx], [vb_measurements[j] for j in selected_idx],
                       s=200, facecolors='none', edgecolors='red', linewidths=2,
                       zorder=5, label='Model input channel' if i == 0 else None)
    ax.plot(x, average_vb, marker = 'o', label = f'Average VB Signal ; median res = {average_residual:.3f}')
    if selected_idx:
        ax.scatter(x[selected_idx], [average_vb[j] for j in selected_idx],
                   s = 200, facecolors = 'none', edgecolors='red', linewidths= 2,
                    zorder = 5)
    ax.set_title(f'Shot {shot} VB Worst and Best')
    ax.set_xlabel('Chord tangency radius [m]')
    ax.set_ylabel('Brightness')
    # Channel names kept as tick labels at their true radii -- the diagnostic
    # question is usually "which channel", but the spacing has to be physical.
    ax.set_xticks(x)
    ax.set_xticklabels(vb_col_names, rotation=90, fontsize=7)
    ax.legend()
    fig.tight_layout()
    # Named by snapshot time rather than a running counter: it's unique within
    # a shot, it says which slice the figure is, and it's stable across runs so
    # a re-run overwrites instead of piling _0/_1/_2 copies alongside the old
    # ones. Falls back to the plain shot name when no focus row was given.
    if focus_idx is not None:
        save_name = f'shot_{shot}_t{worst_row["snapshot_time_ms"]:.0f}.png'
    else:
        save_name = f'shot_{shot}.png'
    fig.savefig(os.path.join(worst_best_dir, save_name))
    plt.close(fig)


if __name__ == "__main__":
    # Single model trained on the regenerated database (prepared_data
    # run_20260805_121505). The 20260804_1359-1405 ensemble is NOT usable here:
    # it trained on run_20260804_135904, from the old shot population and the
    # pre-reshuffle split, so its frozen normalization stats don't correspond
    # to these real profiles -- and validate_ensemble would apply them silently.
    trained_model_run = os.path.join('trained_models', 'run_20260812_105835')

    # Val shots, measured VB. The test-shot run (real_validation_rawvb/
    # run_20260804_162554, and its fitted counterpart fitted_vb/
    # run_20260804_162739) stays untouched until the configuration is frozen --
    # RESULTS.md section 9.1.
    real_run_dir = os.path.join(
        '..', 'dataAcquisition', 'databaseBuilding',
        'fitted_vb', 'run_20260806_092801',
    )
    result = validate_real(trained_model_run, real_run_dir)
    print('Saved to:', result['save_dir'])

    shot_params_path = os.path.join('..', 'toksearch', 'shotParams_v2.csv')
    categorize_outliers(result, shot_params_path, 40)