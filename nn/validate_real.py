import pandas as pd
import numpy as np
import os
import json
import torch
import evaluate
import matplotlib.pyplot as plt
import compute_gradients
from scipy.stats import norm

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
        'selected_vb_channels' : np.asarray(metadata['selected_vb_channels']) - 1,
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


def validate_real(trained_model_run, real_run_dir, data_dir='prepared_data', require_all_channels=True, xlim = None, make_plots = True):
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

    Saves predicted-vs-true/residuals plots and a metrics json under
    trained_model_run/real_validation -- alongside, but not overwriting, the
    model's own synthetic-test-set evaluation saved in trained_model_run/plots.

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

    model_pred, sigma = evaluate._predict(run['model'], torch.tensor(X_real).float())
    residuals, metrics = evaluate._compute_metrics(model_pred, y_real)
    shot_metrics, n_shots = _shot_grouped_metrics(real_data['shot_nums'], y_real, model_pred)
    calibration = None
    if sigma is not None:
        mu = model_pred
        confidence_levels = [0.5, 0.68, 0.8, 0.95]
        calibration = []
        for c in confidence_levels:
            z = norm.ppf((1 + c) / 2)
            lower = mu - z * sigma
            upper = mu + z * sigma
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

    save_dir = os.path.join(trained_model_run, 'real_validation')
    if make_plots:
        evaluate._plot_predictions(y_real, model_pred, residuals, metrics, save_dir)
        if sigma is not None:
            evaluate._plot_predictions_with_uncertainty(y_real, model_pred, sigma, metrics, save_dir)
    else:
        os.makedirs(save_dir, exist_ok=True)

    _save_predictions_csv(real_data['shot_nums'], real_data['snapshot_time_ms'], y_real, model_pred, save_dir)

    with open(os.path.join(save_dir, 'real_metrics.json'), 'w') as f:
        json.dump({'per_row': metrics, 'per_shot': shot_metrics, 'n_shots': n_shots,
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
        'calibration' : calibration
    }

def validate_ensemble(run_dirs, real_run_dir, data_dir = 'prepared_data', require_all_channels = True, make_plots = True):
    run = evaluate._load_trained_run(run_dirs[0], data_dir)
    stats = _load_frozen_stats(run['data_dir_path'])
    real_data = _load_real_run(real_run_dir)

    if require_all_channels:
        real_data, n_dropped = _filter_complete_channels(real_data, stats['selected_vb_channels'])
        print(f"Dropped {n_dropped} shots with missing VB channels, {len(real_data['Zeff'])} remain")

    X_real = _transform_real_data(real_data, stats)
    y_real = real_data['Zeff']

    model_pred, sigma, breakdown = evaluate.predict_ensemble(run_dirs, torch.tensor(X_real).float(), data_dir)
    residuals, metrics = evaluate._compute_metrics(model_pred, y_real)
    shot_metrics, n_shots = _shot_grouped_metrics(real_data['shot_nums'], y_real, model_pred)
    calibration = None
    if sigma is not None:
        mu = model_pred
        confidence_levels = [0.5, 0.68, 0.8, 0.95]
        calibration = []
        for c in confidence_levels:
            z = norm.ppf((1 + c) / 2)
            lower = mu - z * sigma
            upper = mu + z * sigma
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

    save_dir = os.path.join(run_dirs[0], 'real_validation_ensemble')
    if make_plots:
        evaluate._plot_predictions(y_real, model_pred, residuals, metrics, save_dir)
        if sigma is not None:
            evaluate._plot_predictions_with_uncertainty(y_real, model_pred, sigma, metrics, save_dir)
        if calibration is not None:
            evaluate._plot_calibration(calibration, sigma, residuals, save_dir)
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
        'calibration' : calibration,
        'breakdown' : breakdown,
        'breakdown_summary' : breakdown_summary
    }

def save_worst_predictions(df, n, save_dir):
    """Saves the n worst predictions (largest absolute residual, regardless
    of over/under-prediction direction) to a csv -- shot, snapshot time, true
    Zeff, and predicted Zeff -- for quick manual lookup of exactly which rows
    the model missed most.
    """
    worst = df.reindex(df['residual'].abs().sort_values(ascending=False).index).head(n)
    out = worst[['shot', 'snapshot_time_ms', 'true_zeff', 'pred_zeff']]
    out_path = os.path.join(save_dir, 'worst_predictions.csv')
    out.to_csv(out_path, index=False)
    print(f"Saved {len(out)} worst predictions to {out_path}")


def categorize_outliers(results, shot_params_path, n = 20):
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
    save_worst_predictions(merged_df, n, results['save_dir'])
    te_bounds = results['Te_bounds'] ; ne_bounds = results['ne_bounds']
    merged_df['te_outside'] = (merged_df['te_max'] < te_bounds[0]) | (merged_df['te_max'] > te_bounds[1])
    merged_df['ne_outside'] = (merged_df['ne_max'] < ne_bounds[0]) | (merged_df['ne_max'] > ne_bounds[1])
    print(merged_df[shot_params_df.columns].isna().all(axis = 1).sum())
    ovepred_dict = merged_df.nlargest(n, 'residual')
    underpred_dict = merged_df.nsmallest(n, 'residual')
    numeric_cols = shot_params_df.select_dtypes(include='number').columns.drop('shot')

    def param_shift(outlier_df, full_df, cols):
        rows = []
        for col in cols:
            full_mean, full_std = full_df[col].mean(), full_df[col].std()
            outlier_mean = outlier_df[col].mean()
            if full_std > 0:
                rows.append({'param': col, 'outlier_mean': outlier_mean,
                            'full_mean': full_mean, 'shift_in_stds': (outlier_mean - full_mean) / full_std})
        return pd.DataFrame(rows).sort_values('shift_in_stds', key=abs, ascending=False)
    
    print(param_shift(ovepred_dict, merged_df, numeric_cols))
    print(param_shift(underpred_dict, merged_df, numeric_cols))

    print('Te outside envelope -- overpred:', ovepred_dict['te_outside'].mean(),
      'underpred:', underpred_dict['te_outside'].mean(),
      'full population:', merged_df['te_outside'].mean())
    print('ne outside envelope -- overpred:', ovepred_dict['ne_outside'].mean(),
        'underpred:', underpred_dict['ne_outside'].mean(),
        'full population:', merged_df['ne_outside'].mean())

    print()
    print("Model Input VB Channels")
    print(param_shift(ovepred_dict, merged_df, selected_vb_col_names))
    print(param_shift(underpred_dict, merged_df, selected_vb_col_names))

    print()

    print()
    print('Equilibrium Features')
    print(param_shift(ovepred_dict, merged_df, new_equilibrum_keys))
    print(param_shift(underpred_dict, merged_df, new_equilibrum_keys))
    print()

    print('Equilibrium Features compared to Frozen')
    print(param_shift(ovepred_dict, merged_df, ['KAPPA_dev', 'TRITOP_dev', 'TRIBOT_dev']))
    print(param_shift(underpred_dict, merged_df, ['KAPPA_dev', 'TRITOP_dev', 'TRIBOT_dev']))
    vb_col_names = list(vb_cols.keys())
    for shot in ovepred_dict['shot']:
        investigate_VB(shot, merged_df, vb_col_names, results['save_dir'], selected_vb_col_names)
    for shot in underpred_dict['shot']:
        investigate_VB(shot, merged_df, vb_col_names, results['save_dir'], selected_vb_col_names)

def investigate_VB(shot, df, vb_col_names, model_path, selected_vb_col_names=None):
    worst_best_dir = os.path.join(model_path, 'worst_best_diagnostic')
    os.makedirs(worst_best_dir, exist_ok=True)
    shot_rows = df[df['shot'] == shot]
    worst_row = shot_rows.loc[shot_rows['residual'].abs().idxmax()]
    best_row = shot_rows.loc[shot_rows['residual'].abs().idxmin()]
    average_vb = np.array([np.average(shot_rows.loc[:, name]) for name in vb_col_names ])
    average_residual = np.median(shot_rows.loc[:, 'residual'])
    x = np.arange(len(vb_col_names))
    fig, ax = plt.subplots(figsize = (10,5))
    selected_x = [i for i, col in enumerate(vb_col_names) if selected_vb_col_names and col in selected_vb_col_names]
    for i, (title, row) in enumerate(zip(['Worst Row', 'Best Row'], [worst_row, best_row])):
        vb_measurements = [row[col] for col in vb_col_names]
        time_val = row['snapshot_time_ms']
        ax.plot(x, vb_measurements, marker='o', label = f'{title} ; t={time_val:.0f}ms ; res = {row["residual"]}')
        if selected_x:
            selected_y = [vb_measurements[j] for j in selected_x]
            ax.scatter(selected_x, selected_y, s=200, facecolors='none', edgecolors='red', linewidths=2,
                       zorder=5, label='Model input channel' if i == 0 else None)
    ax.plot(x, average_vb, marker = 'o', label = f'Average VB Signal ; res = {average_residual}')
    if selected_x:
        selected_y = [average_vb[j] for j in selected_x]
        ax.scatter(selected_x, selected_y, s = 200, facecolors = 'none', edgecolors='red', linewidths= 2,
                    zorder = 5)
    ax.set_title(f'Shot {shot} VB Worst and Best')
    ax.set_xlabel('VB Channel')
    ax.set_ylabel('Brightness')
    ax.set_xticks(x)
    ax.set_xticklabels(vb_col_names, rotation=45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(worst_best_dir, f'shot_{shot}.png'))
    plt.close(fig)




if __name__ == "__main__":
    trained_model_run = os.path.join('trained_models', 'run_20260803_102148')
    # real_run_dir = os.path.join(
    #     '..', 'dataAcquisition', 'databaseBuilding', 'real_validation', 'run_20260710_135725',
    # )
    real_run_dir = os.path.join(
        '..', 'dataAcquisition', 'databaseBuilding' , 'real_validation_rawvb/run_20260723_151230'
    )
    result = validate_real(trained_model_run, real_run_dir)
    print('Saved to:', result['save_dir'])
    shot_params_path = os.path.join('..','dataAcquisition', 'shotParams.csv')
    categorize_outliers(result, shot_params_path, 10)
