import pandas as pd
import numpy as np
import os
import json
import torch
import evaluate
import compute_gradients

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
    return stats


def _norm_and_zscore(x, mean, std):
    """Log-transforms and z-scores x using pre-fitted mean/std (no fitting here)."""
    return (np.log(x) - mean) / std


def _transform_real_data(real_data, stats):
    """Subsamples and normalizes real Te/ne/vb (and gradient features, if
    the model was trained with them) using a trained model's frozen stats.

    Returns the concatenated feature matrix, in the same column order
    _normalize_splits used at training time (Te, ne, [grad], vb).
    """
    has_gradients = 'grad_mean' in stats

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

    Te = real_data['Te'][:, stats['subsample_idx']]
    ne = real_data['ne'][:, stats['subsample_idx']]
    vb = real_data['vb'][:, stats['selected_vb_channels']]

    norm_Te = _norm_and_zscore(Te, stats['Te_mean'], stats['Te_std'])
    norm_ne = _norm_and_zscore(ne, stats['ne_mean'], stats['ne_std'])
    norm_vb = _norm_and_zscore(vb, stats['vb_mean'], stats['vb_std'])
    parts = [norm_Te, norm_ne]
    if has_gradients:
        parts.append(grad_norm)
    parts.append(norm_vb)
    return np.concatenate(parts, axis=1)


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


def validate_real(trained_model_run, real_run_dir, data_dir='prepared_data', require_all_channels=True, xlim = None):
    """Scores a trained model against real shot data instead of its synthetic test split.

    Args:
        trained_model_run: Path to a train.py output run directory.
        real_run_dir: Path to a realDataMaker.py run directory (real Te/ne/Zeff/vb).
        data_dir: Parent directory the model's source prepared_data run is
            looked up under.
        require_all_channels: If True, drops shots with any NaN VB channel
            before scoring (see _filter_complete_channels) instead of letting
            them silently turn into NaN predictions.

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

    model_pred = evaluate._predict(run['model'], torch.tensor(X_real).float())
    residuals, metrics = evaluate._compute_metrics(model_pred, y_real)
    shot_metrics, n_shots = _shot_grouped_metrics(real_data['shot_nums'], y_real, model_pred)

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
    evaluate._plot_predictions(y_real, model_pred, residuals, metrics, save_dir)

    with open(os.path.join(save_dir, 'real_metrics.json'), 'w') as f:
        json.dump({'per_row': metrics, 'per_shot': shot_metrics, 'n_shots': n_shots}, f, indent=2)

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
        'ne_bounds' : stats['ne_bounds']
    }

def categorize_outliers(results, shot_params_path, n = 20):
    residuals = results['residuals']
    y_real = results['y_real']
    shot_nums = results['shot_nums']
    model_pred = results['model_pred']
    metrics = results['metrics']

    results_df = pd.DataFrame({
        'shot' : shot_nums,
        'true_zeff': y_real,
        'pred_zeff' : model_pred,
        'residual' : residuals,
        'te_max' : results['Te_max'],
        'ne_max': results['ne_max']
    })

    shot_params_df = pd.read_csv(shot_params_path, index_col = 0)
    merged_df = results_df.merge(shot_params_df, on = 'shot', how = 'left')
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





if __name__ == "__main__":
    trained_model_run = os.path.join('trained_models', 'run_20260721_114055')
    # real_run_dir = os.path.join(
    #     '..', 'dataAcquisition', 'databaseBuilding', 'real_validation', 'run_20260710_135725',
    # )
    real_run_dir = os.path.join(
        '..', 'dataAcquisition', 'databaseBuilding' , 'real_validation_rawvb/run_20260721_112414'
    )
    result = validate_real(trained_model_run, real_run_dir)
    print('Saved to:', result['save_dir'])
    shot_params_path = os.path.join('..','dataAcquisition', 'shotParams.csv')
    categorize_outliers(result, shot_params_path)
