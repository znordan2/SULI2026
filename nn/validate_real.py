import numpy as np
import os
import json
import torch
import evaluate


def _load_real_run(real_run_dir):
    """Loads a realDataMaker.py run's raw Te/ne/Zeff/vb arrays."""
    data = np.load(os.path.join(real_run_dir, 'data.npz'))
    return {
        'Te': data['Te'],
        'ne': data['ne'],
        'Zeff': data['Zeff'],
        'vb': data['vb'],
        'shot_nums': data['shot_nums'],
    }


def _filter_complete_channels(real_data):
    """Drops shots with any missing or non-positive VB channel.

    A single missing (NaN) channel, or a channel <= 0 (baseline correction
    in filter_data can push a near-zero real signal slightly negative),
    would otherwise propagate to NaN through the log-transform in
    _norm_and_zscore and then through every layer of the model, silently
    turning an otherwise-good row's prediction into NaN instead of being
    excluded up front.

    Returns:
        (filtered_real_data, n_dropped).
    """
    vb = real_data['vb']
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
    return {
        'subsample_idx': np.asarray(metadata['subsample_idx']),
        'Te_mean': data['Te_mean'], 'Te_std': data['Te_std'],
        'ne_mean': data['ne_mean'], 'ne_std': data['ne_std'],
        'vb_mean': data['vb_mean'], 'vb_std': data['vb_std'],
    }


def _norm_and_zscore(x, mean, std):
    """Log-transforms and z-scores x using pre-fitted mean/std (no fitting here)."""
    return (np.log(x) - mean) / std


def _transform_real_data(real_data, stats):
    """Subsamples and normalizes real Te/ne/vb using a trained model's frozen stats.

    Returns the concatenated (Te, ne, vb) feature matrix, in the same column
    order _normalize_splits used at training time.
    """
    Te = real_data['Te'][:, stats['subsample_idx']]
    ne = real_data['ne'][:, stats['subsample_idx']]
    vb = real_data['vb']

    norm_Te = _norm_and_zscore(Te, stats['Te_mean'], stats['Te_std'])
    norm_ne = _norm_and_zscore(ne, stats['ne_mean'], stats['ne_std'])
    norm_vb = _norm_and_zscore(vb, stats['vb_mean'], stats['vb_std'])
    return np.concatenate([norm_Te, norm_ne, norm_vb], axis=1)


def validate_real(trained_model_run, real_run_dir, data_dir='prepared_data', require_all_channels=True):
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
        Dict with 'metrics', 'model_pred', 'y_real', 'residuals', 'save_dir'.
    """
    run = evaluate._load_trained_run(trained_model_run, data_dir)
    stats = _load_frozen_stats(run['data_dir_path'])
    real_data = _load_real_run(real_run_dir)

    if require_all_channels:
        real_data, n_dropped = _filter_complete_channels(real_data)
        print(f"Dropped {n_dropped} shots with missing VB channels, {len(real_data['Zeff'])} remain")

    X_real = _transform_real_data(real_data, stats)
    y_real = real_data['Zeff']

    model_pred = evaluate._predict(run['model'], torch.tensor(X_real).float())
    residuals, metrics = evaluate._compute_metrics(model_pred, y_real)

    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"Bias: {metrics['bias']:.4f}")
    print(f"R2:   {metrics['r2']:.4f}")

    save_dir = os.path.join(trained_model_run, 'real_validation')
    evaluate._plot_predictions(y_real, model_pred, residuals, save_dir)

    with open(os.path.join(save_dir, 'real_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    return {
        'metrics': metrics,
        'model_pred': model_pred,
        'y_real': y_real,
        'residuals': residuals,
        'save_dir': save_dir,
    }


if __name__ == "__main__":
    trained_model_run = os.path.join('trained_models', 'run_20260710_113447')
    # real_run_dir = os.path.join(
    #     '..', 'dataAcquisition', 'databaseBuilding', 'real_validation', 'run_20260710_135725',
    # )
    real_run_dir = os.path.join(
        '..', 'dataAcquisition', 'databaseBuilding' , 'real_validation_rawvb/run_20260713_122607'
    )
    result = validate_real(trained_model_run, real_run_dir)
    print('Saved to:', result['save_dir'])
