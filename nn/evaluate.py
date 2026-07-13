import torch
import models
import json
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def _load_trained_run(trained_model_run, data_dir):
    """Loads a train.py run's metadata and rebuilds the model with its best checkpoint.

    Args:
        trained_model_run: Path to a train.py run directory (containing
            metadata.json and best_model.pt).
        data_dir: Parent directory the run's source prepared_data run is
            looked up under.

    Returns:
        Dict with 'model' (best-checkpoint weights loaded), 'metadata', and
        'data_dir_path' (the prepared_data run this model was trained on).
    """
    with open(os.path.join(trained_model_run, 'metadata.json')) as f:
        metadata = json.load(f)

    model = models.get_model(metadata['model_name'], **metadata['model_kwargs'])
    model.load_state_dict(torch.load(os.path.join(trained_model_run, 'best_model.pt')))

    return {
        'model': model,
        'metadata': metadata,
        'data_dir_path': os.path.join(data_dir, metadata['data_run']),
    }


def _load_test_data(data_dir_path):
    """Loads a prepare_dataset.py run's test split as float32 tensors."""
    data_npz = np.load(os.path.join(data_dir_path, 'data.npz'))
    X_test = torch.from_numpy(data_npz['X_test']).float()
    y_test = torch.from_numpy(data_npz['y_test']).unsqueeze(1).float()
    return X_test, y_test


def _predict(model, X_test):
    """Runs eval-mode, no-grad inference, returning predictions as a flat numpy array."""
    model.eval()
    with torch.no_grad():
        pred = model(X_test)
    return pred.squeeze().numpy()


def _compute_metrics(model_pred, y_test):
    """Computes MAE/RMSE/bias/R2 between predictions and true values.

    Returns:
        (residuals, metrics): residuals is model_pred - y_test; metrics is a
        dict of {mae, rmse, bias, r2}.
    """
    residuals = model_pred - y_test
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals ** 2))
    bias = np.mean(residuals)

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot

    metrics = {'mae': float(mae), 'rmse': float(rmse), 'bias': float(bias), 'r2': float(r2)}
    return residuals, metrics


def _plot_predictions(y_test, model_pred, residuals, plot_save_dir):
    """Builds and saves the predicted-vs-true and residuals-vs-true plots.

    Split out from the loss-curve plot so this can be reused anywhere a
    model's predictions need scoring against true values, even outside a
    training run (e.g. validate_real.py, which has no train/val loss
    history to plot).
    """
    os.makedirs(plot_save_dir, exist_ok=True)

    fig, ax = plt.subplots()
    ax.scatter(y_test, model_pred, alpha=0.3, color='red')
    lims = [min(y_test.min(), model_pred.min()), max(y_test.max(), model_pred.max())]
    ax.plot(lims, lims, 'k--')
    ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Predicted $Z_{eff}$')
    fig.savefig(os.path.join(plot_save_dir, 'predicted_vs_true_scatter.png'))

    fig, ax = plt.subplots()
    ax.scatter(y_test, residuals, alpha=0.3, color='red')
    ax.axhline(0, color='k', linestyle='--')
    ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Residual ($y* - y$)')
    fig.savefig(os.path.join(plot_save_dir, 'residuals_vs_true.png'))


def _plot_loss_curve(train_losses, val_losses, plot_save_dir):
    """Builds and saves the train/val loss-curve plot."""
    os.makedirs(plot_save_dir, exist_ok=True)

    fig, ax = plt.subplots()
    epoch_count = len(train_losses)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.plot(np.arange(epoch_count) + 1, train_losses, label='Train', color='k')
    ax.plot(np.arange(epoch_count) + 1, val_losses, label='Val', color='r')
    ax.set_xlabel('Epoch'); ax.set_ylabel('MSE Loss'); ax.legend()
    fig.savefig(os.path.join(plot_save_dir, 'train_val_loss_curve.png'))


def evaluate_model(trained_model_run, data_dir='prepared_data'):
    """Evaluates a train.py run on its test split: metrics + diagnostic plots.

    Args:
        trained_model_run: Path to a train.py output run directory.
        data_dir: Parent directory the run's source prepared_data run is
            looked up under.

    Saves predicted-vs-true, residual, and loss-curve plots plus a
    eval_metrics.json under trained_model_run/plots -- the same plot
    save-location convention as before.

    Returns:
        Dict with 'metrics', 'model_pred', 'y_test', 'residuals'.
    """
    run = _load_trained_run(trained_model_run, data_dir)
    X_test, y_test = _load_test_data(run['data_dir_path'])

    model_pred = _predict(run['model'], X_test)
    y_test = y_test.squeeze().numpy()
    residuals, metrics = _compute_metrics(model_pred, y_test)

    print(f"MAE:  {metrics['mae']:.4f}")
    print(f"RMSE: {metrics['rmse']:.4f}")
    print(f"Bias: {metrics['bias']:.4f}")
    print(f"R2:   {metrics['r2']:.4f}")

    plot_save_dir = os.path.join(trained_model_run, 'plots')
    _plot_predictions(y_test, model_pred, residuals, plot_save_dir)
    _plot_loss_curve(run['metadata']['train_losses'], run['metadata']['val_losses'], plot_save_dir)

    with open(os.path.join(plot_save_dir, 'eval_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    return {'metrics': metrics, 'model_pred': model_pred, 'y_test': y_test, 'residuals': residuals}


if __name__ == "__main__":
    trained_model_run = os.path.join('trained_models', 'run_20260708_170333')
    result = evaluate_model(trained_model_run)
