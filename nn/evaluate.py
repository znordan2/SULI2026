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
        if isinstance(pred, tuple):
            mu, log_var = pred
            sigma = torch.exp(0.5 * log_var)
            return mu.squeeze().numpy(), sigma.squeeze().numpy()
        else:
            return pred.squeeze().numpy(), None


def _compute_metrics(model_pred, y_test):
    """Computes MAE/RMSE/bias/sigma/R2 between predictions and true values.

    sigma is the residual standard deviation -- unlike RMSE (which conflates
    spread and bias, RMSE^2 = bias^2 + sigma^2), sigma isolates the spread
    around the mean residual alone.

    Returns:
        (residuals, metrics): residuals is model_pred - y_test; metrics is a
        dict of {mae, rmse, bias, sigma, r2}.
    """
    residuals = model_pred - y_test
    mae = np.mean(np.abs(residuals))
    rmse = np.sqrt(np.mean(residuals ** 2))
    bias = np.mean(residuals)
    sigma = np.std(residuals)

    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y_test - np.mean(y_test)) ** 2)
    r2 = 1 - ss_res / ss_tot

    metrics = {'mae': float(mae), 'rmse': float(rmse), 'bias': float(bias),
               'sigma': float(sigma), 'r2': float(r2)}
    return residuals, metrics


def _add_metrics_legend(ax, metrics, extra_lines=None):
    """Adds a legend box to ax listing MAE/RMSE/Bias/Sigma/R2 (plus any
    extra_lines), via an invisible proxy handle -- lets every
    prediction-scoring plot show the metrics it's illustrating without
    needing a separate stats table alongside it.
    """
    metrics_text = (
        f"MAE: {metrics['mae']:.3f}\n"
        f"RMSE: {metrics['rmse']:.3f}\n"
        f"Bias: {metrics['bias']:.3f}\n"
        r"$\sigma$: " + f"{metrics['sigma']:.3f}\n"
        r"$R^2$: " + f"{metrics['r2']:.3f}"
    )
    if extra_lines:
        metrics_text += "\n" + "\n".join(extra_lines)
    ax.plot([], [], ' ', label=metrics_text)
    ax.legend(loc='best', handlelength=0, handletextpad=0)


RESIDUAL_HIST_BINS = 120


def _draw_scatter(ax, y_test, model_pred, metrics, ax_lim = None):
    """Draws the predicted-vs-true scatter (1:1 line, 15% band, legend) onto ax."""
    ax.scatter(y_test, model_pred, alpha=0.3, color='red')
    lims = [min(y_test.min(), model_pred.min()), max(y_test.max(), model_pred.max())]
    ax.plot(lims, lims, 'k--')
    band_x = np.array(lims)
    ax.fill_between(band_x, band_x * 0.85, band_x * 1.15, color='gray', alpha=0.2)
    within_15pct = float(np.mean(np.abs(model_pred - y_test) / y_test <= 0.15) * 100)
    ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Predicted $Z_{eff}$')
    if ax_lim:
        ax.set_xlim(0, ax_lim)
        ax.set_ylim(0, ax_lim)
    _add_metrics_legend(ax, metrics, extra_lines=[f"Within 15%: {within_15pct:.1f}%"])


def _draw_residual_hist(ax, residuals, metrics, bins=RESIDUAL_HIST_BINS):
    """Draws the residual histogram (with legend) onto ax."""
    ax.hist(residuals, bins=bins, color='red', alpha=0.7)
    ax.axvline(0, color='k', linestyle='--')
    ax.set_xlabel(r'Residual ($y* - y$)'); ax.set_ylabel('Count')
    _add_metrics_legend(ax, metrics)


def _plot_predictions(y_test, model_pred, residuals, metrics, plot_save_dir):
    """Builds and saves the predicted-vs-true, residuals-vs-true, and
    residual-histogram plots (plus a combined scatter+histogram figure),
    each annotated with a MAE/RMSE/Bias/Sigma/R2 legend.

    Split out from the loss-curve plot so this can be reused anywhere a
    model's predictions need scoring against true values, even outside a
    training run (e.g. validate_real.py, which has no train/val loss
    history to plot).
    """
    os.makedirs(plot_save_dir, exist_ok=True)

    fig, ax = plt.subplots()
    _draw_scatter(ax, y_test, model_pred, metrics)
    fig.savefig(os.path.join(plot_save_dir, 'predicted_vs_true_scatter.png'))

    fig, ax = plt.subplots()
    ax.scatter(y_test, residuals, alpha=0.3, color='red')
    ax.axhline(0, color='k', linestyle='--')
    ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Residual ($y* - y$)')
    _add_metrics_legend(ax, metrics)
    fig.savefig(os.path.join(plot_save_dir, 'residuals_vs_true.png'))

    fig, ax = plt.subplots()
    _draw_residual_hist(ax, residuals, metrics)
    fig.savefig(os.path.join(plot_save_dir, 'residual_histogram.png'))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    _draw_scatter(ax1, y_test, model_pred, metrics)
    _draw_residual_hist(ax2, residuals, metrics)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_save_dir, 'scatter_and_residual_hist.png'))


def _draw_scatter_with_errorbars(ax, y_test, model_pred, sigma, metrics, ax_lim=None):
    """Same as _draw_scatter but with per-point error bars (yerr=sigma)
    instead of a plain scatter -- kept as its own plot rather than modifying
    the existing clean scatter, since overlaying error bars on every point
    of a large real-validation set (thousands of rows) would otherwise turn
    it into an unreadable smear.
    """
    ax.errorbar(y_test, model_pred, yerr=sigma, fmt='o', color='red', markersize=4,
                ecolor='red', elinewidth=0.5, alpha=0.15, capsize=0)
    lims = [min(y_test.min(), model_pred.min()), max(y_test.max(), model_pred.max())]
    ax.plot(lims, lims, 'k--')
    band_x = np.array(lims)
    ax.fill_between(band_x, band_x * 0.85, band_x * 1.15, color='gray', alpha=0.2)
    within_15pct = float(np.mean(np.abs(model_pred - y_test) / y_test <= 0.15) * 100)
    ax.set_xlabel(r'True $Z_{eff}$'); ax.set_ylabel(r'Predicted $Z_{eff}$')
    if ax_lim:
        ax.set_xlim(0, ax_lim)
        ax.set_ylim(0, ax_lim)
    _add_metrics_legend(ax, metrics, extra_lines=[f"Within 15%: {within_15pct:.1f}%"])


def _plot_predictions_with_uncertainty(y_test, model_pred, sigma, metrics, plot_save_dir):
    """Builds and saves the predicted-vs-true scatter with per-point error
    bars (yerr=sigma), for models/ensembles that produce a per-row sigma."""
    os.makedirs(plot_save_dir, exist_ok=True)
    fig, ax = plt.subplots()
    _draw_scatter_with_errorbars(ax, y_test, model_pred, sigma, metrics)
    fig.savefig(os.path.join(plot_save_dir, 'predicted_vs_true_scatter_with_errorbars.png'))


def _plot_calibration(calibration, sigma, residuals, plot_save_dir):
    """Builds and saves the reliability diagram (nominal vs empirical
    coverage) and a sigma-vs-|residual| scatter, for ensembles/heteroscedastic
    models that produce a per-row sigma.
    """
    os.makedirs(plot_save_dir, exist_ok=True)
    nominal = [c['nominal'] for c in calibration]
    empirical = [c['empirical'] for c in calibration]

    fig, ax = plt.subplots()
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect calibration')
    ax.plot(nominal, empirical, 'o-', color='red', label='Ensemble')
    ax.set_xlabel('Nominal confidence'); ax.set_ylabel('Empirical coverage')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.legend()
    fig.savefig(os.path.join(plot_save_dir, 'reliability_diagram.png'))

    fig, ax = plt.subplots()
    ax.scatter(sigma, np.abs(residuals), alpha=0.3, color='red')
    ax.set_xlabel(r'Predicted $\sigma$'); ax.set_ylabel(r'$|Residual|$')
    fig.savefig(os.path.join(plot_save_dir, 'sigma_vs_residual.png'))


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

def predict_ensemble(run_dirs, X, data_dir = 'prepared_data'):
    runs = [_load_trained_run(run_dir, data_dir) for run_dir in run_dirs]
    data_runs = [run['metadata']['data_run'] for run in runs]
    assert len(set(data_runs)) == 1, f"Ensemble members trained on different prepared_data runs: {set(data_runs)}"

    mus = [] ; sigmas = []
    for run in runs:
        mu, sigma = _predict(run['model'], X)
        mus.append(mu) ; sigmas.append(sigma)
    assert all(s is not None for s in sigmas)

    mus = np.stack(mus, axis = 0)
    sigmas = np.stack(sigmas, axis = 0)

    mu_ensemble = mus.mean(axis = 0)
    epistemic_var = mus.var(axis = 0)
    aleatoric_var = (sigmas ** 2).mean(axis = 0)
    sigma_ensemble = np.sqrt(aleatoric_var + epistemic_var)
    breakdown = {'aleatoric_var': aleatoric_var, 'epistemic_var' : epistemic_var}
    return (mu_ensemble, sigma_ensemble, breakdown)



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

    model_pred, sigma = _predict(run['model'], X_test)
    y_test = y_test.squeeze().numpy()
    residuals, metrics = _compute_metrics(model_pred, y_test)

    print(f"MAE:   {metrics['mae']:.4f}")
    print(f"RMSE:  {metrics['rmse']:.4f}")
    print(f"Bias:  {metrics['bias']:.4f}")
    print(f"Sigma: {metrics['sigma']:.4f}")
    print(f"R2:    {metrics['r2']:.4f}")

    plot_save_dir = os.path.join(trained_model_run, 'plots')
    _plot_predictions(y_test, model_pred, residuals, metrics, plot_save_dir)
    _plot_loss_curve(run['metadata']['train_losses'], run['metadata']['val_losses'], plot_save_dir)

    with open(os.path.join(plot_save_dir, 'eval_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    return {'metrics': metrics, 'model_pred': model_pred, 'y_test': y_test, 'residuals': residuals}


if __name__ == "__main__":
    trained_model_run = os.path.join('trained_models', 'run_20260708_170333')
    result = evaluate_model(trained_model_run)
