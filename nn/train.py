from tqdm import tqdm
import models
import torch
import torch.nn as nn
import torch.optim
from torch.utils.data import DataLoader, TensorDataset
import os
import json
import numpy as np
from datetime import datetime


def _load_dataset(data_dir_path):
    """Loads a prepare_dataset.py run directory and converts arrays to float32 tensors.

    Args:
        data_dir_path: Path to a prepare_dataset.py run directory containing
            data.npz (with 'X_train'/'X_val'/'X_test'/'y_train'/'y_val'/'y_test').

    Returns:
        Dict of X_train/y_train/X_val/y_val/X_test/y_test tensors. y tensors
        are unsqueezed to (n, 1) to match model output shape.
    """
    data_npz = np.load(os.path.join(data_dir_path, "data.npz"))
    with open(os.path.join(data_dir_path, 'metadata.json')) as f:
        metadata = json.load(f)
    return {
        'X_train': torch.from_numpy(data_npz['X_train']).float(),
        'y_train': torch.from_numpy(data_npz['y_train']).float().unsqueeze(1),
        'X_val': torch.from_numpy(data_npz['X_val']).float(),
        'y_val': torch.from_numpy(data_npz['y_val']).float().unsqueeze(1),
        'X_test': torch.from_numpy(data_npz['X_test']).float(),
        'y_test': torch.from_numpy(data_npz['y_test']).float().unsqueeze(1),
        'vb_mean' : torch.from_numpy(data_npz['vb_mean']).float(),
        'vb_std' : torch.from_numpy(data_npz['vb_std']).float()
    }, metadata


def _train_one_epoch(model, train_loader, criterion, optimizer, epoch, epoch_count, pools, vb_std, noise_rng):
    """Runs one training epoch over train_loader.

    Displays a live tqdm progress bar over batches with a running loss
    readout, matching the Keras/TensorFlow model.fit() style.

    Returns:
        The sample-weighted average training loss for this epoch.
    """
    model.train()
    running_loss = 0.0
    n_seen = 0
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epoch_count}")
    if pools is not None:
        assert(len(vb_std) == len(pools))
    for x_bat, y_bat in progress_bar:
        optimizer.zero_grad()
        if pools is not None:
            n_vb = len(pools)
            vb_noise = np.stack(
                [noise_rng.choice(pool, size = x_bat.shape[0], replace = True) for pool in pools],
                axis = 1
            )
            vb_noise = torch.from_numpy(vb_noise).float() / vb_std
            # print(vb_noise.std())
            x_bat = x_bat.clone()
            x_bat[:, -n_vb:] += vb_noise


        pred = model(x_bat)
        if isinstance(pred, tuple):
            mu, log_var = pred
            loss = criterion(mu, y_bat, log_var.exp())
        else:
            loss = criterion(pred, y_bat)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * x_bat.size(0)
        n_seen += x_bat.size(0)
        progress_bar.set_postfix(loss=running_loss / n_seen)

    return running_loss / n_seen


def _evaluate(model, X, y, criterion):
    """Computes loss on (X, y) in eval mode with no gradient tracking.

    Used for both validation (per epoch) and test (final) evaluation, since
    both are just a single forward pass over an already-in-memory tensor.
    """
    model.eval()
    with torch.no_grad():
        pred = model(X)
        if isinstance(pred, tuple):
            mu, log_var = pred
            loss = criterion(mu, y, log_var.exp())
        else:
            loss = criterion(pred, y)
    return loss.item()


def train_model(data_run, model_name='mlp', loss_fn = 'mse', model_kwargs=None, batch_size=32,
                 lr=1e-3, weight_decay=1e-4, epoch_count=5, patience=None,
                 seed=1000, vb_noise_model_dir = None, data_dir='prepared_data', out_dir='trained_models'):
    """Trains a registry model on a prepare_dataset.py run, tracking loss and
    checkpointing the best weights by validation loss.

    Args:
        data_run: Name of the prepare_dataset.py run directory (under data_dir)
            to train on.
        model_name: Key into models.registry_dict.
        model_kwargs: Kwargs forwarded to the model constructor. 'input_dim'
            and 'output_dim' default to the actual feature count from data
            and 1 respectively, so they don't need to be hardcoded separately
            from it; any keys this dict does set (including input_dim/
            output_dim themselves) override those defaults.
        batch_size, lr, weight_decay, epoch_count: Standard training hyperparameters.
        patience: If set, stops training early once val loss hasn't improved
            for this many consecutive epochs. If None, always runs epoch_count
            epochs.
        seed: Seeds torch's global RNG (model init) and a dedicated generator
            for DataLoader shuffling, so runs are reproducible.
        data_dir: Parent directory data_run is looked up under.
        out_dir: Parent directory the timestamped output run is saved under.

    Returns:
        Dict with 'model' (loaded with best-checkpoint weights), 'run_dir',
        'train_losses', 'val_losses', 'test_loss'.
    """
    torch.manual_seed(seed)
    noise_rng = np.random.default_rng(seed)
    data, prep_metadata = _load_dataset(os.path.join(data_dir, data_run))
    selected_vb_channels = np.asarray(prep_metadata['selected_vb_channels']) - 1
    if vb_noise_model_dir:
        noise_data = np.load(os.path.join(vb_noise_model_dir, 'data.npz'))
        noise_residuals = noise_data['vb_residuals'][: ,selected_vb_channels]
        pools = [noise_residuals[:, i][np.isfinite(noise_residuals[:, i])] for i in range(noise_residuals.shape[1])]
    else:
        pools = None
    default_model_kwargs = {'input_dim': data['X_train'].shape[1], 
                            'output_dim': 2 if loss_fn == 'gaussian_nll' else 1}
    model_kwargs = {**default_model_kwargs, **(model_kwargs or {})}

    train_dataset = TensorDataset(data['X_train'], data['y_train'])
    shuffle_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, generator=shuffle_generator
    )

    model = models.get_model(model_name, **model_kwargs)
    # Checked up front rather than left to fail inside the epoch loop: a
    # heteroscedastic model returns (mu, log_var) and _train_one_epoch calls
    # criterion with three arguments, which MSELoss rejects with a TypeError
    # only after the data has loaded and the first batch has run.
    if model_name == 'heteroscedastic_mlp' and loss_fn != 'gaussian_nll':
        raise ValueError(
            f"model_name='heteroscedastic_mlp' needs loss_fn='gaussian_nll' "
            f"(got '{loss_fn}') -- it predicts a variance, so the loss has to "
            f"consume one and output_dim has to be 2"
        )
    criterion = nn.GaussianNLLLoss() if loss_fn == 'gaussian_nll' else nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)
    checkpoint_path = os.path.join(run_dir, 'best_model.pt')

    best_val_loss = float('inf')
    epochs_since_improvement = 0
    train_losses, val_losses = [], []

    for epoch in range(epoch_count):
        train_loss = _train_one_epoch(model, train_loader, criterion, optimizer, epoch, epoch_count, pools, data['vb_std'], noise_rng)
        val_loss = _evaluate(model, data['X_val'], data['y_val'], criterion)
        print(f"Epoch {epoch + 1}/{epoch_count} - train_loss: {train_loss:.4f} - val_loss: {val_loss:.4f}")
        train_losses.append(train_loss)
        val_losses.append(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_since_improvement = 0
            torch.save(model.state_dict(), checkpoint_path)
        else:
            epochs_since_improvement += 1
            if patience is not None and epochs_since_improvement >= patience:
                print(f"No val improvement in {patience} epochs, stopping early at epoch {epoch + 1}.")
                break

    model.load_state_dict(torch.load(checkpoint_path))
    test_loss = _evaluate(model, data['X_test'], data['y_test'], criterion)
    print(f"Test loss: {test_loss:.4f}")

    metadata = {
        'data_run': data_run,
        'model_name': model_name,
        'loss_fn' : loss_fn,
        'model_kwargs': model_kwargs,
        'batch_size': batch_size,
        'lr': lr,
        'weight_decay': weight_decay,
        'epoch_count': epoch_count,
        'epochs_run': len(train_losses),
        'patience': patience,
        'seed': seed,
        'vb_noise_model_dir': vb_noise_model_dir,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'test_loss': test_loss,
        'timestamp': now.isoformat(),
    }
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    print('Saved to:', run_dir)

    return {
        'model': model,
        'run_dir': run_dir,
        'train_losses': train_losses,
        'val_losses': val_losses,
        'test_loss': test_loss,
    }


if __name__ == "__main__":
    noise_path = os.path.join('..', 'dataAcquisition/databaseBuilding/vb_noise_model/run_20260805_114054')
    model_kwargs = {
    'hidden_dims' : (128, 256, 128),
    'activation' : 'relu',
    'dropout' : 0.01,
    }

    result = train_model(data_run='run_20260812_105701', vb_noise_model_dir= noise_path, model_name = 'heteroscedastic_mlp', loss_fn = 'gaussian_nll', epoch_count= 100, model_kwargs=model_kwargs, seed = 5, patience=20)
