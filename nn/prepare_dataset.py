"""Loads dataMaker.py-style synthetic run(s), filters physically implausible
samples, splits into train/val/test, normalizes, and saves the result for NN
training."""

from datetime import datetime
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split


def _load_runs(run_dirs):
    """Loads and concatenates one or more dataMaker.py-style run directories.

    Args:
        run_dirs: List of paths to run directories, each containing a
            data.npz (with 'rho', 'Te', 'ne', 'Zeff', 'vb') and a
            metadata.json (with 'vb_channels').

    Returns:
        Dict with concatenated 'Te'/'ne'/'Zeff'/'vb' arrays (axis 0 = samples,
        pooled across all runs), the shared 'rho' array, the shared
        'vb_channels' list, and 'source_metadata' (list of {run_dir,
        metadata} for each run, for provenance).

    Raises:
        ValueError: If any two runs disagree on their rho grid or channel
            ordering -- concatenating those would silently misalign samples.
    """
    rho_ref = None
    vb_channels_ref = None
    Te_list, ne_list, Zeff_list, vb_list = [], [], [], []
    source_metadata = []

    for run_dir in run_dirs:
        data_npz = np.load(os.path.join(run_dir, 'data.npz'))
        with open(os.path.join(run_dir, 'metadata.json')) as f:
            run_metadata = json.load(f)

        rho = data_npz['rho']
        vb_channels = run_metadata['vb_channels']

        if rho_ref is None:
            rho_ref = rho
            vb_channels_ref = vb_channels
        else:
            if not np.array_equal(rho, rho_ref):
                raise ValueError(f"rho grid mismatch in {run_dir}: does not match earlier runs.")
            if vb_channels != vb_channels_ref:
                raise ValueError(f"vb_channels mismatch in {run_dir}: does not match earlier runs.")

        Te_list.append(data_npz['Te'])
        ne_list.append(data_npz['ne'])
        Zeff_list.append(data_npz['Zeff'])
        vb_list.append(data_npz['vb'])
        source_metadata.append({'run_dir': run_dir, 'metadata': run_metadata})

    return {
        'Te': np.concatenate(Te_list, axis=0),
        'ne': np.concatenate(ne_list, axis=0),
        'Zeff': np.concatenate(Zeff_list, axis=0),
        'vb': np.concatenate(vb_list, axis=0),
        'rho': rho_ref,
        'vb_channels': vb_channels_ref,
        'source_metadata': source_metadata,
    }


def _filter_samples(Te_arr, ne_arr, Zeff_arr, vb_arr, real_Te_path, real_ne_path, zeff_bounds,
                     te_percentiles=(0.1, 99.9), ne_percentiles=(0.1, 99.9)):
    """Drops samples outside the physically plausible Te/ne/Zeff envelope.

    Te/ne bounds come from percentiles of the real DIII-D shot database
    (real_Te_path/real_ne_path), since the KDE samplers used to generate
    synthetic profiles are only constrained on their *training* data --
    nothing stops a sampled draw from landing far outside it.

    Args:
        Te_arr, ne_arr, Zeff_arr, vb_arr: Synthetic sample arrays, aligned by
            row (same sample order across all four).
        real_Te_path, real_ne_path: Paths to the real-shot Te/ne profile
            databases used to derive the sanity envelope.
        zeff_bounds: (min, max) physically plausible Zeff range.
        te_percentiles, ne_percentiles: (low, high) percentile pair used to
            derive Te_bounds/ne_bounds from the real database. Defaults keep
            the original symmetric 0.1/99.9 cutoff; loosen the low value to
            stop dropping rare-but-real low-density (etc.) synthetic samples
            that the KDE already reproduces faithfully -- see
            validate_real.py's outlier investigation.

    Returns:
        (Te_arr, ne_arr, Zeff_arr, vb_arr, info): the four arrays filtered to
        the same kept rows, and info -- a dict of the bounds used plus
        total/dropped/kept sample counts, for metadata.
    """
    real_Te = np.load(real_Te_path)
    real_ne = np.load(real_ne_path)
    Te_bounds = np.percentile(real_Te.max(axis=1), te_percentiles)
    ne_bounds = np.percentile(real_ne.max(axis=1), ne_percentiles)

    zeff_mask = (Zeff_arr >= zeff_bounds[0]) & (Zeff_arr <= zeff_bounds[1])
    Te_mask = (Te_arr.max(axis=1) >= Te_bounds[0]) & (Te_arr.max(axis=1) <= Te_bounds[1])
    ne_mask = (ne_arr.max(axis=1) >= ne_bounds[0]) & (ne_arr.max(axis=1) <= ne_bounds[1])
    mask = zeff_mask & Te_mask & ne_mask

    info = {
        'zeff_bounds': list(zeff_bounds),
        'Te_bounds': Te_bounds.tolist(),
        'ne_bounds': ne_bounds.tolist(),
        'n_samples_total': int(len(mask)),
        'n_samples_dropped': int(len(mask) - mask.sum()),
        'n_samples_kept': int(mask.sum()),
    }
    print('Total Samples:', info['n_samples_total'], ' |  Dropped Samples:', info['n_samples_dropped'])

    return Te_arr[mask], ne_arr[mask], Zeff_arr[mask], vb_arr[mask], info



def _split_samples(Te_arr, ne_arr, Zeff_arr, vb_arr, test_frac, val_frac, seed):
    """Splits filtered samples into train/val/test, aligned across all four arrays.

    Args:
        Te_arr, ne_arr, Zeff_arr, vb_arr: Filtered synthetic sample arrays.
        test_frac: Fraction of samples held out for the test split.
        val_frac: Fraction of samples held out for the val split, as a
            fraction of the *original* total (the test_size passed to the
            second train_test_split call is adjusted so this holds).
        seed: random_state forwarded to both train_test_split calls.

    Returns:
        Dict with 'Te'/'ne'/'Zeff'/'vb' sub-dicts, each holding 'train',
        'val', 'test' arrays.
    """
    Te_temp, Te_test, ne_temp, ne_test, Zeff_temp, Zeff_test, vb_temp, vb_test = train_test_split(
        Te_arr, ne_arr, Zeff_arr, vb_arr, test_size=test_frac, shuffle=True, random_state=seed
    )
    Te_train, Te_val, ne_train, ne_val, Zeff_train, Zeff_val, vb_train, vb_val = train_test_split(
        Te_temp, ne_temp, Zeff_temp, vb_temp, test_size=val_frac / (1 - test_frac), shuffle=True, random_state=seed
    )

    print('Total Samples after Filtering:', len(Zeff_arr))
    print('Train Samples:', len(Zeff_train), ' | ', round(len(Zeff_train) / len(Zeff_arr), 4))
    print('Val Samples:', len(Zeff_val), ' | ', round(len(Zeff_val) / len(Zeff_arr), 4))
    print('Test Samples:', len(Zeff_test), ' | ', round(len(Zeff_test) / len(Zeff_arr), 4))

    return {
        'Te': {'train': Te_train, 'val': Te_val, 'test': Te_test},
        'ne': {'train': ne_train, 'val': ne_val, 'test': ne_test},
        'Zeff': {'train': Zeff_train, 'val': Zeff_val, 'test': Zeff_test},
        'vb': {'train': vb_train, 'val': vb_val, 'test': vb_test},
    }

def _subsample_profiles(splits, subsample_idx):
    """Reduces Te/ne to a fixed subset of rho-grid columns, in place.

    Applied after splitting (so filtering upstream sees the full-resolution
    profile, which is more sensitive to outliers) and before normalization
    (so mean/std end up shaped to match the reduced column count). The same
    subsample_idx is used across all three splits, so a given column index
    always corresponds to the same rho location regardless of split.

    Args:
        splits: Dict as returned by _split_samples. Mutated in place --
            splits['Te']/['ne'] are each replaced with the columns selected
            by subsample_idx, for every split ('train'/'val'/'test').
        subsample_idx: 1-D integer array of column indices into the original
            rho grid to keep.
    """
    for split_name in ('train', 'val', 'test'):
        for datatype in ('Te', "ne"):
            splits[datatype][split_name] = splits[datatype][split_name][:, subsample_idx]

def _subsample_vb(splits, channels):
    channels_idx = np.array(channels) - 1
    for split_name in ('train', 'val', 'test'):
        splits['vb'][split_name] = splits['vb'][split_name][:, channels_idx]


def _normalize_splits(splits):
    """Log-transforms and z-scores Te/ne/vb, fitting stats on the train split only.

    Zeff (the regression target) is left untransformed -- it's already a
    bounded, mild-range quantity, unlike Te/ne (modeled in log-space
    upstream in profileDistribution) and vb (spans several orders of
    magnitude).

    Args:
        splits: Dict as returned by _split_samples.

    Returns:
        (X, y, stats): X/y are dicts with 'train'/'val'/'test' arrays (X is
        the concatenated, normalized Te+ne+vb feature matrix; y is raw
        Zeff), and stats holds the train-fitted mean/std for Te/ne/vb.
    """
    Te_train_log = np.log(splits['Te']['train'])
    ne_train_log = np.log(splits['ne']['train'])
    vb_train_log = np.log(splits['vb']['train'])
    Te_mean, Te_std = np.mean(Te_train_log, axis=0), np.std(Te_train_log, axis=0)
    ne_mean, ne_std = np.mean(ne_train_log, axis=0), np.std(ne_train_log, axis=0)
    vb_mean, vb_std = np.mean(vb_train_log, axis=0), np.std(vb_train_log, axis=0)

    X = {}
    for split_name in ('train', 'val', 'test'):
        Te_norm = (np.log(splits['Te'][split_name]) - Te_mean) / Te_std
        ne_norm = (np.log(splits['ne'][split_name]) - ne_mean) / ne_std
        vb_norm = (np.log(splits['vb'][split_name]) - vb_mean) / vb_std
        X[split_name] = np.concatenate([Te_norm, ne_norm, vb_norm], axis=1)

    y = {split_name: splits['Zeff'][split_name] for split_name in ('train', 'val', 'test')}

    stats = {
        'Te_mean': Te_mean, 'Te_std': Te_std,
        'ne_mean': ne_mean, 'ne_std': ne_std,
        'vb_mean': vb_mean, 'vb_std': vb_std,
    }
    return X, y, stats


def _save_dataset(out_dir, X, y, stats, rho, run_metadata):
    """Saves the assembled train/val/test arrays and provenance to a timestamped run directory.

    Args:
        out_dir: Parent directory the timestamped run subdirectory is
            created under.
        X, y: Dicts with 'train'/'val'/'test' arrays, as returned by
            _normalize_splits.
        stats: Normalization stats dict, as returned by _normalize_splits.
        rho: The shared rho grid, saved for reference (e.g. to later plot or
            reconstruct which physical location each Te/ne feature belongs
            to).
        run_metadata: Dict of everything else worth recording for
            provenance (source runs, filter bounds/counts, split config).

    Returns:
        Path to the created run directory.
    """
    now = datetime.now()
    os.makedirs(out_dir, exist_ok=True)
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    np.savez(
        os.path.join(run_dir, 'data.npz'),
        X_train=X['train'], X_val=X['val'], X_test=X['test'],
        y_train=y['train'], y_val=y['val'], y_test=y['test'],
        rho=rho,
        **stats,
    )

    run_metadata['timestamp'] = now.isoformat()
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(run_metadata, f, indent=2)

    return run_dir


def prepare_dataset(run_dirs, real_Te_path, real_ne_path, test_frac=0.15,
                     val_frac=0.15, seed=1000, zeff_bounds=(1, 8),
                     te_percentiles=(0.1, 99.9), ne_percentiles=(0.1, 99.9),
                     subsample_idx = None, vb_channels = list(range(1, 17)),
                     out_dir='prepared_data'):
    """Loads, filters, splits, normalizes, and saves synthetic samples for NN training.

    Args:
        run_dirs: List of dataMaker.py run directories to merge (each must
            share the same rho grid and vb_channels ordering).
        real_Te_path, real_ne_path: Paths to the real-shot Te/ne profile
            databases, used to derive the physical-plausibility filter.
        test_frac: Fraction of filtered samples held out for test.
        val_frac: Fraction of filtered samples held out for val, as a
            fraction of the original total.
        seed: random_state used for both train/val/test splits.
        zeff_bounds: (min, max) physically plausible Zeff range.
        te_percentiles, ne_percentiles: (low, high) percentile pair defining
            the Te/ne physical-plausibility envelope (see _filter_samples).
        out_dir: Parent directory the timestamped output run is saved under.

    Returns:
        Dict with 'X'/'y' (each a 'train'/'val'/'test' dict), 'stats'
        (normalization mean/std for Te/ne/vb), and 'save_dir' (path to the
        saved run directory).
    """
    loaded = _load_runs(run_dirs)
    Te_arr, ne_arr, Zeff_arr, vb_arr, filter_info = _filter_samples(
        loaded['Te'], loaded['ne'], loaded['Zeff'], loaded['vb'],
        real_Te_path, real_ne_path, zeff_bounds,
        te_percentiles=te_percentiles, ne_percentiles=ne_percentiles,
    )
    splits = _split_samples(Te_arr, ne_arr, Zeff_arr, vb_arr, test_frac, val_frac, seed)
    if subsample_idx is None:
        subsample_idx = np.linspace(0, loaded['rho'].shape[0] - 1, 10).round().astype(int)
    _subsample_profiles(splits, subsample_idx)
    _subsample_vb(splits, vb_channels)
    X, y, stats = _normalize_splits(splits)

    run_metadata = {
        'source_run_dirs': run_dirs,
        'source_run_metadata': loaded['source_metadata'],
        'filters': filter_info,
        'test_frac': test_frac,
        'val_frac': val_frac,
        'seed': seed,
        'subsample_idx' : subsample_idx.tolist(),
        'selected_vb_channels' : vb_channels,
        'n_train': int(len(y['train'])),
        'n_val': int(len(y['val'])),
        'n_test': int(len(y['test'])),
    }
    save_dir = _save_dataset(out_dir, X, y, stats, loaded['rho'][subsample_idx], run_metadata)

    return {'X': X, 'y': y, 'stats': stats, 'save_dir': save_dir}


if __name__ == "__main__":
    run_dirs = [
        os.path.join('..', 'dataAcquisition', 'databaseBuilding', 'synthetic_testing_data', 'run_20260707_134619'),
    ]
    real_Te_path = os.path.join('..', 'dataAcquisition', 'Te_profiles.npy')
    real_ne_path = os.path.join('..', 'dataAcquisition', 'ne_profiles.npy')

    result = prepare_dataset(run_dirs, real_Te_path, real_ne_path)
    print('Saved to:', result['save_dir'])
