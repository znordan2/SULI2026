"""Loads dataMaker.py-style synthetic run(s), filters physically implausible
samples, splits into train/val/test, normalizes, and saves the result for NN
training."""

from datetime import datetime
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
import compute_gradients


def _load_runs(run_dirs):
    """Loads and concatenates one or more dataMaker.py-style run directories.

    Args:
        run_dirs: List of paths to run directories, each containing a
            data.npz (with 'rho', 'Te', 'ne', 'Zeff', 'vb') and a
            metadata.json (with 'vb_channels').

    Returns:
        Dict with concatenated 'Te'/'ne'/'Zeff'/'vb' arrays (axis 0 = samples,
        pooled across all runs), the shared 'rho' array, the shared
        'vb_channels' list, 'source_metadata' (list of {run_dir, metadata}
        for each run, for provenance), 'equilibrium' (the concatenated
        per-sample equilibrium features, or None -- see below), and
        'runs_missing_equilibrium' (the run_dirs that lacked them).

        'equilibrium' is all-or-nothing: realDataMaker.py runs don't carry it
        while dataMaker.py runs do, and a partial concatenation would produce
        an equilibrium array shorter than Te/ne/Zeff/vb -- silently misaligned
        rather than loudly broken. So if *any* run lacks the key, the merged
        result has no equilibrium at all, and the caller decides whether that
        is acceptable.

    Raises:
        ValueError: If any two runs disagree on their rho grid or channel
            ordering -- concatenating those would silently misalign samples.
    """
    rho_ref = None
    vb_channels_ref = None
    Te_list, ne_list, Zeff_list, vb_list = [], [], [], []
    equilibrium_list = []
    runs_missing_equilibrium = []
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
        if 'equilibrium' in data_npz:
            equilibrium_list.append(data_npz['equilibrium'])
        else:
            runs_missing_equilibrium.append(run_dir)
        source_metadata.append({'run_dir': run_dir, 'metadata': run_metadata})

    # All-or-nothing: concatenating only the runs that happen to have
    # equilibrium would produce an array shorter than Te/ne/Zeff/vb, which
    # misaligns rows instead of failing.
    has_equilibrium = len(runs_missing_equilibrium) == 0

    return {
        'Te': np.concatenate(Te_list, axis=0),
        'ne': np.concatenate(ne_list, axis=0),
        'Zeff': np.concatenate(Zeff_list, axis=0),
        'vb': np.concatenate(vb_list, axis=0),
        'equilibrium': np.concatenate(equilibrium_list, axis=0) if has_equilibrium else None,
        'runs_missing_equilibrium': runs_missing_equilibrium,
        'rho': rho_ref,
        'vb_channels': vb_channels_ref,
        'source_metadata': source_metadata,
    }


def _filter_samples(Te_arr, ne_arr, Zeff_arr, vb_arr, eq_arr, real_Te_path, real_ne_path, zeff_bounds,
                     te_percentiles=(0.1, 99.9), ne_percentiles=(0.1, 99.9), real_shot_mask=None,
                     vb_channels=None):
    """Drops samples outside the physically plausible Te/ne/Zeff envelope.

    Te/ne bounds come from percentiles of the real DIII-D shot database
    (real_Te_path/real_ne_path), since the KDE samplers used to generate
    synthetic profiles are only constrained on their *training* data --
    nothing stops a sampled draw from landing far outside it.

    Args:
        Te_arr, ne_arr, Zeff_arr, vb_arr: Synthetic sample arrays, aligned by
            row (same sample order across all four).
        eq_arr: Per-sample equilibrium features, row-aligned to the four
            above, or None when the model isn't using them (see
            prepare_dataset's use_equilibrium_features) -- in which case None
            is passed straight back out.
        real_Te_path, real_ne_path: Paths to the real-shot Te/ne profile
            databases used to derive the sanity envelope.
        zeff_bounds: (min, max) physically plausible Zeff range.
        te_percentiles, ne_percentiles: (low, high) percentile pair used to
            derive Te_bounds/ne_bounds from the real database. Defaults keep
            the original symmetric 0.1/99.9 cutoff; loosen the low value to
            stop dropping rare-but-real low-density (etc.) synthetic samples
            that the KDE already reproduces faithfully -- see
            validate_real.py's outlier investigation.
        real_shot_mask: Optional boolean mask (aligned to real_Te_path's/
            real_ne_path's rows) restricting the percentile bounds to a shot
            subset -- e.g. shotSplitting.py's train_shots, so held-out
            test/val shots never influence anything derived for training,
            same as dataMaker.py's profileDistribution/zeffScalarDistribution
            shot_mask. If None, bounds are computed over every real row.
        vb_channels: 1-based channel numbers the model will actually use. If
            given, rows whose vb is NaN or <= 0 in any of those channels are
            dropped, since np.log would turn them into NaN/-inf and propagate
            through every layer. Forward-modelled vb (dataMaker/realDataMaker)
            is always finite and positive so nothing is dropped there, but
            *measured* vb (realVBMaker) has both -- baseline subtraction can
            push a near-zero real signal negative. Mirrors what
            validate_real._filter_complete_channels already does at scoring
            time. If None, no vb-based filtering is applied.

    Returns:
        (Te_arr, ne_arr, Zeff_arr, vb_arr, eq_arr, info): the five arrays
        filtered to the same kept rows (eq_arr stays None if it came in as
        None), and info -- a dict of the bounds used plus total/dropped/kept
        sample counts, for metadata.
    """
    real_Te = np.load(real_Te_path)
    real_ne = np.load(real_ne_path)
    if real_shot_mask is not None:
        real_Te = real_Te[real_shot_mask]
        real_ne = real_ne[real_shot_mask]
    Te_bounds = np.percentile(real_Te.max(axis=1), te_percentiles)
    ne_bounds = np.percentile(real_ne.max(axis=1), ne_percentiles)

    zeff_mask = (Zeff_arr >= zeff_bounds[0]) & (Zeff_arr <= zeff_bounds[1])
    Te_mask = (Te_arr.max(axis=1) >= Te_bounds[0]) & (Te_arr.max(axis=1) <= Te_bounds[1])
    ne_mask = (ne_arr.max(axis=1) >= ne_bounds[0]) & (ne_arr.max(axis=1) <= ne_bounds[1])
    mask = zeff_mask & Te_mask & ne_mask

    if vb_channels is not None:
        vb_sel = vb_arr[:, np.asarray(vb_channels) - 1]
        vb_mask = np.isfinite(vb_sel).all(axis=1) & (vb_sel > 0).all(axis=1)
        n_dropped_vb = int((mask & ~vb_mask).sum())
        mask = mask & vb_mask
    else:
        n_dropped_vb = None

    info = {
        'zeff_bounds': list(zeff_bounds),
        'Te_bounds': Te_bounds.tolist(),
        'ne_bounds': ne_bounds.tolist(),
        'vb_channels_checked': list(vb_channels) if vb_channels is not None else None,
        'n_samples_dropped_bad_vb': n_dropped_vb,
        'n_samples_total': int(len(mask)),
        'n_samples_dropped': int(len(mask) - mask.sum()),
        'n_samples_kept': int(mask.sum()),
    }
    print('Total Samples:', info['n_samples_total'], ' |  Dropped Samples:', info['n_samples_dropped'])
    return (Te_arr[mask], ne_arr[mask], Zeff_arr[mask], vb_arr[mask],
            eq_arr[mask] if eq_arr is not None else None, info)



def _split_samples(arrays, test_frac, val_frac, seed):
    """Splits filtered samples into train/val/test, aligned across every array.

    Splits row *indices* rather than the arrays themselves, then indexes each
    array with them. That keeps the set of split arrays open-ended -- optional
    ones (equilibrium features) are handled by simply not being in `arrays`,
    rather than by threading a None through train_test_split, which rejects it.
    The partition is identical to splitting the arrays directly, since
    train_test_split permutes indices internally either way.

    Args:
        arrays: Dict of {name: filtered sample array}, all row-aligned. Every
            key present is carried through to the returned splits, so adding a
            new feature array needs no change here. Must include 'Zeff' (used
            for the sample count in the summary print).
        test_frac: Fraction of samples held out for the test split.
        val_frac: Fraction of samples held out for the val split, as a
            fraction of the *original* total (the test_size passed to the
            second train_test_split call is adjusted so this holds).
        seed: random_state forwarded to both train_test_split calls.

    Returns:
        Dict with one sub-dict per key in `arrays`, each holding 'train',
        'val', 'test' arrays.
    """
    n_samples = len(arrays['Zeff'])
    temp_idx, test_idx = train_test_split(
        np.arange(n_samples), test_size=test_frac, shuffle=True, random_state=seed
    )
    train_idx, val_idx = train_test_split(
        temp_idx, test_size=val_frac / (1 - test_frac), shuffle=True, random_state=seed
    )

    print('Total Samples after Filtering:', n_samples)
    for split_name, idx in (('Train', train_idx), ('Val', val_idx), ('Test', test_idx)):
        print(f'{split_name} Samples:', len(idx), ' | ', round(len(idx) / n_samples, 4))

    return {
        name: {'train': arr[train_idx], 'val': arr[val_idx], 'test': arr[test_idx]}
        for name, arr in arrays.items()
    }

def _compute_gradients(splits, rho):
    """Adds splits['gradient_features'] -- 4 engineered profile-shape features
    per sample (compute_gradients.GRADIENT_FEATURE_NAMES), computed from the
    full-resolution Te/ne profiles (must run before _subsample_profiles
    reduces them to a handful of columns).

    Returns:
        info: dict recording the actual rho grid points used and the
        transform hyperparameters, for run_metadata -- so validate_real.py
        can reconstruct the identical features on real profiles.
    """
    ped_idx, core_idx1, core_idx2 = compute_gradients.rho_indices(rho)
    splits['gradient_features'] = {}
    for split_name in ('train', 'val', 'test'):
        splits['gradient_features'][split_name] = compute_gradients.compute_gradient_features(
            splits['Te'][split_name], splits['ne'][split_name], rho, ped_idx, core_idx1, core_idx2
        )
    return compute_gradients.build_gradient_metadata(rho, ped_idx, core_idx1, core_idx2)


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
    """Log-transforms and z-scores Te/ne/vb (and gradient features, if
    present), fitting stats on the train split only.

    Zeff (the regression target) is left untransformed -- it's already a
    bounded, mild-range quantity, unlike Te/ne (modeled in log-space
    upstream in profileDistribution) and vb (spans several orders of
    magnitude).

    Args:
        splits: Dict as returned by _split_samples. If 'gradient_features'
            is present (see _compute_gradients / use_gradient_features),
            it's normalized and concatenated in too; otherwise X is just
            Te+ne+vb, same as before gradient features existed.

    Returns:
        (X, y, stats): X/y are dicts with 'train'/'val'/'test' arrays (X is
        the concatenated, normalized feature matrix; y is raw Zeff), and
        stats holds the train-fitted mean/std for each feature group.
    """
    has_gradients = 'gradient_features' in splits
    has_equilibrium = 'eq' in splits

    Te_train_log = np.log(splits['Te']['train'])
    ne_train_log = np.log(splits['ne']['train'])
    vb_train_log = np.log(splits['vb']['train'])
    Te_mean, Te_std = np.mean(Te_train_log, axis=0), np.std(Te_train_log, axis=0)
    ne_mean, ne_std = np.mean(ne_train_log, axis=0), np.std(ne_train_log, axis=0)
    vb_mean, vb_std = np.mean(vb_train_log, axis=0), np.std(vb_train_log, axis=0)

    if has_gradients:
        grad_features = splits['gradient_features']['train']
        grad_log = compute_gradients.signed_log(grad_features)
        grad_mean = np.mean(grad_log, axis = 0) ; grad_std = np.std(grad_log,axis = 0)
    if has_equilibrium:
        eq_train = splits['eq']['train']
        eq_mean, eq_std = np.mean(eq_train, axis = 0), np.std(eq_train, axis = 0)
    

    X = {}
    for split_name in ('train', 'val', 'test'):
        Te_norm = (np.log(splits['Te'][split_name]) - Te_mean) / Te_std
        ne_norm = (np.log(splits['ne'][split_name]) - ne_mean) / ne_std
        vb_norm = (np.log(splits['vb'][split_name]) - vb_mean) / vb_std
        parts = [Te_norm, ne_norm]
        if has_gradients:
            grad_norm = (compute_gradients.signed_log(splits['gradient_features'][split_name]) - grad_mean) / grad_std
            grad_norm = np.clip(grad_norm, -compute_gradients.GRAD_NORM_CLIP, compute_gradients.GRAD_NORM_CLIP)
            parts.append(grad_norm)
        if has_equilibrium:
            eq_norm = (splits['eq'][split_name] - eq_mean) / eq_std
            parts.append(eq_norm)
        parts.append(vb_norm)
        X[split_name] = np.concatenate(parts, axis=1)

    y = {split_name: splits['Zeff'][split_name] for split_name in ('train', 'val', 'test')}

    stats = {
        'Te_mean': Te_mean, 'Te_std': Te_std,
        'ne_mean': ne_mean, 'ne_std': ne_std,
        'vb_mean': vb_mean, 'vb_std': vb_std,
    }
    if has_equilibrium:
        stats['eq_mean'] = eq_mean ; stats['eq_std'] = eq_std
    if has_gradients:
        stats['grad_mean'] = grad_mean
        stats['grad_std'] = grad_std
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
                     use_gradient_features=True, use_equilibrium_features = True,
                     shot_nums_path=os.path.join('..', 'toksearch', 'shot_nums_v2.npy'),
                     shot_splits_path=os.path.join('..', 'toksearch', 'shot_splits_v2.npz'),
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
        use_gradient_features: If False, skips the pedestal/core gradient
            ratio features entirely -- X is just Te+ne+vb, and
            run_metadata['gradient_features'] is None, so validate_real.py
            knows not to expect them either. For isolating whether the
            gradient features actually help vs. some other change.
        use_equilibrium_features: If False, skips the per-sample KAPPA/TRITOP/
            TRIBOT equilibrium features even when the source runs carry them,
            and run_metadata['equilibrium_features'] is None. If True, every
            source run must have them -- realDataMaker.py runs don't, so
            merging one of those with a dataMaker.py run requires False.
        shot_nums_path, shot_splits_path: Paths to shotStatsV2.py's
            shot_nums_v2.npy and shotSplitting.py's shot_splits_v2.npz. Restricts the
            physical-plausibility bounds in _filter_samples to train_shots
            only, so held-out val/test shots (same split dataMaker.py's
            profileDistribution/zeffScalarDistribution already respect) never
            influence anything used to build training data.
        out_dir: Parent directory the timestamped output run is saved under.

    Returns:
        Dict with 'X'/'y' (each a 'train'/'val'/'test' dict), 'stats'
        (normalization mean/std for Te/ne/vb), and 'save_dir' (path to the
        saved run directory).
    """
    shot_nums = np.load(shot_nums_path)
    train_shots = np.load(shot_splits_path)['train_shots']
    train_mask = np.isin(shot_nums, train_shots)

    loaded = _load_runs(run_dirs)
    if use_equilibrium_features and loaded['equilibrium'] is None:
        raise ValueError(
            "use_equilibrium_features=True, but these run directories have no "
            f"'equilibrium' array in their data.npz: {loaded['runs_missing_equilibrium']}. "
            "realDataMaker.py runs don't carry equilibrium features while dataMaker.py "
            "runs do, and mixing the two drops them for the whole batch (see _load_runs). "
            "Either use only runs that have them, or pass use_equilibrium_features=False."
        )
    # Resolved once here rather than read from `loaded` downstream, so turning
    # the flag off actually drops the features even when the data has them.
    eq_arr_in = loaded['equilibrium'] if use_equilibrium_features else None

    Te_arr, ne_arr, Zeff_arr, vb_arr, eq_arr, filter_info = _filter_samples(
        loaded['Te'], loaded['ne'], loaded['Zeff'], loaded['vb'], eq_arr_in,
        real_Te_path, real_ne_path, zeff_bounds,
        te_percentiles=te_percentiles, ne_percentiles=ne_percentiles,
        real_shot_mask=train_mask, vb_channels=vb_channels,
    )
    split_arrays = {'Te': Te_arr, 'ne': ne_arr, 'Zeff': Zeff_arr, 'vb': vb_arr}
    if eq_arr is not None:
        split_arrays['eq'] = eq_arr
    splits = _split_samples(split_arrays, test_frac, val_frac, seed)
    if subsample_idx is None:
        subsample_idx = np.linspace(0, loaded['rho'].shape[0] - 1, 10).round().astype(int)
    if use_gradient_features:
        gradient_info = _compute_gradients(splits, rho = loaded['rho'])
    else:
        gradient_info = None
    _subsample_profiles(splits, subsample_idx)
    _subsample_vb(splits, vb_channels)
    X, y, stats = _normalize_splits(splits)

    if eq_arr is not None:
        # Feature names live in whichever source run actually carried them;
        # they're identical across runs since _load_runs is all-or-nothing.
        eq_names = next(
            (src['metadata']['equilibrium_feature_names'] for src in loaded['source_metadata']
             if 'equilibrium_feature_names' in src['metadata']), None
        )
        equilibrium_info = {'feature_names': eq_names, 'n_features': int(eq_arr.shape[1])}
    else:
        equilibrium_info = None

    run_metadata = {
        'source_run_dirs': run_dirs,
        'source_run_metadata': loaded['source_metadata'],
        'filters': filter_info,
        'shot_nums_path': shot_nums_path,
        'shot_splits_path': shot_splits_path,
        'n_train_shots_used_for_bounds': int(len(train_shots)),
        'test_frac': test_frac,
        'val_frac': val_frac,
        'seed': seed,
        'subsample_idx' : subsample_idx.tolist(),
        'selected_vb_channels' : vb_channels,
        'gradient_features': gradient_info,
        'equilibrium_features': equilibrium_info,
        'n_train': int(len(y['train'])),
        'n_val': int(len(y['val'])),
        'n_test': int(len(y['test'])),
    }
    save_dir = _save_dataset(out_dir, X, y, stats, loaded['rho'][subsample_idx], run_metadata)

    return {'X': X, 'y': y, 'stats': stats, 'save_dir': save_dir}


if __name__ == "__main__":
    run_dirs = [
        os.path.join('..', 'dataAcquisition', 'databaseBuilding', 'synthetic_testing_data', 'run_20260811_155355'),
    ]
    real_Te_path = os.path.join('..', 'toksearch', 'Te_profiles_v3.npy')
    real_ne_path = os.path.join('..', 'toksearch', 'ne_profiles_v3.npy')

    # vb_channels = list(range(7,13))
    vb_channels = [7,8,9,10,11,12]
    subsample_idx = np.arange(0, 74, 10).round().astype(int)
    shot_nums_path = os.path.join('..', 'toksearch', 'shot_nums_v3.npy')


    result = prepare_dataset(run_dirs, real_Te_path, real_ne_path,
        vb_channels= vb_channels, use_equilibrium_features=False, use_gradient_features = False,
        subsample_idx = subsample_idx, shot_nums_path = shot_nums_path)
    print('Saved to:', result['save_dir'])
