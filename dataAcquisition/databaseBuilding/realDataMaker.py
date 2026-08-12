from tqdm import tqdm
import emissions
import geometry_pool
import numpy as np
import gaunt
import os
import json
from datetime import datetime

Te_profile_path = '../../toksearch/Te_profiles_v2.npy'
ne_profile_path = '../../toksearch/ne_profiles_v2.npy'
Zeff_scalar_path = '../../toksearch/Zeff_scalar_vals_v2.npy'
shot_num_path = '../../toksearch/shot_nums_v2.npy'
shot_time_path = '../../toksearch/shot_times_v2.npy'
geom_pool_path   = '../../toksearch/frozen_geometry_v2'
equilibrium_path = '../../toksearch/equilibrium_features_v2.npz'
# geom_path = 'frozen_geometry'
sight_path = '../vb_spatial_june_2023_jul_update.csv'


def _match_geometry(row_features, pool_features):
    """Closest pool geometry per row, in standardized (KAPPA, TRITOP, TRIBOT)
    space, plus the distance to it.

    Nearest-match rather than dataMaker's random sampling: these are real
    shots whose actual shaping is known, so handing one an arbitrary geometry
    would inject error rather than remove it. Random sampling is right for
    synthetic data, where the point is to span the population, and wrong here.

    Standardized on the *population* spread rather than the pool's, so a
    distance means the same thing regardless of which pool is loaded. Unscaled,
    KAPPA (~1.2-2.0) would swamp TRITOP/TRIBOT (~0-0.7) and the match would
    effectively ignore triangularity.

    Note this is the distance between the two vectors, not the difference of
    their lengths -- two shaping vectors of equal magnitude can point in
    opposite directions (high kappa/low delta vs the reverse) and are not a
    match.

    Returns:
        (match_idx, match_dist, n_fallback). Rows whose shaping is non-finite
        can't be matched; they take the pool member nearest the population
        centre and carry match_dist NaN so they stay identifiable downstream.
    """
    finite = np.isfinite(row_features).all(axis=1)
    centre = np.nanmean(row_features, axis=0)      # axis=0 -> per feature
    scale = np.nanstd(row_features, axis=0)
    scale[scale == 0] = 1.0

    rows = (row_features - centre) / scale
    pool = (pool_features - centre) / scale        # same transform on both sides

    # One pass per pool member with a running minimum, rather than the full
    # (n_rows, n_pool, 3) difference array -- that would be ~400 MB at 163k
    # rows and 100 geometries, for identical arithmetic.
    best_idx = np.zeros(len(rows), dtype=int)
    best_d2 = np.full(len(rows), np.inf)
    for j in range(len(pool)):
        d2 = ((rows - pool[j]) ** 2).sum(axis=1)
        closer = d2 < best_d2                      # NaN < x is False: NaN rows never win
        best_idx[closer] = j
        best_d2[closer] = d2[closer]

    match_dist = np.sqrt(best_d2)
    fallback = int(np.argmin((pool ** 2).sum(axis=1)))
    best_idx[~finite] = fallback
    match_dist[~finite] = np.nan
    return best_idx, match_dist, int((~finite).sum())

def make_real_data(Te_path, ne_path, Zeff_path, shot_num_path, shot_time_path, sight_path,
                    geom_pool_path, equilibrium_path,
                    gauntFunc=gaunt.MaxwellianFreeFreeGauntFactor, wl=523.5,
                    out_dir='real_validation', message='', shot_filter=None,
                    pool_train_shots=None):
    """Computes forward-model VB for real shots, each on the pool geometry
    closest to that shot's own shaping.

    Two independent restrictions, easy to confuse:
      shot_filter       -- which ROWS get computed (shot numbers). None
                           computes every row, which is usually what you want
                           here since there's no MDSplus cost.
      pool_train_shots  -- which GEOMETRIES may be used. Passing the training
                           split keeps held-out shots' equilibria out of
                           anything downstream (see geometry_pool).
    """
    start_time = datetime.now()
    Te_profs = np.load(Te_path)
    ne_profs = np.load(ne_path)
    Zeffs = np.load(Zeff_path)
    shot_nums = np.load(shot_num_path)
    shot_times = np.load(shot_time_path)
    # Row-aligned with the *unfiltered* arrays, so it has to be loaded here and
    # sliced by the same mask below. Slicing it separately -- or forgetting to
    # -- pairs each shot with some other shot's shaping, which broadcasts
    # cleanly and produces entirely plausible-looking wrong answers.
    row_features = np.load(equilibrium_path)['features']
    if len(row_features) != len(shot_nums):
        raise ValueError(
            f"equilibrium features ({len(row_features)}) and shot_nums "
            f"({len(shot_nums)}) disagree -- they must come from the same "
            f"shotStatsV2.py run"
        )

    if shot_filter is not None:
        keep = np.isin(shot_nums, shot_filter)
        Te_profs = Te_profs[keep]
        ne_profs = ne_profs[keep]
        Zeffs = Zeffs[keep]
        shot_nums = shot_nums[keep]
        shot_times = shot_times[keep]
        row_features = row_features[keep]
    assert len(row_features) == len(shot_nums), 'equilibrium features fell out of alignment'

    rho = np.linspace(0, 1, 100)
    pool_dirs, pool_shot_nums = geometry_pool.load_pool_dirs(geom_pool_path, pool_train_shots)
    vb_em_pool = geometry_pool.build_pool(geom_pool_path, pool_dirs, sight_path,
                                          Te_profs[0], ne_profs[0], Zeffs[0], rho)
    pool_features = geometry_pool.load_pool_features(geom_pool_path, pool_dirs)
    match_idx, match_dist, n_fallback = _match_geometry(row_features, pool_features)
    print(f"Matched {len(match_idx)} rows to {len(pool_dirs)} geometries "
          f"(median distance {np.nanmedian(match_dist):.3f} sigma, "
          f"p95 {np.nanpercentile(match_dist, 95):.3f}, {n_fallback} fallbacks)")

    n_channels = len(vb_em_pool[0].sight_lines_dict)
    n_samples = Te_profs.shape[0]
    vb_brightness = np.zeros((n_samples, n_channels))
    # Grouped by geometry: the chord->rho mapping now lives on the emission
    # object rather than being rebuilt inside set_profiles, so touching each
    # geometry once is much cheaper than cycling through the pool row by row.
    # Writing to vb_brightness[r] keeps output rows in input order.
    with tqdm(total=n_samples) as pbar:
        for pool_i in np.unique(match_idx):
            vb_em = vb_em_pool[pool_i]
            for r in np.flatnonzero(match_idx == pool_i):
                vb_em.set_profiles(Te_profs[r], ne_profs[r], Zeffs[r], rho)
                vb_em.compute_all_channels(wl=wl, gauntFunc=gauntFunc)
                vb_brightness[r] = vb_em.get_integrated_brightness_df()['brightness'].to_numpy()
                pbar.update(1)

    # save -- same data.npz/metadata.json schema as dataMaker.py, so
    # prepare_dataset.py's _load_runs can read this real run unchanged,
    # plus shot_nums for tracing a row back to a specific real shot.
    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    np.savez(
        os.path.join(run_dir, 'data.npz'),
        rho=rho, Te=Te_profs, ne=ne_profs, Zeff=Zeffs, vb=vb_brightness, shot_nums=shot_nums,
        snapshot_time_ms=shot_times,
        # 'equilibrium' is the key dataMaker.py writes and prepare_dataset.py's
        # _load_runs looks for, so real runs can now be used with
        # use_equilibrium_features=True instead of forcing it False.
        equilibrium=row_features,
        # Which geometry each row got and how good the match was, so residuals
        # can be checked against match quality later.
        geom_match_idx=match_idx, geom_match_dist=match_dist,
    )

    metadata = {
        'n_samples': n_samples,
        'source_paths': {
            'Te_path': Te_path,
            'ne_path': ne_path,
            'Zeff_path': Zeff_path,
            'shot_num_path': shot_num_path,
            'shot_time_path': shot_time_path,
            'sight_path': sight_path,
            'geom_pool_path': geom_pool_path,
            'equilibrium_path': equilibrium_path,
        },
        'equilibrium_feature_names': list(geometry_pool.FEATURE_NAMES),
        'geometry_matching': {
            'n_pool_used': len(pool_dirs),
            'n_pool_dirs_on_disk': len(os.listdir(geom_pool_path)),
            'pool_restricted_to': 'train_shots' if pool_train_shots is not None else None,
            'n_fallback_rows': n_fallback,
            'match_dist_median': float(np.nanmedian(match_dist)),
            'match_dist_p95': float(np.nanpercentile(match_dist, 95)),
            'match_dist_max': float(np.nanmax(match_dist)),
            'n_geometries_used': int(len(np.unique(match_idx))),
        },
        'vb_channels': list(vb_em_pool[0].sight_lines_dict.keys()),
        'wl': wl,
        'gaunt_func': gauntFunc.__name__,
        'message': message,
        'generation_time_seconds': (now - start_time).total_seconds(),
        'timestamp': now.isoformat(),
    }
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    return run_dir


if __name__ == "__main__":
    splits = np.load('../../toksearch/shot_splits_v2.npz')
    run_dir = make_real_data(
        Te_profile_path, ne_profile_path, Zeff_scalar_path, shot_num_path, shot_time_path,
        sight_path, geom_pool_path, equilibrium_path,
        # No shot_filter: this is the forward model on arrays already on disk,
        # so computing every shot costs only time and gives one run that any
        # split can be subset out of downstream.
        shot_filter=None,
        pool_train_shots=splits['train_shots'],
        message='per-shot nearest-match equilibrium geometry, all shots.',
    )
    print('Saved to:', run_dir)
