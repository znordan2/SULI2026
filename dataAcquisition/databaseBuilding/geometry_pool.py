"""Shared loading for the frozen-equilibrium geometry pool.

Both dataMaker.py (random sampling, for synthetic profiles) and
realDataMaker.py (nearest-match, for real shots) draw geometries from
toksearch/frozen_geometry_v2/. Both need the pool restricted to the current
training split -- see load_pool_dirs for why that's re-checked at use time
rather than trusted.
"""
import os
import numpy as np

FEATURE_FILES = ('kappa.npy', 'tritop.npy', 'tribot.npy')
FEATURE_NAMES = ('KAPPA', 'TRITOP', 'TRIBOT')


def pool_shot_num(shot_dir):
    """'shot_190175' -> 190175."""
    return int(shot_dir.split('_')[1])


def load_pool_dirs(pool_path, train_shots=None, strict=False):
    """Pool directory names, restricted to the current training split.

    toksearch/filter_for_frozen_geom.py selects the pool from train_shots,
    but a later reshuffle moves shots between splits without touching the
    directories on disk -- so membership is re-checked here rather than
    trusted. Geometries outside the split are filtered rather than deleted,
    since a future split may make them usable again.

    A pool geometry that has become a val/test shot is a real leak for
    dataMaker: with prepare_dataset's use_equilibrium_features=True its
    KAPPA/TRITOP/TRIBOT become model inputs, so synthetic training rows would
    carry a held-out shot's exact shaping, and that shot's chord geometry
    would shape their vb.

    Args:
        pool_path: Directory of per-shot frozen geometries.
        train_shots: Shot numbers of the current training split. None skips
            the restriction, which is only appropriate when the output won't
            be used to build training data.
        strict: Raise instead of filtering. Worth setting for long generation
            runs, where silently proceeding on a smaller pool is worse than
            stopping to regenerate the missing geometries.

    Returns:
        (dirs, shot_nums) -- kept directory names, and their shot numbers.
    """
    dirs = sorted(os.listdir(pool_path))
    nums = np.array([pool_shot_num(d) for d in dirs])
    if train_shots is None:
        return dirs, nums

    keep = np.isin(nums, train_shots)
    if not keep.all():
        msg = (f"{int((~keep).sum())} of {len(dirs)} pool geometries in {pool_path} "
               f"are not in train_shots -- the split was reshuffled after the pool "
               f"was built. Re-run toksearch/filter_for_frozen_geom.py to rebuild it")
        if strict:
            raise ValueError(msg)
        print(f"WARNING: {msg}; excluding them for now")
    return [d for d, k in zip(dirs, keep) if k], nums[keep]


def load_pool_features(pool_path, dirs):
    """(len(dirs), 3) array of (KAPPA, TRITOP, TRIBOT).

    Same column order as toksearch/equilibrium_features_v2.npz, so per-row
    real shaping and per-geometry pool shaping are directly comparable.
    """
    feats = np.zeros((len(dirs), len(FEATURE_FILES)))
    for i, d in enumerate(dirs):
        p = os.path.join(pool_path, d)
        feats[i] = [np.load(os.path.join(p, f)) for f in FEATURE_FILES]
    return feats


def build_pool(pool_path, dirs, sightline_path, Te0, ne0, Zeff0, rho):
    """One visibleBremsstrahlung per pool geometry.

    Construction maps the 16 sightlines onto that equilibrium, which is the
    expensive part -- done once per geometry here rather than once per
    sample. emissions is imported lazily so the filtering helpers above stay
    usable without pulling in the forward model.
    """
    import emissions
    return [
        emissions.visibleBremsstrahlung(
            sightline_path, os.path.join(pool_path, d), Te0, ne0, Zeff0, rho
        )
        for d in dirs
    ]
