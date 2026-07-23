"""Engineered profile-shape features (pedestal/core gradient ratios) shared
between prepare_dataset.py (synthetic training data) and validate_real.py
(real shots) -- kept in one place so the two can't silently drift apart on
the same formula.
"""
import numpy as np


GRADIENT_FEATURE_NAMES = ['Te_pedestal_ratio', 'Te_core_ratio', 'ne_pedestal_ratio', 'ne_core_ratio']

PEDESTAL_RHO = 0.95
CORE_RHO1 = 0.4
CORE_RHO2 = 0.5

DENOM_FLOOR_EPS = 0.1  # floors |denominator| away from 0 (sign preserved) -- picked from the
                       # real ne core-gradient distribution: only ~3.65% of samples have
                       # |denom| < 0.1, so this only touches the genuinely near-zero cases.
RATIO_CLIP = 50.0      # hard cap on the ratio itself, as a safety net for whatever residual
                       # extreme cases the eps floor alone doesn't fully tame.
GRAD_NORM_CLIP = 10.0  # hard cap on the final z-scored gradient features -- some of these
                       # (e.g. Te_core_ratio) have a very tight bulk distribution, so even a
                       # legitimate (non-degenerate) outlier sample can land tens of standard
                       # deviations out after z-scoring; this bounds what actually reaches the
                       # model regardless of which failure mode produced the extreme value.


def rho_indices(rho):
    """Finds the nearest-grid-point indices for the pedestal/core rho targets
    on a given rho grid.

    Returns:
        (ped_idx, core_idx1, core_idx2)
    """
    ped_idx = np.argmin(np.abs(PEDESTAL_RHO - rho))
    core_idx1 = np.argmin(np.abs(CORE_RHO1 - rho))
    core_idx2 = np.argmin(np.abs(CORE_RHO2 - rho))
    return ped_idx, core_idx1, core_idx2


def build_gradient_metadata(rho, ped_idx, core_idx1, core_idx2):
    """Records exactly how the gradient features were computed, for
    run_metadata -- so validate_real.py (or anyone else) can reproduce the
    identical features on a different Te/ne dataset, using the transform
    hyperparameters a given trained model actually saw rather than whatever
    this module's constants happen to be at validation time.
    """
    return {
        'feature_names': GRADIENT_FEATURE_NAMES,
        'pedestal_rho_target': PEDESTAL_RHO, 'pedestal_rho_actual': float(rho[ped_idx]),
        'core_rho1_target': CORE_RHO1, 'core_rho1_actual': float(rho[core_idx1]),
        'core_rho2_target': CORE_RHO2, 'core_rho2_actual': float(rho[core_idx2]),
        'denom_floor_eps': DENOM_FLOOR_EPS,
        'ratio_clip': RATIO_CLIP,
        'grad_norm_clip': GRAD_NORM_CLIP,
    }


def _safe_denom(x, eps=DENOM_FLOOR_EPS):
    """Floors |x| away from 0 (preserving sign), so dividing by it can't blow
    up even when the true gradient is at or near zero."""
    return np.sign(x) * np.clip(np.abs(x), eps, None)


def signed_log(x):
    """sign(x) * log1p(|x|) -- compresses heavy tails while staying defined
    and sign-preserving for negative inputs, unlike a plain log (these ratios
    can be negative, unlike Te/ne/vb)."""
    return np.sign(x) * np.log1p(np.abs(x))


def compute_gradient_features(Te_arr, ne_arr, rho, ped_idx, core_idx1, core_idx2,
                               ratio_clip=RATIO_CLIP, denom_floor_eps=DENOM_FLOOR_EPS):
    """Computes the 4 engineered profile-shape features (GRADIENT_FEATURE_NAMES)
    for one Te/ne array pair. Must be called on full-resolution profiles,
    before any column subsampling reduces them to a handful of points.

    Args:
        Te_arr, ne_arr: (n_samples, n_rho) profile arrays, aligned by row.
        rho: The shared rho grid both profiles are defined on.
        ped_idx, core_idx1, core_idx2: Column indices into rho, from
            rho_indices() on this same rho grid.
        ratio_clip, denom_floor_eps: Transform hyperparameters -- pass the
            values a trained model actually used (from its saved metadata)
            when reproducing features for real-shot validation, rather than
            this module's current defaults.

    Returns:
        (n_samples, 4) array, columns in GRADIENT_FEATURE_NAMES order.
    """
    arr = []
    for datatype, profile in (('Te', Te_arr), ('ne', ne_arr)):
        if datatype == 'ne':
            profile = np.clip(profile, 1e5, None)
        prof_log = np.log(profile)
        prof_grad = -np.gradient(prof_log, rho, axis=1)
        denom = _safe_denom(prof_grad[:, core_idx1], eps=denom_floor_eps)
        ped_ratio = np.clip(prof_grad[:, ped_idx] / denom, -ratio_clip, ratio_clip)
        core_ratio = np.clip(prof_grad[:, core_idx2] / denom, -ratio_clip, ratio_clip)
        arr.append(ped_ratio) ; arr.append(core_ratio)
    return np.stack(arr, axis=1)
