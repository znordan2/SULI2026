"""Checks a profile-error model against the measured VB residual spread.

Two modes:

  --model fitted   (default) sweeps perturbations.py's parameters, the original
                   behaviour, described in the rest of this docstring.
  --model ts       evaluates ts_observation.py. No sweep: that model's mean and
                   covariance are measured off paired ZIPFIT/TS slices, so there
                   is nothing to fit -- which also means the *level* below stops
                   being a free parameter and becomes a real prediction. See
                   main_ts().

Fits perturbations.py's parameters against the measured VB residual spread.

The perturbation amplitudes aren't guessed -- they're chosen so that the
per-channel spread they induce in log(VB) reproduces the measured
log(VB_measured / VB_computed) spread in vb_noise_model/.

The comparison mirrors the real situation exactly: the measured residual is
log(VB_measured) - log(VB_computed_from_fit), and realDataMaker computes VB
from the ZIPFIT profiles, so truth plays the role of the diagnostic and the
perturbed copy plays the role of the fit.

Two things to hold in mind when reading the output:

  - The measured sigma includes every error source -- diagnostic calibration,
    per-shot geometry mismatch, Zeff label error, photon noise -- not only
    profile error. So a predicted/measured ratio below 1 is the expected
    result, and its value quantifies profile error's share of the budget.
    Matching exactly would be suspicious.
  - What tests the mechanism is the *shape* of that ratio across channels,
    not its level. For small perturbations log(VB_pert/VB_true) is linear in
    the amplitude, so scaling both sigmas by a constant rescales every
    predicted sigma and leaves the shape untouched -- the level is a free
    parameter solvable after the fact, the shape is not.
"""

import argparse
import itertools
import json
import os
from datetime import datetime

import numpy as np
import perturbations
import ts_observation
from emissions import visibleBremsstrahlung
from tqdm import tqdm
from gaunt import LowZGauntFactor

sightline_info_path = "../vb_spatial_june_2023_jul_update.csv"
geom_info_path = 'frozen_geometry'
noise_run_dir = 'vb_noise_model/run_20260730_111351'

Te_profiles = np.load('../../toksearch/Te_profiles_v2.npy')
ne_profiles = np.load('../../toksearch/ne_profiles_v2.npy')
shot_nums = np.load('../../toksearch/shot_nums_v2.npy')
shot_times = np.load('../../toksearch/shot_times_v2.npy')
Zeff_vals = np.load('../../toksearch/Zeff_scalar_vals_v2.npy')

rho = np.linspace(0, 1, 100)

vb_em = visibleBremsstrahlung(sightline_info_path, geom_info_path, Te_profiles[0], ne_profiles[0], Zeff_vals[0], rho)

# Channels the fit is judged on. vb1/vb14/vb16 have measured sigma near 1.0 --
# they're unreliable, and fitting to them would distort everything. vb10 is
# anomalous against its neighbours (0.678 vs ~0.3), so it's held out too:
# whether the fitted model *predicts* it correctly then becomes a check rather
# than something tuned into.
FIT_CHANNELS = [3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 15]


def finite_rows(Te, ne, Zeff):
    """Boolean mask of rows usable by the forward model.

    Zeff_scalar_vals_v2.npy carries non-finite entries (the same ones
    prepare_dataset's zeff_mask drops), and a single NaN Zeff yields a NaN
    brightness, then a NaN log, then a NaN std for that whole channel. Filtered
    rather than handled with nanstd downstream, so a data problem surfaces as a
    changed row count instead of being silently skipped.
    """
    return (np.isfinite(Te).all(axis=1) & np.isfinite(ne).all(axis=1)
            & np.isfinite(Zeff) & (Te > 0).all(axis=1) & (ne > 0).all(axis=1))


def report(sigma_real, sigma_pred, fit_channels=FIT_CHANNELS):
    """Prints measured vs predicted per-channel sigma, and their ratio.

    The ratio column is the one to read. Roughly flat across channels means the
    mechanism is right and the level gives profile error's share of the total
    residual budget -- the measured sigma includes calibration, geometry, label
    and photon-noise contributions too, so a ratio below 1 is the expected
    outcome, not a failure. Structure in the ratio (fits the inner chords,
    misses the outer ones, or the reverse) says something else dominates where
    it fails, and points at what.
    """
    print(f"\n{'ch':>5} {'measured':>10} {'predicted':>10} {'ratio':>8}   ")
    print('-' * 42)
    for i in range(len(sigma_real)):
        mark = ' <- fit' if (i + 1) in fit_channels else ''
        print(f'vb{i + 1:<3} {sigma_real[i]:>10.3f} {sigma_pred[i]:>10.3f} '
              f'{sigma_pred[i] / sigma_real[i]:>8.3f}{mark}')

    idx = np.array(fit_channels) - 1
    ratios = sigma_pred[idx] / sigma_real[idx]
    print(f"\nfit channels {fit_channels}:")
    print(f"  mean ratio   {ratios.mean():.3f}   (share of measured variance explained: "
          f"{ratios.mean() ** 2 * 100:.0f}%)")
    print(f"  spread       {ratios.std():.3f}   (flat => mechanism reproduces the channel pattern)")


def profiles_subsample(shot_nums, n, Te, ne, Zeff, rng):
    assert n < len(np.unique(shot_nums))
    shuffled_idx = rng.permutation(len(shot_nums))
    shuffled_shot_nums = shot_nums[shuffled_idx]
    _, unique_idx = np.unique(shuffled_shot_nums, return_index=True)
    candidate_indices = shuffled_idx[unique_idx]
    selected_idx = rng.choice(candidate_indices, size = n, replace = False)
    return (Te[selected_idx], ne[selected_idx], Zeff[selected_idx])



def compute_vb_batch(Te, ne, Zeff, rho, vb_em, show_progress=True):
    """Chord-integrated brightness for a batch of profiles.

    Args:
        Te, ne: (n_samples, n_rho) profile arrays, row-aligned.
        Zeff: (n_samples,) scalar Zeff per sample.
        rho: the shared rho grid.
        vb_em: a visibleBremsstrahlung instance; its geometry is reused across
            every sample, so the frozen equilibrium is held fixed and geometry
            variation can't contaminate the profile-error measurement.
        show_progress: turn off inside a sweep, which would otherwise print one
            progress bar per parameter set.

    Returns:
        (n_samples, 16) brightness array.
    """
    vb_arr = []
    iterator = tqdm(range(Te.shape[0])) if show_progress else range(Te.shape[0])
    for i in iterator:
        vb_em.set_profiles(Te[i], ne[i], Zeff[i], rho)
        vb_em.compute_all_channels(gauntFunc = LowZGauntFactor)
        vb_df = vb_em.get_integrated_brightness_df()
        vb_arr.append(vb_df['brightness'].to_numpy())

    return np.stack(vb_arr, axis = 0)

def measured_sigma(noise_run_dir):
    noisenpz = np.load(os.path.join(noise_run_dir, 'data.npz'))
    res = noisenpz['vb_residuals']
    return np.nanstd(res, axis = 0)

def predicted_sigma(Te, ne, Zeff, rho, vb_true, params, vb_em, rng, show_progress=True):
    """Per-channel spread in log(VB) induced by one perturbation parameter set.

    vb_true is passed in rather than recomputed because it doesn't depend on
    params -- recomputing it per parameter set would double the sweep cost.
    """
    Te_obs, ne_obs = perturbations.perturb_profiles(Te, ne, rho, params, rng)
    vb_pert = compute_vb_batch(Te_obs, ne_obs, Zeff, rho, vb_em, show_progress=show_progress)
    return np.std(np.log(vb_true) - np.log(vb_pert), axis = 0)


def score(sigma_pred, sigma_real, fit_channels=FIT_CHANNELS):
    """Scores one parameter set against the measured per-channel spread.

    Returns:
        (shape_score, level): shape_score is the std of the log-ratio over the
        fit channels -- the quantity to minimize, since it measures whether the
        channel-to-channel *pattern* is reproduced. level is the geometric mean
        ratio, which is absorbable by rescaling both sigmas and so should not
        drive the ranking.

        Log-ratio rather than plain ratio because these are multiplicative:
        a channel predicted 2x too high and one predicted 2x too low ought to
        contribute equally.
    """
    idx = np.array(fit_channels) - 1
    log_ratio = np.log(sigma_pred[idx] / sigma_real[idx])
    return float(log_ratio.std()), float(np.exp(log_ratio.mean()))


def sweep(grid, fixed_params, Te, ne, Zeff, rho, vb_true, sigma_real, vb_em, perturb_seed):
    """Evaluates every combination in grid, ranked by shape_score.

    Every combination is evaluated with a generator seeded identically. That
    makes it a paired comparison -- the same underlying white-noise draws for
    each candidate, so differences between them are due to the parameters
    rather than to sampling noise in the sigma estimates, which at 2000 samples
    is not negligible.

    Args:
        grid: {param_name: [values]} swept as a full product.
        fixed_params: merged under each combination (the Te amplitudes, which
            at a sixth the sensitivity of ne can't earn a grid dimension).

    Returns:
        List of result dicts sorted by shape_score, best first.
    """
    names = list(grid.keys())
    combos = list(itertools.product(*grid.values()))
    print(f'sweeping {len(combos)} combinations...')

    results = []
    for combo in tqdm(combos):
        params = {**fixed_params, **dict(zip(names, combo))}
        sigma_pred = predicted_sigma(
            Te, ne, Zeff, rho, vb_true, params, vb_em,
            np.random.default_rng(perturb_seed), show_progress=False,
        )
        shape_score, level = score(sigma_pred, sigma_real)
        results.append({'params': params, 'shape_score': shape_score, 'level': level,
                        'sigma_pred': sigma_pred.tolist()})

    return sorted(results, key=lambda r: r['shape_score'])

# Te amplitudes are held fixed: dlog(VB)/dlog(Te) = -0.35 against ne's +2.00,
# so Te error is roughly a sixth as consequential per unit.
FIXED_PARAMS = {'Te_sigma_core': 0.04, 'Te_sigma_edge': 0.10}

# The first hand-picked run (core 0.15 / edge 0.35 / l 0.15) got the magnitude
# about right -- mean ratio 1.14 -- but produced far too flat a channel
# gradient: measured falls 0.915 -> 0.246 across vb1..vb7 (a factor of 3.7)
# while predicted only fell 0.668 -> 0.449 (a factor of 1.5). A steeper
# gradient needs a wider edge/core ratio (inner chords average over more core,
# outer chords see mostly edge) and/or a shorter correlation length (long
# chords then average over more independent patches, suppressing their
# effective sigma harder). The grid pushes in both directions.
GRID = {
    'ne_sigma_core': [0.03, 0.05, 0.08, 0.12],
    'ne_sigma_edge': [0.25, 0.35, 0.45, 0.60],
    'corr_length':   [0.02, 0.03, 0.04, 0.06, 0.10],
}

N_PROFILES = 2000
MASTER_SEED = 100000


def setup():
    """Shared preparation: measured sigma, a profile subsample, and VB from truth.

    Split out of main() so the observation-model check can reuse it verbatim --
    both paths must see the same profiles and the same measured target, or their
    ratios aren't comparable.

    Returns:
        (sigma_real, sub_Te, sub_ne, sub_Zeff, vb_true, perturb_seed)
    """
    rng = np.random.default_rng(seed=MASTER_SEED)
    # Separate streams for the subsample and the perturbation, so a parameter
    # sweep varies only the perturbation while every candidate sees the exact
    # same profiles -- same reason dataMaker derives te_ne_seed/zeff_seed/
    # pool_seed from one master seed.
    subsample_seed, perturb_seed = rng.integers(0, 2**32, size=2)

    sigma_real = measured_sigma(noise_run_dir)

    valid = finite_rows(Te_profiles, ne_profiles, Zeff_vals)
    print(f'{valid.sum()}/{len(valid)} rows finite, '
          f'{len(np.unique(shot_nums[valid]))} shots')

    sub_Te, sub_ne, sub_Zeff = profiles_subsample(
        shot_nums[valid], N_PROFILES, Te_profiles[valid], ne_profiles[valid], Zeff_vals[valid],
        np.random.default_rng(subsample_seed),
    )

    print('computing VB from true profiles...')
    vb_true = compute_vb_batch(sub_Te, sub_ne, sub_Zeff, rho, vb_em)
    return sigma_real, sub_Te, sub_ne, sub_Zeff, vb_true, perturb_seed


def main_ts(scale=1.0):
    """Checks ts_observation.py against the measured VB residual spread.

    No sweep, because the TS observation model has no free parameters -- its
    mean and covariance are measured off paired ZIPFIT/TS slices. That changes
    how the output should be read. For the fitted model the level is absorbable
    and only the *shape* of the ratio tests the mechanism; here the level is a
    genuine prediction:

      level ~ 1   the observation model plus known VB noise accounts for the
                  whole measured residual budget
      level << 1  something real is still missing from the error model
      level >> 1  the model over-perturbs and would inject noise into training
                  data that the real diagnostic does not have

    Args:
        scale: Passed through to observe_profiles -- scale=0 applies the
            systematic offset with no scatter, which separates the bias term
            from the noise term.
    """
    sigma_real, sub_Te, sub_ne, sub_Zeff, vb_true, perturb_seed = setup()

    print(f'applying the TS observation model (scale={scale})...')
    Te_obs, ne_obs = ts_observation.observe_profiles(
        sub_Te, sub_ne, rho, rng=np.random.default_rng(perturb_seed), scale=scale)
    vb_pert = compute_vb_batch(Te_obs, ne_obs, sub_Zeff, rho, vb_em)
    sigma_pred = np.std(np.log(vb_true) - np.log(vb_pert), axis=0)

    report(sigma_real, sigma_pred)
    shape_score, level = score(sigma_pred, sigma_real)
    print(f'\nshape score {shape_score:.3f}   level {level:.3f}')

    now = datetime.now()
    out = {'timestamp': now.isoformat(), 'model': 'ts_observation', 'scale': scale,
           'n_profiles': N_PROFILES, 'master_seed': MASTER_SEED,
           'noise_run_dir': noise_run_dir, 'fit_channels': FIT_CHANNELS,
           'stats_path': ts_observation.STATS_PATH,
           'sigma_measured': sigma_real.tolist(), 'sigma_predicted': sigma_pred.tolist(),
           'shape_score': shape_score, 'level': level}
    out_path = f"ts_observation_check_{now.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'Saved to {out_path}')
    return out


def main():
    sigma_real, sub_Te, sub_ne, sub_Zeff, vb_true, perturb_seed = setup()

    results = sweep(GRID, FIXED_PARAMS, sub_Te, sub_ne, sub_Zeff, rho,
                    vb_true, sigma_real, vb_em, perturb_seed)

    print(f"\n{'rank':>5} {'core':>7} {'edge':>7} {'corr_l':>7} {'shape':>8} {'level':>7}")
    print('-' * 46)
    for i, r in enumerate(results[:8]):
        p = r['params']
        print(f"{i + 1:>5} {p['ne_sigma_core']:>7.3f} {p['ne_sigma_edge']:>7.3f} "
              f"{p['corr_length']:>7.3f} {r['shape_score']:>8.3f} {r['level']:>7.3f}")

    best = results[0]
    print(f"\nbest: {best['params']}")
    report(sigma_real, np.array(best['sigma_pred']))

    # The level is absorbable because log(VB_pert/VB_true) is linear in the
    # amplitude for small perturbations -- so dividing both ne sigmas by it
    # should land the ratio column near 1 without disturbing its shape. That
    # linearity is only approximate (exp is not linear, and at sigma ~ 0.3 the
    # second-order term is not nothing), so the rescaled set is printed as a
    # suggestion to verify with one more run, not applied blind.
    rescaled = dict(best['params'])
    for key in ('ne_sigma_core', 'ne_sigma_edge'):
        rescaled[key] = round(rescaled[key] / best['level'], 4)
    print(f"\nrescaled to level 1.0 (verify with a single run): {rescaled}")

    now = datetime.now()
    out = {'timestamp': now.isoformat(), 'grid': GRID, 'fixed_params': FIXED_PARAMS,
           'n_profiles': N_PROFILES, 'master_seed': MASTER_SEED,
           'noise_run_dir': noise_run_dir, 'fit_channels': FIT_CHANNELS,
           'sigma_measured': sigma_real.tolist(),
           'best_rescaled': rescaled, 'results': results}
    out_path = f"perturbation_calibration_{now.strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nSaved {len(results)} results to {out_path}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=('fitted', 'ts'), default='fitted',
                        help="'fitted' sweeps perturbations.py's parameters (the "
                             "original behaviour); 'ts' evaluates ts_observation.py, "
                             "which has nothing to fit")
    parser.add_argument('--scale', type=float, default=1.0,
                        help='ts only: scales the random part, leaving the systematic '
                             'offset alone. 0 isolates the bias from the noise.')
    args = parser.parse_args()

    if args.model == 'ts':
        main_ts(scale=args.scale)
    else:
        main()