"""Observation model for raw Thomson scattering profiles.

Same contract as perturbations.py -- truth in, "what the diagnostic would have
reported" out -- but modelling TS instead of ZIPFIT, and driven by a measured
covariance rather than fitted parameters.

Why the target is TS-relative-to-ZIPFIT, not TS-relative-to-the-plasma: the
training label is the true Zeff and VB is computed from the true profile, so
truth plays exactly the role ZIPFIT plays on real shots -- the real label is
Recon(VB_measured, ne_ZIPFIT, Te_ZIPFIT), which makes ZIPFIT and the label
mutually consistent by construction. The model is then handed TS. So what has
to be reproduced is the discrepancy between TS and ZIPFIT, *including its
systematic part*: TS density reads ~4.9% above ZIPFIT, and a model that never
sees that offset never learns to correct it.

## Why a covariance and not a parametric model

The first version of this module followed perturbations.py's structure -- a
systematic offset, a per-slice common-mode scalar, and a smooth random field --
with each term measured separately off the paired slices. It does not close.
The estimator that separates "common mode" from "field" (the per-slice median
over rho) cannot do so cleanly: a smooth field with a finite correlation length
has a non-zero median of its own, which leaks into the common-mode term. For Te
the leak alone (0.049) exceeds the measured common-mode (0.030), so no choice
of the three parameters reproduces the measurements.

Rather than tune around that, this models log(TS/ZIPFIT) directly as a Gaussian
process in rho with the mean and covariance measured off the paired slices. The
systematic offset, the common mode, the rho-dependent amplitude and the radial
correlation structure all fall out together, by construction, with no
decomposition to get wrong.

## Provenance

Measured on 14,700 paired slices where the same shots and times have both a
ZIPFIT and a TS profile: `real_validation_rawvb/run_20260807_162512` against its
`real_validation_rawvb_ts` twin, built by ts_profile_variant.py.

**Those slices are test-split shots, not validation shots** (this docstring said
"validation" until 2026-08-12; `validate_real.py`'s name appears to be where the
word came from). The statistics measured here shape the synthetic training data,
so any number reported on those same shots is not clean -- in particular the
systematic offset below is precisely what a TS-trained model is credited with
learning to correct. The consequence, and the reporting split that replaced
them, are recorded in RESULTS.md section 12.
Statistics live in `ts_observation_stats.npz` (mean profile plus a covariance
factor per quantity, 99% of variance retained). Nothing is fitted against VB
residuals, so perturbation_calibrate.py's caveat about the overall level being
a free parameter does not apply here.

Two measurements worth recording:

  - The per-channel sigma TS itself reports (1.9% on ne, 4.1% on Te inside
    rho <= 0.71) is roughly 3x and 2x *too small* to explain the observed
    residual scatter (5.9% and 8.8%). The TS/ZIPFIT difference is therefore
    mostly genuine profile-shape disagreement between two reconstructions, not
    TS measurement noise. Building this bottom-up -- sampling real channel
    positions and adding the reported sigmas -- would have under-modelled the
    discrepancy by about 3x in ne.
  - The covariance includes an artefact of our own making beyond rho ~ 0.9: TS's
    outermost channel sits near rho 0.986 and ts_slice's np.interp holds that
    value flat to rho = 1, inflating the scatter to 0.46 (ne) and 0.72 (Te) in
    the final bin. That is honest as a description of what this pipeline
    currently produces, but if ts_slice's endpoint handling is changed, rerun
    `build_stats()` -- otherwise training data keeps a defect the real pipeline
    no longer has.
"""

import os

import numpy as np

STATS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'ts_observation_stats.npz')
_STATS_CACHE = {}


def load_stats(path=STATS_PATH):
    """Loads (and caches) the measured mean/covariance factor per quantity."""
    if path not in _STATS_CACHE:
        with np.load(path) as f:
            _STATS_CACHE[path] = {k: f[k] for k in f.files}
    return _STATS_CACHE[path]


def build_stats(zipfit_run, ts_run, out_path=STATS_PATH, var_kept=0.99):
    """Re-measures the statistics from a paired ZIPFIT/TS validation pair.

    Rerun this whenever ts_slice's interpolation changes, or when the paired
    runs are rebuilt on a different shot population -- the model is only as
    current as the slices it was measured on.

    Args:
        zipfit_run, ts_run: Run directories holding data.npz. Must be row-
            aligned, which ts_profile_variant.py guarantees by construction.
        var_kept: Fraction of variance retained in the covariance factor.

    Returns:
        Path to the saved stats file.
    """
    z = np.load(os.path.join(zipfit_run, 'data.npz'))
    t = np.load(os.path.join(ts_run, 'data.npz'))
    if z['Te'].shape != t['Te'].shape:
        raise ValueError(f"runs are not row-aligned: {z['Te'].shape} vs {t['Te'].shape}")

    out = {'rho': z['rho'], 'n_slices': np.array(len(z['Zeff']))}
    for name in ('ne', 'Te'):
        L = np.log(t[name] / z[name])
        mu = L.mean(axis=0)
        w, V = np.linalg.eigh(np.cov((L - mu).T))
        w, V = np.clip(w[::-1], 0, None), V[:, ::-1]
        k = int(np.searchsorted(np.cumsum(w) / w.sum(), var_kept) + 1)
        out[f'{name}_mu'] = mu
        # A A^T reproduces the retained covariance, so z ~ N(0,I) of length k
        # maps to a log-ratio field with the measured structure
        out[f'{name}_A'] = V[:, :k] * np.sqrt(w[:k])
    np.savez(out_path, **out)
    return out_path


def observe_profiles(Te, ne, rho, rng=None, stats=None, scale=1.0, clip_sigma=5.0):
    """Returns "observed" copies of Te/ne, as raw TS would have reported them.

    Applied multiplicatively in log space, for the same reasons
    perturbations.perturb_profiles gives: the error is fractional rather than
    additive, and the result stays positive by construction, which matters
    because prepare_dataset log-transforms both quantities.

    Args:
        Te, ne: (n_samples, n_rho) true profile arrays, row-aligned. **Not
            mutated** -- dataMaker must compute VB from the originals. If VB is
            computed from the returned copies instead, the inputs become
            self-consistent again and the model learns a deterministic inverse
            with no uncertainty signal, which is the exact failure this module
            exists to prevent.
        rho: 1-D rho grid both profiles are defined on. Must match the grid the
            statistics were measured on.
        rng: A numpy Generator. Required rather than defaulted so generation is
            reproducible from the caller's master seed, matching
            perturbations.py and train.py.
        stats: Override for the loaded statistics, mainly for testing.
        scale: Multiplies the *random* part only, leaving the systematic offset
            alone. For ablations -- scale=0 gives the offset with no scatter,
            which isolates how much of any training effect is the bias
            correction rather than the noise.
        clip_sigma: Caps the random field at this many local standard
            deviations. The measured covariance is enormous beyond rho ~ 0.9
            (the np.interp endpoint artefact, see module docstring) and a
            Gaussian tail there has no floor, where real TS does -- unclipped,
            the model occasionally emits Te below 1 eV, which real TS never
            reports and which would distort prepare_dataset's normalization
            stats. Inside rho <= 0.71 this clips essentially nothing. Set to
            None to disable.

    Returns:
        (Te_obs, ne_obs), each the same shape as its input.
    """
    if rng is None:
        raise ValueError("rng is required, so generation stays reproducible "
                         "from the caller's master seed")
    s = stats if stats is not None else load_stats()
    if len(rho) != len(s['rho']):
        raise ValueError(f"rho grid has {len(rho)} points but the statistics were "
                         f"measured on {len(s['rho'])}; rerun build_stats() or "
                         f"pass matching profiles")

    n = Te.shape[0]
    out = {}
    for name, arr in (('ne', ne), ('Te', Te)):
        A = s[f'{name}_A']
        field = rng.standard_normal((n, A.shape[1])) @ A.T
        if clip_sigma is not None:
            local = np.sqrt((A ** 2).sum(axis=1))   # per-rho std implied by A
            field = np.clip(field, -clip_sigma * local, clip_sigma * local)
        out[name] = arr * np.exp(s[f'{name}_mu'] + scale * field)
    return out['Te'], out['ne']


if __name__ == '__main__':
    # Self-check: push real ZIPFIT profiles through the model and confirm the
    # induced statistics match those measured off real TS. The point is to catch
    # exactly what killed the parametric version -- a model whose injected
    # parameters do not survive round-tripping through the estimator.
    tok = os.path.join('..', '..', 'toksearch')
    truth_ne = np.load(os.path.join(tok, 'ne_profiles_v3.npy'))[:14700]
    truth_Te = np.load(os.path.join(tok, 'Te_profiles_v3.npy'))[:14700]
    s = load_stats()
    rho = s['rho']
    Te_obs, ne_obs = observe_profiles(truth_Te, truth_ne, rho,
                                      rng=np.random.default_rng(0))

    print(f'{"":4} {"offset":>17} {"common sigma":>17} {"resid rho=0":>17} {"resid rho=0.9":>17}')
    fit = rho <= 0.90
    for name, obs, truth in (('ne', ne_obs, truth_ne), ('Te', Te_obs, truth_Te)):
        A, mu = s[f'{name}_A'], s[f'{name}_mu']
        # target statistics implied by the measured mean/covariance
        C = A @ A.T
        tgt_L = np.random.default_rng(1).standard_normal((60000, A.shape[1])) @ A.T + mu
        rows = []
        for L in (np.log(obs / truth), tgt_L):
            cm = np.median(L, axis=1)
            res = (L - cm[:, None]).std(axis=0)
            a, b = np.polyfit(rho[fit], res[fit], 1)
            rows.append((np.exp(cm.mean()), cm.std(), b, a * 0.9 + b))
        got, tgt = rows
        print(f'{name:4} ' + ' '.join(f'{g:8.4f}/{t:<8.4f}' for g, t in zip(got, tgt)))
    print('\n(model / measured-target -- these should now agree to ~1%)')
