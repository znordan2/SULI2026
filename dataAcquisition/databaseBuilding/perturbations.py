"""Measurement-error model for Te/ne profiles.

dataMaker.py's synthetic samples are *self-consistent*: VB is computed from
exactly the Te/ne/Zeff the model is then handed, so the mapping from inputs to
Zeff is nearly noiseless. Real data isn't like that -- the diagnostic measures
bremsstrahlung from the true plasma while the model receives ZIPFIT's *fit* of
that plasma, and the two disagree. A model trained on self-consistent data has
never seen that inconsistency, so it under-estimates its own error on real
shots (95% intervals covering ~72%; see RESULTS.md section 3.3).

This module supplies the missing piece: profiles are sampled as "truth", VB is
computed from truth, and a perturbed copy is handed to the model in truth's
place -- reproducing the real correlation between input error and brightness
error rather than treating them as independent.

Design choices, each pinned by a measurement in RESULTS.md section 5.1:

  - The perturbation is a *smooth random field in rho*, not a scalar multiplier.
    A scalar would scale every chord identically (common-mode), but the measured
    per-shot residuals correlate only 0.04-0.35 between channels. A field with a
    finite correlation length gives each chord a different effective error,
    because chords weight different radii.
  - Amplitude rises from core to edge. ZIPFIT is least reliable near the
    separatrix -- sparse Thomson coverage, steep gradients, fitting artifacts --
    and outer chords weight the edge more, so this shapes the predicted
    channel-to-channel pattern in a way that is testable rather than free.
  - Te gets its own, much smaller amplitudes. dlog(VB)/dlog(ne) = +2.00 while
    dlog(VB)/dlog(Te) = -0.35, so Te error is roughly a sixth as consequential
    per unit and does not warrant tuning effort.
  - Te and ne use independent fields. ZIPFIT fits them separately, and given the
    sensitivity ratio any correlation between their errors is third-order.

Parameters are not guesses: they are fitted so the induced per-channel spread
in log(VB) matches the measured log(VB_measured / VB_computed) distribution in
vb_noise_model/.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d


def smooth_field(n_samples, rho, corr_length, rng):
    """Draws smooth, unit-variance random fields over the rho grid.

    Amplitude is deliberately left out -- callers scale by
    amplitude_profile() -- so correlation length and magnitude stay
    independently tunable during calibration.

    The unit-variance guarantee needs care. Smoothing white noise reduces its
    variance by sum(k^2) for kernel k, so without renormalization the field's
    amplitude would silently depend on corr_length, and a sweep over
    correlation length would secretly be sweeping amplitude too. Rather than
    correct by a single scalar, the smoothing operator is built explicitly
    (K's row i is the kernel centred at rho_i) and normalized per position.
    That matters at the boundaries specifically: with mode='reflect' the
    effective kernel near rho=0 and rho=1 is truncated and reweighted, so a
    scalar correction would leave the variance wrong exactly where the
    edge-weighted amplitude is largest.

    Args:
        n_samples: Number of independent fields to draw.
        rho: 1-D rho grid the field is defined on. Assumed uniformly spaced;
            the spacing converts corr_length into kernel width in grid points.
        corr_length: Correlation length in rho units (not grid points), so it
            stays physically interpretable and reportable.
        rng: A numpy Generator. Passed in rather than created here so runs are
            reproducible from the caller's master seed -- the same reason
            train.py threads its noise generator through _train_one_epoch.

    Returns:
        (n_samples, len(rho)) array with std 1.0 at every rho, including both
        endpoints.
    """
    w = rng.standard_normal((n_samples, len(rho)))
    s = corr_length / (rho[1] - rho[0])
    K = gaussian_filter1d(np.eye(len(rho)), s, axis = 1, mode = 'reflect')
    norm = np.sqrt((K**2).sum(axis = 1))
    return (w @ K.T) / norm

def amplitude_profile(rho, sigma_core, sigma_edge):
    """Per-rho perturbation amplitude, ramping linearly core to edge.

    Linear on purpose, for now: the calibration has 16 measured per-channel
    sigmas to fit against and only a few parameters, so if a linear ramp can't
    reproduce the channel-to-channel pattern that is itself informative -- it
    would say the error concentrates in the pedestal rather than growing
    steadily, and a shape exponent should then be added knowing why.

    Args:
        rho: 1-D rho grid.
        sigma_core: Amplitude (std of the log perturbation) at rho = 0.
        sigma_edge: Amplitude at rho = 1.

    Returns:
        1-D array of length len(rho).
    """
    s = np.linspace(sigma_core, sigma_edge, len(rho))
    return s

def perturb_profiles(Te, ne, rho, params, rng):
    """Returns "observed" copies of Te/ne, as a profile fit would see them.

    Applied multiplicatively in log space -- ne_obs = ne * exp(sigma(rho) *
    field) -- because a fit error is fractional rather than additive, and
    because this keeps the result positive by construction.

    Note the perturbation is median-preserving but not mean-preserving:
    exp(sigma * delta) has median 1 and mean exp(sigma^2 / 2), so perturbed
    profiles run ~3% denser than truth at the edge on average. That is a
    property of log-normal error, not a bug, and log-symmetric is the honest
    model here (a fit is equally likely to be 10% high or 10% low in log
    terms). Subtracting sigma^2/2 would fix the mean at the cost of biasing
    the median low, which is worse. At 3% against a 25% scatter it is well
    below the noise either way.

    Args:
        Te, ne: (n_samples, n_rho) true profile arrays, row-aligned. Not
            mutated -- dataMaker needs the originals to compute VB from.
        rho: 1-D rho grid both profiles are defined on.
        params: Dict with 'corr_length', 'ne_sigma_core', 'ne_sigma_edge',
            'Te_sigma_core', 'Te_sigma_edge'. Kept as a dict so the whole
            parameter set can be swept by the calibration and recorded
            verbatim in dataMaker's run metadata.
        rng: A numpy Generator, drawn from twice (once per quantity), which is
            what makes the Te and ne fields independent.

    Returns:
        (Te_obs, ne_obs), each the same shape as its input.
    """
    corr_length = params['corr_length']
    Te_smooth = smooth_field(Te.shape[0], rho, corr_length, rng)
    ne_smooth = smooth_field(ne.shape[0], rho, corr_length, rng)
    Te_sig_core = params['Te_sigma_core']
    Te_sig_edge = params['Te_sigma_edge']
    Te_sig = amplitude_profile(rho, Te_sig_core, Te_sig_edge)
    ne_sig_core = params['ne_sigma_core']
    ne_sig_edge = params['ne_sigma_edge']
    ne_sig = amplitude_profile(rho, ne_sig_core, ne_sig_edge)
    ne_obs = ne * np.exp(ne_sig * ne_smooth)
    Te_obs = Te * np.exp(Te_sig * Te_smooth)
    return (Te_obs, ne_obs)

