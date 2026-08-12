"""Computes an H-mode/L-mode discriminator metric for every real shot in the
Te/ne profile database (Te_profiles_v2.npy/ne_profiles_v2.npy/shot_nums_v2.npy,
from toksearch/shotStatsV2.py), without needing any new MDSplus queries.

H-mode is defined by an edge transport-barrier pedestal: a region near the
separatrix where the profile's gradient steepens sharply relative to the
core. We quantify that directly as a pedestal-sharpness ratio (peak edge
log-gradient / typical core log-gradient) on the electron density profile --
ne pedestals are the most robust, least heating-profile-dependent H-mode
signature (Te pedestals can be washed out/distorted by ECH/NBI deposition
shape).

This is step 1 of the H/L-mode categorization work: compute and look at the
metric's distribution across the real shot database before picking any hard
threshold to split shots into H-mode/L-mode groups.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', 'toksearch')
rho_common = np.linspace(0, 1, 100)

CORE_RHO_RANGE = (0.1, 0.6)
EDGE_RHO_RANGE = (0.85, 0.97)


def _rho_mask(lo, hi):
    return (rho_common >= lo) & (rho_common <= hi)


CORE_MASK = _rho_mask(*CORE_RHO_RANGE)
EDGE_MASK = _rho_mask(*EDGE_RHO_RANGE)


def pedestal_sharpness(ne_prof):
    """Ratio of the peak edge log-gradient magnitude to the median core
    log-gradient magnitude for one ne(rho) profile. Large values indicate a
    steep edge pedestal relative to the core (H-mode-like); values near 1
    indicate a uniformly-graded profile (L-mode-like). NaN if the profile
    has no usable positive core density (bad fit) or the core is already
    flat (core_typical <= 0, so the ratio is undefined).
    """
    ne_prof = np.clip(ne_prof, 1e5, None)  # ZIPFIT tails occasionally dip to ~0/negative
    log_ne = np.log(ne_prof)
    grad = -np.gradient(log_ne, rho_common)  # positive for the normal outward-decreasing case

    edge_peak = np.max(grad[EDGE_MASK])
    core_typical = np.median(grad[CORE_MASK])
    if core_typical <= 0:
        return np.nan
    return edge_peak / core_typical


if __name__ == '__main__':
    Te_profiles = np.load(os.path.join(DATA_DIR, 'Te_profiles_v2.npy'))
    ne_profiles = np.load(os.path.join(DATA_DIR, 'ne_profiles_v2.npy'))
    shot_nums = np.load(os.path.join(DATA_DIR, 'shot_nums_v2.npy'))

    sharpness = np.array([pedestal_sharpness(ne_profiles[i]) for i in range(len(shot_nums))])
    percentiles = np.nanpercentile(sharpness, [100 * 1/3, 100 * 2/3])
    mode_list = []
    for shot_sharpness in sharpness:
        if not np.isfinite(shot_sharpness):
            mode_list.append('NA')
        elif shot_sharpness >= percentiles[1]:
            mode_list.append('H')
        elif shot_sharpness <= percentiles[0]:
            mode_list.append('L')
        else:
            mode_list.append('NA')
    print(len(mode_list), len(sharpness))
    

    df = pd.DataFrame({'shot': shot_nums, 'pedestal_sharpness': sharpness, 'mode' : mode_list})
    df.to_csv('shot_mode_metric.csv', index=False)

    finite = np.isfinite(sharpness)
    negative = finite & (sharpness <= 0)
    positive = finite & (sharpness > 0)
    print(f"{finite.sum()}/{len(sharpness)} shots have a finite metric "
          f"({negative.sum()} non-positive, excluded from the log view below)")
    print(df['pedestal_sharpness'].describe())

    log_sharpness = np.log10(sharpness[positive])
    fig, ax = plt.subplots()
    ax.hist(log_sharpness, bins=60)
    ax.set_xlabel(r'$\log_{10}$(pedestal sharpness)')
    ax.set_ylabel('Shot count')
    ax.set_title('H/L-mode discriminator metric distribution (log scale)')
    fig.savefig('pedestal_sharpness_distribution.png', dpi=150, bbox_inches='tight')
