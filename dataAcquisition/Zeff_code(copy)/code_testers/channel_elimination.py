# channel_elimination.py
#
# Script to test automatic routines to improve Zeff reconstruction through eliminiating
# channels

import os
import sys

sys.path.insert(0, os.pardir)
import classes.class_recon
import matplotlib.pyplot as plt
import numpy as np
import scipy.signal
from scipy.interpolate import Rbf

# Shots :: Problem(s)
# 184840 : Chan 11 is too high? Chan 8 increases rapidly after 4300 ms
#
#

shot = 198551
# shot = 195235


def _outliers_emiss(
    recon,
    ignore_sigs=[],
    percent_off_limit=5.0,
    plot_time=None,
):
    """
    Preforms a Rbf fit on the data to find outliers based off the observed data
    """

    # --- Find array locations that are not in ignored channels
    signals = np.array(list(recon.signals.keys()))
    loc = np.in1d(signals, ignore_sigs, invert=True)
    num_signals = loc.sum()
    outlier = np.full((recon.get_zeff_time().shape[0], num_signals), False)
    diff_ = np.full((recon.get_zeff_time().shape[0], num_signals), 0.0)

    # --- Loop over each time slice, preform fit, find outliers
    times = recon.get_zeff_time()
    x = recon.get_zeff_R()[loc]

    for it, time in enumerate(times):
        y = []
        for sig in signals[loc]:
            y.append(recon.signals[sig].get_observed(time=time))

        # --- Preform Rbf fit
        fit = Rbf(x, y, function="multiquadric", smooth=1.0)

        # --- Interpolate y values
        y_interp = fit(x)

        # --- Calculate percent difference
        diff = np.abs(y - y_interp) / y
        diff_[it, :] = diff.copy()

        outlier[it, :] = diff > percent_off_limit

    if plot_time:
        y = []
        for sig in signals[loc]:
            y.append(recon.signals[sig].get_observed(time=plot_time))

        # --- Preform Rbf fit
        fit = Rbf(x, y, function="multiquadric", smooth=1.0)

        # --- Interpolate y values
        y_interp = fit(x)

        for ii, sig in enumerate(signals[loc]):
            print(f"{sig} Diff {np.abs(y[ii] - y_interp[ii]) / y[ii]:.2f}")

        f = plt.figure()
        ax = f.add_subplot(111)
        ax.scatter(x, y)
        ax.plot(x, y_interp)

        labels = []
        for r, d, ch in zip(x, y, signals[loc]):
            labels.append(
                ax.text(
                    r,
                    d,
                    ch,
                    clip_on=True,
                    horizontalalignment="left",
                    verticalalignment="top",
                )
            )

    return outlier


def _find_increasing_signals(
    recon,
    ignore_signals=["VB1", "VB2"],
):
    """
    Definition determines if a signal increases unnaturally with time. An example
    would be VB8 for 184840. The program evulates the difference between the
    observed emissivity and the expected emissivity. It will then increase the
    error to infinite if the difference is greater than a given threshold.

    Inputs:
        ignore_signals=[]  :: The program will ignore these channels. I keep the edge
                    channels in there since they usually have a high error
    """

    def consecutive(data, stepsize=1):
        return np.split(data, np.where(np.diff(data) != stepsize)[0] + 1)

    signals = np.array(list(recon.signals.keys()))
    loc = np.in1d(signals, ignore_signals, invert=True)

    diff = {}

    for ii, sig in enumerate(signals[loc]):
        observed = np.interp(
            recon.recon["TIME"],
            recon.signals[sig].get_time(),
            recon.signals[sig].get_observed(),
        )
        loc_ = np.where(sig == signals)[0][0]
        modeled = recon.recon["vb_data_fit"][:, loc_]

        percent_off = np.abs(observed - modeled) / modeled
        diff[sig] = percent_off > 0.8


def _find_zero_segments(recon, ignore_sigs=[], dt=500):
    """
    Increases the signal's error if it is near zero for longer than dt
    """

    def ranges(nums):
        nums = sorted(set(nums))
        gaps = [[s, e] for s, e in zip(nums, nums[1:]) if s + 1 < e]
        edges = iter(nums[:1] + sum(gaps, []) + nums[-1:])
        return list(zip(edges, edges))

    data = {}
    signals = np.array(list(recon.signals.keys()))
    loc = np.in1d(signals, ignore_sigs, invert=True)
    num_signals = loc.sum()

    # --- Only look over the time of the reconstruction
    loc_s = np.abs(recon.signals[signals[0]].get_time() - recon.time[0]).argmin()
    loc_e = np.abs(recon.signals[signals[0]].get_time() - recon.time[-1]).argmin()

    for sig in signals[loc]:
        loc_zero = np.where(recon.signals[sig].get_observed()[loc_s:loc_e] < 1.0e-4)[0]
        try:
            # --- Find the starting and ending indicies when the signal is zero
            locs_ = ranges(loc_zero)
            for l_ in locs_:
                dt_ = (
                    recon.signals[sig].get_time()[loc_s + l_[1]]
                    - recon.signals[sig].get_time()[loc_s + l_[0]]
                )
                if dt_ > dt:
                    data[sig] = [
                        recon.signals[sig].get_time()[loc_s + l_[0]],
                        recon.signals[sig].get_time()[loc_s + l_[1]],
                    ]
                print(
                    f"{sig}\t{recon.signals[sig].get_time()[loc_s + l_[0]]:.2f}\t{recon.signals[sig].get_time()[loc_s + l_[1]]:.2f}\t{dt_:.2f}"
                )

        except Exception:
            pass
    return data


recon = classes.class_recon.Recon(
    shot, runner=False, config_file="config_save_shot.yaml"
)
recon._signal_data_handler()
recon._setup_profiles()

# recon._bad_whole_shot()
recon._setup_recon()
recon._recon_pre_process()
