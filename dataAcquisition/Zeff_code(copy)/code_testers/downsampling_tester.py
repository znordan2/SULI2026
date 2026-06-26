# downsampling_tester.py
#
# This script test and compares the various downsampling routines to see which
# is the fastest and best for our signals
#
# Written by Jeffrey Herfindal, July 4, 2023
#
#
# Results:
# 1. Program works great! Adding a dt = 20, for the missing time segments
#    seems to make things worse!
# 2. One does not need to filter the data in the original program, since this is
#    done when the signal is averaged, that should save some time in the main
#    reconstruction program
#
# Done!

import os
import sys

sys.path.insert(0, os.pardir)
import matplotlib.pyplot as plt
import numpy as np

import classes.class_recon

shot = 193754
sig = "VB7"
zoom_time = 2000


test_recon = classes.class_recon.Recon(
    shot,
    recon_times=[2000],
    runner=False,
    restore_processed_signals=True,
)
test_recon._signal_data_handler(new_info=True)

old_sig_t = test_recon.signals[sig].get_time().copy()
old_sig = test_recon.signals[sig].get_observed().copy()


new_taxis = np.arange(2000, 2250, 20)

test_recon.signals[sig].new_timebase(new_taxis=new_taxis)
new_sig_no_skips_t = test_recon.signals[sig].get_time().copy()
new_sig_no_skips = test_recon.signals[sig].get_observed().copy()

# Try skipping a few timesteps
test_recon = classes.class_recon.Recon(
    shot,
    recon_times=[2000],
    runner=False,
    restore_processed_signals=True,
)
test_recon._signal_data_handler(new_info=True)
new_taxis_skips = np.delete(new_taxis, [2, 5, 6])
test_recon.signals[sig].new_timebase(new_taxis=new_taxis_skips)

new_sig_skips_t = test_recon.signals[sig].get_time().copy()
new_sig_skips = test_recon.signals[sig].get_observed().copy()

# Now set the dt = 20, with the skipped steps
test_recon = classes.class_recon.Recon(
    shot,
    recon_times=[2000],
    runner=False,
    restore_processed_signals=True,
)
test_recon._signal_data_handler(new_info=True)
test_recon.signals[sig].new_timebase(new_taxis=new_taxis_skips, dt=20)

new_sig_skips_dt_t = test_recon.signals[sig].get_time().copy()
new_sig_skips_dt = test_recon.signals[sig].get_observed().copy()

test_recon = classes.class_recon.Recon(
    shot,
    recon_times=[2000],
    runner=False,
    restore_processed_signals=True,
)
test_recon._signal_data_handler(new_info=True)
test_recon.signals[sig].filter_data()

plt.rcParams.update(
    {
        "axes.linewidth": 1.5,
        "font.weight": "bold",
        "font.size": 20,
        "legend.fontsize": 16,
        "legend.framealpha": 1.0,
        "legend.borderaxespad": 0.2,
        "legend.labelspacing": 0.2,
        "legend.handletextpad": 0.6,
        "legend.shadow": False,
        "ytick.labelsize": 16,
        "ytick.major.size": 10,
        "ytick.major.width": 1.5,
        "ytick.direction": "inout",
        "xtick.labelsize": 16,
        "xtick.major.size": 10,
        "xtick.major.width": 1.5,
        "xtick.direction": "inout",
    }
)


plt.ion()
fig = plt.figure(figsize=(8, 6))
# Top-down view of the chords
ax0 = fig.add_subplot(111)


ax0.plot(old_sig_t, old_sig, label="original signal", color="black")

ax0.plot(
    test_recon.signals[sig].get_time(),
    test_recon.signals[sig].get_observed(),
    color="grey",
    label="filtered signal",
)


ax0.plot(
    new_sig_no_skips_t,
    new_sig_no_skips,
    color="red",
    marker="d",
    label="full time axis",
)

ax0.plot(
    new_sig_skips_t,
    new_sig_skips,
    color="green",
    marker="o",
    label="skipped some segments",
)


ax0.plot(
    new_sig_skips_dt_t, new_sig_skips_dt, color="purple", marker=">", label="dt = 20"
)


ax0.set_xlim(new_taxis[0] - 100, new_taxis[-1] + 100)
ax0.set_ylim(0.003, 0.012)
ax0.set_ylabel("voltage [V]")
ax0.set_xlabel("time [ms]")
ax0.legend()

plt.tight_layout()
