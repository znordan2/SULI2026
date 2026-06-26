# chord_physical_parameters.py
#
# This script tests to make sure that R_along_chord, psi_along_chord, etc.
# are correct.
#
# Written by Jeffrey Herfindal, July 3, 2023
#
# Updated Nov. 16, 2023 to work with the class_recon.py restructuring
#
# Results:
# 1. Fixed the R, z chord endpoints within the program since they were wrong initially.
#    Now using pre-calcualted R, phi, z values for when each chord intersects the vessel wall
#
# 2. X_ALONG_CHORD, Y_ALONG_CHORD, Z_ALONG_CHORD appear correct
# 3. PSI_N_ALONG_CHORD appears to be correct
#
# Result: Done!

import os
import sys

sys.path.insert(0, os.pardir)
import matplotlib.pyplot as plt
import numpy as np

import classes.class_recon

shot = 184840

test_recon = classes.class_recon.Recon(
    shot,
    config_file="config_general.yaml",
    runner=False,
)

test_recon._signal_data_handler()


def make_circle(r):
    t = np.arange(0, np.pi * 2.0, 0.01)
    t = t.reshape((len(t), 1))
    x = r * np.cos(t)
    y = r * np.sin(t)
    return np.hstack((x, y))


def Rphi_to_xy(r=[], phi=[]):
    x = []
    y = []
    for ii in range(2):
        x.append(r[ii] * np.sin(np.deg2rad(phi[ii])) * 1000.0)
        y.append(r[ii] * np.cos(np.deg2rad(phi[ii])) * 1000.0)
        print(f"R: {r[ii]:.2f} PHI: {phi[ii]:.2f} X: {x[ii]:.2f} Y: {y[ii]:.2f}")

    return x, y


# --- Testing a new x, y, z fitting routine

for sig in test_recon.signals:
    # --- Calculate chord parameters
    # test_recon.signals[sig]._chord_r_z_pts()
    # test_recon.signals[sig]._get_psi_n_rho_along_chord()

    """
    ____________________________________________
    Working example below, now in _chord_r_z_pts
    ____________________________________________

    phi = np.deg2rad(test_recon.signals[sig].data["PHI"])
    start, end = np.array(
        [
            test_recon.signals[sig].data["R"] * np.cos(phi),
            test_recon.signals[sig].data["R"] * np.sin(phi),
            test_recon.signals[sig].data["Z"],
        ]
    ).T
    # 3D space vector in polar (x,y,z) from optic to wall
    nl = 501
    t = np.linspace(0, 1.0, nl)
    xyz = (end - start) * t[:, None, None] + start
    X, Y, Z = xyz.T
    R = np.hypot(X, Y)
    L = np.linalg.norm(xyz - start, axis=-1).T
    test_recon.signals[sig].data["X_ALONG_CHORD"] = Y[0, :].copy()
    test_recon.signals[sig].data["Y_ALONG_CHORD"] = X[0, :].copy()
    test_recon.signals[sig].data["R_ALONG_CHORD"] = R[0, :].copy()
    test_recon.signals[sig].data["L_ALONG_CHORD"] = L[0, :].copy()
    """


inner_wall_xy = make_circle(1016.0)
outer_wall_xy = make_circle(2354.0)
xpts = np.arange(np.min(outer_wall_xy[:, 0]), np.max(outer_wall_xy[:, 0]) + 0.01, 1.0)


# --- Plot the data
plt.ion()
fig = plt.figure(figsize=(14, 10))
# Top-down view of the chords
ax0 = fig.add_subplot(221)

# Rho vs chord length
ax2 = fig.add_subplot(222)

# PSI_N vs chord length
ax1 = fig.add_subplot(223)

# R_ALONG_CHORD - R_MAG_AXIS vs chord length, similar to psi_n
ax4 = fig.add_subplot(224)


# --- Plot the vessel wall
ax0.plot(inner_wall_xy[:, 0], inner_wall_xy[:, 1], color="black")
ax0.plot(outer_wall_xy[:, 0], outer_wall_xy[:, 1], color="black")


# test_recon.time = np.array([1800])
# test_recon._setup_signals()


for sig in test_recon.signals:
    print(f"\n---{sig}---")
    x = []
    y = []
    x, y = Rphi_to_xy(
        r=test_recon.signals[sig].data["R"],
        phi=test_recon.signals[sig].data["PHI"],
    )
    ax0.plot(x, y, marker="s")
    ax0.plot(
        test_recon.signals[sig].data["X_ALONG_CHORD"] * 1000.0,
        test_recon.signals[sig].data["Y_ALONG_CHORD"] * 1000.0,
        color="black",
    )

loc_efit = np.abs(test_recon.signals_profile["EFIT"].data["TIME"] - 1800.0).argmin()
R0_MAG = test_recon.signals_profile["EFIT"].data["R_MAG_AXIS"][loc_efit]

for sig in test_recon.signals:
    ax1.plot(
        test_recon.signals[sig].data["L_ALONG_CHORD"] * 1000.0,
        test_recon.signals[sig].get_rho_along_chord(time=1800),
    )
    ax1.text(
        test_recon.signals[sig].data["L_ALONG_CHORD"][-1] * 1000.0,
        test_recon.signals[sig].get_rho_along_chord(time=1800)[-1],
        str(sig),
        ha="center",
        size=8,
    )

    ax2.plot(
        test_recon.signals[sig].data["L_ALONG_CHORD"] * 1000.0,
        test_recon.signals[sig].get_rho_along_chord(time=1800),
    )
    ax2.text(
        test_recon.signals[sig].data["L_ALONG_CHORD"][-1] * 1000.0,
        test_recon.signals[sig].get_rho_along_chord(time=1800)[-1],
        str(sig),
        ha="center",
        size=8,
    )

    ax4.plot(
        test_recon.signals[sig].data["L_ALONG_CHORD"] * 1000.0,
        np.abs(test_recon.signals[sig].data["R_ALONG_CHORD"] - R0_MAG),
    )


ax0.set_xlabel("x [mm]")
ax0.set_ylabel("y [mm]")
ax0.set_aspect(1.0)
ax0.set_ybound((0.0, 1.01 * max(xpts)))
ax0.set_xbound((1.01 * min(xpts), 1.01 * max(xpts)))

ax1.set_xlabel("l [mm]")
ax1.set_ylabel("rho")

ax2.set_xlabel("l [mm]")
ax2.set_ylabel("rho")

ax4.set_xlabel("l [mm]")
ax4.set_ylabel("R - R_MAG")
plt.tight_layout()
plt.rcParams.update(
    {
        "axes.linewidth": 1.5,
        "font.weight": "bold",
        "font.size": 20,
        "legend.fontsize": 16,
        "legend.framealpha": 0.0,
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
