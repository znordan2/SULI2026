# Uses the mock signals and preforms a reconstruction on it

# RESULT:
# 1. Works fine for flat values of Zeff, no halo contribution
#

import os
import sys

sys.path.insert(0, os.pardir)
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Button, Slider

import classes.class_recon
import mock_generators.mock_signals

shot = 184840
zeff_peak_val = 3.0
plot_before_after = False

# zeff_profile = flat or two_power
mock_sigs = mock_generators.mock_signals.create_signals(
    shot, zeff_peak_val=zeff_peak_val, zeff_profile_type="two_power"
)

recon = classes.class_recon.Recon(shot, runner=False, config_file="config_general.yaml")
recon._signal_data_handler()
recon._setup_profiles()


if plot_before_after:
    sig = "VB5"
    plt.ion()
    plt.figure()
    plt.plot(
        recon.signals[sig].get_time(),
        recon.signals[sig].get_observed(),
        color="black",
        label="original signal",
    )


for sig in recon.signals:
    recon.signals[sig].data["TIME"] = mock_sigs["TIME"].copy()
    recon.signals[sig].data["OBSERVED"] = mock_sigs["SIGNALS_INT"][sig].copy()
    recon.signals[sig].data["SIGMA"] = mock_sigs["SIGNALS_INT"][sig].copy() * 0.05

recon._setup_profiles()
recon._setup_signals()

# --- Preform the reconstruction
recon._run_recon(post_process=False)

if plot_before_after:
    plt.plot(
        mock_sigs["TIME"],
        mock_sigs["SIGNALS"][sig],
        color="green",
        label="mock signal",
    )
    plt.legend()

if True:
    # function for animation of fill_between
    def update_fill_between(fill, x, y_low, y_up, min, max):
        (paths,) = fill.get_paths()
        nx = len(x)

        y_low = np.maximum(y_low, min)
        y_low[y_low == max] = min
        y_up = np.minimum(y_up, max)

        vertices = paths.vertices.T
        vertices[:, 1 : nx + 1] = x, y_up
        vertices[:, nx + 1] = x[-1], y_up[-1]
        vertices[:, nx + 2 : -1] = x[::-1], y_low[::-1]
        vertices[:, 0] = x[0], y_up[0]
        vertices[:, -1] = x[0], y_up[0]

    # function for animation of errorbars
    def update_errorbar(err_plot, x, y, yerr):
        plotline, caplines, barlinecols = err_plot

        # Replot the data first
        plotline.set_data(x, y)

        # Find the ending points of the errorbars
        error_positions = (x, y - yerr), (x, y + yerr)

        # Update the caplines
        if len(caplines) > 0:
            for j, pos in enumerate(error_positions):
                caplines[j].set_data(pos)

        # Update the error bars
        barlinecols[0].set_segments(
            list(zip(list(zip(x, y - yerr)), list(zip(x, y + yerr))))
        )

    f, ax = plt.subplots(1, 1, figsize=(6, 6))

    ax_reg = plt.axes([0.2, 0.02, 0.65, 0.03], facecolor="y")
    slide_reg = Slider(
        ax_reg,
        "Regularisation:",
        0,
        1,
        valinit=recon.info["REGULARIZATION_LEVEL"],
        valstep=0.001,
        valfmt="%1.3f",
    )

    zeff_time = recon.get_zeff_time()
    ax_time = plt.axes([0.2, 0.07, 0.65, 0.03], facecolor="y")
    slide_time = Slider(
        ax_time,
        "Time [s]:",
        zeff_time[0],
        zeff_time[-1],
        valinit=zeff_time[0],
        valstep=1,
        valfmt="%d ms",
    )

    R = recon.recon["R_grid"]
    R_tg = recon.get_zeff_R()

    f.subplots_adjust(bottom=0.2)

    zeff_sigma = ax.fill_between(
        R,
        R * 0,
        R * 0,
        alpha=0.5,
        facecolor="tab:green",
        edgecolor="None",
        label="Local Zeff reconstruction",
    )
    (zeff_mean,) = ax.plot([], [], lw=2, c="tab:green")

    errorbar = ax.errorbar(
        0,
        0,
        0,
        capsize=4,
        c="r",
        marker="o",
        ls="none",
        label="Observed line-integrated Zeff",
    )
    (retro,) = ax.plot([], [], "bx-", label="Reconstructed line-integrated Zeff")

    ax.axhline(1, c="k")
    ax.grid(True)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    (Rsep_line,) = ax.plot([0, 0], [0, 10], ls="--", c="k")
    ax.set_xlim(R.min(), R.max())
    ax.set_ylim(0, np.nanmax(np.nanmax(recon.recon["Zeff_fit"])))
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z$_{eff}$ [-] ")

    labels = []
    for r, d, ch in zip(R_tg, R_tg * 0, recon.signals):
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

    # --- Plot the Zeff profile
    zeff_plot = ax.errorbar(
        0,
        0,
        0,
        capsize=4,
        c="black",
        marker="s",
        ls="none",
        label="Input Zeff",
    )

    f.subplots_adjust(wspace=0.3)

    title = f.suptitle("")

    def update(reg=None, time=None):
        if reg is not None:
            recon._preform_recon(reg_level=reg)

        if time is None:
            time = slide_time.val

        it = np.argmin(np.abs(zeff_time - time))
        zeff = recon.recon["Zeff_fit"][it]
        zeff_err = recon.recon["Zeff_fit_err"][it]

        update_fill_between(
            zeff_sigma, R, zeff - zeff_err, zeff + zeff_err, -np.inf, np.inf
        )
        zeff_mean.set_data(R, zeff)

        Rsep = recon.recon["Rsep"][it]
        Rsep_line.set_xdata([Rsep, Rsep])

        int_zeff_retro = (
            recon.recon["vb_data_fit"][it] - recon.recon["Zeff0VB_integ"][it]
        ) / recon.recon["Zeff1VB_integ"][it]

        retro.set_data(R_tg, int_zeff_retro)

        int_zeff = recon.get_zeff()[it]
        int_zeff_err = recon.get_zeff_err()[it]

        update_errorbar(errorbar, R_tg, int_zeff, int_zeff_err)

        # --- Update Zeff values
        loc_zeff = np.abs(mock_sigs["TIME"] - time).argmin()
        zeff_y = mock_sigs["ZEFF"][loc_zeff, :]
        zeff_x = mock_sigs["ZEFF_R"][loc_zeff, :]
        update_errorbar(zeff_plot, zeff_x, zeff_y, np.zeros(zeff_y.shape[0]))

        title.set_text(f'#{shot}  $\chi^2/nDoF$ = {recon.recon["chi2"][it]:.2f}')

        for l, z in zip(labels, int_zeff):
            l.set_y(z)

        # f.subplots().set_ylim(0, np.nanmax(np.nanmax(recon.recon["Zeff_fit"])))
        f.canvas.draw_idle()

    def update_time(time):
        update(time=time)

    def update_reg(reg):
        update(reg=reg)

    def on_key(event):
        dt = (zeff_time[-1] - zeff_time[0]) / (len(zeff_time) - 1)
        tnew = slide_time.val

        if hasattr(event, "step"):
            # scroll_event
            tnew += event.step * dt

        elif "left" == event.key:
            # key_press_event
            tnew -= dt

        elif "right" == event.key:
            tnew += dt

        tnew = np.clip(tnew, zeff_time[0], zeff_time[-1])
        slide_time.set_val(tnew)
        update(time=tnew)

    slide_reg.on_changed(update_reg)
    slide_time.on_changed(update_time)

    update(slide_reg.valinit, slide_time.valinit)

    cid = f.canvas.mpl_connect("key_press_event", on_key)
    cid_scroll = f.canvas.mpl_connect("scroll_event", on_key)

    l = ax.legend(loc="lower left", fancybox=True)
    l.set_draggable(state=True)

    axbutton = plt.axes([0.85, 0.11, 0.1, 0.05])
    save_button = Button(axbutton, "Save")
    save_button.on_clicked(recon.save_reconstructions)
    plt.show()
