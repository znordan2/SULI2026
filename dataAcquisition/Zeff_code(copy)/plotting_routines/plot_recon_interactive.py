# plot_recon_interactive
# This is T. Odstril's fancy plotting routine that has a slider
# to change the time and regularization level

import matplotlib.pyplot as plt
import numpy as np
from IPython import embed
from matplotlib.widgets import Button, Slider
from plotting_routines.plot_updators import *


def plot_interactive(recon, compare_with_cer=False):
    """
    Produces a nice plot of the Zeff reconstructions with the ability
    to compare with Zeff from CER
    """

    if compare_with_cer:
        recon._fetch_cer_zeff_data()

    def update(reg=None, time=None):
        if reg is not None:
            recon._preform_recon(reg_level=reg)

        if time is None:
            time = slide_time.val

        it = np.argmin(np.abs(zeff_time - time))

        zeff = recon.get_zeff_fit(time=time)
        zeff_err = recon.get_zeff_fit_err(time=time)

        update_fill_between(
            zeff_sigma, R, zeff - zeff_err, zeff + zeff_err, -np.inf, np.inf
        )
        zeff_mean.set_data(R, zeff)

        Rsep = recon.recon["Rsep"][it]
        Rsep_line.set_xdata([Rsep, Rsep])

        # --- Reconstructed line-integrated Zeff
        int_zeff_retro = recon.get_zeff_recon_line_int(time=time)
        retro.set_data(R_tg, int_zeff_retro)

        # --- Observed line-integrated Zeff
        int_zeff = recon.get_zeff_observed(time=time)
        int_zeff_err = recon.get_zeff_observed_err(time=time)
        # Only plot values actually used in the recon
        loc = np.isfinite(int_zeff_err)
        update_errorbar(errorbar, R_tg[loc], int_zeff[loc], int_zeff_err[loc])

        if compare_with_cer:
            _, cer_r_tg, cer_zeff = recon.get_cer_data(time=time)
            cer_err = np.zeros(len(cer_zeff))

            update_errorbar(errorbar_cer, cer_r_tg, cer_zeff, cer_err)

            for l, z, x in zip(cer_labels, cer_zeff, cer_r_tg):
                l.set_y(z)
                l.set_x(x)

        title.set_text(
            f'#{recon.info["SHOT"]}  $\chi^2/nDoF$ = {recon.recon["chi2"][it]:.2f}'
        )

        for l, z in zip(labels, int_zeff):
            l.set_y(z)

        # --- Ignore Zeff from VB1 when updating plot limits
        ax.set_ylim(0, np.nanmax(int_zeff[1:]) * 1.1)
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

    if compare_with_cer:
        errorbar_cer = ax.errorbar(
            0,
            0,
            0,
            capsize=4,
            c="gold",
            marker="s",
            ls="none",
            label="CER Zeff",
        )
        cer_labels = []
        cer_num_chan = len(recon.cer_zeff.keys())
        cer_r_tg = np.zeros(cer_num_chan)
        for cer_r, cer_d, cer_ch in zip(cer_r_tg, cer_r_tg, recon.cer_zeff):
            cer_labels.append(
                ax.text(
                    cer_r,
                    cer_d,
                    cer_ch,
                    clip_on=True,
                    horizontalalignment="left",
                    verticalalignment="top",
                )
            )

    ax.axhline(1, c="k")
    ax.grid(True)
    ax.yaxis.set_major_locator(plt.MaxNLocator(5))
    (Rsep_line,) = ax.plot([0, 0], [0, 10], ls="--", c="k")
    ax.set_xlim(R.min(), R.max())
    # ax.set_ylim(0, np.nanmax(np.nanmax(recon.recon["Zeff_fit"])))
    ax.set_ylim(0, 4)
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

    f.subplots_adjust(wspace=0.3)

    title = f.suptitle("")

    slide_reg.on_changed(update_reg)
    slide_time.on_changed(update_time)

    update(slide_reg.valinit, slide_time.valinit)

    cid = f.canvas.mpl_connect("key_press_event", on_key)
    cid_scroll = f.canvas.mpl_connect("scroll_event", on_key)

    l = ax.legend(loc="upper left", fancybox=True)
    l.set_draggable(state=True)

    axbutton = plt.axes([0.85, 0.11, 0.1, 0.05])
    save_button = Button(axbutton, "Save")
    save_button.on_clicked(recon.save_reconstructions)
    plt.show()
