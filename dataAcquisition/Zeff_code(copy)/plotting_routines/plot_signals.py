# plot_signals.py
# This is T. Odstril's fancy plotting routine that has a slider
# to change the time. This will plot the signals as a function of R_tang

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

    def update(time=None):
        if time is None:
            time = slide_time.val

        int_sig = []
        int_sig_err = []
        for sig in recon.signals:
            int_sig.append(recon.signals[sig].get_observed(time=time))
            int_sig_err.append(recon.signals[sig].get_sigma(time=time))

        int_sig = np.array(int_sig)
        int_sig_err = np.array(int_sig_err)

        update_errorbar(errorbar, R_tg, int_sig, int_sig_err)

        if compare_with_cer:
            _, cer_r_tg, cer_vb, cer_svb = recon.get_cer_vb_data(time=time)

            cer_vb = np.array(cer_vb)
            cer_svb = np.array(cer_svb)

            update_errorbar(errorbar_cer, cer_r_tg, cer_vb, cer_svb)

            for l, z, x in zip(cer_labels, cer_vb, cer_r_tg):
                l.set_y(z)
                l.set_x(x)

        title.set_text(f'#{recon.info["SHOT"]}')

        for l, z in zip(labels, int_sig):
            l.set_y(z)

        ax.set_ylim(0, np.nanmax(int_sig) * 1.15)

        f.canvas.draw_idle()

    def update_time(time):
        update(time=time)

    def on_key(event):
        dt = (sig_time[-1] - sig_time[0]) / (len(sig_time) - 1)
        tnew = slide_time.val

        if hasattr(event, "step"):
            # scroll_event
            tnew += event.step * dt

        elif "left" == event.key:
            # key_press_event
            tnew -= dt

        elif "right" == event.key:
            tnew += dt

        tnew = np.clip(tnew, sig_time[0], sig_time[-1])
        slide_time.set_val(tnew)
        update(time=tnew)

    f, ax = plt.subplots(1, 1, figsize=(6, 6))

    sig_time = recon.get_time()

    ax_time = plt.axes([0.2, 0.07, 0.65, 0.03], facecolor="y")
    slide_time = Slider(
        ax_time,
        "Time [s]:",
        sig_time[0],
        sig_time[-1],
        valinit=sig_time[0],
        valstep=1,
        valfmt="%d ms",
    )

    R = recon.recon["R_grid"]
    R_tg = recon.get_zeff_R()

    errorbar = ax.errorbar(
        0,
        0,
        0,
        capsize=4,
        c="r",
        marker="o",
        ls="none",
        label="Observed signal",
    )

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
    ax.set_ylim(0, 2.0e-3)
    ax.set_xlabel("R [m]")
    ax.set_ylabel("emissivity W / (sr * m2 * nm)")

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

    f.subplots_adjust(wspace=0.3, bottom=0.2)

    title = f.suptitle("")

    slide_time.on_changed(update_time)

    cid = f.canvas.mpl_connect("key_press_event", on_key)
    cid_scroll = f.canvas.mpl_connect("scroll_event", on_key)

    l = ax.legend(loc="lower left", fancybox=True)
    l.set_draggable(state=True)

    axbutton = plt.axes([0.85, 0.11, 0.1, 0.05])
    save_button = Button(axbutton, "Save")
    save_button.on_clicked(recon.save_reconstructions)
    plt.show()
