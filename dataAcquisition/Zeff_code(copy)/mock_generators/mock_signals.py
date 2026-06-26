# mock_signals.py
#
# This defintion will
# 1. Restore some previously saved data from a real shot
# 2. Zero out the observed signal for each data point
# 3. Find the emissivity along each chord using some Zeff profile
# 4. Add the


import os
import sys

sys.path.insert(0, os.pardir)
from collections import OrderedDict

import numpy as np
import scipy.integrate
import scipy.interpolate

import classes.class_recon


def zeff_profile(amplitude=3.0):
    """
    Creates a mock Zeff profile

    """

    def _two_power(R, a, c, b, d):
        return c * (1 - (R / a) ** b) ** d

    rho = np.linspace(0, 1.2, 100)

    zeff_ = _two_power(rho, 1.0, amplitude, 2.0, 0.5)
    zeff_[~np.isfinite(zeff_)] = 0.0

    zeff_fit = scipy.interpolate.Rbf(rho, zeff_, function="linear")

    return rho, zeff_, zeff_fit


def create_signals(shot, zeff_peak_val=1, zeff_profile_type="flat") -> dict:
    """
    Creates a mock VB signal for each channel using the specified shot
    number. It will load previously saved and trimmed data, use save_one_shot.py to do this
    """

    signals = OrderedDict()
    signals["ZEFF"] = []
    signals["ZEFF_R"] = []
    signals["SIGNALS_INT"] = {}
    signals["SIGNALS_DR"] = {}
    signals["SIGNALS_HALO"] = {}

    recon = classes.class_recon.Recon(
        shot, runner=False, config_file="config_general.yaml"
    )
    recon._signal_data_handler()  # Load the data
    recon._setup_profiles()  # Find Te, ne, profiles

    signals["TIME"] = recon.signals["VB5"].get_time().copy()
    nt = len(signals["TIME"])

    # --- Create the Zeff profile
    R_ = recon.signals_profile["EFIT"].data["R"].tolist()
    z_ = np.zeros(len(R_)).tolist()

    if zeff_profile_type.upper() == "TWO_POWER":
        rho_z, zeff, zeff_fit = zeff_profile(amplitude=zeff_peak_val)

        # --- Find R for Zeff, which is only used for plotting purposes

        for t in signals["TIME"]:
            psin_fit, _ = recon.signals_profile["EFIT"].get_psi_fit(time=t)
            psin = psin_fit.ev(R_, z_)
            rho = recon.signals_profile["EFIT"].psi_n_to_rho(psin=psin, time=t)
            signals["ZEFF_R"].append(R_)
            signals["ZEFF"].append(zeff_fit(rho))

    elif zeff_profile_type.upper() == "FLAT":
        signals["ZEFF"] = np.tile(np.zeros(len(R_)) + zeff_peak_val, (nt, len(R_)))
        signals["ZEFF_R"] = np.tile(np.array(R_.copy()), (nt, len(R_)))
        zeff_fit = np.poly1d(
            np.polyfit(signals["ZEFF_R"][0, :], signals["ZEFF"][0, :], 1)
        )

    signals["ZEFF"] = np.array(signals["ZEFF"])
    signals["ZEFF_R"] = np.array(signals["ZEFF_R"])

    recon._setup_recon()

    if True:
        # --- Find the VB coeff for each channel
        lambda0 = 5230.0
        hc = 1.24e4

        for sig in recon.signals:
            # Find the halo contribution
            r_ = recon.signals[sig].get_R_along_chord_truncated_at_R_tang()
            halo_width = 0.02  # [m] just guess
            halo = np.zeros((r_.shape[0], nt))
            Rsep = np.zeros(nt)
            for it, t in enumerate(signals["TIME"]):
                rho = recon.signals[sig].get_rho_along_chord(time=t)
                irmin = np.argmin(rho)
                Rsep[it] = np.interp(1, rho[irmin:], r_[irmin:])

                halo[r_ > Rsep[it], it] = np.exp(
                    (Rsep[it] - r_[r_ > Rsep[it]]) / halo_width
                )

            # only from lens to the tangential radius!
            ne = recon.signals[sig].get_ne_along_chord() * 1.0e6  # m^-3
            te = recon.signals[sig].get_te_along_chord()  # eV
            zeff = zeff_fit(recon.signals[sig].get_rho_along_chord())

            # --- Set negative values of Te to a small value
            te[te < 1] = 1
            zeff[zeff < 0] = 0

            vb_coeff = 1.89e-28 * (ne**2 * 1e-6) / np.sqrt(te)
            wl_resp = np.exp(-hc / (te * lambda0)) / lambda0**2
            vb_coeff *= wl_resp
            vb_coeff *= zeff
            vb_coeff[~np.isfinite(vb_coeff)] = 0.0

            gff = 1.35 * te**0.15

            vb_coeff_ = vb_coeff * gff

            # --- Add the halo contribution
            vb_coeff_ += halo * 0.001

            # ---- Save the vb_coeff for a single time slice
            signals["SIGNALS_HALO"][sig] = vb_coeff_.copy()

            # --- Double the signal since r_ only goes to R_tang
            dl = np.mean(np.diff(recon.signals[sig].data["L_ALONG_CHORD"]))
            vb_ = np.sum(vb_coeff_, axis=0) * dl * 2.0

            signals["SIGNALS_INT"][sig] = vb_.copy()

    # Method below works but does not multiply by Zeff
    if False:
        recon._setup_recon()
        lambda0 = 5230.0
        hc = 1.24e4
        Rgrid = recon.recon["R_grid"]
        use_zeff_dependent_geff = False

        num_channels = len(recon.signals.keys())
        nt = len(signals["TIME"])
        Zeff1VB_integ = np.zeros((nt, num_channels))
        Zeff0VB_integ = np.zeros((nt, num_channels))
        Zeff1VB = np.zeros((nt, num_channels, 200))

        for it, t in enumerate(signals["TIME"]):
            for ii, sig in enumerate(recon.signals):
                r_ = recon.signals[sig].get_R_along_chord_truncated_at_R_tang()

                # only from lens to the tangential radius!
                ne = recon.signals[sig].get_ne_along_chord(time=t) * 1.0e6  # m^-3
                te = recon.signals[sig].get_te_along_chord(time=t)  # eV

                # --- Set negative values of Te to a small value
                te[te < 1] = 1

                vb_coeff = 1.89e-28 * (ne**2 * 1e-6) / np.sqrt(te)
                wl_resp = np.exp(-hc / (te * lambda0)) / lambda0**2
                vb_coeff *= wl_resp

                vb_coeff[~np.isfinite(vb_coeff)] = 0.0

                if use_zeff_dependent_geff:
                    # Review of Scientific Instruments 58 (1987) 1211
                    # gff = 3.77 * Zeff**-0.0579 * (T_e / 1e3) ** 0.147

                    # M A Van Zeeland et al 2010 Plasma Phys. Control. Fusion 52 045006

                    # gff = 5.542 - (3.108 - log(T_e / 1e3)) * (0.6905 - 0.1323 / Zeff)

                    # zeff independent part of qeff
                    gff = 5.542 - (3.108 - np.log(te / 1e3)) * 0.6905
                    # qeff part inversely  proportional to zeff
                    gff0 = -(3.108 - np.log(te / 1e3)) * -0.1323
                else:
                    # basic version for low zeff plasma
                    # zeff independent part of qeff
                    gff = 1.35 * te**0.15
                    # qeff part inversely  proportional to zeff
                    gff0 = gff * 0

                vb_coeff_ = np.interp(Rgrid, r_, vb_coeff * gff)
                vb_coeff0_ = np.interp(Rgrid, r_, vb_coeff * gff0)

                Zeff1VB[it, ii] = vb_coeff_ * recon.recon["dL_R"][ii]
                Zeff0VB_integ[it, ii] = np.sum(vb_coeff0_ * recon.recon["dL_R"][ii])

        # line integrated VB signal for Zeff = 1
        Zeff1VB_integ = np.sum(Zeff1VB, 2)

        for ii, sig in enumerate(recon.signals):
            signals["SIGNALS_DR"][sig] = Zeff0VB_integ[:, ii] + Zeff1VB_integ[:, ii]

    return signals
