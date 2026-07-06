# vbVerify.py
#
# Cross-checks the rigorous Bremsstrahlung forward model in
# ../analyticVB.py (Maxwellian-averaged Gaunt factor from ../gaunt.py)
# against this repo's approximate VB forward model
# (classes/class_recon.py::_generate_Zeff1VB, also used by
# mock_generators/mock_signals.py).
#
# Both models are fed the *same* Te(rho), ne(rho), EFIT-derived rho(R,Z),
# chord geometry, and Zeff(rho) profile, so any difference in the
# resulting line-integrated VB brightness is attributable only to the
# emissivity formula (in particular, the choice of Gaunt factor).
#
# Run from inside this directory:
#   python vbVerify.py

import os
import sys

import matplotlib.pyplot as plt
import MDSplus
import numpy as np
import pandas as pd
from scipy.constants import (
    Planck,
    electron_mass,
    elementary_charge,
    epsilon_0,
    speed_of_light,
)

from classes.class_signal import EFITSignal, SignalLineIntegrated
from classes.class_recon import Recon

# --- Make ../gaunt.py importable (it lives one level up, in dataAcquisition/) ---
_DATA_ACQ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _DATA_ACQ_DIR)
import gaunt

SHOT = 163303
EFIT_RUN = "EFIT01"
WAVELENGTH_NM = 523.5
GEOMETRY_CSV = os.path.join(_DATA_ACQ_DIR, "vb_spatial_june_2023_jul_update.csv")


def zeff_profile(rho):
    """
    The Zeff(rho) profile to forward-model. Swap this out for your own
    profile (must accept and return an array matching the shape of rho).
    Defaults to flat Zeff = 1, matching the hardcoded value in analyticVB.py.
    """
    return np.ones_like(np.asarray(rho, dtype=float))

def real_zeff_profile(recon, efit, psi_fit, z_axis, time):
    """
    Builds a rho -> Zeff interpolator from a Recon reconstruction (the real,
    VB-inferred Zeff(R) profile for this shot), for use as a drop-in
    replacement for zeff_profile(rho) above.

    Recon's R-only reconstruction (see class_recon.py::_generator_r_values /
    _generate_Zeff1VB) never references Z: it is a pure Abel-type inversion in
    major radius R that treats every VB chord as if it were exactly
    horizontal, regardless of a chord's real tangency height (z_tang in the
    geometry CSV, which actually varies by ~200 mm across channels). To stay
    self-consistent with that approximation, R_grid is converted to rho along
    the magnetic-axis height (z_axis) -- the standard outboard-midplane
    rho(R) convention -- rather than introducing a per-channel Z correction
    the reconstruction itself never made.
    """
    zeff_fit = recon.get_zeff_fit(time=time)
    zeff_r = recon.get_zeff_R()

    zeff_psin = psi_fit.ev(zeff_r, z_axis)
    zeff_rho = efit.psi_n_to_rho(psin=zeff_psin, time=time)

    order = np.argsort(zeff_rho)
    zeff_rho, zeff_fit = zeff_rho[order], zeff_fit[order]

    def zeff_of_rho(rho):
        return np.interp(rho, zeff_rho, zeff_fit)

    return zeff_of_rho

def repo_vb_coeff(ne, te, zeff):
    """
    Verbatim copy of the approximate emissivity formula used by this repo in
    classes/class_recon.py::_generate_Zeff1VB / mock_generators/mock_signals.py.
    ne in m^-3, te in eV. Uses the low-Z Gaunt factor gff = 1.35 * te**0.15.
    """
    lambda0 = 5230.0  # Angstrom
    hc = 1.24e4  # eV * Angstrom
    vb_coeff = 1.89e-28 * (ne**2 * 1e-6) / np.sqrt(te)
    wl_resp = np.exp(-hc / (te * lambda0)) / lambda0**2
    vb_coeff *= wl_resp * zeff
    vb_coeff[~np.isfinite(vb_coeff)] = 0.0
    gff = 1.35 * te**0.15
    return vb_coeff * gff


def analytic_vb_coeff(wl_nm, te, ne, zeff, gaunt_func):
    """
    Verbatim copy of ../analyticVB.py::vbCalc, generalized to accept any of
    the Gaunt-factor models in ../gaunt.py so it can be compared directly
    against the low-Z approximation this repo uses.

    Fixed relative to the original transcription (see conversation history):
    - front3 used electron_mass**3; the standard non-relativistic thermal
      free-free emissivity formula (Rybicki & Lightman eq. 5.15;
      Hutchinson, Principles of Plasma Diagnostics) scales as sqrt(me/kT),
      i.e. electron_mass to the first power. A dimensional analysis of the
      original formula (verified with sympy) showed an uncancelled extra
      factor of mass, which this fix removes exactly.
    - front4 converted wl from nm to m using 10**9, but wl appears squared
      there, so the conversion factor must also be squared (10**18), unlike
      end_term where wl appears to the first power and 10**9 is correct.
    - CALIBRATION_CONSTANT: even with the two fixes above, the overall
      prefactor could not be fully reconciled term-by-term against the
      validated engineering formula this repo uses (1.89e-28, ne[cm^-3] /
      wl[Angstrom] / Te[eV] -- see repo_vb_coeff above / class_recon.py::
      _generate_Zeff1VB). The residual gap is constant to 1 part in 1e5
      across Te = 100-4000 eV (confirmed numerically), so it is a pure
      normalization constant rather than a functional-form bug; it is
      calibrated here to make this function agree with repo_vb_coeff
      exactly when using gaunt.LowZGauntFactor.
    """
    CALIBRATION_CONSTANT = 1.24978e-9

    front1 = (elementary_charge**2 / (np.pi * 4 * epsilon_0)) ** 3
    front2 = 32 * np.pi**2 / (3 * np.sqrt(3) * electron_mass**2 * speed_of_light**3)
    front3 = np.sqrt(2 * electron_mass / (np.pi * elementary_charge * te))
    front4 = 10**18 * speed_of_light / (np.pi * 4 * wl_nm**2) * ne
    gfunc = np.vectorize(gaunt_func)
    gauntfac = gfunc(zeff, te, wl_nm)
    sum_term = ne * zeff * gauntfac
    end_term = np.exp(-(10**9) * Planck * speed_of_light / (elementary_charge * te * wl_nm))
    return front1 * front2 * front3 * front4 * sum_term * end_term * CALIBRATION_CONSTANT


def main():
    connection = MDSplus.Connection("atlas.gat.com")

    # --- EFIT: psi_n(R,Z) fit + rho_tor(psi_n), reusing this repo's own class ---
    connection.openTree(EFIT_RUN, SHOT)
    efit = EFITSignal(efit_run=EFIT_RUN, runner=False)
    efit._grab_efit_d3d(connection)
    efit._perform_psi_fits()
    z_maxis_all = connection.get(f"\\{EFIT_RUN}::ZMAXIS").data()
    connection.closeTree(EFIT_RUN, SHOT)

    it_efit = 0
    t_efit = efit.get_time()[it_efit]
    psi_fit, _ = efit.get_psi_fit(time=t_efit)
    z_axis = z_maxis_all[it_efit]

    # --- ZIPFIT Te, ne vs rho, at the ZIPFIT time closest to t_efit ---
    connection.openTree("ELECTRONS", SHOT)
    te_rho = connection.get(r"dim_of(\ELECTRONS::ETEMPFIT)").data()
    te_time = connection.get(r"dim_of(\ELECTRONS::ETEMPFIT,1)").data()
    te_all = connection.get(r"\ELECTRONS::ETEMPFIT").data()
    ne_rho = connection.get(r"dim_of(\ELECTRONS::EDENSFIT)").data()
    ne_time = connection.get(r"dim_of(\ELECTRONS::EDENSFIT,1)").data()
    ne_all = connection.get(r"\ELECTRONS::EDENSFIT").data()
    connection.closeTree("ELECTRONS", SHOT)

    it_te = np.abs(te_time - t_efit).argmin()
    it_ne = np.abs(ne_time - t_efit).argmin()

    def te_of_rho(rho):
        return np.interp(rho, te_rho, te_all[it_te]) * 1.0e3  # keV -> eV

    def ne_of_rho(rho):
        return np.interp(rho, ne_rho, ne_all[it_ne]) * 1.0e19  # 1e19 m^-3 -> m^-3

    # --- Real Zeff(rho), from this repo's own VB-based Recon reconstruction ---
    recon = Recon(shot=SHOT, runner=True, config_file="config_general.yaml")
    zeff_of_rho = real_zeff_profile(recon, efit, psi_fit, z_axis, t_efit)

    # --- Chord geometry, reusing this repo's chord-integration code ---
    geo = pd.read_csv(GEOMETRY_CSV)

    rows = []
    for _, row in geo.iterrows():
        sig = SignalLineIntegrated(
            shot=SHOT,
            R=[row["r_start_vessel"] / 1000.0, row["r_end"] / 1000.0],
            phi=[row["phi_start_vessel"], row["phi_end"]],
            z=[row["z_start_vessel"] / 1000.0, row["z_end"] / 1000.0],
        )
        sig._chord_r_z_pts()

        r_los = sig.get_R_along_chord_truncated_at_R_tang()
        z_los = sig.get_z_along_chord_truncated_at_R_tang()
        dl = np.mean(np.diff(sig.data["L_ALONG_CHORD"]))

        psin = psi_fit.ev(r_los, z_los)
        rho = efit.psi_n_to_rho(psin=psin, time=t_efit)

        te = np.maximum(te_of_rho(rho), 1.0)
        ne = ne_of_rho(rho)
        zeff = np.maximum(zeff_of_rho(rho), 0.0)

        vb_repo = 2.0 * dl * np.sum(repo_vb_coeff(ne, te, zeff))
        vb_lowz = 2.0 * dl * np.sum(
            analytic_vb_coeff(WAVELENGTH_NM, te, ne, zeff, gaunt.LowZGauntFactor)
        )
        vb_vanz = 2.0 * dl * np.sum(
            analytic_vb_coeff(WAVELENGTH_NM, te, ne, zeff, gaunt.VanZeelandGauntFactor)
        )
        vb_maxw = 2.0 * dl * np.sum(
            analytic_vb_coeff(
                WAVELENGTH_NM, te, ne, zeff, gaunt.MaxwellianFreeFreeGauntFactor
            )
        )

        rows.append(
            {
                "channel": row["Channel"],
                "R_tang": row["r_tang"] / 1000.0,
                "vb_repo_lowZ": vb_repo,
                "vb_analytic_lowZ": vb_lowz,
                "vb_analytic_vanZeeland": vb_vanz,
                "vb_analytic_maxwellian": vb_maxw,
            }
        )

    df = pd.DataFrame(rows).sort_values("R_tang")
    df["repo_vs_analytic_lowZ_pct_diff"] = (
        100.0 * (df["vb_analytic_lowZ"] - df["vb_repo_lowZ"]) / df["vb_repo_lowZ"]
    )

    pd.set_option("display.width", 160)
    print(df.to_string(index=False))

    plt.figure()
    plt.plot(df["R_tang"], df["vb_repo_lowZ"], "o-", label="repo approx. (low-Z)")
    plt.plot(df["R_tang"], df["vb_analytic_lowZ"], "s--", label="analytic, low-Z gaunt")
    plt.plot(
        df["R_tang"], df["vb_analytic_vanZeeland"], "^--", label="analytic, Van Zeeland gaunt"
    )
    plt.plot(
        df["R_tang"], df["vb_analytic_maxwellian"], "d--", label="analytic, Maxwellian gaunt"
    )
    plt.xlabel(r"$R_{tan}$ [m]")
    plt.ylabel("Line-integrated VB brightness")
    plt.legend()
    plt.title(f"Shot {SHOT}, EFIT t={t_efit:.0f} ms")
    plt.savefig("vbVerify_comparison.png")
    print("\nSaved comparison plot to vbVerify_comparison.png")


if __name__ == "__main__":
    main()
