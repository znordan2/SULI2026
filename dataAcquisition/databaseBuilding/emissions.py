"""Chord-integrated visible bremsstrahlung (VB) brightness forward model.

Given synthetic Te(rho)/ne(rho)/Zeff(rho) profiles (e.g. sampled by
distributions.py) and a frozen reference plasma equilibrium (built once by
equilibrium_geometry.py and saved under frozen_geometry/), visibleBremsstrahlung
maps each spectroscopic sightline's line-of-sight geometry onto that
equilibrium to get local Te/ne/Zeff along the chord, then integrates the
Maxwellian-averaged bremsstrahlung emissivity (vbCalc, ported from
analyticVB.py::vbCalc) along each chord to get total brightness.
"""

import sys
from pathlib import Path
parent_dir = str(Path(__file__).resolve().parent.parent)
sys.path.append(parent_dir)
import numpy as np
from d3ddata import d3dsignal
import pandas as pd
import matplotlib.pyplot as plt
from scipy.constants import elementary_charge, epsilon_0, electron_mass,Planck, speed_of_light
from scipy.interpolate import RectBivariateSpline
import scipy.integrate 
import gaunt
import os

class visibleBremsstrahlung:
    """Computes chord-integrated VB brightness for a set of DIII-D sightlines.

    The equilibrium (R_grid, Z_grid, psin_2d, psin, rho_tor) is loaded once
    from geom_info_path and used to map every sightline's (R, Z) chord points
    to rho, so the same Te(rho)/ne(rho)/Zeff(rho) profiles can be evaluated
    along each chord without needing a live shot pull.

    Attributes:
        sight_line_df: Raw sightline geometry CSV, one row per channel.
        sight_lines_dict: Per-channel dict of unpacked geometry, chord
            sampling ('r_along_chord', 'z_along_chord', 'dl'), and mapped
            profiles ('rho_along_chord', 'Te_along_chord', 'ne_along_chord',
            'Zeff_along_chord'), keyed by channel name.
        Te, ne, Zeff, rho: The profiles (as arrays over the same rho grid)
            used to evaluate local plasma parameters along each chord.
        rho_interpolator: Callable rho_interpolator(r, z) -> rho, built by
            _make_rho_interpolator.
        vb_dict: Per-channel integrated brightness, populated by vbCalc.
        vb_total_df: All-channel brightness DataFrame, populated by
            compute_all_channels.
    """

    def __init__(self, sightline_info_path, geom_info_path, Te, ne, Zeff, rho):
        """Loads sightline geometry and a frozen equilibrium, and maps Te/ne/Zeff onto every chord.

        Args:
            sightline_info_path: Path to the sightline geometry CSV (e.g.
                vb_spatial_june_2023_jul_update.csv), one row per channel.
            geom_info_path: Path to a directory of frozen equilibrium arrays
                produced by equilibrium_geometry.py (R_grid.npy, Z_grid.npy,
                psin.npy, psin2d.npy, rho_tor.npy).
            Te: Electron temperature profile, as an array over `rho` (eV).
            ne: Electron density profile, as an array over `rho` (m^-3).
            Zeff: Effective charge, either a scalar (broadcast to a flat
                profile over `rho`) or an array/list profile over `rho`.
            rho: 1-D array of rho values that Te/ne/Zeff are defined on. Must
                match the grid used to build the Te/ne profile database (see
                distributions.py).
        """

        self.sight_line_df = pd.read_csv(sightline_info_path)
        self.sight_lines_dict = {}
        for channel in self.sight_line_df.loc[:, 'Channel'].to_list():
            self.sight_lines_dict[channel] = self._sightline_unpack(channel)
            self._coordinate_make(channel)
        self._make_rho_interpolator(geom_info_path)
        for channel in self.sight_lines_dict:
            self._map_chord_to_rho(channel)
        self.set_profiles(Te, ne, Zeff, rho)
        self.vb_dict = {}

    def _sightline_unpack(self, sl_idx):
        """Extracts one channel's geometry row into a dict, converting mm to m.

        Args:
            sl_idx: Value in the 'Channel' column identifying the sightline row.

        Returns:
            Dict of that row's fields (length fields converted from mm to m),
            plus computed 'x_start'/'y_start'/'x_end'/'y_end' Cartesian
            start/end points.
        """
        sightline_series = self.sight_line_df.loc[self.sight_line_df['Channel'] == sl_idx].iloc[0]
        sightline_dict = {}
        sightline_series_idx = sightline_series.index.to_list()
        length_names = ['r_start', 'r_start_vessel',
                        'r_end', 'z_start', 'z_start_vessel',
                          'z_end', 'z_tang', 'r_tang', 'chord_length',
                          'ellipse_a', 'ellipse_b']
        for idx in sightline_series_idx:
            if idx == 'Channel':
                continue
            sightline_dict[idx] = sightline_series[idx]
            if idx in length_names:
                sightline_dict[idx] /= 1000 #mm to m
        start_end = self._make_x_and_y_locs(*[sightline_dict[k] for k in ('r_start', 'phi_start', 'r_end', 'phi_end')])
        for n, x in zip(('x_start', 'y_start','x_end', 'y_end'), start_end):
            sightline_dict[n] = x
        return sightline_dict

    def _make_x_and_y_locs(self, rs, phis, re, phie):
        """Converts (R, phi) start/end points to Cartesian (x, y).

        Args:
            rs: Start-point major radius (m).
            phis: Start-point toroidal angle (deg).
            re: End-point major radius (m).
            phie: End-point toroidal angle (deg).

        Returns:
            (x_start, y_start, x_end, y_end) tuple.
        """
        x_start = rs * np.cos(np.deg2rad(phis))
        y_start = rs * np.sin(np.deg2rad(phis))
        x_end = re * np.cos(np.deg2rad(phie))
        y_end = re * np.sin(np.deg2rad(phie))
        return x_start, y_start, x_end, y_end

    def _coordinate_make(self, channel):
        """Discretizes a chord into 1000 points and stores (R, Z) samples and step length.

        Args:
            channel: Channel name key into self.sight_lines_dict.

        Populates the channel's dict with 'r_along_chord'/'z_along_chord'
        (major radius and height at each of 1000 evenly-spaced points along
        the chord) and 'dl' (the constant physical step length between
        consecutive points, m).
        """
        d = self.sight_lines_dict[channel]
        x_start = d['x_start']
        y_start = d['y_start']
        z_start = d['z_start_vessel']
        x_end = d['x_end']
        y_end = d['y_end']
        z_end = d['z_end']
        n = 1000
        points = np.linspace(0, 1, 1000)
        x_along_chord = x_start + points * (x_end - x_start)
        y_along_chord = y_start + points * (y_end - y_start)
        r_along_chord = np.sqrt(x_along_chord**2 + y_along_chord **2)
        z_along_chord = z_start + points * (z_end - z_start)
        dx = x_along_chord[1] - x_along_chord[0]
        dy = y_along_chord[1] - y_along_chord[0]
        dz = z_along_chord[1] - z_along_chord[0]
        dl = np.sqrt(dx**2 + dy**2 + dz**2)
        d['r_along_chord'] = r_along_chord
        d['z_along_chord'] = z_along_chord
        d['dl'] = dl

    def _make_rho_interpolator(self, geom_path):
        """Builds an (R, Z) -> rho callable from a frozen equilibrium.

        Loads R_grid/Z_grid/psin/psin2d/rho_tor saved by
        equilibrium_geometry.py and composes a 2-D psi_n(R, Z) spline with a
        1-D psin -> rho_tor interpolation, so (R, Z) points anywhere in the
        vessel can be converted to a flux-surface label.

        Args:
            geom_path: Directory containing R_grid.npy, Z_grid.npy, psin.npy,
                psin2d.npy, rho_tor.npy.

        Sets:
            self.rho_interpolator: Callable rho_interpolator(r, z) -> rho,
                vectorized over array-like r/z.
        """
        R_grid = np.load(os.path.join(geom_path, "R_grid.npy"))
        Z_grid = np.load(os.path.join(geom_path, "Z_grid.npy"))
        psin = np.load(os.path.join(geom_path, "psin.npy"))
        psin_2d = np.load(os.path.join(geom_path, 'psin2d.npy'))
        rho_tor = np.load(os.path.join(geom_path, 'rho_tor.npy'))
        psi_interp = RectBivariateSpline(Z_grid, R_grid, psin_2d)
        def rho_at(r,z):
            psin_pts = psi_interp(z,r, grid = False)
            rho = np.interp(psin_pts, psin, rho_tor)
            return np.where(psin_pts > 1.0, np.nan, rho)
            # return np.interp(psin_pts, psin, rho_tor)
        self.rho_interpolator = rho_at

    def _map_chord_to_rho(self, channel):
        """Maps a channel's chord (R, Z) points to rho, and flags which of
        them fall inside the LCFS.

        This depends only on the frozen equilibrium and the chord geometry --
        not on Te/ne/Zeff -- so it runs once from __init__ (after
        _make_rho_interpolator) rather than on every set_profiles call. In
        dataMaker.py's per-sample loop that's the difference between
        evaluating the psi_n spline once and evaluating it n_samples times;
        the spline is ~90% of what set_profiles used to cost.

        Args:
            channel: Channel name key into self.sight_lines_dict. Must
                already have 'r_along_chord'/'z_along_chord' populated (see
                _coordinate_make).

        Populates the channel's dict with 'rho_along_chord' (NaN outside the
        LCFS, left that way for diagnostics), 'inside_lcfs' (the mask vbCalc
        uses to zero out-of-plasma emission), and 'rho_lookup' (the same rho
        with NaNs replaced, so _profile_map's np.interp calls stay finite).
        """
        d = self.sight_lines_dict[channel]
        rho_along_chord = self.rho_interpolator(d['r_along_chord'], d['z_along_chord'])
        inside = np.isfinite(rho_along_chord)
        d['rho_along_chord'] = rho_along_chord
        d['inside_lcfs'] = inside
        # The substituted value is arbitrary -- these points are zeroed in
        # vbCalc before integration, so it only has to be finite (and in
        # np.interp's domain) to keep NaN out of the Gaunt-factor lookup.
        d['rho_lookup'] = np.where(inside, rho_along_chord, 1.0)

    def _profile_map(self, channel):
        """Evaluates Te/ne/Zeff along a channel's chord.

        Args:
            channel: Channel name key into self.sight_lines_dict. Must
                already have 'rho_lookup' populated (see _map_chord_to_rho).

        Populates the channel's dict with 'Te_along_chord',
        'ne_along_chord', and 'Zeff_along_chord'.
        """
        d = self.sight_lines_dict[channel]
        rho_lookup = d['rho_lookup']
        d['Te_along_chord'] = np.interp(rho_lookup, self.rho, self.Te)
        d['ne_along_chord'] = np.interp(rho_lookup, self.rho, self.ne)
        d["Zeff_along_chord"] = np.interp(rho_lookup, self.rho, self.Zeff)


    def set_profiles(self, Te, ne, Zeff, rho):
        """Updates Te/ne/Zeff/rho and re-maps them onto every chord.

        This is the cheap, repeatable half of what __init__ does: it lets
        one visibleBremsstrahlung instance (with its geometry and
        rho_interpolator already built once) be reused across many synthetic
        profile samples, by only re-running _profile_map -- the part that
        actually depends on Te/ne/Zeff/rho -- instead of rebuilding the
        sightline geometry and rho_interpolator from scratch each time.

        Args:
            Te: Electron temperature profile, as an array over `rho` (eV).
            ne: Electron density profile, as an array over `rho` (m^-3).
            Zeff: Effective charge, either a scalar (broadcast to a flat
                profile over `rho`) or an array/list profile over `rho`.
            rho: 1-D array of rho values that Te/ne/Zeff are defined on.
        """
        self.Te = Te
        self.ne = ne
        self.rho = rho
        if isinstance(Zeff, (int, float, np.integer, np.floating)):
            self.Zeff = np.array([Zeff] * len(self.rho))
        elif isinstance(Zeff, (list, np.ndarray)):
            self.Zeff = np.asarray(Zeff)
        for channel in self.sight_lines_dict.keys():
            self._profile_map(channel)

    def vbCalc(self, channel, wl=523.5,  gauntFunc=gaunt.MaxwellianFreeFreeGauntFactor):
        """
        Rigorous Bremsstrahlung forward model (Maxwellian-averaged Gaunt factor),
        ported from analyticVB.py::vbCalc, generalized to accept any of the
        Gaunt-factor models in gaunt.py.

        Fixed relative to the original transcription (see analyticVB.py history):
        - front3 uses electron_mass to the first power (not cubed), matching the
          standard non-relativistic thermal free-free emissivity formula
          (Rybicki & Lightman eq. 5.15; Hutchinson, Principles of Plasma
          Diagnostics), which scales as sqrt(me/kT).
        - front4 converts wl from nm to m (wl appears squared there, so the
          conversion factor is squared: 10**18).
        - CALIBRATION_CONSTANT is an empirical normalization (not a functional-
          form bug) that reconciles this formula against the repo's validated
          engineering formula (1.89e-28, ne[cm^-3] / wl[Angstrom] / Te[eV] --
          see Zeff_code(copy)/vbVerify.py::repo_vb_coeff /
          classes/class_recon.py::_generate_Zeff1VB), calibrated to agree with
          gaunt.LowZGauntFactor.

        Args:
            channel: Channel name key into self.sight_lines_dict. Must
                already have 'Te_along_chord'/'ne_along_chord'/
                'Zeff_along_chord'/'dl' populated (see _profile_map).
            wl: Wavelength (nm) the brightness is evaluated at.
            gauntFunc: Gaunt-factor model from gaunt.py, called as
                gauntFunc(Zeff, Te, wl).

        Returns:
            Chord-integrated brightness (total_brightness). Also stores the
            per-point emissivity as 'vb_along_chord' on the channel's dict,
            and the integrated result in self.vb_dict[channel].
        """
        CALIBRATION_CONSTANT = 1.24978e-9

        d = self.sight_lines_dict[channel]
        Te = d['Te_along_chord']
        ne = d['ne_along_chord']
        Zeff = d['Zeff_along_chord']
        dl = d['dl']

        front1 = (elementary_charge**2 / (np.pi * 4 * epsilon_0))**3
        front2 = 32 * np.pi**2 / (3 * np.sqrt(3) * electron_mass**2 * speed_of_light**3)
        front3 = np.sqrt(2 * electron_mass / (np.pi * elementary_charge * Te))
        front4 = 10**18 * speed_of_light / (np.pi * 4 * wl**2) * ne
        gauntfac = gauntFunc(Zeff, Te, wl)
        sum_term = ne * Zeff * gauntfac
        end_term = np.exp(-10**9 * Planck * speed_of_light / (elementary_charge * Te * wl))
        vb_along_chord = front1 * front2 * front3 * front4 * sum_term * end_term * CALIBRATION_CONSTANT
        vb_along_chord = np.where(d['inside_lcfs'], vb_along_chord, 0.0)

        total_brightness = np.trapz(vb_along_chord, dx=dl)
        d['vb_along_chord'] = vb_along_chord
        self.vb_dict[channel] = total_brightness
        return total_brightness

    def compute_all_channels(self, wl = 523.5, gauntFunc = gaunt.MaxwellianFreeFreeGauntFactor):
        """Runs vbCalc for every channel and assembles the results into a DataFrame.

        Args:
            wl: Wavelength (nm), forwarded to vbCalc for every channel.
            gauntFunc: Gaunt-factor model from gaunt.py, forwarded to vbCalc
                for every channel.

        Sets:
            self.vb_total_df: DataFrame with one row per channel ('channel',
                'r_tang', 'brightness').
        """
        b_list = []
        channel_list = []
        r_tang_list = []
        for channel in self.sight_lines_dict.keys():
            b = self.vbCalc(channel, wl, gauntFunc)
            b_list.append(b)
            channel_list.append(channel)
            r_tang_list.append(self.sight_lines_dict[channel]['r_tang'])
        self.vb_total_df = pd.DataFrame({'channel' : channel_list,
                                         'r_tang' : r_tang_list,
                                         'brightness' : b_list})

    def get_integrated_brightness_df(self):
        """Returns the per-channel brightness DataFrame built by compute_all_channels.

        Returns:
            self.vb_total_df. Raises AttributeError if compute_all_channels
            hasn't been called yet.
        """
        return self.vb_total_df


if __name__ == "__main__":
    sight_line_info_path = '../vb_spatial_june_2023_jul_update.csv'
    geom_info_path = 'frozen_geometry'
    Te_profiles = np.load('../../toksearch/Te_profiles_v2.npy')
    ne_profiles = np.load('../../toksearch/ne_profiles_v2.npy')
    print(Te_profiles.shape)
    Te = Te_profiles[0].flatten()
    ne = ne_profiles[0].flatten()
    rho = np.linspace(0, 1, 100)
    Zeff = 1
    test_emission = visibleBremsstrahlung(sight_line_info_path, geom_info_path, Te, ne, Zeff, rho)
    test_emission.compute_all_channels()
    df = test_emission.get_integrated_brightness_df()
    print(df)
