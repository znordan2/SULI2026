# class_signal.py
# Main file to hold the signal classes
#
# This file contains the bare minimum to preform Tikhonov minimizations on the data
# and is pruned from class_signal_quasi_newton.py

# TODO
# 1. Update progrm to grab chord information from the tree
# 2. Make sure that the program grabs and formats cal_g_pmt correctly after shot 197761

import os
import sys

sys.path.insert(0, "../")

import general_files.utilities as utilities
import numpy as np
import pandas as pd
import scipy.constants
import scipy.integrate
import scipy.interpolate
import scipy.signal


class Signal:
    """
    Base signal class. Contains basic definitions which several signals may call
    """

    def __init__(
        self,
        shot=0,
        observed=[],
        sigma=[],
        time=[],
        units="",
        verbose=False,
    ):
        self.data = {}
        self.data = {}
        self.data["OBSERVED"] = observed
        self.data["SIGMA"] = sigma
        self.data["TIME"] = time
        self.data["UNITS"] = units

        self.info = {}
        self.info["SHOT"] = shot
        self.info["VERBOSE"] = verbose
        self.info["ERROR_FREE"] = True

    def get_observed(self, time=None, time_range=None):
        if time is None and time_range is None:
            return self.data["OBSERVED"]
        elif time and len(self.get_time()) > 0:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["OBSERVED"][loc]
        elif time_range and len(self.get_time()) > 0:
            loc_start = np.abs(self.get_time() - time_range[0]).argmin()
            loc_end = np.abs(self.get_time() - time_range[1]).argmin()
            return self.data["OBSERVED"][loc_start:loc_end]
        else:
            return None

    def get_time(self, time_range=None):
        if time_range is None:
            return self.data["TIME"]
        elif time_range:
            loc_start = np.abs(self.data["TIME"] - time_range[0]).argmin()
            loc_end = np.abs(self.data["TIME"] - time_range[1]).argmin()
            return self.data["TIME"][loc_start:loc_end]
        else:
            return None

    def get_sigma(self, time=None, time_range=None):
        if time is None and time_range is None:
            return self.data["SIGMA"]
        elif time and len(self.get_time()) > 0:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["SIGMA"][loc]
        elif time_range and len(self.get_time()) > 0:
            loc_start = np.abs(self.get_time() - time_range[0]).argmin()
            loc_end = np.abs(self.get_time() - time_range[1]).argmin()
            return self.data["SIGMA"][loc_start:loc_end]
        else:
            return None

    def get_channel_info(self):
        if hasattr(self, "info"):
            return self.info["CHANNEL"]

    def _delete_zeros(self):
        """
        This definition will remove values from 'OBSERVED', 'SIGMA', and 'TIME' where
        the 'OBSERVED' value is equal to or less than zero
        """

        try:
            loc = self.get_observed() < 0.0
            if np.any(loc) and not np.all(loc):
                if len(self.data["OBSERVED"]) > 0:
                    self.data["OBSERVED"][loc] = 0.0
                if len(self.data["SIGMA"]) > 0:
                    self.data["SIGMA"][loc] = 1.0e-3

        except Exception as e:
            print("An error occured in Signal.delete_zeros")
            print(f"Error {e}")

    def _new_timebase(self, new_taxis=[], dt=None):
        """
        This definition will convert the taxis under self.data['TIME'] to
        match the input time axis (new_taxis).

        if dt is nt defined, it will use an average from differences between new_taxis values


        The new error is given as the the square root of the sum of the squares divided
        by the number of data points used in the average. e.g.
        f = N (x_1 + x_2 + x_3 + x_4 + ...) = a * A
        delta_f = a * delta_A
        delta_A = quadrature of the errors

        OUTPUT:
             Program replaces 'OBSERVED', 'SIGMA', 'TIME' with the downsampled data
        """

        try:
            new_axis = np.array(new_taxis)
            old_taxis = self.get_time()

            # --- Make sure that the 'OBSERVED' and 'TIME' arrays actually have values
            if len(self.get_observed()) < 1 or len(old_taxis) < 1:
                raise Exception("No data in the OBSERVED or TIME arrays!")

            if dt is None:
                dt = (new_taxis[-1] - new_taxis[0]) / (len(new_taxis) - 1)

            n_avg = int(np.ceil((old_taxis[-1] - old_taxis[0]) / dt))

            signal = self.get_observed()
            err = self.get_sigma()

            # downsample using the requested dt
            old_taxis = (
                old_taxis[: (len(signal) // n_avg) * n_avg].reshape(-1, n_avg).mean(1)
            )

            # --- Ignore conversion if the time axis has already been downsampled
            if len(old_taxis) > 1:
                # --- Find the SIGMA
                if len(err) > 0:
                    err = np.sqrt(
                        (err**2)[: (len(signal) // n_avg) * n_avg]
                        .reshape(-1, n_avg)
                        .mean(1)
                    )
                else:
                    err = (
                        signal[: (len(signal) // n_avg) * n_avg]
                        .reshape(-1, n_avg)
                        .std(1)
                    )

                signal = (
                    signal[: (len(signal) // n_avg) * n_avg].reshape(-1, n_avg).mean(1)
                )

                # --- Put the reduced arrays back into 'OBSERVED' and 'SIGMA'
                self.data["OBSERVED"] = np.interp(new_taxis, old_taxis, signal)
                self.data["SIGMA"] = np.interp(new_taxis, old_taxis, err)
                self.data["TIME"] = new_axis

        except Exception as e:
            print("An error occured in Signal.new_timebase")
            print(f"Error {e}")

    def _filter_data(self, filter_type="hamming", window_len=51, sigma_percentage=None):
        """
        The majority of the definition was taken from the scipycookbook.
        This definition will filter the VB data based on the following definitions:

        From scipy.signal ::
                window_len  :: The window length for the specific filtering scheme
                boxcar      :: A running average, default 100 data points
                hamming     :: DEFAULT
                bartlett    ::
                blackman    ::
        """

        try:
            temp_data = self.get_observed()
            # Checking to see if the data is longer than the window length
            if self.get_observed().shape[0] < window_len:
                raise Exception("The window length is greater than the data length!")

            # Checking to see if the window length is long enough
            if window_len < 3:
                raise Exception("The window length is too small!")

            # Checking to see if the window type is defined
            try:
                w = scipy.signal.get_window(filter_type, window_len)
            except ValueError:
                raise Exception("Unsupported window type")

            temp_data2 = scipy.signal.fftconvolve(temp_data, w / w.sum(), mode="same")

            temp_err = self.get_observed() - temp_data2

            temp_err2 = np.sqrt(
                scipy.signal.fftconvolve(temp_err**2, w / w.sum(), mode="same")
            )

            # Storing the filtered data, remove edge affected by boundary effects
            valid = slice((window_len - 1) // 2, -(window_len - 1) // 2)
            self.data["OBSERVED"] = temp_data2[valid]
            self.data["TIME"] = self.data["TIME"][valid]

            if sigma_percentage:
                self.data["SIGMA"] = temp_data2[valid] * sigma_percentage
            else:
                self.data["SIGMA"] = temp_err2[valid]

        except Exception as e:
            print(f"The signal couldn't be filtered due to {e}")


class SignalLineIntegrated(Signal):
    """
    Basic line integrated signal, used for VB and CER signals
    """

    def __init__(
        self,
        shot=0,
        R=[],
        phi=[],
        z=[],
        resolution=1000,
        use_pyatomdb_gaunt=False,
        verbose=False,
    ):
        super().__init__(shot=shot, verbose=verbose)

        self.data = {}
        self.data["R"] = R
        self.data["PHI"] = phi
        self.data["Z"] = z
        self.info["RESOLUTION"] = resolution
        self.info["USE_PYATOMDB_GAUNT"] = use_pyatomdb_gaunt

    # ----------------------------------------------------------------------------------------
    # ----------------
    # Def to call data
    # ----------------
    # ----------------------------------------------------------------------------------------
    def get_chord_info(self):
        self._chord_r_z_pts()

    def get_R_tang(self):
        return self.data["R_TANG"]

    def get_ne_along_chord(self, time=None):
        if time and len(self.get_time()) > 1:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["NE_ALONG_CHORD"][:, loc] * 1.0e13
        else:
            return self.data["NE_ALONG_CHORD"] * 1.0e13

    def get_te_along_chord(self, time=None):
        if time and len(self.get_time()) > 1:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["TE_ALONG_CHORD"][:, loc] * 1.0e3
        else:
            return self.data["TE_ALONG_CHORD"] * 1.0e3

    def get_R_along_chord_truncated_at_R_tang(self):
        return self.data["R_ALONG_CHORD_TRUNCATED_AT_R_TANG"]

    def get_z_along_chord_truncated_at_R_tang(self):
        return self.data["Z_ALONG_CHORD_TRUNCATED_AT_R_TANG"]

    def get_rho_along_chord(self, time=None):
        if time and len(self.get_time()) > 1:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["RHO_ALONG_CHORD"][:, loc]
        else:
            return self.data["RHO_ALONG_CHORD"]

    # ----------------------------------------------------------------------------------------
    # -----------------------
    # Def's called internally
    # -----------------------
    # ----------------------------------------------------------------------------------------
    def _chord_r_z_pts(self):
        """
        Definition to determine major R along the chord and DL integration width. This
        needs to be called prior to running get_modeled.

        General concept taken from VB_tomo.py, written by Tomas Odstrcil
        Inputs needed:
            self.data['R'] = [0.0, 0.0] in meters
            self.data['PHI'] = [0.0, 0.0] in degrees
            self.data['Z'] = [0.0, 0.0] in meters

        Outputs added in self.data:

        X_ALONG_CHORD = interpolated x values along the chord, in m
        Y_ALONG_CHORD = interpolated y values along the chord, in m
        Z_ALONG_CHORD = interpolated z values along the chord, in m
        R_ALONG_CHORD = interpolated major radius R values along the chord, in m
        L_ALONG_CHORD = the length of the chord as you progress down it, in m
        DL = spacing in L_ALONG_CHORD
        """

        try:
            phi = np.deg2rad(self.data["PHI"])
            start, end = np.array(
                [
                    self.data["R"] * np.cos(phi),
                    self.data["R"] * np.sin(phi),
                    self.data["Z"],
                ]
            ).T

            # 3D space vector in polar (x,y,z) from optic to wall
            nl = self.info["RESOLUTION"]
            t = np.linspace(0, 1.0, nl)
            xyz = (end - start) * t[:, None, None] + start
            X, Y, Z = xyz.T
            R = np.hypot(X, Y)
            L = np.linalg.norm(xyz - start, axis=-1).T
            self.data["X_ALONG_CHORD"] = Y[0, :].copy()
            self.data["Y_ALONG_CHORD"] = X[0, :].copy()
            self.data["Z_ALONG_CHORD"] = Z[0, :].copy()
            self.data["R_ALONG_CHORD"] = R[0, :].copy()
            self.data["L_ALONG_CHORD"] = L[0, :].copy()
            self.data["R_TANG"] = min(self.data["R_ALONG_CHORD"])
            self.data["Z_TANG"] = min(self.data["Z_ALONG_CHORD"])
            loc = (
                self.data["R_ALONG_CHORD"].argmin() + 1
            )  # Add one to include this point!
            self.data["R_ALONG_CHORD_TRUNCATED_AT_R_TANG"] = np.flip(
                self.data["R_ALONG_CHORD"][:loc]
            )
            self.data["Z_ALONG_CHORD_TRUNCATED_AT_R_TANG"] = np.flip(
                self.data["Z_ALONG_CHORD"][:loc]
            )

        except Exception as e:
            print("An error occured in _chord_r_z_pts", e)

    def _get_psi_n_rho_along_chord(self, efit_struc, dt_leeway=50):
        """
        Definition to convert R_along_chord and Z_along_chord to psi values. This
        definition uses the EFITSignal which must have the PSI_FITS done.

        This is an important step since the ne and Te profiles are typically calculated
        as a function of rho. Therefore once we have the ne and Te fits, we can just pass
        the rho_along_chord values to get ne and Te along each chord.

        INPUT:
            efit_struc :: The efit structure called with the EFITSignal class and
                          with the _perform_psi_fits definition called
            dt_leeway  :: Maximum amount of dt differential between the EFIT time and
                          the signal time to perform a fit. NOT IMPLIMENTED!

        OUTPUT:
             self.data['PSI_ALONG_CHORD'] = []
             self.data['RHO_ALONG_CHORD'] = []
        """

        try:
            R_LOS = self.get_R_along_chord_truncated_at_R_tang()
            Z_LOS = self.get_z_along_chord_truncated_at_R_tang()

            vb_time = self.get_time()
            # --- Make sure that the psi fits exist
            if not "PSI_FITS" in efit_struc.data:
                raise Exception(
                    "PSI_FITS not found in the EFIT structure, run"
                    + " ._perform_psi_fits on the EFIT structure"
                )

            # --- Create the empty array to fill
            self.data["PSI_N_ALONG_CHORD"] = np.zeros([len(R_LOS), len(vb_time)])
            self.data["RHO_ALONG_CHORD"] = np.zeros([len(R_LOS), len(vb_time)])

            # --- Find PSI_N_ALONG_CHORD for each time segment
            for ii, time in enumerate(vb_time):
                # --- Find closest EFIT time
                fit, dt = efit_struc.get_psi_fit(time=time)

                # --- Printing warning if the dt is greater than dt_leeway
                if dt > dt_leeway:
                    if self.info["VERBOSE"]:
                        print(
                            f"! WARNING ! There is a {dt:.1f} ms differential between the data"
                            + f' and EFIT time {time:.1f} for the {self.info["CHANNEL"]} signal in ._get_psi_n_rho_along_chord'
                        )

                self.data["PSI_N_ALONG_CHORD"][:, ii] = psin = fit.ev(R_LOS, Z_LOS)

                # --- Now find rho along chord
                self.data["RHO_ALONG_CHORD"][:, ii] = efit_struc.psi_n_to_rho(
                    psin, time
                )

        except Exception as e:
            print("An error occured in Signal.get_psi_n_along_chord")
            print(f"Error {e}")

    def _get_profile_along_chord(self, profile_struc, dt_leeway=50):
        """
        Definition uses profile_ne fits of ne vs rho and RHO_ALONG_CHORD to find
        the interpolated ne and Te values along the chord.

        INPUT:
            profile_x_struc :: The ProfileSignal structure where each time slice was fit
            dt_leeway       :: Maximum amount of dt differential between the
                               profile_x_struc fit time and the signal time in ms. The
                               program will still fit the closest value in time, but it
                               will not be happy about it and spit out a warning.

        OUTPUT:
             self.data['X_ALONG_CHORD'] = []

        """

        try:
            # --- Make sure that the psi fits exist
            if "FITS" not in profile_struc.data:
                raise Exception(
                    "FITS not found in the profile structures!, run"
                    + " ._fit_profile on the Profile structure"
                )

            # --- Make sure that the profile is either Ne, Te, or Zeff
            acceptable_profiles = ["ZEFF", "TE", "NE"]
            if profile_struc.get_profile_name() not in acceptable_profiles:
                raise Exception(
                    "{} is not an acceptable profile to call"
                    + " get_profile_along_chord with! \nPlease"
                    + " use {}".format(
                        profile_struc.get_profile_name(), acceptable_profiles
                    )
                )

            # --- Create the empty array to fill
            dict_name = profile_struc.get_profile_name() + "_ALONG_CHORD"
            # --- Set values outside of the fit to very small values
            nlos = len(self.get_R_along_chord_truncated_at_R_tang())
            self.data[dict_name] = 1e-6 + np.zeros([nlos, len(self.get_time())])

            # --- Find RHO_ALONG_CHORD for each time segment
            for ii, time in enumerate(self.get_time()):
                # --- Find closest EFIT time
                fit, dt = profile_struc.get_fit(time=time)

                # --- Printing warning if the dt is greater than dt_leeway
                if dt > dt_leeway:
                    if self.info["VERBOSE"]:
                        print(
                            "! WARNING ! There is a {:.1f} ms differential between the {} data"
                            + " and EFIT time for the {} signal in ._get_psi_n_rho_along_chord".format(
                                dt,
                                profile_struc.get_profile_name(),
                                self.get_channel_info(),
                            )
                        )

                else:
                    rho = self.get_rho_along_chord(time=time)
                    fit_x = getattr(fit["FIT"], "xi", getattr(fit["FIT"], "x"))
                    inside = (rho >= fit_x.min()) & (rho <= fit_x.max())
                    # values  outside are set to 1e-6
                    self.data[dict_name][inside, ii] = (
                        fit["FIT"](rho[inside]) * 10 ** fit["SCALE_FACTOR"]
                    )

                # --- Set negative values equal to zero
                self.data[dict_name] = np.maximum(self.data[dict_name], 1.0e-6)

        except Exception as e:
            print("An error occured in self._get_profile_along_chord")
            print(f"Error {e}")


class VBSignal(SignalLineIntegrated):
    def __init__(self, shot=0, channel=1, verbose=False):
        super().__init__(shot=shot, verbose=verbose)

        self.info["CHANNEL"] = "VB" + int(channel < 10) * "0" + str(channel)

    def _read_setup_file(self, database_location="") -> None:
        """
        Definition reads the vb_setup.xlsx file and stores each value in self.info for the
        current channel
        """

        try:
            if self.info["ERROR_FREE"]:
                # --- Define the location of the spreadsheet, if it doesn't exist
                if len(database_location) == 0:
                    parent_dir = utilities.get_parent_directory()
                    database_location = utilities.combine_paths(
                        values=[parent_dir, "calibration", "vb_setup.xlsx"]
                    )

                # --- Read the spreadsheet data
                vb_setup = pd.read_excel(database_location, sheet_name=None)

                # --- Find the correct sheet name and update the values with the values in the spreadsheet
                for val in vb_setup:
                    sheetname = None
                    try:
                        if "to" in val:
                            shots = val.split(" to ")
                            if self.info["SHOT"] > int(shots[0]) and self.info[
                                "SHOT"
                            ] < int(shots[1]):
                                sheetname = val
                                break

                    except Exception as e:
                        print(f"Could not find the sheetname in vb_setup.xlsx {e}")

                if sheetname is None:
                    raise Exception("Calibration data for this shot are not availible!")

                # --- Store the data as a dictonary for the current channel
                loc_database = np.where(
                    vb_setup[sheetname]["PMT_DESC"] == self.info["CHANNEL"]
                )[0][0]
                for key in vb_setup[sheetname]:
                    self.info[key] = vb_setup[sheetname][key][loc_database]

        except Exception as e:
            print(f"ERROR during _read_setup_file, {e}")
            self.info["ERROR_FREE"] = False

    def _read_chord_info_file(self, file_location="") -> None:
        """
        Definition reads csv and populates R_START, R_END, PHI_START, etc.
        """

        # --- Define the location of the spreadsheet, if it doesn't exist
        if len(file_location) == 0:
            parent_dir = utilities.get_parent_directory()
            vb_chord_location = utilities.combine_paths(
                values=[
                    parent_dir,
                    "calibration",
                    "spatial",
                    "vb_spatial_june_2023_jul_update.txt",
                ]
            )

        vb_chords = pd.read_csv(vb_chord_location, delimiter=",")
        loc = int(self.info["CHANNEL"][2:]) - 1

        self.data["R"] = [
            vb_chords["r_start_vessel"][loc] / 1000.0,
            vb_chords["r_end"][loc] / 1000.0,
        ]

        self.data["Z"] = [
            vb_chords["z_start_vessel"][loc] / 1000.0,
            vb_chords["z_end"][loc] / 1000.0,
        ]

        self.data["PHI"] = [
            vb_chords["phi_start_vessel"][loc],
            vb_chords["phi_end"][loc],
        ]

        self.data["Z_TANG"] = vb_chords["z_tang"][loc] / 1000.0

        self.data["R_TANG"] = vb_chords["r_tang"][loc] / 1000.0

    def _load_pmt_calibration_file(self, pmt_calib_location="") -> None:
        """
        Loads the calibration file in data_calib/

        Returns:
        cal_g :: The calibraiton file. Returns None if it failed to load
        """

        try:

            # --- Set the pmt_calib_location to the correct directory
            if len(pmt_calib_location) == 0:
                parent_dir = utilities.get_parent_directory()
                pmt_calib_folder = utilities.combine_paths(
                    values=[parent_dir, "calibration", "pmt_calibration"]
                )
                for folder in os.listdir(pmt_calib_folder):
                    # ---- Only read valid folder types xxxxxx_xxxxxx:
                    if folder[0] == "1":
                        shot_range = folder.split("_")
                        if self.info["SHOT"] >= int(shot_range[0]) and self.info[
                            "SHOT"
                        ] <= int(shot_range[1]):
                            pmt_calib_folder += "/" + folder + "/"
                            break

            cal_pmt = np.load(
                pmt_calib_folder + self.info["PMT calib filename"],
                allow_pickle=True,
            ).item()
            return cal_pmt

        except Exception as e:
            print(f"Error during _load_pmt_calibration_file, {e}")
            return None

    def _correct_offset(self, t_range=[-1300, -1000]) -> None:
        """Subtracts the offset on the signal over the input time range"""

        try:
            if self.info["ERROR_FREE"]:
                loc_s = np.abs(self.get_time() - t_range[0]).argmin()
                loc_e = np.abs(self.get_time() - t_range[1]).argmin()
                # --- Look at the data at the end of the shot, if there is no data at the start
                if abs(loc_s - loc_e) < 100:
                    raise Exception(
                        f"Specified time range of {t_range} not found, the offset has not been subtracted!"
                    )
                else:
                    self.data["OBSERVED"] -= np.mean(self.data["OBSERVED"][loc_s:loc_e])
        except Exception as e:
            print(f"ERROR during _correct_offset, {e}")
            self.info["ERROR_FREE"] = False

    def _new_calibration(self, cal_g) -> None:
        """
        Applies the new calibration technique to the data. The new calibration
        technique uses measured G_PMT values instead of interpolated values.
        Units:
        """

        try:
            if self.info["ERROR_FREE"]:
                # --- Backwards compatability, called when the pmt_calib files are manually loaded
                if "nd_fixer_mean" in cal_g:
                    cal_g["control_voltages"] = cal_g["nd_fixer_mean"][
                        "control_voltages"
                    ]
                    cal_g["g_pmt"] = cal_g["nd_fixer_mean"]["g_pmt"]

                loc_cal = np.abs(
                    self.data["CAL_CTRL"] - cal_g["control_voltages"]
                ).argmin()
                loc_sig = np.abs(
                    np.mean(self.data["PMT_CTRL"]) - cal_g["control_voltages"]
                ).argmin()

                self.data["G_CAL"] = cal_g["g_pmt"][loc_cal]
                self.data["G_SIG"] = cal_g["g_pmt"][loc_sig]

                self.data["OBSERVED"] = (
                    (self.data["PMT_VOLT"] / cal_g["g_pmt"][loc_sig])
                    * (cal_g["g_pmt"][loc_cal] / self.data["CAL_PMT"])
                    * self.data["TOT_FILT_REP"]
                    / self.data["GAIN"]
                )
        except Exception as e:
            print(f"ERROR during _new_calibration, {e}")
            self.data["OBSERVED"] = []
            self.info["ERROR_FREE"] = False

    def _old_calibration(self):
        """
        Applys the old calibration method to the signal.
        """

        def _g_tot(v_cal=0.0, coeff_array=[0.0, 0.0, 0.0, 0.0, 0.0]):
            """
            This definition will return G_tot = exp(A0 + A1 * v_cal + A2 * v_cal^2 + ...)
            where A0, A1, etc. are given in the coeff_array
            inputs:
                v_cal = calibration voltage, between 0.05 and 1.0
                coeff_array = [a0, a1, a2, a3, a4]
            """
            return np.exp(
                coeff_array[0]
                + coeff_array[1] * v_cal
                + coeff_array[2] * v_cal**2
                + coeff_array[3] * v_cal**3
                + coeff_array[4] * v_cal**4
            )

        try:
            if self.info["ERROR_FREE"]:
                print(
                    f"New calibration method failed... trying the old calibration method"
                )

                coeffs = [
                    self.data["PMT_COEFFA0"],
                    self.data["PMT_COEFFA1"],
                    self.data["PMT_COEFFA2"],
                    self.data["PMT_COEFFA3"],
                    self.data["PMT_COEFFA4"],
                ]

                cal_g_sig = _g_tot(
                    v_cal=np.mean(self.data["PMT_CTRL"]), coeff_array=coeffs
                )
                cal_g_cal = _g_tot(
                    v_cal=np.mean(self.data["CAL_CTRL"]), coeff_array=coeffs
                )

                self.data["OBSERVED"] = (
                    (self.data["PMT_VOLT"] / cal_g_sig)
                    * (cal_g_cal / self.data["CAL_PMT"])
                    * self.data["TOT_FILT_REP"]
                    / self.data["GAIN"]
                )

                print("Old calibration successfull!")

        except Exception as e:
            print(f"ERROR during _old_calibration, {e}")
            self.data["OBSERVED"] = []
            self.info["ERROR_FREE"] = False

    def grab_d3d_data(self, connection, time=None):
        """
        This definition:

        1. Grabs the VB data stored on the DIII-D tree for the given shot.
        2. Loads the chord data using self._read_chord_info_file()
        3. Calibrates the signal

        !!!!! Please note that the calibrated in the tree is bad, so we don't use it

        Populates the following values in self.data:
        TIME, OBSERVED, R, Z, PHI, R_TANG, Z_TANG,
        """

        try:
            if self.info["VERBOSE"]:
                print("* Retrieving data")

            # --- Grabbing the data
            channel = int(self.info["CHANNEL"][2:])

            # --- Time
            # All channels have the same timebase, fetch it only once!
            if time is None:
                try:
                    data_string = f".VB:TUBE{channel:02d}:PMT_VOLT"
                    self.data["TIME"] = connection.get(
                        "dim_of(" + data_string + ")"
                    ).data()
                    time = self.data["TIME"]

                except Exception:
                    print("No calibrated data available")
            else:
                self.data["TIME"] = time

            tube_name = f"TUBE{channel:02d}"
            subnodes = (
                connection.get('getnci(".VB:' + tube_name + '.", "node_name")').value
            ).astype(str)
            for ii in range(0, subnodes.shape[0]):
                subnodes[ii] = subnodes[ii].strip()

            for node in subnodes:
                try:
                    if node[:4] != "TUBE":
                        self.data[node] = connection.get(
                            ".VB:" + tube_name + ":" + node
                        ).data()
                        # --- Grab the cal_g_control voltages
                        if node == "CAL_G_PMT":
                            self.data[node] = {}
                            self.data[node]["g_pmt"] = connection.get(
                                ".VB:" + tube_name + ":" + node
                            ).data()
                            self.data[node]["control_voltages"] = connection.get(
                                "dim_of(.VB:" + tube_name + ":" + node + ")"
                            ).data()
                except:
                    pass

            # --- Add backwards compatability
            if "V_CAL" in self.data:
                self.data["CAL_PMT"] = self.data["V_CAL"]

            # if "REL_CONST" in self.data:
            #    if self.data["REL_CONST"] == 1:
            #        raise Exception(f"REL_CONST = 1, signal is bad")

            # --- Grab the chord information
            self._read_chord_info_file()

            # --- Add backwards capability
            if "CTRL_CAL" in self.data:
                self.data["CAL_CTRL"] = self.data["CTRL_CAL"]

            # --- Calibrate the signal
            try:
                # Grab already calibrated data for older shots
                # ---- Need to multiply OBSERVED values in the tree by 1e4 to convert cm-2 to m-2
                if self.info["SHOT"] < 181150:
                    temp = connection.get(f"\\VB{channel:02d}").data()
                    self.data["OBSERVED"] = temp.copy() * 1.0e4
                else:
                    self.calibrate_signal()

            except Exception as e:
                print(f"Calibration of {channel} failed due to {e}")

        except Exception as e:
            print(f"An error occured under grab_d3d_data {e}")
            self.info["ERROR_FREE"] = False

        return time

    def filter_data(self, window_len=2001) -> None:
        """Definition to used to filter the data"""

        if self.info["ERROR_FREE"]:
            if self.info["VERBOSE"]:
                print("* Filtering data")

            # --- Increase error in edge channels for a better reconstruction
            if self.info["CHANNEL"] in ["VB01", "VB02"]:
                self._filter_data(window_len=window_len, sigma_percentage=0.5)
            else:
                self._filter_data(window_len=window_len)

            if self.info["VERBOSE"]:
                print("* Correcting signal offset")
            self._correct_offset()

    def calibrate_signal(self, pmt_calib_location="") -> None:
        """
        Returns the calibrated VB signal using the old and new techniques
        Units: W / (sr * m2 * nm)? Should be W/(m2 A)
        """

        try:
            if self.info["ERROR_FREE"]:
                cal_g = None

                if self.info["VERBOSE"]:
                    print("* Calibrating the signal")

                # --- Manually calibrate every shot post 181149 ---
                if self.info["SHOT"] > 181149:

                    # --- Read the setup file for shots prior to the VB tree change
                    if self.info["SHOT"] < 197761:
                        self._read_setup_file()

                        # --- Put CAL_CTRL in self.data if the setup file was read
                        self.data["CAL_CTRL"] = self.info["CAL_CTRL"]

                        # --- Load the PMT calibration file
                        cal_g = self._load_pmt_calibration_file(
                            pmt_calib_location=pmt_calib_location
                        )
                    else:
                        cal_g = self.data["CAL_G_PMT"]

                # --- Add backwards capability
                # Shots between 181149 and 197585 might of used "VB_COEFF_I_N" instead
                # of "TOT_FILT_REP"
                if "TOT_FILT_REP" not in self.data:
                    if "VB_COEFF_I_N" in self.data:
                        self.data["TOT_FILT_REP"] = self.data["VB_COEFF_I_N"]
                    elif "FS_COEFF_I_N" in self.data:
                        self.data["TOT_FILT_REP"] = self.data["FS_COEFF_I_N"] * 1.0e4
                    elif "TOT_FILT_REP" in self.info:
                        self.data["TOT_FILT_REP"] = self.info["TOT_FILT_REP"]
                    else:
                        self.data["TOT_FILT_REP"] = None

                # --- Calculating the calibrated values
                if self.info["ERROR_FREE"]:
                    if cal_g:
                        self._new_calibration(cal_g)
                    else:
                        self._old_calibration()

        except Exception as e:
            print(f"Calibration of signal failed due to {e}")
            self.info["ERROR_FREE"] = False


class ProfileSignal(SignalLineIntegrated):
    def __init__(
        self,
        shot=0,
        runner=True,
        grab_data=False,
        profile_name="",
        data_path="",
        resolution=1000,
    ):
        super().__init__(shot=shot, resolution=resolution)

        self.info["PROFILE_NAME"] = profile_name.upper()
        acceptable_names = ["ZEFF", "NE", "TE", "ZIPFIT", "EFIT", "CUSTOM"]

        if self.info["PROFILE_NAME"] not in acceptable_names:
            print(
                "\n\n ERROR! {} is not an acceptable name the profile signal"
                + " class!".format(self.info["PROFILE_NAME"])
            )
            print("Please use one of these: ", acceptable_names)

        # --- Restore the data if the user gives a data_path, otherwise grab it from
        # the tree
        if grab_data:
            if len(data_path) > 1:
                self.info["RAW_DATA_PATH"] = data_path
                self.restore_saved_data()

            # --- Grab data from DIII-D
            else:
                print("Grabbing data from DIII-D not yet implimented!")

        if runner:
            # --- Perform fits on all of the data
            self._fit_profile()

    def get_profile_name(self):
        return self.info["PROFILE_NAME"]

    '''
    def restore_saved_data(self):
        """This definition will restore the saved data file"""

        # determine the type of file either only a p file works right now!
        # TODO: add options for saved ZIPFITS and g_files
        file_type = self.info["RAW_DATA_PATH"].split("/")[-1][0]

        if file_type.upper() == "P":
            temp_data = self._read_pfile(self.info["RAW_DATA_PATH"])

        if file_type.upper() == "Z":
            temp_data = self._read_h5(self.info["RAW_DATA_PATH"])

        for key in temp_data:
            self.data[key] = temp_data[key].copy()

        del temp_data
    '''

    def _rbf_fit(self, x, y, scale_data=True, function="multiquadric"):
        """This function will fit a profile with given x_vals and y_vals. The program will
        automatically scale down the data to have better fits. To get a fitted value
        just do: fit(x_new) * 10**scale

        OUTPUT:
            fit, scale
        """
        try:
            if scale_data:
                scale = np.log10(np.nanmax(y))
                y = y / 10**scale
            else:
                scale = 0.0

            return scipy.interpolate.Rbf(x, y, function=function), scale
        except Exception as e:
            print(f"An error occured in _rbf_fit {e}")

    def _fit_profile(self, x_vals_dict="RHO", function="linear"):
        """This function will perform a fit on the input OBSERVED profile signal for each
        time segment. By default it will use the x values from
        self.data['PSI_N'], but one can fit vs R by changing x_vals_dict = 'R'

        OUTPUT:
            self.data['FITS'][time]['FIT'] : the actual fit function, input is a new x value
            self.data['FITS'][time]['SCALE_FACTOR'] : Multiply the fit output by this value
        """

        try:
            # --- First check to see if the profiles exist
            if len(self.get_observed()) < 1:
                raise Exception(
                    'No self.data["OBSERVED"] signal found while'
                    + " trying to _fit_profile"
                )

            if len(self.data[x_vals_dict]) < 1:
                raise Exception(
                    'No self.data["{}"] signal found while'
                    + " trying to _fit_profile".format(x_vals_dict)
                )

            self.data["FITS"] = {}
            self.data["X_VAL_PARAMETER"] = x_vals_dict

            # --- Fitting the data
            data = np.atleast_2d(self.get_observed().copy())
            time = np.atleast_1d(self.get_time())
            # --- Raise an error if both of the dimensions of the data are the same, since
            # the program won't be able to determine which one is the time axis
            """
            data must be loaded such that first dimension is time. The end. 
            if data.shape == (len(time), len(time)):
                raise Exception(
                    "Time axis could not be determined in _fit_profile"
                    + " because the OBSERVED data has the same dimension in"
                    + " both axis!"
                )
            
            if len(data) != len(time):
                data = data.T
            """

            scale = 0
            for it, t in enumerate(time):
                if function == "linear":
                    fit = scipy.interpolate.interp1d(
                        self.data[x_vals_dict], data[it], assume_sorted=True
                    )
                else:
                    fit, scale = self._rbf_fit(
                        self.data[x_vals_dict], data[it], function=function
                    )

                self.data["FITS"][t] = {"FIT": fit, "SCALE_FACTOR": scale}

        except Exception as e:
            print("An error occured in ProfileSignal._fit_profile")
            print("Error {}".format(e))

    def _read_pfile(self, pfile_loc):
        """
        THIS DEFINITION IS TAKEN FROM SOLPSutils.py written by A. Sontag and B. Wilcox


        Read in the kinetic profiles from a p file to be used as inputs (successfully tested 2018/1/3)

        Returns a dictionary with a non-intuitive set of keys (units are included)

        ** Note: pfiles don't go into the SOL **
        """
        with open(pfile_loc, mode="r") as pfile:
            lines = pfile.readlines()

        profiles = {}
        nprofs = 0  # counter for total number of profiles so far
        linestart = 0  # counter for which line to start at for each profile
        nlines_tot = len(lines)

        while True:
            # Read the header line for each profile first
            lin1 = lines[linestart].split()
            npts_prof = int(lin1[0])

            xname = lin1[1]
            yname = lin1[2]
            dyname = "".join(lin1[3:])[:-1]

            # Generate and populate the profile arrays
            x = np.zeros(npts_prof)
            y = np.zeros(npts_prof)
            dy = np.zeros(npts_prof)
            for i in range(npts_prof):
                split_line = lines[linestart + i + 1].split()
                x[i] = float(split_line[0])
                y[i] = float(split_line[1])
                dy[i] = float(split_line[2][:-1])

            # profiles[xname + '_' + yname] = x  # psinorm
            profiles[xname] = x
            profiles[yname] = y
            profiles[dyname] = dy

            nprofs += 1
            linestart += 1 + npts_prof

            if linestart >= nlines_tot:
                break

        return profiles

    def _grab_zipfit_d3d(self, connection):
        """Definition to grab ZIPFIT from the DIII-D tree"""

        try:
            self.data["TE"] = connection.get("\\ELECTRONS::ETEMPFIT").data()
            self.data["TE_RHO"] = connection.get("dim_of(\\ELECTRONS::ETEMPFIT)").data()
            self.data["TE_TIME"] = connection.get(
                "dim_of(\\ELECTRONS::ETEMPFIT,1)"
            ).data()
            self.data["NE"] = connection.get("\\ELECTRONS::EDENSFIT").data()
            self.data["NE_RHO"] = connection.get("dim_of(\\ELECTRONS::EDENSFIT)").data()
            self.data["NE_TIME"] = connection.get(
                "dim_of(\\ELECTRONS::EDENSFIT,1)"
            ).data()

        except Exception as e:
            print(f"An error occured under _grab_zipfit_d3d {e}")

    def get_fit(self, time=0.0):
        """Returns the psi fit closest to the input time

        OUTPUT:
             tuple: fit, dt from input time and efit time
        """

        try:
            if len(self.get_time()) > 1:
                loc = np.abs(self.get_time() - time).argmin()
                t0 = self.get_time()[loc]
                dt = np.abs(t0 - time)
                if dt > 10:
                    if self.info["VERBOSE"]:
                        print(
                            f"*" * 20
                            + f"WARNING, dt between fit of profile and input time is greater than 10 ms"
                        )
            else:
                t0 = 0
                dt = 0

            return self.data["FITS"][t0], dt

        except Exception as e:
            print("An error occured in ReconstructionSignal.get_fit")
            print("Error {}".format(e))


class EFITSignal:
    """
    Base EFIT signal class.
    """

    def __init__(self, efit_run="EFIT01", data_path="", runner=True):
        self.info = {}
        self.info["EFIT_RUN"] = efit_run
        if len(data_path) > 1:
            self.info["RAW_DATA_PATH"] = data_path

        self.data = {}

        if runner:
            # --- Grab the data
            # -- Restore old data if the user inputs a data_path
            if len(data_path) > 1:
                self.restore_saved_data()
            # TODO, grab data from tree routine (copy from vb program)
            else:
                pass

            # --- Perform the psi_fits
            self._perform_psi_fits()

    def get_time(self):
        return self.data["TIME"]

    def get_R0(self, time=None):
        """Returns the magnetic axis at a given time"""
        if time:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["R_MAG_AXIS"][loc]

        else:
            return self.data["R_MAG_AXIS"]

    def get_qpsi(self, time=None):
        """Returns the magnetic axis at a given time"""
        if time:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["QPSI"][loc, :]
        else:
            return self.data["QPSI"]

    def get_simag(self, time=None):
        """Returns the magnetic axis at a given time"""
        if time:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["PSI_AXIS"][loc]
        else:
            return self.data["PSI_AXIS"]

    def get_sibry(self, time=None):
        """Returns the magnetic axis at a given time"""
        if time:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["PSI_BDRY"][loc]
        else:
            return self.data["PSI_BDRY"]

    def get_Bt0(self, time=None):
        """Returns the magnetic axis at a given time"""
        if time:
            loc = np.abs(self.get_time() - time).argmin()
            return self.data["BCENTR"][loc]
        else:
            return self.data["BCENTR"]

    def get_mw(self, time=None):
        """Returns the magnetic axis at a given time"""
        if time:
            loc = np.abs(self.get_time() - time).argmin()
            return int(self.data["MW"][loc])
        else:
            return self.data["MW"]

    def R_Z_to_psi(self, R=[], Z=[], time=0.0):
        """Definition used to convert given R and Z values to psi. This definition will
        find the psi fit (from _perform_psi_fits) closest to the input time and use that
        fit

        INPUT::
           R : Major radius, in meters. Can either be an array or a single value
           Z : Vertical position, in meters. Can either be an array or a single value
           time : Time during the shot to find psi values

        OUTPUT::
           PSI_N :: PSI_N values with the same dimension as the input R, Z arrays
        """

        try:
            # --- Make sure that the fits exist! Otherwise call the function
            if not "PSI_FITS" in self.data:
                print(
                    "PSI_FITS not found in the EFIT structure, attempting to perform the fits"
                )
                self._perform_psi_fits

            # --- Make sure the R and Z have the same dimensions!
            if len(R) != len(Z):
                raise Exception(
                    "Input R and Z arrays are not the same size in EFITSignal.R_Z_to_psi"
                )

            # --- Finding the closest time of the fits to the user input time
            loc = np.abs(time - self.get_time()).argmin()
            t0 = self.get_time()[loc]

            # --- Raise a warning if the dt is too large
            if np.abs(time - t0) > 100:
                print("\n!!! WARNING !!!")
                print(
                    f"Input time of {time} ms is {time - t0} away from the closest EFIT time!"
                )

            # --- Perform the fits and return the data!
            psi_n = self.data["PSI_FITS"][t0].ev(R, Z).item()

            return psi_n

        except Exception as e:
            print("\nAn error occured in ReconstructionSignal.R_Z_to_psi")
            print("Error {}".format(e))

    def psi_n_to_rho(self, psin=[], time=0.0):
        """
        Converts psi_n values to rho
        """

        loc = np.abs(self.get_time() - time).argmin()
        rhop = self.data["PSIN"] ** 0.5

        # extrapolate outside of separatrix by rho_pol
        return np.interp(
            psin, self.data["PSIN"][1:], self.data["RHO_TOR"][loc][1:] / rhop[1:]
        ) * np.sqrt(psin)

    def _grab_efit_d3d(self, connection):
        """Definition to grab EFIT from the DIII-D tree"""

        try:
            efit_quantities = {
                "TIME": "GTIME",
                "BDRY": "BDRY",
                "PSIRZ": "PSIRZ",
                "QPSI": "QPSI",
                "PSIN": "PSIN",
                "LIM": "LIM",
                "PSI_BDRY": "SSIBRY",
                "R": "R",
                "Z": "Z",
                "PSI_AXIS": "SSIMAG",
                "R_MAG_AXIS": "RMAXIS",
                "RHOVN": "RHOVN",
                "MW": "MW",
                "BCENTR": "BCENTR",
            }

            path = "\\" + self.info["EFIT_RUN"] + "::"

            for name, efit_name in efit_quantities.items():
                self.data[name] = connection.get(path + efit_name).data()

            # Normalizing the poloidal flux matrix
            self.data["PSIGRID_N"] = (
                (self.data["PSIRZ"].T - self.data["PSI_AXIS"])
                / (self.data["PSI_BDRY"] - self.data["PSI_AXIS"])
            ).T

            # Normalised toroidal flux profile
            TF = scipy.integrate.cumtrapz(
                np.abs(self.data["QPSI"]), self.data["PSIN"], initial=0, axis=1
            )
            self.data["RHO_TOR"] = np.sqrt(TF / TF[:, [-1]])

        except Exception as e:
            print(f"An error occured under _grab_efit_d3d {e}")

    '''
    def _read_h5(self, path=""):
        # This definition will read the h5 files and return them

        files = h5py.File(path, "r")
        data = {ii.upper(): np.array(file) for ii, file in files.items()}

        return data

    def restore_saved_data(self):
        """This definition will read a .h5 file containing the EFIT or ZIPFIT data"""

        try:
            temp_data = self._read_h5(path=self.info["RAW_DATA_PATH"])

            for key in temp_data:
                self.data[key] = temp_data[key].copy()

            del temp_data

        except Exception as e:
            print("Could not open {}".format(self.info["RAW_DATA_PATH"]))
            print("Error: {}".format(e))
        '''

    def _perform_psi_fits(self):
        """This definition will perform a fit to convert R, Z values to psi. It will
        save this fit for each time segment

           OUTPUT:
               self.data['PSI_FITS'][time][fit]

           Use R_Z_to_psi to convert R, Z values to psi at a given time segement
        """

        try:
            # --- Check to make sure that the values exists
            needed_vals = ["PSIGRID_N", "R", "Z"]
            for val in needed_vals:
                if val not in list(self.data):
                    raise Exception("{} not found in the EFIT!".format(val))

            # --- Loop over each time segment and perform a fit
            self.data["PSI_FITS"] = {}

            for it, time in enumerate(self.get_time()):
                self.data["PSI_FITS"][time] = scipy.interpolate.RectBivariateSpline(
                    self.data["R"],
                    self.data["Z"],
                    self.data["PSIGRID_N"][it, :, :].transpose(),
                )

        except Exception as e:
            print("\nAn error occured in ReconstructionSignal.perform_psi_fits")
            print("Error {}".format(e))

    def get_psi_fit(self, time=0.0):
        """Returns the psi fit closest to the input time

        OUTPUT:
             tuple: psi_fit, dt from input time and efit time
        """

        try:
            loc = np.abs(self.get_time() - time).argmin()
            t0 = self.get_time()[loc]
            return self.data["PSI_FITS"][t0], np.abs(t0 - time)

        except Exception as e:
            print("\nAn error occured in ReconstructionSignal.get_psi_fit")
            print(f"Error {e}")
