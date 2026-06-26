# class_recon.py
# This file contains the runner class, which will automatically perform a Zeff reconstruction
# by grabbing the signals, etc.

# Written by Jeffrey Herfindal in August 2023
# Main Zeff inversion technique written by T. Odstrcil

# TODO:
#

import os
import sys

sys.path.insert(0, "../")
import time
from collections import OrderedDict

import general_files.utilities as utilities
import MDSplus
import numpy as np
import plotting_routines.plot_recon_interactive as plot_recon_interactive
import plotting_routines.plot_signals as plot_signals
import yaml
from classes.class_signal import *
from scipy.interpolate import Rbf
from scipy.linalg import solve_banded
from scipy.stats.mstats import mquantiles

try:
    import flammkuchen as fl  # Module to save the process signals as h5 files

    _fl = True
except ImportError:
    _fl = False
    print(f"Could not import flammkuchen module, saving of signals is unsupported")

try:
    import h5py  # Module to save the process signals as h5 files

    _h5py = True
except ImportError:
    _h5py = False
    print(f"Could not import the h5py module, saving of Zeff is unsupported")


def Error(error_code, exit_upon_completion=False):
    """Base definition for exceptions in this module"""
    if exit_upon_completion:
        sys.exit(f"ERROR: {error_code}")
    else:
        print(error_code)


# -------------------------------------------------------------------------------
#  Recon class
# -------------------------------------------------------------------------------
class Recon:
    """
    Basic class which incorporates all of the reconstructions and has the ability
    to upload them to the tree, etc.

    The basic premises of this is to perform a mantle and Zeff reconstruction at every
    time step.

    INPUT VARIABLES:

         ::shot::
             - Shot number

         ::config_file::
            - The reconstruction configuration file to load. Looks in /config_files


    INPUT True/False

         ::runner::
             - True, the program will automatically perform the steps required for a Zeff recon

        ::save_to_tree::
             - Saves Zeff reconstructions to the D3D tree


    """

    def __init__(
        self,
        shot,
        config_file="",
        config_directory="",
        runner=False,
    ):
        self._load_config(config_file=config_file, config_dir=config_directory)

        self.info["SHOT"] = shot
        self.info["RUNNER"] = runner
        self.info["ERROR_FREE"] = True

        temp = os.path.dirname(os.path.realpath(__file__))
        temp = os.path.dirname(temp)
        self.info["SAVE_DATA_PATH"] = os.path.join(temp, "data")

        # --- Create dictionaries to populate
        self.signals = OrderedDict()  # Must be ordered dictionary!
        self.signals_profile = {}
        self.recon = {}

        # --- Start the timer
        overall_start_time = time.time()

        if runner:
            self._runner()

        if self.info["VERBOSE"]:
            print(
                f"\n\n--- Program completed in {time.time() - overall_start_time:.2f} seconds ---\n"
            )

    # ----------------------------------------------------------------------------------------
    # ----------------
    # Def to call data
    # ----------------
    # ----------------------------------------------------------------------------------------
    def get_time(self):
        return self.time

    def get_zeff_time(self):
        return self.recon["TIME"]

    def get_zeff(self, time=None):
        if time is None:
            return self.recon["Zeff"]
        elif time:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff"][loc]
        else:
            return None

    def get_zeff_err(self, time=None):
        if time == None:
            return self.recon["Zeff_err"]
        else:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff_err"][loc]

    def get_zeff_observed(self, time=None):
        if time == None:
            return self.recon["Zeff_observed"]
        elif time:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff_observed"][loc]
        else:
            return None

    def get_zeff_observed_err(self, time=None):
        if time == None:
            return self.recon["Zeff_observed_err"]
        elif time:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff_observed_err"][loc]
        else:
            return None

    def get_zeff_recon_line_int(self, time=None):
        if time == None:
            return self.recon["Zeff_recon_line_int"]
        elif time:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff_recon_line_int"][loc]
        else:
            return None

    def get_zeff_R(self):
        return self.recon["R_tg"]

    def get_zeff_fit(self, time=None):
        if time == None:
            return self.recon["Zeff_fit"]
        elif time:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff_fit"][loc]
        else:
            return None

    def get_zeff_fit_err(self, time=None):
        if time == None:
            return self.recon["Zeff_fit_err"]
        elif time:
            loc = np.abs(self.get_zeff_time() - time).argmin()
            return self.recon["Zeff_fit_err"][loc]
        else:
            return None

    def get_cer_data(self, time=None):
        if time is None:
            return None
        elif time:
            dt = 50.0
            cer_zeff = []
            cer_r_tg = []
            cer_key = []
            for key in self.cer_zeff:
                loc_zeff = np.abs(self.cer_zeff[key]["zeff_time"] - time).argmin()
                if (self.cer_zeff[key]["zeff_time"][loc_zeff] - time) < dt:
                    cer_zeff.append(self.cer_zeff[key]["zeff"][loc_zeff])
                    loc_r = np.abs(self.cer_zeff[key]["r_time"] - time).argmin()
                    cer_r_tg.append(self.cer_zeff[key]["r"][loc_r])
                    cer_key.append(key)
            return cer_key, cer_r_tg, cer_zeff
        else:
            return None

    def get_cer_vb_data(self, time=None):
        if time is None:
            return None
        elif time:
            dt = 50.0
            cer_vb = []
            cer_svb = []
            cer_r_tg = []
            cer_key = []
            for key in self.cer_zeff:
                loc_zeff = np.abs(self.cer_zeff[key]["zeff_time"] - time).argmin()
                if (self.cer_zeff[key]["zeff_time"][loc_zeff] - time) < dt:
                    cer_vb.append(self.cer_zeff[key]["vb"][loc_zeff])
                    cer_svb.append(self.cer_zeff[key]["svb"][loc_zeff])
                    loc_r = np.abs(self.cer_zeff[key]["r_time"] - time).argmin()
                    cer_r_tg.append(self.cer_zeff[key]["r"][loc_r])
                    cer_key.append(key)
            return cer_key, cer_r_tg, cer_vb, cer_svb
        else:
            return None

    # ----------------------------------------------------------------------------------------
    # -----------------------
    # Def's called internally
    # -----------------------
    # ----------------------------------------------------------------------------------------
    def _load_config(self, config_file="", config_dir=""):
        if len(config_file) == 0:
            config_file = "config_general.yaml"

        if len(config_dir) == 0:
            path = utilities.combine_paths(values=["config_files", config_file])
        else:
            path = utilities.combine_paths(values=[config_dir, config_file])

        # --- Open the file
        with open(path, "r") as f:
            config = yaml.safe_load(f)
        print(f"Loaded config file: {config_file}")

        self.info = config["INFO"]

    def _d3d_connection_open(self, tree="SPECTROSCOPY"):
        """
        Establishes a connection to the MDS tree at DIII-D.

        Stored under self.connection
        """
        try:
            if self.info["ERROR_FREE"]:
                # --- Close current connection, if any
                if "CONNECTION_TREE" in self.info:
                    if self.info["CONNECTION_TREE"] != None:
                        print(
                            "Attempting to close an already open connection prior to making another one"
                        )
                        self._d3d_connection_close()

                # Establishing a connection to the MDS plus server and opening the tree
                self.connection = MDSplus.Connection("atlas.gat.com")
                self.connection.openTree(tree, self.info["SHOT"])
                self.info["CONNECTION_TREE"] = tree

        except Exception as e:

            try:
                self._d3d_connection_close()
            except:
                pass
            self.info["ERROR_FREE"] = False
            Error(
                f'Could not connect to DIII-D {tree} tree for shot {self.info["SHOT"]}, error: {e}',
                exit_upon_completion=True,
            )

    def _d3d_connection_close(self, quite=False):
        """
        Closes a connection to the MDS tree at DIII-D.
        """

        try:
            # Establishing a connection to the MDS plus server and opening the tree
            self.connection.closeTree(self.info["CONNECTION_TREE"], self.info["SHOT"])

            if self.info["VERBOSE"] and not quite:
                print(
                    f'Connection to {self.info["CONNECTION_TREE"]} tree closed for shot {self.info["SHOT"]}'
                )

            self.info["CONNECTION_TREE"] = None

        except Exception as e:
            Error(
                f'Could not close the {self.info["CONNECTION_TREE"]} tree for shot {self.info["SHOT"]}, error: {e}'
            )

    def _fetch_vb_data(self, num_channels=16, filter=True):
        """
        Definition used to call the VBSignal class, grabs or restores the data, then
        puts it in self.signals['VBxx']. This will grab all of the VB channels
        """

        start_time = time.time()
        if self.info["VERBOSE"]:
            print("\n--- Fetching VB data from the tree ---")
        # --- Open the connection
        self._d3d_connection_open(tree="SPECTROSCOPY")
        vb_time = None
        for ii in range(1, num_channels + 1):
            try:
                # --- Create the signal, if it isn't already there
                ch_str = "VB" + str(ii)
                if (
                    ch_str not in self.signals
                    and ch_str not in self.info["IGNORED_CHANNELS"]
                ):
                    self.signals[ch_str] = VBSignal(
                        shot=self.info["SHOT"], channel=ii, verbose=self.info["VERBOSE"]
                    )

                    if self.info["VERBOSE"]:
                        print(f"     -- {ch_str} --")

                    vb_time = self.signals[ch_str].grab_d3d_data(
                        self.connection, vb_time
                    )

                    if self.signals[ch_str].info["ERROR_FREE"]:
                        if len(self.signals[ch_str].get_observed()) == 0:
                            if self.info["VERBOSE"]:
                                print(
                                    f"No signal detected in {ch_str}, deleting channel"
                                )
                                del self.signals[ch_str]

                        if filter:
                            self.signals[ch_str].filter_data()

                    else:
                        # --- Delete the signal if there is an error
                        del self.signals[ch_str]

            except Exception as e:
                Error(f"Could not grab data for VB Ch {ii} due to {e}")
                # --- Delete the channel
                del self.signals[ch_str]

        # --- Close the connection to the tree
        self._d3d_connection_close()

        # --- Raise an error if the program did not grab any data
        if len(self.signals.keys()) < 4:
            self.info["ERROR_FREE"] = False
            Error(
                "Could not grab VB data for more than 3 channels",
                exit_upon_completion=True,
            )

        if self.info["VERBOSE"]:
            print(f"--- VB Data loaded in {time.time() - start_time:.2f} seconds ---")

    def _fetch_cer_zeff_data(self):
        """
        Definition used to call the Zeff data from CER
        """

        # --- Only grab the data if it hasn't already been retrieved
        if not hasattr(self, "cer_zeff"):
            start_time = time.time()

            vals = ["zeff", "r", "z", "vb", "svb"]
            del_chans = []
            temp_data = {}

            if self.info["VERBOSE"]:
                print("\n--- Fetching CER Zeff data from the tree ---")
            # --- Open the connection
            self._d3d_connection_open(tree="IONS")

            # --- Get all of the tangential cer chord names
            cer_str = "CERAUTO"

            try:
                try:
                    tangential = (
                        self.connection.get(
                            'getnci("\\CER.' + cer_str + '.TANGENTIAL.*", "node_name")'
                        ).value
                    ).astype(str)
                    for ii in range(0, len(tangential)):
                        tangential[ii] = tangential[ii].strip()
                except Exception:
                    tangential = []
                    pass

                # --- Grabbing the Tangential channels
                if len(tangential) > 0:
                    for ii in range(0, len(tangential)):
                        chan_str = "t" + str(int(tangential[ii][-2:]))
                        temp_data[chan_str] = {}
                        try:
                            for val in vals:
                                try:
                                    t_ = self.connection.get(
                                        "\\IONS::"
                                        + cer_str[:4]
                                        + val.upper()
                                        + chan_str.upper()
                                    ).data()

                                    temp_data[chan_str][val] = t_.copy()

                                except Exception as e:
                                    del_chans.append(chan_str)
                                    break

                                try:
                                    temp_time = self.connection.get(
                                        "dim_of(\\IONS::"
                                        + cer_str[:4]
                                        + val
                                        + chan_str
                                        + ")"
                                    ).data()
                                    temp_data[chan_str][
                                        val + "_time"
                                    ] = temp_time.copy()
                                except Exception:
                                    break

                            # --- Grab the wavelength data
                            try:
                                st = (
                                    "CHANNEL"
                                    + "0" * (int(chan_str[1:]) < 10)
                                    + str(chan_str[1:])
                                )

                                temp_wave = self.connection.get(
                                    "\\IONS::TOP.CER.CALIBRATION.TANGENTIAL:"
                                    + st
                                    + ":WAVELENGTH"
                                ).data()

                                temp_data[chan_str]["wavelength"] = temp_wave
                            except Exception:
                                pass

                        except Exception as e:
                            print(f"An error occured {e}")

                # --- Close the connection to the tree
                self._d3d_connection_close()

                # --- Delete the channels that didn't have any data
                for chan in del_chans:
                    try:
                        del temp_data[chan]
                    except:
                        pass

                for chan in temp_data:
                    try:
                        if "vb" in temp_data[chan]:
                            for val in ["vb", "svb"]:
                                temp_data[chan][val] *= (
                                    scipy.constants.h
                                    * scipy.constants.c
                                    * 4.0
                                    * scipy.constants.pi
                                )
                                temp_data[chan][val] /= (
                                    temp_data[chan]["wavelength"] * 1.0e-10
                                )
                    except Exception:
                        print(f"Could not {chan}")

                # --- Place the dict
                self.cer_zeff = temp_data

            except Exception as e:
                print("ERROR", e)
                try:
                    self._d3d_connection_close()
                except Exception:
                    pass

            if self.info["VERBOSE"]:
                print(
                    f"--- CER Zeff data loaded in {time.time() - start_time:.2f} seconds ---"
                )

    def _fetch_profile_signal(self, profile_name="EFIT"):
        """
        Definition used to call the EFITSignal class or ZIPFIT class.
        This def will grab or restore the data and put it into self.signals_profile['X']

        INPUT:
            profile_name :: Either EFIT or ZIPFIT
        """

        start_time = time.time()
        try:
            if self.info["ERROR_FREE"]:
                profile_name = profile_name.upper()

                if profile_name not in ["EFIT", "ZIPFIT"]:
                    raise Exception(
                        f"profile_signal must be either EFIT or ZIPFIT, not {profile_name}"
                    )

                # --- Grab the data from the tree
                if self.info["VERBOSE"]:
                    if profile_name == "EFIT":
                        val = f', run {self.info["EFIT_RUN"]}'
                    else:
                        val = ""

                    print(f"\n--- Fetching {profile_name}{val} from the tree ---")

                try:
                    # --- Open the tree
                    if profile_name == "EFIT":
                        self._d3d_connection_open(tree=self.info["EFIT_RUN"])

                        temp = EFITSignal(efit_run=self.info["EFIT_RUN"], runner=False)

                        temp._grab_efit_d3d(self.connection)
                        temp._perform_psi_fits()

                    elif profile_name == "ZIPFIT":
                        self._d3d_connection_open(tree="ELECTRONS")

                        temp = ProfileSignal(
                            shot=self.info["SHOT"],
                            grab_data=False,
                            runner=False,
                            profile_name="ZIPFIT",
                        )

                        temp._grab_zipfit_d3d(self.connection)

                    # --- Close the tree
                    self._d3d_connection_close()

                    self.signals_profile[profile_name] = temp

                    if self.info["VERBOSE"]:
                        print(
                            f"--- {profile_name}{val} fetched in {time.time() - start_time:.2f} seconds ---\n"
                        )

                except Exception as e:
                    Error(
                        f'Could not grab {self.info["EFIT_RUN"]} for shot {self.info["SHOT"]}'
                    )
                    try:
                        self._d3d_connection_close()
                    except Exception:
                        pass

        except Exception as e:
            self.info["ERROR_FREE"] = False
            Error(
                f"An error occured in fetch_profile_signal: {e}",
                exit_upon_completion=True,
            )

    def _signal_data_handler(self):
        """
        This definition grabs, restores, and/or saves the signals
        for the reconstructions
        """
        try:
            # --- Restore the processed signals
            if self.info["RESTORE_PROCESSED_SIGNALS"]:
                self._restore_processed_signals()
                self._delete_unwanted_signals()
            # --- Or grab the raw data and process the signals
            else:
                self._fetch_vb_data()
                self._fetch_profile_signal(profile_name="EFIT")
                self._fetch_profile_signal(profile_name="ZIPFIT")

        except Exception as e:
            self.info["ERROR_FREE"] = False
            Error(
                f"An error occured while trying to grab the data, skipping shot {self.info['SHOT']}, error: {e}",
                exit_upon_completion=True,
            )

    def _restore_processed_signals(self, raw=False) -> None:
        """
        Definition to restore the processed signals. This module uses flammkuchen, which
        is a maintain version of deepdish to save h5 files

        set new_info to True in order to not replace the self.info parameters with the ones
        stored in the file.
        """

        try:
            t0 = time.time()
            a = "raw" if raw else "processed"
            file_name = str(self.info["SHOT"]) + "_" + "Zeff_sigs_" + a + ".h5"

            path = os.path.join(self.info["SAVE_DATA_PATH"], file_name)

            if self.info["VERBOSE"]:
                print(f"\n--- Restoring signals from {path} ---")

            try:
                temp = fl.load(path)
            except Exception as e:
                print(f"Could not load file {path}")

            # channels were loaded in alphabetical order, which was wrong!
            for i in range(1, 17):
                sig = f"VB{i}"
                if sig in temp:
                    VB = temp.pop(sig)
                    self.signals[sig] = VBSignal(shot=self.info["SHOT"], channel=i)
                    for key, val in VB.items():
                        self.signals[sig].data[key] = val

            for sig in temp:
                # --- Restore thei signals_profile
                if sig.startswith("SI"):
                    for key, val in temp[sig].items():
                        self.signals_profile[key] = val

            if self.info["VERBOSE"]:
                dt_ = time.time() - t0
                print(f"--- Signals restored in {dt_:.2f} seconds ---")

        except Exception as e:
            Error(f"Error while running restore_processed_signals: {e}")

    def _setup_profiles(self) -> None:
        """
        This definition will set up the Te and Ne profiles, it will also find the
        time axis that this program will use, since it is dependent on having Te and
        ne profiles at that time.

        This definition basically splits the ZIPFIT signal into separate Te and ne
        signal profile classes.

        *** Must run grab_zipfit prior to running this routine

        ITEMS ADDED:
            self.signals_profile['TE'] with OBSERVED, TIME, and RHO filled in
            self.signals_profile['NE'] with OBSERVED, TIME, and RHO filled in
            self.time :: The time array where the Ne and Te profiles have data
        """

        try:
            if self.info["VERBOSE"]:
                print(f"--- Setting up profile signals for reconstruction ---")

            # --- Check to see if 'ZIPFIT' is in signals profile
            if "ZIPFIT" not in self.signals_profile:
                print(
                    "Program could not find the ZIPFIT data. Make sure to run _fetch_profile_signal"
                )
                print(
                    "or put a ZIPFIT class under self.signals_profile prior to calling _setup_profiles"
                )
                raise Exception

            t0 = time.time()

            # --- Skipping putting ZIPFIT profiles in place, if the user already has
            #     the profiles in place
            if "TE" not in self.signals and "NE" not in self.signals_profile:
                # --- Making empty ne and Te profiles
                self.signals_profile["TE"] = ProfileSignal(
                    shot=self.info["SHOT"], runner=False, profile_name="TE"
                )
                self.signals_profile["NE"] = ProfileSignal(
                    shot=self.info["SHOT"], runner=False, profile_name="NE"
                )

            # --- Fill in the blank profile arrays with the values from zipfit
            for val in ["NE", "TE"]:
                self.signals_profile[val].data["OBSERVED"] = self.signals_profile[
                    "ZIPFIT"
                ].data[val]
                self.signals_profile[val].data["TIME"] = self.signals_profile[
                    "ZIPFIT"
                ].data[f"{val}_TIME"]
                self.signals_profile[val].data["RHO"] = self.signals_profile[
                    "ZIPFIT"
                ].data[f"{val}_RHO"]

            self.time = np.intersect1d(
                self.signals_profile["TE"].data["TIME"],
                self.signals_profile["NE"].data["TIME"],
            )

            # --- Perform fits on the Te and ne data
            self.signals_profile["NE"]._fit_profile()
            self.signals_profile["TE"]._fit_profile()

            if self.info["VERBOSE"]:
                print(
                    f"--- Profile signals setup in {time.time() - t0:.2f} seconds ---"
                )

        except Exception as e:
            self.info["ERROR_FREE"] = False
            Error(
                f"Error while running _setup_profiles: {e}",
                exit_upon_completion=True,
            )

    def _setup_signals(self) -> None:
        """
        This definition will go through each signal and set it up for a Zeff reconstruction

        Specifically, this definition will:
        1. Change the timebase of each signal to match self.time
        2. Delete time segments in each signal that don't have any signal
        3. Calculate psi_n and rho along the chord
        4. Calculate Te and Ne profiles along the chord
        5. Calculate how much of each chord is outside of the plasma

        Must run _fetch_profile_signal (EFIT and ZIPFIT runs), and _setup_profiles prior to running this routine

        """

        try:
            t0 = time.time()
            if self.info["VERBOSE"]:
                print(f"--- Setting up signals for reconstruction ---")

            # --- Determine if there are missing EFIT segments
            missing_segs = []

            dt = self.signals_profile["EFIT"].get_time()[:, None] - self.get_time()
            missing_segs = self.get_time()[np.abs(dt).min(0) > 10]

            if len(missing_segs) > 0:
                print(
                    f"\nWarning, the following EFIT times are missing compared to the Te and ne profile times:"
                )
                print(f"{missing_segs}")
                print(f"The closest time segment will be used")
                dt_leeway = max(np.abs(dt).min(0)) + 10
            else:
                dt_leeway = 50

            # --- Loop over each signal
            for name, sig in self.signals.items():
                # --- Delete the signal if it has no observed values
                if len(sig.get_observed()) == 0:
                    if self.info["VERBOSE"]:
                        print(f"Deleting signal {sig} since there is no VB data")
                    del self.signals[name]
                else:
                    # --- Calculate the new timebase
                    sig._new_timebase(new_taxis=self.get_time())

                    # --- Delete signals with no signal
                    sig._delete_zeros()

                    # --- Calculate R, Z along the chord
                    sig._chord_r_z_pts()

                    # --- Calculate Psi_N and Rho along the chord
                    sig._get_psi_n_rho_along_chord(
                        self.signals_profile["EFIT"], dt_leeway=dt_leeway
                    )

                    # --- Calculate Te and ne along the chord
                    sig._get_profile_along_chord(self.signals_profile["TE"])
                    sig._get_profile_along_chord(self.signals_profile["NE"])

            if self.info["VERBOSE"]:
                print(
                    f"--- Signals setup for reconstruction in {time.time() - t0 :.2f} seconds ---"
                )

        except Exception as e:
            self.info["ERROR_FREE"] = False
            Error(f"Error while running _setup_signals: {e}", exit_upon_completion=True)

    def _replace_profiles(self):
        """
        Definition used to replace existing Te and ne profiles.

        To do this:
        1) Run OMFITPROFILES, after you are done with the fit, go to the browser
           and right-click on FIT (under OUTPUTS) then Deploy as...
        2) Deploy the FIT as an x.h5 file
        3) This definition will automatically replace the existing Te and Ne profiles
           for each time segment

            You can check this by running self.plot_profiles(time=x)
        """

        try:
            t0 = time.time()

            if self.info["VERBOSE"]:
                print(
                    f'--- Replacing profile signals from {self.info["MANUAL_TE_NE_PROFILE_PATH"]} ---'
                )

            # --- Read the data
            if _h5py:
                temp = utilities.read_h5(self.info["MANUAL_TE_NE_PROFILE_PATH"])

                # --- Making empty ne and Te profiles
                self.signals_profile["TE"] = ProfileSignal(
                    shot=self.info["SHOT"], runner=False, profile_name="TE"
                )
                self.signals_profile["NE"] = ProfileSignal(
                    shot=self.info["SHOT"], runner=False, profile_name="NE"
                )

                # --- Fill in the blank profile arrays with the values from zipfit
                self.signals_profile["NE"].data["OBSERVED"] = (
                    temp["n_e"].copy() / 1.0e19
                )
                self.signals_profile["NE"].data["SIGMA"] = (
                    temp["n_e__uncertainty"].copy() / 1.0e19
                )
                self.signals_profile["NE"].data["TIME"] = temp["time"].copy()
                if "psi_n" not in temp:
                    print(
                        "WARNING! No PSI_N values in the manual Te, ne profiles, assuming psi_n = rho"
                    )
                    self.signals_profile["NE"].data["PSI_N"] = temp["rho"]
                else:
                    self.signals_profile["NE"].data["PSI_N"] = temp["psi_n"]

                self.signals_profile["TE"].data["OBSERVED"] = temp["T_e"].copy() / 1.0e3
                self.signals_profile["TE"].data["SIGMA"] = (
                    temp["T_e__uncertainty"].copy() / 1.0e3
                )
                self.signals_profile["TE"].data["TIME"] = temp["time"].copy()
                if "psi_n" not in temp:
                    self.signals_profile["TE"].data["PSI_N"] = temp["rho"]
                else:
                    self.signals_profile["TE"].data["PSI_N"] = temp["psi_n"]

                self.time = np.intersect1d(
                    self.signals_profile["TE"].data["TIME"],
                    self.signals_profile["NE"].data["TIME"],
                )

                # --- Perform fits on the Te and ne data
                self.signals_profile["NE"]._fit_profile()
                self.signals_profile["TE"]._fit_profile()

                if self.info["VERBOSE"]:
                    print(
                        "--- Profile signals restored in {:.2f} seconds ---".format(
                            time.time() - t0
                        )
                    )

            else:
                print(
                    "************** h5py module not loaded, could not replace te, ne profiles"
                )
        except Exception as e:
            Error(f"An error occured during _replace_profiles {e}")

    def _delete_unwanted_signals(self):
        """
        This routine should be called after one restores the data.
        It will eliminate CER data or other VB channels from the
        restored data if the Recon call routine says to not use
        CER data or if some VB channels are in the ignored channels list
        """

        sig_list = list(self.signals.keys())
        if len(self.info["IGNORED_CHANNELS"]) > 0:
            for signal in sig_list:
                if signal.upper() in self.info["IGNORED_CHANNELS"]:
                    if self.info["VERBOSE"]:
                        print(f"Deleting {signal} from the restored signals")
                    del self.signals[signal]

    def _nullify_signal(self, signal="", time_range=[0, 0]):
        """
        Definition increases the error to infinite over the given time range.
        The next reconstruction should then ignore that channel for that time range.
        """

        if self.info["ERROR_FREE"]:
            if signal in self.signals:
                loc_start = np.abs(
                    self.signals[signal].get_time() - time_range[0]
                ).argmin()
                loc_end = np.abs(
                    self.signals[signal].get_time() - time_range[1]
                ).argmin()

                self.signals[signal].data["SIGMA"][loc_start:loc_end] = np.inf

    def _write_to_tree(self):
        """This definition will write the calibrated data to the tree"""

        try:
            # Skip if the error_code is enabled
            if self.info["ERROR_FREE"]:

                # Setting the start time
                start_time = time.time()

                # --- Open a connection to the tree
                self._d3d_connection_open(tree="SPECTROSCOPY")

                mds_expression = 'BUILD_SIGNAL(BUILD_WITH_UNITS(BUILD_WITH_ERROR($,$),"Zeff"),*,BUILD_WITH_UNITS($,"ms"))'

                # --- Store Zeff data in the tree
                tag = "\\ZEFF"
                try:
                    self.connection.put(
                        tag,
                        mds_expression,
                        self.get_zeff(),
                        self.get_zeff_err(),
                        self.get_zeff_time(),
                    )
                except Exception:
                    print(f"Could not store Zeff data!")

                # --- Store Zeff_fit value in the tree
                tag = "\\ZEFF_FIT"
                try:
                    self.connection.put(
                        tag,
                        mds_expression,
                        self.get_zeff_fit(),
                        self.get_zeff_fit_err(),
                        self.get_zeff_time(),
                    )
                except Exception:
                    print(f"Could not store Zeff_fit data!")

                # --- Store individual channels
                for ii, sig in enumerate(self.signals):
                    try:
                        tag = f"\\ZEFF_{int(sig[2:]):02d}"

                        # Put the data in the tree
                        self.connection.put(
                            tag,
                            mds_expression,
                            self.get_zeff_observed()[:, ii],
                            self.get_zeff_observed_err()[:, ii],
                            self.get_zeff_time(),
                        )
                    except Exception:
                        print(f"Could not store data for {tag}")

                # --- Store Zeff_user value in the tree (2D reconstructed line-integrated value)
                mds_expression = 'BUILD_SIGNAL(BUILD_WITH_UNITS($,"Zeff"),*,BUILD_WITH_UNITS($,"ms"))'
                tag = "\\ZEFF_USER"
                try:
                    self.connection.put(
                        tag,
                        mds_expression,
                        self.get_zeff_recon_line_int(),
                        self.get_zeff_time(),
                    )
                except Exception:
                    print(f"Could not store Zeff_fit data!")

                # --- Store calibrated VB data in the tree, only for shots after the tree re-org
                if self.info["SHOT"] > 181149:
                    mds_expression = 'BUILD_SIGNAL(BUILD_WITH_UNITS(BUILD_WITH_ERROR($,$),"W/(m2 A)"),*,BUILD_WITH_UNITS($,"ms"))'
                    for chan_ in self.signals:
                        tag = f"\\VB{int(chan_[2:]):02d}"
                        try:
                            self.connection.put(
                                tag,
                                mds_expression,
                                self.signals[chan_].get_observed(),
                                self.signals[chan_].get_sigma(),
                                self.signals[chan_].get_time(),
                            )
                        except Exception:
                            print(f"Could not store {tag} data!")

                # --- Close the connection to the tree
                self._d3d_connection_close()

                if self.info["VERBOSE"]:
                    print(
                        f"--- Zeff Data Saved in {time.time() - start_time:.2f} seconds ---"
                    )

        except Exception as e:
            try:
                self._d3d_connection_close()
            except Exception:
                pass
            self.info["ERROR_FREE"] = False
            Error(
                "Error during write_to_tree: {e}",
                exit_upon_completion=True,
            )

    # ----------------------------------------------------------------------------------------
    # -----------------------
    # Def's used to set up the reconstructions
    # -----------------------
    # ----------------------------------------------------------------------------------------
    def _runner(self):
        print(f'\n\n--- Working on shot {self.info["SHOT"]} ---\n')

        if self.info["ERROR_FREE"]:
            # Grab or restore the data
            self._signal_data_handler()

            # --- Replace specific profiles if the user wants
            if len(self.info["MANUAL_TE_NE_PROFILE_PATH"]) > 0:
                self._replace_profiles()

            # --- Set up the profiles and signals
            self._setup_profiles()

            # --- Skip setting up signals if processed data was restored unless a new Te/ne profile
            # was added
            if (
                len(self.info["MANUAL_TE_NE_PROFILE_PATH"]) == 0
                and not self.info["RESTORE_PROCESSED_SIGNALS"]
            ):
                self._setup_signals()

            # --- Save the processed signals if the user wants
            if self.info["SAVE_PROCESSED_SIGNALS"]:
                self.save_processed_signals()

            # --- Run the reconstruction
            self._run_recon(post_process=False)

            # --- Save the signals
            if self.info["SAVE_TO_TREE"]:
                self._write_to_tree()

    def _run_recon(self, post_process=False):
        """
        Definition set's up reconstruction then runs it
        """
        if self.info["ERROR_FREE"]:
            # --- Pre-process signals to see if they are good
            self._recon_pre_process()

            # --- Setup the reconstructions
            self._setup_recon()

            # --- Figure out Zeff1VB
            self._generate_Zeff1VB()

            # --- Run the reconstructions
            self._preform_recon()

            # --- Populate the Zeff arrays from the reconstruction
            self._recon_populate_zeff()

            # --- Run a Zeff post-processing routine
            if post_process:
                self._recon_post_process()

    def _setup_recon(self):
        """
        This definition will set up the signals, etc. for Tikhonov minimization. Please note
        that the signals should be downsampled prior to calling this routine. This usually happens
        in self._setup_signals()
        """
        t0 = time.time()
        if self.info["VERBOSE"]:
            print(f"--- Setting up reconstruction ---")

        # --- Set up the time array
        time_range = self.info["RECON_TIME_RANGE"]
        loc_start = np.abs(self.time - time_range[0]).argmin()
        loc_end = np.abs(self.time - time_range[1]).argmin()
        self.recon["TIME"] = self.time[loc_start:loc_end]

        # -- Populate VB, VB_err arrays
        self._generator_sig_arrays()

        # --- Populate R_tang array, make R_grid, R_edge, and dL_R matrix
        self._generator_r_values()

        # --- Create the blank arrays required for the inversion
        self._generate_blank_arrays()

        if self.info["VERBOSE"]:
            print(f"--- Reconstruction setup in {time.time() - t0:.2f} seconds ---")

    def _preform_recon(self, reg_level=None):
        """
        This definition calls the reconstruction
        """

        t0 = time.time()
        if reg_level is None:
            reg_level = self.info["REGULARIZATION_LEVEL"]

        if self.info["VERBOSE"]:
            print(f"--- Starting inversions ---")

        # regularization band matrix
        D = np.ones((2, self.nr))
        D[1, :] *= -1
        # add small bias towards zero
        D[1, -1] = 1e-10
        DT = D[::-1].copy()

        # remove halo contribution
        if self.info.get("HALO_CORRECTION", True):
            # add one last point for regularisation of halo function
            # MANTLE regularization level, 1e-4
            D = np.r_[D.T, [[0, 1e-6]]].T
            DT = D[::-1].copy()
            DT[1, -2] = 0

        for it, t_ in enumerate(self.recon["TIME"]):
            try:
                Zeff1VB = self.recon["Zeff1VB"][it]

                # prepare one time-slice
                d_err = self.recon["VB_err"][it]
                T = Zeff1VB / self.recon["VB_err"][it, :, None]
                d = (
                    self.recon["VB"][it] - self.recon["Zeff0VB_integ"][it]
                ) / self.recon["VB_err"][it]

                # solve Tikhonov regularization
                H = solve_banded((1, 0), DT, T.T).T
                U, S, V = np.linalg.svd(H, full_matrices=False)
                V = solve_banded((0, 1), D, V.T)

                # get projection
                p = np.dot(U.T, d)

                # filtering factor
                g0 = mquantiles(S**2, reg_level)
                w = 1.0 / (1.0 + g0 / S**2)

                # solution
                fit = np.dot(w * p / S, V.T)
                self.recon["Zeff_fit"][it] = fit[: self.nr]

                resid = np.dot(T, fit) - d
                # estimate chi2 only from channels inside of plasma
                resid = resid[self.recon["R_tg"] < self.recon["Rsep"][it] - 0.05]

                self.recon["chi2"][it] = np.sum(resid**2) / len(resid)

                # uncertainty in density and Te is not included!!
                err = np.linalg.norm(w / S * V, axis=1)
                err *= max(1, np.sqrt(self.recon["chi2"][it]))

                self.recon["Zeff_fit_err"][it] = err[: self.nr]
                self.recon["vb_data_fit"][it] = (
                    np.dot(Zeff1VB, fit) + self.recon["Zeff0VB_integ"][it]
                )

            except Exception as e:
                Error(f"An error occured reconstructing time step {t_}, {e}")

        if self.info["VERBOSE"]:
            print(f"--- Inversions done in {time.time() - t0:.2f} seconds ---")

    # ----------------------------------------------------------------------------------------
    # -----------------------
    # Def's used to generate parameters for the minimization routine(s)
    # -----------------------
    # ----------------------------------------------------------------------------------------
    def _generator_sig_arrays(self):
        """
        Populates self.recon['VB'] and self.recon['VB_err']
        """
        try:
            self.recon["VB"] = np.zeros((len(self.recon["TIME"]), len(self.signals)))
            self.recon["VB_err"] = np.zeros(
                (len(self.recon["TIME"]), len(self.signals))
            )

            for ich, (name, sig) in enumerate(self.signals.items()):
                # why is sig.get_time() different from self.recon["TIME"]? It should be the same.
                self.recon["VB"][:, ich] = np.interp(
                    self.recon["TIME"], sig.get_time(), sig.get_observed()
                )
                self.recon["VB_err"][:, ich] = np.interp(
                    self.recon["TIME"], sig.get_time(), sig.get_sigma()
                )
        except Exception as e:
            Error(f"An error occured in _generator_sig_arrays {e}")
            self.info["ERROR_FREE"] = False

    def _generator_r_values(self):
        """
        This definition finds R_tang, R_edge, R_grid, and dL_R arrays
        """
        try:
            self.recon["R_tg"] = []
            r_limits = [1000.0, 0]
            for sig in self.signals:
                if sig[:3] not in ["DER", "UNI"]:
                    self.recon["R_tg"].append(self.signals[sig].get_R_tang())

                    r_limits[0] = min(r_limits[0], self.recon["R_tg"][-1])
                    r_limits[1] = max(r_limits[1], self.signals[sig].data["R"][0])

            self.recon["R_tg"] = np.array(self.recon["R_tg"])

            # --- Decrease the minimum value by a bit for a better reconstruction
            r_limits[0] -= 0.05

            # get radial coordinate for reconstruction
            self.nr = 200
            R_edge = np.linspace(r_limits[0], r_limits[1], self.nr + 1)
            self.recon["R_grid"] = (R_edge[1:] + R_edge[:-1]) / 2

            # assuming that all LOS are horizontal
            self.recon["dL_R"] = 2 * (
                np.sqrt(
                    np.maximum((R_edge[1:]) ** 2 - self.recon["R_tg"][:, None] ** 2, 0)
                )
                - np.sqrt(
                    np.maximum(R_edge[:-1] ** 2 - self.recon["R_tg"][:, None] ** 2, 0)
                )
            )

        except Exception as e:
            Error(f"An error occured in _generator_r_values {e}")
            self.info["ERROR_FREE"] = False

    def _generate_blank_arrays(self):
        """
        Generates blank arrays needed for the reconstruction
        """
        try:
            num_channels = self.recon["VB"].shape[1]
            nt = len(self.recon["TIME"])
            # initialise arrays with results
            self.recon["Zeff_fit"] = np.zeros((nt, self.nr))
            self.recon["Zeff_fit_err"] = np.zeros((nt, self.nr))
            self.recon["VB_fit"] = np.zeros((nt, self.nr))
            self.recon["rho_grid"] = np.zeros(self.nr)
            self.recon["vb_data_fit"] = np.zeros((nt, num_channels))
            self.recon["chi2"] = np.zeros(nt)
            self.recon["Zeff1VB_integ"] = np.zeros((nt, num_channels))
            self.recon["Zeff0VB_integ"] = np.zeros((nt, num_channels))
            self.recon["Rsep"] = np.zeros(nt)

            num_channels = self.recon["VB"].shape[1]
            self.recon["Zeff1VB"] = np.zeros((nt, num_channels, self.nr))

        except Exception as e:
            Error(f"An error occured in _generate_blank_arrays {e}")
            self.info["ERROR_FREE"] = False

    def _generate_Zeff1VB(self, use_zeff_dependent_geff=False):
        """
        Creates Zeff1VB at one time slice using all of the channels
        #it returns the measured VB signal normalised by VB calculated assuming Zeff = 1
        """

        try:
            lambda0 = 5230.0
            hc = 1.24e4
            Rgrid = self.recon["R_grid"]

            for it, t in enumerate(self.get_zeff_time()):
                for ii, sig in enumerate(self.signals):
                    r_ = self.signals[sig].get_R_along_chord_truncated_at_R_tang()

                    # only from lens to the tangential radius!
                    ne = self.signals[sig].get_ne_along_chord(time=t) * 1.0e6  # m^-3
                    te = self.signals[sig].get_te_along_chord(time=t)  # eV

                    # --- Set negative values of Te to a small value
                    te[te < 1] = 1

                    # Units: W / (m3 A)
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

                    self.recon["Zeff1VB"][it, ii] = vb_coeff_ * self.recon["dL_R"][ii]
                    self.recon["Zeff0VB_integ"][it, ii] = np.sum(
                        vb_coeff0_ * self.recon["dL_R"][ii]
                    )

                # need  an estimate of rho near separatrix.
                rho = self.signals[sig].get_rho_along_chord(time=t)
                irmin = np.argmin(rho)
                self.recon["Rsep"][it] = np.interp(1, rho[irmin:], r_[irmin:])

            # line integrated VB signal for Zeff = 1
            self.recon["Zeff1VB_integ"] = np.sum(self.recon["Zeff1VB"], 2)

            # remove halo contribution
            if self.info.get("HALO_CORRECTION", True):
                Rsep = self.recon["Rsep"]
                integ_halo = np.zeros((len(Rsep), len(self.signals)))

                halo_width = 0.02  # [m] just guess
                # rho grid is generated by _generate_Zeff1VB for every timeslice
                # rho_grid = self.recon["rho_grid"]
                for it, t in enumerate(self.get_zeff_time()):
                    # assume exponential decay shape of halo outside of separatrix
                    halo = np.zeros_like(Rgrid)
                    halo[Rgrid > Rsep[it]] = np.exp(
                        (Rsep[it] - Rgrid[Rgrid > Rsep[it]]) / halo_width
                    )

                    dL_R_halo = np.dot(halo, self.recon["dL_R"].T)
                    # multiply by Zeff1VB.mean() for better normalisation
                    # (everything will have the same order of magnitude)
                    integ_halo[it] = dL_R_halo * self.recon["Zeff1VB"][it].mean()

                # add halo as the last radial gridd point of the reconstruction
                self.recon["Zeff1VB"] = np.dstack(
                    (self.recon["Zeff1VB"], integ_halo[:, :, None])
                )

        except Exception as e:
            Error(f"An error occured in _generate_Zeff1VB {e}")
            self.info["ERROR_FREE"] = False

    # ----------------------------------------------------------------------------------------
    # ----------------------
    # Def's to process data after reconstructions
    # ----------------------
    # ----------------------------------------------------------------------------------------
    def _recon_pre_process(self):
        """
        Definition determines if signals are bad or railing.
        It will delete bad signals
        It will set the sigma to np.inf for the railing portion of signals
        """

        # --- Find signals that are bad the whole shot
        self._bad_whole_shot(ignore_signals=["VB1", "VB2"])

        # --- Find signals that go to zero sometime during the shot
        values = self._find_zero_segments(
            ignore_sigs=["VB1", "VB2"] + self.info["IGNORED_CHANNELS"]
        )
        if len(values.keys()) > 0:
            for key in values:
                self._nullify_signal(signal=key, time_range=values[key])

    def _recon_post_process(self, eliminate_outliers=True):
        """
        Definition can eliminate outliers
        """
        # --- Improve the reconstruction by eliminating outliers
        if eliminate_outliers:
            print(
                f"\n* Improving reconstruction by eliminating channels with high error *"
            )
            count = 0
            run_loop = True
            while True:
                run_loop = self._find_high_error_chans()
                if run_loop:
                    # post_process should ALWAYS be false here, otherwise -> infinte loop
                    self._run_recon(post_process=False)

                # --- Stop deleting channels after 5 have been deleted
                count += 1
                if count > 5 or not run_loop:
                    break

    def _recon_populate_zeff(self):
        """
        Populates:
        Zeff = Local Zeff reconstruction between R = 1.3 to 2.1 (from Zeff_fit)
        Zeff_observed = VB / VB(Zeff=1)
        Zeff_recon_line_int = Local Zeff recon + mantle emission (to compare to Zeff_observed)
        """

        # --- Observed line-integrated Zeff
        # normalise line integrated VB emission to get line integrated Zeff
        zeff_observed = (self.recon["VB"] - self.recon["Zeff0VB_integ"]) / self.recon[
            "Zeff1VB_integ"
        ]
        zeff_observed_err = self.recon["VB_err"] / self.recon["Zeff1VB_integ"]

        # --- set infinite error for suspiciosly large values > 10.0 and small values < 0.5
        zeff_observed_err[(zeff_observed > 10) & (zeff_observed < 0.5)] = np.infty

        self.recon["Zeff_observed"] = zeff_observed
        self.recon["Zeff_observed_err"] = zeff_observed_err

        # ---- Reconstructed line-integrated Zeff (to be put into Zeff_X, where x = channel number)
        self.recon["Zeff_recon_line_int"] = (
            self.recon["vb_data_fit"] - self.recon["Zeff0VB_integ"]
        ) / self.recon["Zeff1VB_integ"]

        # --- Core is R = 1.3 to 2.1
        core = np.nanmean(self.signals_profile["EFIT"].data["R_MAG_AXIS"])
        loc_core = (self.recon["R_grid"] > (core * 0.8)) & (
            self.recon["R_grid"] < (core * 1.2)
        )
        zeff = np.nanmean(self.recon["Zeff_fit"][:, loc_core], axis=1)

        # --- Find the error
        zeff_err = []
        N = loc_core.sum()
        for it in range(self.recon["Zeff_fit_err"].shape[0]):
            zeff_err.append(
                np.sqrt(
                    sum(val * val for val in self.recon["Zeff_fit_err"][it, loc_core])
                )
                / N
            )

        self.recon["Zeff"] = zeff
        self.recon["Zeff_err"] = np.array(zeff_err)

    # ----------------------------------------------------------------------------------------
    # ----------------------
    # Def's used to modify reconstruction parameters, used for re-running the reconstruction
    # ----------------------
    # ----------------------------------------------------------------------------------------
    def _find_high_error_chans(
        self,
        ignore_signals=["VB1", "VB2"],
    ) -> bool:
        """
        Definition determines how far off the Zeff is for each channel.
        It will then eliminate channel with the highest error from the
        reconstruction. This will continue until the average standard
        deviation is less than the std_limit.

        Inputs:
            ignore=[]  :: The program will ignore these channels. I keep the edge
                        channels in there since they usually have a high error

        Output:
            True -> A channel has been eliminated, need to re-run reconstruction
            False -> Std. deviation of Zeff is within the std_limit
        """

        pass

    def _bad_whole_shot(self, ignore_signals=[]) -> None:
        """
        Finds signals that are bad the whole shot.
        Returns true if the recon requires a re-run
        """
        # --- Create empty arrays
        bad_channels = []

        signals = np.array(list(self.signals.keys()))
        loc = np.in1d(signals, ignore_signals, invert=True)

        emiss_outlier = self._outliers_emiss(
            ignore_signals=ignore_signals, percent_off_limit=5.0
        )

        # --- If some channels are outliers for 90% of the shot, eliminate them
        dt = self.time.shape[0]
        for ii in range(emiss_outlier.shape[1]):
            if emiss_outlier[:, ii].sum() > (0.95 * dt):
                print("Bad channel detected!", signals[loc][ii])
                print(emiss_outlier[:, ii].sum(), 0.95 * dt)
                bad_channels.append(signals[loc][ii])

            # --- Eliminate if the signal level is zero or lower
            if np.mean(self.signals[signals[loc][ii]].get_observed()) <= 0.0:
                bad_channels.append(signals[loc][ii])

        if len(bad_channels) > 0:
            self.info["IGNORED_CHANNELS"] += bad_channels
            self._delete_unwanted_signals()

    def _outliers_emiss(
        self,
        ignore_signals=[],
        percent_off_limit=5.0,
    ):
        """
        Preforms a Rbf fit on the data to find outliers based off the observed data.
        Returns True for each time slice (and channel) if it outside of percent_off_limit
        """

        # --- Find array locations that are not in ignored channels
        signals = np.array(list(self.signals.keys()))
        loc = np.in1d(signals, ignore_signals, invert=True)
        num_signals = loc.sum()
        outlier = np.full((self.time.shape[0], num_signals), False)

        # --- Loop over each time slice, preform fit, find outliers
        times = self.time

        x = []
        for sig in signals[loc]:
            x.append(self.signals[sig].get_R_tang())

        for it, time in enumerate(times):
            y = []
            for sig in signals[loc]:
                y.append(self.signals[sig].get_observed(time=time))

            # --- Preform Rbf fit
            fit = Rbf(x, y, function="multiquadric", smooth=1.0)

            # --- Interpolate y values
            y_interp = fit(x)

            # --- Set values of zero to a small value
            y = np.array(y)
            y[y < 1.0e-7] = 1.0e-7

            # --- Calculate percent difference
            diff = np.abs(y - y_interp) / y

            outlier[it, :] = diff > percent_off_limit

        return outlier

    def _find_zero_segments(self, ignore_sigs=[], dt=500):
        """
        Increases the signal's error if it is near zero for longer than dt
        """

        def ranges(nums):
            nums = sorted(set(nums))
            gaps = [[s, e] for s, e in zip(nums, nums[1:]) if s + 1 < e]
            edges = iter(nums[:1] + sum(gaps, []) + nums[-1:])
            return list(zip(edges, edges))

        data = {}
        signals = np.array(list(self.signals.keys()))
        loc = np.in1d(signals, ignore_sigs, invert=True)

        # --- Only look over the time of the reconstruction
        loc_s = np.abs(self.signals[signals[0]].get_time() - self.time[0]).argmin()
        loc_e = np.abs(self.signals[signals[0]].get_time() - self.time[-1]).argmin()

        for sig in signals[loc]:
            loc_zero = np.where(self.signals[sig].get_observed()[loc_s:loc_e] < 1.0e-4)[
                0
            ]
            try:
                # --- Find the starting and ending indicies when the signal is zero
                locs_ = ranges(loc_zero)
                for l_ in locs_:
                    dt_ = (
                        self.signals[sig].get_time()[loc_s + l_[1]]
                        - self.signals[sig].get_time()[loc_s + l_[0]]
                    )
                    if dt_ > dt:
                        data[sig] = [
                            self.signals[sig].get_time()[loc_s + l_[0]],
                            self.signals[sig].get_time()[loc_s + l_[1]],
                        ]

            except Exception:
                pass
        return data

    # ----------------------------------------------------------------------------------------
    # ----------------------
    # Def's to save the data
    # ----------------------
    # ----------------------------------------------------------------------------------------
    def save_processed_signals(self, raw=False):
        """
        Definition to save the processed signals. This module uses flammkuchen, which
        is a maintained version of deepdish to save h5 files
        """

        try:
            if _fl:
                t0 = time.time()
                temp = OrderedDict()

                if raw:
                    file_name = str(self.info["SHOT"]) + "_" + "Zeff_sigs_raw.h5"
                else:
                    file_name = str(self.info["SHOT"]) + "_" + "Zeff_sigs_processed.h5"

                # --- Create the new dictionary to save
                for sig in self.signals:
                    # --- VB signals

                    if sig[:2] == "VB":
                        temp[sig] = {}
                        for val in self.signals[sig].data.keys():
                            temp[sig][val] = self.signals[sig].data[val]

                    # --- CER signals
                    elif sig.startswith("CE"):
                        temp[sig] = {}
                        for val in [
                            "R",
                            "PHI",
                            "Z",
                            "R_TANG",
                            "Z_TANG",
                            "TIME",
                            "OBSERVED",
                            "SIGMA",
                            "ZEFF_TIME",
                            "ZEFF",
                        ]:
                            temp[sig][val] = self.signals[sig].data[val]

                # --- EFIT and ZIPFIT signals
                temp["SIGNALS_PROFILE"] = {}
                for key in ["EFIT", "ZIPFIT"]:
                    temp["SIGNALS_PROFILE"][key] = self.signals_profile[key]

                try:
                    # --- Create the data folder if it doesn't exist
                    from pathlib import Path

                    temp_path = os.path.abspath(__file__).split("classes/")
                    data_folder = temp_path[0] + "data/"
                    Path(data_folder).mkdir(parents=True, exist_ok=True)

                    save_path = os.path.join(self.info["SAVE_DATA_PATH"], file_name)
                    if os.path.exists(save_path):
                        os.remove(save_path)

                    fl.save(save_path, temp)

                    if self.info["VERBOSE"]:
                        print(
                            f"\n--- Signals saved to {save_path} in {time.time() - t0:.2f} seconds ---\n"
                        )

                except Exception as e:
                    print(f"Could not save the signals to {save_path}")

            else:
                print(
                    "Could not save the files since the flammkuchen package was not loaded"
                )
        except Exception as e:
            Error(f"Error while running save_processed_signals: {e}")

    def save_reconstructions(self, event=None):
        """Definition to save the reconstructions. This module uses flammkuchen, which
        is a maintain version of deepdish to save h5 files"""

        try:
            t0 = time.time()
            file_name = str(self.info["SHOT"]) + "_" + "Zeff_reconstructions.h5"

            keys = ["chi2", "Zeff_fit", "Zeff_fit_err", "R_grid", "Rsep", "TIME"]
            data = {k: self.recon[k] for k in keys}

            # print(f"Saving data keys: {keys}")
            save_path = os.path.join(self.info["SAVE_DATA_PATH"], file_name)

            if os.path.exists(save_path):
                os.remove(save_path)

            fl.save(save_path, data)

            if self.info["VERBOSE"]:
                print(
                    f"\n--- Signals saved to {save_path} in {time.time() - t0:.2f} seconds ---\n"
                )

        except Exception as e:
            Error(f"Error while running save_reconstructions: {e}")

    def save_zeff_h5(self):
        """Definition to save the reconstructed Zeff values as an H5 file"""

        try:
            if _h5py:
                t0 = time.time()
                save_path = os.path.join(
                    self.info["SAVE_DATA_PATH"], str(self.info["SHOT"]) + "_ZEFF.h5"
                )
                data_file = h5py.File(save_path, "w")
                for key in [
                    "TIME",
                    "R_grid",
                    "Zeff_fit",
                    "Zeff_fit_err",
                    "Zeff",
                    "Zeff_err",
                ]:
                    data_file.create_dataset(key, data=self.recon[key])

                data_file.close()

                if self.info["VERBOSE"]:
                    dt = time.time() - t0
                    print(
                        f"\n--- Signals saved to {save_path} in {dt:.2f} seconds ---\n"
                    )
            else:
                print("h5py module not loaded, could not save the zeff signals!")

        except Exception as e:
            Error(f"Error while running save_zeff_h5: {e}")

    # ----------------------------------------------------------------------------------------
    # ----------------------
    # Def's to plot the data
    # ----------------------
    # ----------------------------------------------------------------------------------------
    def plot_recon(self, compare_with_cer=False):
        """
        The definition will
        """

        plot_recon_interactive.plot_interactive(self, compare_with_cer=compare_with_cer)

    def plot_signals(self, compare_with_cer=False):
        """
        Plots all of the signals used in the reconstruction
        """
        plot_signals.plot_interactive(self, compare_with_cer=compare_with_cer)


"""
# ----------------------------------------------------------------------------------------
# --- launch main() ---
# ----------------------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Calculate plasma Zeff from VB and CER signals",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument("shot", type=int)
    parser.add_argument(
        "-v", "--verbose", help="be verbose", action="store_true", default=True
    )
    parser.add_argument(
        "-save",
        "--save_to_tree",
        help="save data to SPECTROSCOPY tree",
        action="store_true",
        default=False,
    )

    args = parser.parse_args()
    Recon(args.shot, save_to_tree=args.save_to_tree, verbose=args.verbose)
"""
