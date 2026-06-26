# mock_plasma.py
#
# This file contains a class to make a mock plasma. This is used for the VB code to
# test different configurations


# These are written to imitate a real plasma, therefore


# mock_profile, calls the normal ProfileSignal in class_signal and fills in the values

import sys

sys.path.insert(0, "../")
import h5py
import MDSplus
import numpy as np
import scipy.interpolate

import classes.class_signal as class_signal
import testing_writing.general_defs as general_defs


class mock_efit(class_signal.EFITSignal):
    """
    This creates a mock plasmas shape and performs psi_n fits on the data.
    It is used with mock signals to test VB Zeff codes

    INPUT:
        emission_type :: Options: circular, elliptical, or toroidal

        time_array :: the times of the efits, usually needed to be the same as the mock
                      Te and ne profiles for the program to work correctly

        zone_boundary :: The x and y range of the boundary for the psi_fits, this must be
                         greater than the LCFS

        grid_resolution :: The number of x and y points, the grid will be this number squared

        plasma_center :: The center of the mock plasma

    OUTPUT:
        PSI_FITS :: psi_n fits at each time slice either in R, Z coordinates or x and y
                    this depends on the emission_type and if it is axisymmetric or not

    """

    def __init__(
        self,
        emission_type="ELLIPTICAL",
        time_array=[1.0],
        zone_boundary=[-3.0, 3.0],
        grid_resolution=100,
        plasma_offset=[0, 0],
        inner_radius=1.18,
        outer_radius=2.295,
        plasma_radius=0.0,
        ellipse_major_minor_ratio=1.0,
        ellipse_rotation=0.0,
        path="",
        real_efit_time=0.0,
        runner=True,
    ):
        super().__init__(efit_run="EFIT_FAKE", runner=False)

        if emission_type.upper() not in ["CIRCULAR", "ELLIPTICAL", "TOROIDAL"]:
            print("_________________________WARNING_________________________")
            print(f"Emission input type of {emission_type} is not supported")
            print("switching emission type to CIRCULAR")
            print("_________________________________________________________")

        self.data["DATA"]["TIME"] = np.array(time_array)

        self.emission = {}
        self.emission["TYPE"] = emission_type.upper()
        self.emission["GRID_RESOLUTION"] = grid_resolution
        self.emission["ZONE_BOUNDARY"] = zone_boundary
        self.emission["PLASMA_OFFSET"] = plasma_offset
        self.emission["INFO"] = {}

        self.emission["PLASMA_RADIUS"] = plasma_radius

        # --- Creating the information dictionaries for the emission types
        if emission_type.upper() == "CIRCULAR":
            self.info["SYMMETRY"] = "AXISYMMETRIC"
            self.emission["INFO"]["RADIUS"] = outer_radius
            self.emission["INFO"]["MAJOR_RADIUS"] = outer_radius
            self.emission["INFO"]["MINOR_RADIUS"] = outer_radius

        if emission_type.upper() == "ELLIPTICAL":
            self.info["SYMMETRY"] = "NON-AXISYMMETRIC"
            if ellipse_major_minor_ratio <= 1.0:
                self.emission["INFO"]["MAJOR_RADIUS"] = (
                    outer_radius * ellipse_major_minor_ratio
                )
                self.emission["INFO"]["MINOR_RADIUS"] = outer_radius
            else:
                self.emission["INFO"]["MAJOR_RADIUS"] = outer_radius
                self.emission["INFO"]["MINOR_RADIUS"] = (
                    outer_radius / ellipse_major_minor_ratio
                )

            self.emission["INFO"]["ROTATION_ANGLE"] = ellipse_rotation

        if emission_type.upper() == "TOROIDAL":
            self.info["SYMMETRY"] = "AXISYMMETRIC"
            self.emission["INFO"]["OUTER_RADIUS"] = outer_radius
            self.emission["INFO"]["INNER_RADIUS"] = inner_radius
            if plasma_radius < 0.1:
                self.emission["INFO"]["PLASMA_RADIUS"] = np.mean(
                    [outer_radius, inner_radius]
                )
            else:
                self.emission["INFO"]["PLASMA_RADIUS"] = plasma_radius

        # --- Restore a saved EFIT file
        if len(path) > 0:
            self.info["SYMMETRY"] = "AXISYMMETRIC"
            self.efit_custom(path, time=real_efit_time)

        if runner and len(path) == 0:
            # --- Create the emission boundary
            if emission_type.upper() == "CIRCULAR":
                self.boundary_circular()

            if emission_type.upper() == "ELLIPTICAL":
                self.boundary_ellipse()

            if emission_type.upper() == "TOROIDAL":
                self.boundary_toroidal()

            self.make_grid()
            self.grid_psi_n()
            self.grid_psi_n()
            self.psi_fits()

    # ----------------
    # Def to call data
    # ----------------
    def get_emission_type(self):
        return self.emission["TYPE"]

    def get_plasma_info(self):
        return self.emission["INFO"]

    def get_resolution(self):
        return self.emission["GRID_RESOLUTION"]

    def get_zone_boundary(self):
        return self.emission["ZONE_BOUNDARY"]

    def get_plasma_offset(self):
        return self.emission["PLASMA_OFFSET"]

    def get_plasma_radius(self):
        return self.emission["PLASMA_RADIUS"]

    def get_plasma_boundary_phi(self):
        return self.emission["BNDRY_PHI"]

    def get_plasma_boundary_outer(self):
        return self.emission["BNDRY_X_PTS_OUT"], self.emission["BNDRY_Y_PTS_OUT"]

    def get_plasma_boundary_inner(self):
        return self.emission["BNDRY_X_PTS_IN"], self.emission["BNDRY_Y_PTS_IN"]

    def get_plasma_boundary_center(self):
        return self.emission["BNDRY_X_PLASMA_X0"], self.emission["BNDRY_Y_PLASMA_Y0"]

    def get_grid_xy_coords(self):
        return self.emission["GRID_X_PTS"], self.emission["GRID_Y_PTS"]

    def get_psi_n(self):
        return self.emission["PSI_N"]

    def get_grid_Rz_coords(self):
        return self.emission["GRID_R_PTS"], self.emission["GRID_Z_PTS"]

    # -------------------
    # Def to create stuff
    # -------------------
    def make_grid(self):
        """
        This definition makes a dense grid of x and y points
        """
        pts = np.linspace(
            self.get_zone_boundary()[0],
            self.get_zone_boundary()[1],
            self.get_resolution(),
        )
        self.emission["GRID_X_PTS"] = pts.copy()
        self.emission["GRID_Y_PTS"] = pts.copy()

        self.emission["GRID_R_PTS"] = np.sqrt(self.emission["GRID_X_PTS"] ** 2)
        self.emission["GRID_Z_PTS"] = np.zeros(self.get_resolution())

    def boundary_circular(self):
        """
        Creates the edge of a circular emission plasma
        """

        phi = np.linspace(0.0, 2.0 * np.pi, self.get_resolution())
        radius = self.get_plasma_info()["RADIUS"]

        self.emission["BNDRY_PHI"] = phi.copy()

        self.emission["BNDRY_X_PTS_OUT"] = (
            radius * np.sin(phi) + self.get_plasma_offset()[0]
        )
        self.emission["BNDRY_Y_PTS_OUT"] = (
            radius * np.cos(phi) + self.get_plasma_offset()[1]
        )

        self.emission["BNDRY_X_PTS_IN"] = np.zeros(phi.shape[0])
        self.emission["BNDRY_Y_PTS_IN"] = np.zeros(phi.shape[0])

        self.emission["BNDRY_X_PLASMA_X0"] = np.zeros(phi.shape[0])
        self.emission["BNDRY_Y_PLASMA_Y0"] = np.zeros(phi.shape[0])

    def boundary_ellipse(self):
        """
        Creates the edge of a circular emission plasma
        phi = 0 corresponds to a point along the +y axis
        """

        phi = np.linspace(0.0, 2.0 * np.pi, self.get_resolution())
        rot_angle = self.get_plasma_info()["ROTATION_ANGLE"]
        width = self.get_plasma_info()["MAJOR_RADIUS"]
        height = self.get_plasma_info()["MINOR_RADIUS"]

        self.emission["BNDRY_PHI"] = phi.copy()

        self.emission["BNDRY_Y_PTS_OUT"] = (
            width * np.cos(phi) * np.cos(rot_angle)
            - height * np.sin(phi) * np.sin(rot_angle)
            + self.get_plasma_offset()[0]
        )
        self.emission["BNDRY_X_PTS_OUT"] = (
            width * np.cos(phi) * np.sin(rot_angle)
            + height * np.sin(phi) * np.cos(rot_angle)
            + self.get_plasma_offset()[1]
        )

        self.emission["BNDRY_X_PTS_IN"] = np.zeros(phi.shape[0])
        self.emission["BNDRY_Y_PTS_IN"] = np.zeros(phi.shape[0])

        self.emission["BNDRY_X_PLASMA_X0"] = np.zeros(phi.shape[0])
        self.emission["BNDRY_Y_PLASMA_Y0"] = np.zeros(phi.shape[0])

    def boundary_toroidal(self):
        """
        Creates the edges of a toroidal emission plasma
        """

        phi = np.linspace(0.0, 2.0 * np.pi, self.get_resolution())
        outer_radius = self.get_plasma_info()["OUTER_RADIUS"]
        inner_radius = self.get_plasma_info()["INNER_RADIUS"]
        plasma_radius = self.get_plasma_info()["PLASMA_RADIUS"]

        self.emission["BNDRY_PHI"] = phi.copy()

        self.emission["BNDRY_X_PTS_OUT"] = (
            outer_radius * np.sin(phi) + self.get_plasma_offset()[0]
        )
        self.emission["BNDRY_Y_PTS_OUT"] = (
            outer_radius * np.cos(phi) + self.get_plasma_offset()[1]
        )

        self.emission["BNDRY_X_PTS_IN"] = (
            inner_radius * np.sin(phi) + self.get_plasma_offset()[0]
        )
        self.emission["BNDRY_Y_PTS_IN"] = (
            inner_radius * np.cos(phi) + self.get_plasma_offset()[1]
        )

        self.emission["BNDRY_X_PLASMA_X0"] = (
            plasma_radius * np.sin(phi) + self.get_plasma_offset()[0]
        )
        self.emission["BNDRY_Y_PLASMA_Y0"] = (
            plasma_radius * np.cos(phi) + self.get_plasma_offset()[1]
        )

    def return_phi(self, x, y):
        """
        Finds toroidal phi in a range between zero and 2 pi
        """

        # --- Set y to a small value if it is zero to avoid errors
        if y == 0:
            y = 1.0e-6

        if x >= 0 and y >= 0:
            phi = np.arctan(x / y)
        if x >= 0 and y < 0:
            phi = np.pi - np.abs(np.arctan(x / y))
        if x <= 0 and y < 0:
            phi = np.abs(np.arctan(x / y)) + np.pi
        if x <= 0 and y >= 0:
            phi = 2.0 * np.pi - np.abs(np.arctan(x / y))

        return phi

    def R_from_origin(self, x, y):
        """
        Returns the distance from the center of the emission zone at the array location, loc
        """
        x_ = x - self.get_plasma_offset()[0]
        y_ = y - self.get_plasma_offset()[1]

        return np.sqrt(x_**2 + y_**2)

    def grid_psi_n(self):
        """
        This definition finds psi_n for each of the grid points
        """

        # --- Find psi_n for each data point
        self.emission["PSI_N"] = np.zeros(
            (self.get_resolution(), self.get_resolution())
        )
        for ii in range(0, self.get_resolution()):
            for jj in range(0, self.get_resolution()):
                # --- Find the phi location at the x, y point
                phi = self.return_phi(
                    self.get_grid_xy_coords()[0][ii], self.get_grid_xy_coords()[1][jj]
                )

                # --- Find the closest value to the boundary phi
                loc = np.abs(self.get_plasma_boundary_phi() - phi).argmin()

                # --- Location of the center of the plasma
                R0 = self.R_from_origin(
                    self.get_plasma_boundary_center()[0][loc],
                    self.get_plasma_boundary_center()[1][loc],
                )

                # --- Location of the current grid coordinate
                R_xy = self.R_from_origin(
                    self.get_grid_xy_coords()[0][ii], self.get_grid_xy_coords()[1][jj]
                )

                # --- Use distance from the closest boundary for a toroidal geometery
                if self.get_emission_type() == "TOROIDAL":
                    if R_xy < R0:
                        R = self.R_from_origin(
                            self.get_plasma_boundary_inner()[0][loc],
                            self.get_plasma_boundary_inner()[1][loc],
                        )
                    else:
                        R = self.R_from_origin(
                            self.get_plasma_boundary_outer()[0][loc],
                            self.get_plasma_boundary_outer()[1][loc],
                        )
                else:
                    R = self.R_from_origin(
                        self.get_plasma_boundary_outer()[0][loc],
                        self.get_plasma_boundary_outer()[1][loc],
                    )

                # --- Plasma minor radius at location
                a = np.abs(R - R0)
                self.emission["PSI_N"][ii, jj] = np.abs(R_xy - R0) / a

    def psi_fits(self):
        """
        This definition will perform 3d fits on the psi_n data and return
        a stacked array based on the number of time segments
        """

        x = self.get_grid_xy_coords()[0]
        y = self.get_grid_xy_coords()[1]

        self.data["PSI_FITS"] = {}

        for time in self.get_time():
            self.data["PSI_FITS"][time] = scipy.interpolate.RectBivariateSpline(
                x, y, self.get_psi_n()
            )

    def efit_custom(self, path, time):
        """
        Definition to call that loads an efit saved with grab_efit.py
        """

        try:
            # --- Load the data
            temp = general_defs.read_h5(path)
        except Exception:
            self._grab_efit(path)
            temp = general_defs.read_h5(path)

        for key in temp:
            self.emission[key] = temp[key]
        self.emission["GRID_R_PTS"] = self.emission["RGRID"]
        self.emission["GRID_Z_PTS"] = self.emission["ZGRID"]

        # --- Find the time
        loc = np.abs(time - self.emission["TIME"]).argmin()

        # --- Find where the boundary points are greater than zero
        loc2 = np.where(self.emission["BDRYEFIT"][loc, :, 0] > 0.0)[0]

        self.emission["INFO"] = {}
        self.emission["INFO"]["OUTER_RADIUS"] = self.emission["BDRYEFIT"][
            loc, loc2, 0
        ].max()
        self.emission["INFO"]["INNER_RADIUS"] = self.emission["BDRYEFIT"][
            loc, loc2, 0
        ].min()

        phi = np.linspace(-1 * np.pi, np.pi, self.get_resolution())
        self.emission["BNDRY_X_PTS_OUT"] = self.emission["INFO"][
            "OUTER_RADIUS"
        ] * np.sin(phi)
        self.emission["BNDRY_Y_PTS_OUT"] = self.emission["INFO"][
            "OUTER_RADIUS"
        ] * np.cos(phi)

        self.emission["BNDRY_X_PTS_IN"] = self.emission["INFO"][
            "INNER_RADIUS"
        ] * np.sin(phi)
        self.emission["BNDRY_Y_PTS_IN"] = self.emission["INFO"][
            "INNER_RADIUS"
        ] * np.cos(phi)

        # --- Create the normalized grid
        self.emission["PSI_N"] = (
            self.emission["PSIGRID"][loc, :, :] - self.emission["PSIAXIS"][loc]
        ) / (self.emission["PSIBDRY"][loc] - self.emission["PSIAXIS"][loc])

        x = self.emission["RGRID"]
        y = self.emission["ZGRID"]
        self.data["PSI_FITS"] = {}

        for time in self.get_time():
            self.data["PSI_FITS"][time] = scipy.interpolate.RectBivariateSpline(
                x, y, self.get_psi_n()
            )

    def _grab_efit(
        self,
        path,
        save_path="/Users/jeff/Documents/zeff_code/vb_ml/data/EFIT/",
        efit_run="EFIT01",
    ):
        """
        Definition to grab EFIT from the tree and save it locally
        """
        shot = int(path.split(".")[0][-6:])
        data = {}

        connection = MDSplus.Connection("atlas.gat.com")
        connection.openTree(efit_run, shot)

        data["PSIGRID"] = connection.get("\\" + efit_run + "::PSIRZ").data()
        data["RGRID"] = connection.get("\\" + efit_run + "::R").data()
        data["ZGRID"] = connection.get("\\" + efit_run + "::Z").data()
        data["TIME"] = connection.get("\\" + efit_run + "::GTIME").data()
        data["PSIBDRY"] = connection.get("\\" + efit_run + "::SSIBRY").data()
        data["PSIAXIS"] = connection.get("\\" + efit_run + "::SSIMAG").data()
        data["BDRYEFIT"] = connection.get("\\" + efit_run + "::BDRY").data()

        connection.closeTree(efit_run, shot)

        f = h5py.File(save_path + "EFIT_" + str(shot) + ".h5", "w")
        for key in data:
            f.create_dataset(key, data=data[key])
        f.close()
        print("File saved to: " + save_path + "EFIT_" + str(shot) + ".h5")


class mock_profile(class_signal.ProfileSignal):
    def __init__(
        self,
        time_array=[1.0],
        psi_limits=[0, 1.2],
        profile_type="",
        profile_name="",
        resolution=1000,
        runner=True,
    ):
        super().__init__(
            shot=-1,
            profile_name=profile_name.upper(),
            resolution=resolution,
            runner=False,
        )

        """
        This class will create a mock ne or Te profile, to be used for testing the VB Zeff 
        solver program. It basically creates a mock ZIPFIT file.

        --- INPUTS ---

        time_array   :: The time, it can be blank or contain something like: [1, 2, 3]

        psi_limits   :: This program will create a profile that represents a normal ne or Te
                        profile, which has a pedestal at psi_n = 1.0, just keep these at 0 to 1.2

        profile_type :: Normal, Hollow, or Peaked. Default: Normal

        profile_name :: The name of the profile to make, choices: ne or Te
        --------------

        --- OUTPUTS ---

        The program will fill the array exactly how a normal ZIPFIT run would fill the array. 
        It will create mock data as a function of psi_n, then perform rbf fits on the data.

        The signal class will then take this profile as an input to the get_profile_along_chord
        to find how the ne or Te changes along the chord  
        ---------------


        """

        if len(profile_type) == 0:
            profile_type = "NORMAL"

        if profile_type.upper() not in ["NORMAL", "HOLLOW", "PEAKED"]:
            print(
                f"Input profile type of: {profile_type} not found. Setting it to NORMAL"
            )
            profile_type = "NORMAL"

        self.info["PROFILE_TYPE"] = profile_type
        self.info["PSI_LIMITS"] = psi_limits
        if len(time_array) > 0:
            self.data["DATA"]["TIME"] = np.array(time_array)

        if runner:
            self.create_profile_3()
            self._fit_profile()

    def get_profile_type(self):
        return self.info["PROFILE_TYPE"]

    def get_psi_limits(self):
        return self.info["PSI_LIMITS"]

    def two_power(self, x, a, b, c):
        if x.max() > 1.0:
            x /= x.max()
        return a * (1.0 - x**b) ** c

    def create_profile_step(self, vals=[]):
        """
        Defintion used to create a step-wise profile within each emission region
        and finds the average in X equally spaced regions, where x is the number of emission zones
        """

        # x_vals = np.linspace(self.emission['BOUNDARY'].min(),
        #                     self.emission['BOUNDARY'].max(),
        #                     self.info['RESOLUTION'])

        x_vals = np.linspace(
            self.get_psi_limits()[0], self.get_psi_limits()[1], self.info["RESOLUTION"]
        )

        y_vals = self.two_power(x_vals.copy(), *vals)

        profile = np.zeros(x_vals.shape[0])

        # --- Loop over each radius in the emission zone and find the average value
        # within that region

        dx = x_vals.max() / self.get_num_emission_zones()
        start = x_vals.min()
        endd = dx

        for ii in range(0, self.get_num_emission_zones()):
            loc_start = np.abs(start - x_vals).argmin()
            loc_end = np.abs(endd - x_vals).argmin()
            profile[loc_start:loc_end] = np.mean(y_vals[loc_start:loc_end])
            start += dx
            endd += dx

        return x_vals, np.array(profile)

    def create_profile_2(self):
        ne = (
            np.array(
                [
                    6.86518002e13,
                    6.86318214e13,
                    6.85542764e13,
                    6.84384376e13,
                    6.82710950e13,
                    6.80586361e13,
                    6.77993985e13,
                    6.74946981e13,
                    6.71450985e13,
                    6.67514751e13,
                    6.63148177e13,
                    6.58361835e13,
                    6.53167703e13,
                    6.47578761e13,
                    6.41608929e13,
                    6.35273180e13,
                    6.28587592e13,
                    6.21569077e13,
                    6.14235441e13,
                    6.06605679e13,
                    5.98699513e13,
                    5.90537557e13,
                    5.82141317e13,
                    5.73532754e13,
                    5.64734985e13,
                    5.55771902e13,
                    5.46667348e13,
                    5.37446579e13,
                    5.28135009e13,
                    5.18758443e13,
                    5.09343300e13,
                    4.99916320e13,
                    4.90504638e13,
                    4.81135524e13,
                    4.71836338e13,
                    4.62634539e13,
                    4.53557901e13,
                    4.44633535e13,
                    4.35889162e13,
                    4.27351085e13,
                    4.19046233e13,
                    4.11000639e13,
                    4.03239569e13,
                    3.95787601e13,
                    3.88668283e13,
                    3.81904173e13,
                    3.75516102e13,
                    3.69523474e13,
                    3.63943492e13,
                    3.58791031e13,
                    3.54078077e13,
                    3.49813508e13,
                    3.46002200e13,
                    3.42644598e13,
                    3.39735642e13,
                    3.37264362e13,
                    3.35212045e13,
                    3.33552341e13,
                    3.32249043e13,
                    3.31255512e13,
                    3.30513338e13,
                    3.29951245e13,
                    3.29483549e13,
                    3.29010248e13,
                    3.28415797e13,
                    3.27570283e13,
                    3.26330108e13,
                    3.24540934e13,
                    3.22041612e13,
                    3.18670496e13,
                    3.14274434e13,
                    3.08720123e13,
                    3.01909439e13,
                    2.93797611e13,
                    2.84413312e13,
                    2.73880109e13,
                    2.62433358e13,
                    2.50429223e13,
                    2.38325811e13,
                    2.26636236e13,
                    2.15748542e13,
                    2.05592658e13,
                    1.94083976e13,
                    1.78597371e13,
                    1.58931645e13,
                    1.35713388e13,
                    1.10624268e13,
                    8.59529324e12,
                    6.38495177e12,
                    4.56378961e12,
                    3.16411823e12,
                    2.14481841e12,
                    1.43127514e12,
                    9.45464481e11,
                    6.20925008e11,
                    4.06862600e11,
                    2.66854851e11,
                    1.75787963e11,
                    1.16770992e11,
                    7.86127524e10,
                ]
            )
            * 1.5
        )

        te = (
            np.array(
                [
                    3.92417526e03,
                    3.92286810e03,
                    3.91793275e03,
                    3.91047809e03,
                    3.89974122e03,
                    3.88608622e03,
                    3.86941458e03,
                    3.84979719e03,
                    3.82726023e03,
                    3.80184887e03,
                    3.77361179e03,
                    3.74260358e03,
                    3.70888391e03,
                    3.67251837e03,
                    3.63357787e03,
                    3.59213772e03,
                    3.54827879e03,
                    3.50208844e03,
                    3.45365638e03,
                    3.40307926e03,
                    3.35045776e03,
                    3.29589742e03,
                    3.23950842e03,
                    3.18140567e03,
                    3.12170734e03,
                    3.06053517e03,
                    2.99801643e03,
                    2.93428125e03,
                    2.86946171e03,
                    2.80369639e03,
                    2.73712288e03,
                    2.66988523e03,
                    2.60212790e03,
                    2.53399867e03,
                    2.46564475e03,
                    2.39721928e03,
                    2.32887301e03,
                    2.26075950e03,
                    2.19303260e03,
                    2.12584672e03,
                    2.05935606e03,
                    1.99371454e03,
                    1.92907574e03,
                    1.86559194e03,
                    1.80341309e03,
                    1.74268842e03,
                    1.68356310e03,
                    1.62618077e03,
                    1.57067958e03,
                    1.51719294e03,
                    1.46585047e03,
                    1.41677347e03,
                    1.37007699e03,
                    1.32586686e03,
                    1.28423892e03,
                    1.24527611e03,
                    1.20904763e03,
                    1.17560513e03,
                    1.14498218e03,
                    1.11718848e03,
                    1.09220848e03,
                    1.06999753e03,
                    1.05047603e03,
                    1.03352545e03,
                    1.01898327e03,
                    1.00663639e03,
                    9.96216914e02,
                    9.87396517e02,
                    9.79780611e02,
                    9.72904312e02,
                    9.66228778e02,
                    9.59137680e02,
                    9.50936934e02,
                    9.40853550e02,
                    9.28036277e02,
                    9.11552504e02,
                    8.90378622e02,
                    8.63376058e02,
                    8.29246399e02,
                    7.86462234e02,
                    7.33215173e02,
                    6.67504214e02,
                    5.87672238e02,
                    4.93753717e02,
                    3.89454188e02,
                    2.83191915e02,
                    1.86182504e02,
                    1.08608768e02,
                    5.63981713e01,
                    3.04404311e01,
                    1.84720308e01,
                    1.12642368e01,
                    6.99135899e00,
                    4.47334790e00,
                    3.01188075e00,
                    2.16289501e00,
                    1.67262355e00,
                    1.38944070e00,
                    1.22617309e00,
                    1.13204137e00,
                ]
            )
            * 0.5
        )

        array_len = len(self.get_time())
        if array_len == 0:
            array_len = 1

        self.data["CHORD_INFO"]["PSI_N"] = np.linspace(
            self.get_psi_limits()[0], self.get_psi_limits()[1], te.shape[0]
        )

        if self.get_profile_name() == "TE":
            val = te / 1.0e3
        if self.get_profile_name() == "NE":
            val = ne / 1.0e13
        if self.get_profile_name() == "ZEFF":
            val = ne / ne.max() + 1.1
        # val = np.ones(te.shape[0]) + 1.5
        # val[-5:] = 1.0
        # te / te.max() + 1.1

        # --- Need to put it in the format: (data, time)
        self.data["DATA"]["OBSERVED"] = (np.tile(val, (array_len, 1))).transpose()

    def create_profile_3(self):
        ne = np.array(
            [
                5.98891544e00,
                5.98829215e00,
                5.98412706e00,
                5.97878515e00,
                5.97093257e00,
                5.96104278e00,
                5.94908842e00,
                5.93512340e00,
                5.91920502e00,
                5.90138118e00,
                5.88170403e00,
                5.86022394e00,
                5.83699327e00,
                5.81206364e00,
                5.78548612e00,
                5.75731090e00,
                5.72758973e00,
                5.69637529e00,
                5.66371782e00,
                5.62966878e00,
                5.59427892e00,
                5.55759976e00,
                5.51968373e00,
                5.48058126e00,
                5.44034382e00,
                5.39902214e00,
                5.35666827e00,
                5.31333345e00,
                5.26906905e00,
                5.22392599e00,
                5.17795536e00,
                5.13120910e00,
                5.08373871e00,
                5.03559494e00,
                4.98682944e00,
                4.93749285e00,
                4.88763725e00,
                4.83731393e00,
                4.78657359e00,
                4.73546793e00,
                4.68404877e00,
                4.63236658e00,
                4.58047295e00,
                4.52841927e00,
                4.47625722e00,
                4.42403734e00,
                4.37181139e00,
                4.31963093e00,
                4.26754667e00,
                4.21561053e00,
                4.16387313e00,
                4.11238644e00,
                4.06120159e00,
                4.01036981e00,
                3.95994236e00,
                3.90997080e00,
                3.86050580e00,
                3.81159939e00,
                3.76330297e00,
                3.71566731e00,
                3.66874395e00,
                3.62258377e00,
                3.57723905e00,
                3.53276075e00,
                3.48919957e00,
                3.44660690e00,
                3.40503359e00,
                3.36452980e00,
                3.32514309e00,
                3.28691144e00,
                3.24985090e00,
                3.21390927e00,
                3.17883316e00,
                3.14378216e00,
                3.10621191e00,
                3.05869519e00,
                2.98041099e00,
                2.81836944e00,
                2.47024929e00,
                1.86551611e00,
                1.18533753e00,
                7.16100653e-01,
                4.85784156e-01,
                3.84587639e-02,
                3.35930448e-03,
                3.06559335e-06,
                2.84072101e-06,
                2.64021897e-06,
                2.44784655e-06,
                2.25712182e-06,
                2.06490134e-06,
                1.86919645e-06,
                1.66839365e-06,
                1.46105955e-06,
                1.24569189e-06,
                1.02084886e-06,
                7.86269923e-07,
                5.34414199e-07,
                2.83986755e-07,
                2.75720168e-07,
            ]
        )

        te = np.array(
            [
                3.06793475e00,
                3.06728593e00,
                3.06415365e00,
                3.05979051e00,
                3.05351871e00,
                3.04560289e00,
                3.03604690e00,
                3.02489698e00,
                3.01220158e00,
                2.99800324e00,
                2.98234734e00,
                2.96527831e00,
                2.94684162e00,
                2.92708241e00,
                2.90604519e00,
                2.88377416e00,
                2.86031470e00,
                2.83571187e00,
                2.81001069e00,
                2.78325586e00,
                2.75549133e00,
                2.72676301e00,
                2.69711568e00,
                2.66659403e00,
                2.63524273e00,
                2.60310640e00,
                2.57023058e00,
                2.53665999e00,
                2.50243944e00,
                2.46761336e00,
                2.43222695e00,
                2.39632493e00,
                2.35995267e00,
                2.32315469e00,
                2.28597525e00,
                2.24846016e00,
                2.21065376e00,
                2.17260116e00,
                2.13434705e00,
                2.09593610e00,
                2.05741356e00,
                2.01882409e00,
                1.98021257e00,
                1.94162404e00,
                1.90310313e00,
                1.86469467e00,
                1.82644355e00,
                1.78839486e00,
                1.75059330e00,
                1.71308379e00,
                1.67591088e00,
                1.63911960e00,
                1.60275513e00,
                1.56686221e00,
                1.53148552e00,
                1.49666985e00,
                1.46245985e00,
                1.42890103e00,
                1.39603801e00,
                1.36391557e00,
                1.33257807e00,
                1.30207031e00,
                1.27243748e00,
                1.24372317e00,
                1.21597022e00,
                1.18921956e00,
                1.16350818e00,
                1.13886369e00,
                1.11529354e00,
                1.09276219e00,
                1.07114450e00,
                1.05012352e00,
                1.02897652e00,
                1.00614236e00,
                9.78381257e-01,
                9.39348601e-01,
                8.77940677e-01,
                7.79090914e-01,
                6.33681353e-01,
                4.57413622e-01,
                2.91572877e-01,
                1.69434484e-01,
                9.43583430e-02,
                5.27028777e-02,
                3.04890392e-02,
                1.86190745e-02,
                1.21109621e-02,
                8.42327002e-03,
                6.28461828e-03,
                5.04698708e-03,
                4.36000873e-03,
                4.01384972e-03,
                3.86435462e-03,
                3.80010435e-03,
                3.72017238e-03,
                3.53207522e-03,
                3.18948340e-03,
                2.38050120e-03,
                1.75638520e-03,
                1.57714096e-08,
            ]
        )

        array_len = len(self.get_time())
        if array_len == 0:
            array_len = 1

        self.data["CHORD_INFO"]["PSI_N"] = np.linspace(
            self.get_psi_limits()[0], self.get_psi_limits()[1], te.shape[0]
        )

        if self.get_profile_name() == "TE":
            val = te
        if self.get_profile_name() == "NE":
            val = ne
        if self.get_profile_name() == "ZEFF":
            val = te / te.max() + 1.1

        # --- Need to put it in the format: (data, time)
        self.data["DATA"]["OBSERVED"] = (np.tile(val, (array_len, 1))).transpose()

    def create_profile_custom(self, x_vals=[], y_vals=[]):
        """
        Definition to call when you want to put in your own data
        """
        array_len = len(self.get_time())
        if array_len == 0:
            array_len = 1

        self.data["CHORD_INFO"]["PSI_N"] = np.array(x_vals.copy())
        self.data["DATA"]["OBSERVED"] = (
            np.tile(np.array(y_vals.copy()), (array_len, 1))
        ).transpose()
        self._fit_profile()


class mock_zipfit(mock_profile):
    def __init__(
        self,
        time_array=[],
        psi_limits=[0, 1.2],
        profile_type="",
        resolution=1000,
        path="",
        time=0,
    ):
        super().__init__(
            time_array=time_array,
            psi_limits=psi_limits,
            profile_type=profile_type,
            resolution=resolution,
            profile_name="CUSTOM",
            runner=False,
        )

        """
        General ZIPFIT and profile creation definition. 
        Set the path to something in order for the program to read the ZIPFIT saved with: grab_zipfit.py
        and load the profiles
        """
        if len(path) > 0:
            # --- Read the file
            try:
                temp = general_defs.read_h5(path)
            except:
                print(f"File not found under {path}, grabbing data from the tree")
                self._grab_zipfit_d3d(path)
                temp = general_defs.read_h5(path)
            data = temp

            te = mock_profile(
                profile_name="TE",
                time_array=time_array,
                psi_limits=[data["TE_PSI"][0], data["TE_PSI"][-1]],
                runner=False,
            )
            loc = np.abs(data["TE_TIME"] - time).argmin()
            te.create_profile_custom(x_vals=data["TE_PSI"], y_vals=data["TE"][loc, :])

            ne = mock_profile(
                profile_name="NE",
                time_array=time_array,
                psi_limits=[data["NE_PSI"][0], data["NE_PSI"][-1]],
                runner=False,
            )
            loc = np.abs(data["NE_TIME"] - time).argmin()
            ne.create_profile_custom(x_vals=data["NE_PSI"], y_vals=data["NE"][loc, :])

        else:
            # --- Create mock te and ne profiles
            te = mock_profile(profile_name="TE", time_array=time_array)
            te.create_profile_3()

            ne = mock_profile(profile_name="NE", time_array=time_array)
            ne.create_profile_3()

        self.data["TE_PROFILE"] = te
        self.data["NE_PROFILE"] = ne

        # --- Put the data in the correct spot
        self.data["DATA"]["NE"] = ne.get_observed().copy()
        self.data["DATA"]["NE_TIME"] = ne.get_time().copy()
        self.data["DATA"]["NE_PSI"] = ne.get_psi_n().copy()

        self.data["DATA"]["TE"] = te.get_observed().copy()
        self.data["DATA"]["TE_TIME"] = te.get_time().copy()
        self.data["DATA"]["TE_PSI"] = te.get_psi_n().copy()

    def _grab_zipfit_d3d(
        self, path, save_path="/Users/jeff/Documents/zeff_code/vb_ml/data/ZIPFIT/"
    ):
        """
        Defintion to grab ZIPFITS from the tree and save them
        """

        shot = int(path.split(".")[0][-6:])
        data = {}
        connection = MDSplus.Connection("atlas.gat.com")
        connection.openTree("ELECTRONS", shot)

        data["TE"] = connection.get("\\ELECTRONS::ETEMPFIT").data()
        data["TE_PSI"] = connection.get("dim_of(\\ELECTRONS::ETEMPFIT)").data()
        data["TE_TIME"] = connection.get("dim_of(\\ELECTRONS::ETEMPFIT,1)").data()
        data["NE"] = connection.get("\\ELECTRONS::EDENSFIT").data()
        data["NE_PSI"] = connection.get("dim_of(\\ELECTRONS::EDENSFIT)").data()
        data["NE_TIME"] = connection.get("dim_of(\\ELECTRONS::EDENSFIT,1)").data()
        connection.closeTree("ELECTRONS", shot)

        f = h5py.File(save_path + "ZIPFIT_" + str(shot) + ".h5", "w")
        for key in data:
            f.create_dataset(key, data=data[key])
        f.close()
        print("File saved to: " + save_path + "ZIPFIT_" + str(shot) + ".h5")
