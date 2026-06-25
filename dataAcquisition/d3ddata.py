"""
Class grabs data from the D3D tree. Written by J.L. Herfindal, Feb. 2026. 
Update: Added usages examples, Jun. 2026

Usage Examples
--------------

1. Basic signal retrieval using MDSplus (falls back to PTdata automatically):

    from d3ddata import d3dsignal

    sig = d3dsignal(shot=180000, tag="ip")

    time = sig.data["time"]       # Time array (ms or s depending on tree)
    data = sig.data["data"]       # Signal values
    units = sig.data["units"]     # Physical units string, e.g. "A"
    t_units = sig.data["time_units"]  # Time units string, e.g. "ms"

2. Verbose mode (prints tree open/close info and fallback messages):

    sig = d3dsignal(shot=180000, tag="ip", verbose=True)

3. Accessing a 2-D signal (e.g. Thomson scattering profiles):

    sig = d3dsignal(shot=180000, tag="ZIPFIT01")

    time   = sig.data["time"]     # 1-D time axis
    y      = sig.data["y"]        # 2nd dimension axis (e.g. radius)
    data   = sig.data["data"]     # 2-D array shaped (len(time), len(y))
    y_units = sig.data["y_units"] # Units for the y-axis

4. Quick check that retrieval succeeded before plotting:

    import matplotlib.pyplot as plt

    sig = d3dsignal(shot=180000, tag="ip")

    if hasattr(sig, "data") and sig.data.get("data") is not None:
        plt.plot(sig.data["time"], sig.data["data"])
        plt.xlabel(sig.data.get("time_units", "time"))
        plt.ylabel(sig.data.get("units", ""))
        plt.title(f"Shot 180000 — ip")
        plt.show()
    else:
        print("Data retrieval failed.")

5. Looping over multiple shots:

    shots = [180000, 180001, 180002]
    results = {}

    for shot in shots:
        sig = d3dsignal(shot=shot, tag="ip")
        if hasattr(sig, "data"):
            results[shot] = sig.data
        else:
            print(f"Shot {shot}: no data retrieved.")
"""

from mdsthin import MDSplus
import numpy


class d3dsignal:
    def __init__(self, shot:int, tag: str, verbose:bool = False):

        self.info = {}
        self.info["shot"] = shot
        self.info["tag"] = tag
        self.info["ptdata"] = False
        self.info["connection_tree"] = None
        self.info["verbose"] = verbose

        # --- Run the program
        self._runner()

    def _d3d_connection_open(self, atlas=True, orion=False) -> None:
        """Establishes a connection to the MDS tree at DIII-D.

        Stored under self.connection.
        """

        try:

            # Establishing a connection to the MDS plus server and opening the tree
            if atlas:
                self.connection = MDSplus.Connection("atlas.gat.com")
            elif orion:
                self.connection = MDSplus.Connection("orion.gat.com")
            else:
                raise RuntimeError(
                    "Please either select atlas or orion for the DIII-D tree!"
                )

        except Exception as e:
            print(
                f'Could not open a connection to DIII-D for shot '
                f'{self.info["shot"]}, error: {e}'
            )
            self._close_connection()

    def _d3d_connection_close(self) -> None:
        """Closes a connection to the MDS tree at DIII-D."""

        try:
            # Establishing a connection to the MDS plus server and opening the tree
            self.connection.closeTree(
                self.info["connection_tree"], self.info["shot"]
            )

            if self.info["verbose"]:
                print(
                    f'Connection to {self.info["connection_tree"]} tree '
                    f'closed for shot {self.info["shot"]}'
                )

            self.info["connection_tree"] = None

        except Exception as e:
            print(
                f'Could not close the {self.info["connection_tree"]} tree '
                f'for shot {self.info["shot"]}, error: {e}'
            )

    def _close_connection(self) -> None:
        """Wrapper for _d3d_connection_close."""
        try:
            self._d3d_connection_close()
        except Exception:
            pass

    def _find_open_tree(self) -> None:
        """Finds the tree where the data is stored and opens it."""
        try:
            self.info["tagname"] = self.connection.get(
                'findsig("' + self.info["tag"] + '",_treename)'
            ).data()
            treename = self.connection.get("_treename").data()

            if treename is not None:
                self.connection.openTree(treename, self.info["shot"])
                self.info["connection_tree"] = treename
            else:
                print(f"Could not find tree name for tag: {self.info['tag']}")
                self._close_connection()
        except Exception as e:
            if self.info["verbose"]:
                print(
                    f"An error occurred in _find_open_tree, trying PTdata: {e}"
                )
            self.info["ptdata"] = True

    def _runner(self) -> None:
        """Opens the tree, grabs the data, closes the connection."""

        # --- Checkers
        if self.info["shot"] is None:
            raise RuntimeError("Please enter a shot number!")

        if self.info["tag"] is None:
            raise RuntimeError("Please enter a valid data tag!")

        try:
            # --- Open connection to DIII-D
            self._d3d_connection_open(atlas=True)
            # --- Open the tree
            self._find_open_tree()
            # --- Attept to grab data from MDSplus
            if self.info["ptdata"] is False:
                self._grab_MDSPlus_data()

            # --- Grab from PTdata if MDSplus failed
            if self.info["ptdata"]:
                self._grab_PTData()

            # --- Warn user if the data was not retrieved
            if not hasattr(self, "data"):
                print(
                    f'Warning: no data was retrieved for shot '
                    f'{self.info["shot"]}, tag "{self.info["tag"]}".'
                )

            # --- Close the connection to the tree
            self._close_connection()

            # --- Warn the user if the length of the data array is small
            if len(self.data['data']) < 2:
                print(
                    f'Warning: no data was retrieved for shot '
                    f'{self.info["shot"]}, tag "{self.info["tag"]}".'
                )


        except Exception as e:
            print(f"An error occured: {e}")
            self._close_connection()

    def _grab_MDSPlus_data(self) -> None:
        """Retrieves signal data and metadata from an MDSplus tree node."""
        try:
            if "tagname" not in self.info or self.info["tagname"] is None:
                raise RuntimeError("The found tag name is None!")

            tagname = self.info["tagname"]
            self.data = {}

            self.data["data"] = self.connection.get("_sig = " + tagname).data()
            units = self.connection.get("units_of(_sig)").data()
            self.data["units"] = units if units is not None else ""

            self.data["ndim"] = (
                numpy.ndim(self.data["data"])
                if self.data["data"] is not None
                else -1
            )

            self.data["time"] = self.connection.get("dim_of(_sig)").data()
            tunit = self.connection.get("units_of(dim_of(_sig))").data()
            self.data["time_units"] = tunit if tunit is not None else ""
            
            if self.data["time_units"] in ("", " "):
                tunit_alt = self.connection.get("units(dim_of(_sig))").data()
                self.data["time_units"] = tunit_alt if tunit_alt is not None else ""

            if self.data["ndim"] > 1:
                self.data["y"] = self.connection.get("dim_of(_sig,1)").data()
                self.data["y_units"] = self.connection.get(
                    "units_of(dim_of(_sig,1))"
                ).data()

        except Exception as e:
            print(
                f"An error occurred in _grab_MDSPlus_data, "
                f"trying to grab data from PTdata: {e}"
            )
            self.info["ptdata"] = True

    def _grab_PTData(self) -> None:
        """Looks for the signal in PTdata as a fallback."""
        try:
            tag = self.info["tag"]
            shot = self.info["shot"]
            self.data = {}
            self.data["data"] = self.connection.get(
                ('_sig=ptdata2("' + tag + '",' + str(shot) + ")")
            ).data()
            self.data["time"] = self.connection.get("dim_of(_sig)").data()
            self.data["units"] = ""

        except Exception as e:
            print(f"An error occured while grabbing PTData, {e}")