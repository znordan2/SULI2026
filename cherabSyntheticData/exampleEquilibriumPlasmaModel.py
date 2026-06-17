#standard python packages
import numpy as np
from scipy.constants import electron_mass, atomic_mass
import matplotlib.pyplot as plt

#raysect imports
from raysect.core.math.function.float import Interpolator1DArray
from raysect.core.math import Vector3D
from raysect.optical import World
from raysect.primitive import Cylinder

#cherab imports
from cherab.tools.equilibrium import example_equilibrium
from cherab.core import Plasma, Species, Maxwellian
from cherab.tools.equilibrium.plot import plot_equilibrium
from cherab.core.atomic import deuterium, elements
from cherab.core.model import Bremsstrahlung
from cherab.openadas import OpenADAS


class exampleEquilibriumPlasma:
    def __init__(self, ion_dict):


        self.world = World()
        self.plasma = Plasma(parent = self.world)
        self.plasma.atomic_data = OpenADAS(permit_extrapolation=True)
        self.plasma.geometry = Cylinder(radius = 3.0, height = 4.0)

        self.ion_names = []
        self.ion_symbols = []
        for ion_name, data_dict in ion_dict.items():
            self.ion_names.append(ion_name)
            










if __name__ == "__main__":
    print("Success")