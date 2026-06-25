#standard python packages
import numpy as np
from scipy.constants import electron_mass, atomic_mass
import matplotlib.pyplot as plt

#raysect imports
from raysect.core.math.function.float import Interpolator1DArray
from raysect.core.math import Vector3D
from raysect.optical import World
from raysect.primitive import Cylinder
from raysect.core.math import translate, rotate
from raysect.core import Point3D, Node
#cherab imports
from cherab.tools.equilibrium import example_equilibrium, plot_equilibrium
from cherab.core import Plasma, Species, Maxwellian
from cherab.tools.equilibrium.plot import plot_equilibrium
from cherab.core.atomic import deuterium, elements
from cherab.core.model import Bremsstrahlung
from cherab.openadas import OpenADAS
from cherab.core.math import sample2d
from cherab.tools.equilibrium.eqdsk import import_eqdsk
class PlasmaModel:
    def __init__(self, ion_dict, electron_temp_profile, electron_psin_points = None, n_psin = 100):
        # self.equilibrium = example_equilibrium()
        self.equilibrium = import_eqdsk('diiid.geqdsk')
        self.rmin, self.rmax = self.equilibrium.r_range
        self.zmin, self.zmax = self.equilibrium.z_range
        self.ion_dict = ion_dict
        self.world = World()
        self.plasma = Plasma(parent = self.world)
        self.plasma.atomic_data = OpenADAS(permit_extrapolation=True)
        # offset_node = Node(parent = self.world, transform = translate(0, 0 , -3.0))
        cylinder = Cylinder(radius = self.rmax * 1.1, height = 2.2 * self.zmax)
        self.plasma.geometry = cylinder
        self.plasma.geometry_transform = translate(0, 0, -self.zmax / 2)
        # self.plasma.geometry.transform = translate(0, 0 ,-3.0)




        # self.plasma.geometry = Cylinder(radius = 3.0, height = 6.0)
        # self.plasma.geometry.transform = translate(0,0,-3.0)

        self.ion_names = []
        self.species_list = []

        all_psin_max, all_psin_min = [], []
        for data_dict in ion_dict.values():
            psin = np.array(data_dict["PsiN"])
            all_psin_min.append(psin.min())
            all_psin_max.append(psin.max())
        
        common_psin = np.linspace(max(all_psin_min), min(all_psin_max), n_psin)
        electron_density_common = np.zeros(n_psin) 

        for ion_name, data_dict in ion_dict.items():
            self.ion_names.append(ion_name)

            psi_n_points = data_dict["PsiN"]
            temp_vals = data_dict["Temperature"]
            density_vals = data_dict["Density"]
            element = data_dict["Element"]
            charge_state = data_dict["Charge State"]

            temp_interp = Interpolator1DArray(psi_n_points, temp_vals, 'cubic', 'none', 0.0)
            dens_interp = Interpolator1DArray(psi_n_points, density_vals, 'cubic', 'none', 0.0)

            density_on_common = np.array([dens_interp(p) for p in common_psin])
            electron_density_common += charge_state * density_on_common

            temp_3d = self.equilibrium.map3d(temp_interp)
            dens_3d = self.equilibrium.map3d(dens_interp)

            distribution = Maxwellian(
                density = dens_3d,
                temperature = temp_3d,
                velocity = Vector3D(0,0,0),
                atomic_mass = element.atomic_weight
            )
            species = Species(element, charge_state, distribution)
            self.species_list.append(species)

        ne_interp = Interpolator1DArray(common_psin, electron_density_common, 'cubic', 'none', 0.0)
        e_psin = np.asarray(electron_psin_points) if electron_psin_points is not None else common_psin
        te_interp = Interpolator1DArray(e_psin, electron_temp_profile, 'cubic', 'none', 0.0)

        ne_3d = self.equilibrium.map3d(ne_interp)
        te_3d = self.equilibrium.map3d(te_interp)

        electron_distribution = Maxwellian(
            density = ne_3d,
            temperature = te_3d,
            velocity = Vector3D(0,0,0),
            atomic_mass = electron_mass / atomic_mass
        )

        self.plasma.electron_distribution = electron_distribution
        self.plasma.composition = self.species_list

        self.common_psin = common_psin
        self.electron_density_profile = electron_density_common
        self.electron_distribution = electron_distribution


    def plot_equilibrium(self):
        plot_equilibrium(self.equilibrium, resolution= 0.001)
    
    def plot_quasineutrality(self, scale = "linear"):
        fig, (ax, ax2) = plt.subplots(1,2, figsize = (10,5))
        ax.plot(self.common_psin, self.electron_density_profile, label = "$n_e$ (quasi-neutrality)", lw = 2)
        ax.set_yscale(scale)
        ax.set_xlabel(r"$\psi_N$")
        ax.set_ylabel(r"Density (m$^{-3}$)")
        ax.legend()

        for name, data_dict in self.ion_dict.items():
            ax2.plot(data_dict["PsiN"], data_dict["Density"], label = name, lw = 1)
            ax2.set_yscale(scale)
            ax2.set_xlabel(r"$\psi_N$")
            ax2.set_ylabel(r"Density (m$^{-3}$)")
            ax2.legend()

        plt.tight_layout()
        plt.show()


    def plot_poloidal_ion_distribution(self, ion, charge_state, title):
        rmin, rmax = self.equilibrium.r_range
        zmin, zmax = self.equilibrium.z_range
        dr , dz = 200, 200
        rvals, zvals = np.linspace(rmin, rmax, dr), np.linspace(zmin, zmax, dz)
        _, _, lcfs_mask = sample2d(self.equilibrium.inside_lcfs, (rmin, rmax, dr), (zmin, zmax, dz))
        n_grid, t_grid = np.zeros((dr,dz)), np.zeros((dr,dz))
        try:
            species = self.plasma.composition.get(ion, charge_state)
            for i, r in enumerate(rvals):
                for j, z in enumerate(zvals):
                    n_grid[i,j] = species.distribution.density(r, 0, z)
                    t_grid[i,j] = species.distribution.effective_temperature(r,0,z)

            fig, axes = plt.subplots(1 ,2, figsize = (14, 7))
            dataset_list = [
                (n_grid, 'viridis', r"Density (m $^{-3}$)"),
                (t_grid, 'plasma', r'Temperature (eV)')
            ]
            for ax, (data, cmap, label) in zip (axes.flatten(), dataset_list):
                im = ax.pcolormesh(rvals, zvals, data.T, cmap = cmap, shading = 'gouraud')
                ax.contour(rvals, zvals, lcfs_mask.T, levels = [0.5], colors = 'cyan', linewidths = 1.5)
                plt.colorbar(im, ax=ax, label = label)
                ax.set_xlabel("R (m)")
                ax.set_ylabel("Z (m)")
            fig.tight_layout()
            plt.suptitle(title)
            plt.show()
        except ValueError:
            print(ValueError)
            print("Element/Charge State Pair not present in Plasma")

    def plot_poloidal_electron_distribution(self, title="Electrons"):
        rmin, rmax = self.equilibrium.r_range
        zmin, zmax = self.equilibrium.z_range
        dr, dz = 200, 200
        rvals, zvals = np.linspace(rmin, rmax, dr), np.linspace(zmin, zmax, dz)
        _, _, lcfs_mask = sample2d(self.equilibrium.inside_lcfs, (rmin, rmax, dr), (zmin, zmax, dz))
        n_grid, t_grid = np.zeros((dr, dz)), np.zeros((dr, dz))

        dist = self.plasma.electron_distribution
        for i, r in enumerate(rvals):
            for j, z in enumerate(zvals):
                n_grid[i, j] = dist.density(r, 0, z)
                t_grid[i, j] = dist.effective_temperature(r, 0, z)

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))
        dataset_list = [
            (n_grid, 'viridis', r"Density (m$^{-3}$)"),
            (t_grid, 'plasma',  r"Temperature (eV)")
        ]
        for ax, (data, cmap, label) in zip(axes.flatten(), dataset_list):
            im = ax.pcolormesh(rvals, zvals, data.T, cmap=cmap, shading='gouraud')
            ax.contour(rvals, zvals, lcfs_mask.T, levels=[0.5], colors='cyan', linewidths=1.5)
            plt.colorbar(im, ax=ax, label=label)
            ax.set_xlabel("R (m)")
            ax.set_ylabel("Z (m)")
        fig.suptitle(title)
        fig.tight_layout()
        plt.show()

    def plot_Zeff_1d(self):
        rmin, rmax = self.equilibrium.r_range
        rvals = np.linspace(rmin, rmax, 200)

        Zeff_vals = np.array([
            self.plasma.z_effective(r, 0, 0) if self.equilibrium.inside_lcfs(r, 0) else 0.0
            for r in rvals
        ])

        fig, ax = plt.subplots()
        ax.plot(rvals, Zeff_vals)
        ax.set_xlabel("R (m)")
        ax.set_ylabel(r"$Z_\mathrm{eff}$")
        ax.set_title(r"$Z_\mathrm{eff}$ on midplane")
        fig.tight_layout()
        plt.show()

    def plot_Zeff_psin(self):
        rmin, rmax = self.equilibrium.r_range
        r_axis = self.equilibrium.magnetic_axis[0]
        r_vals_outboard = np.linspace(r_axis, rmax, 200)
        psin_vals = []
        zeff_vals = []
        for r in r_vals_outboard:
            if self.equilibrium.inside_lcfs(r, 0):
                psin = self.equilibrium.psi_normalised(r, 0)
                zeff = self.plasma.z_effective(r, 0 , 0)
                psin_vals.append(psin), zeff_vals.append(zeff)

        fig, ax = plt.subplots()
        ax.plot(psin_vals, zeff_vals)
        ax.set_xlabel(r"$\psi_N$")
        ax.set_ylabel(r"$Z_\mathrm{eff}$")
        ax.set_title(r"$Z_\mathrm{eff}$ vs $\psi_N$ (outboard midplane)")
        fig.tight_layout()
        plt.show()


        




if __name__ == "__main__":
    
    psin = np.linspace(0, 1, 20)
    density = 1e19 * (1 - psin**2)
    temperature = 1e3 * (1 -psin**2)

    psin_w = np.linspace(0, 1, 20)
    density_w = 1e16 * psin_w**2
    temperature_w = 1e3 * (1 - psin_w**2) 

    ion_dict = {
        "D+" : {
            "PsiN": psin,
            "Temperature": temperature,
            "Density": density,
            "Element": elements.deuterium,
            "Charge State": 1
        },
        "W40+" : {
            "PsiN": psin_w,
            "Temperature": temperature_w,
            "Density" : density_w,
            "Element" : elements.carbon,
            "Charge State": 6
        }
    }

    plasma = exampleEquilibriumPlasma(
        ion_dict= ion_dict,
        electron_temp_profile= temperature,
        electron_psin_points= psin
    )

    plasma.plot_quasineutrality('log')
    plasma.plot_poloidal_ion_distribution(elements.deuterium, 1, "D+")
    plasma.plot_poloidal_ion_distribution(elements.tungsten, 40, "W40+")
    plasma.plot_poloidal_electron_distribution()
    plasma.plot_Zeff_1d()
    plasma.plot_Zeff_psin()
    print("Complete")

