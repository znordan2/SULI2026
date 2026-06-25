import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import ion, ioff
from scipy.interpolate import UnivariateSpline
import pandas as pd

#raysect imports
from raysect.optical import World
from raysect.optical.observer import PinholeCamera, RGBPipeline2D, SpectralPowerPipeline2D, SightLine, SpectralRadiancePipeline0D, FibreOptic, RadiancePipeline0D
from raysect.core.math import translate, rotate
from raysect.primitive import Cylinder
from raysect.core import Point3D, Vector3D
from raysect.core.math import rotate_basis


#cherab imports
from cherab.core.atomic import elements
from cherab.core.model import Bremsstrahlung
import cherab.tools.observers
from cherab.tools.spectroscopy import TrapezoidalFilter, Polychromator


class visualBremsstrahlungPsiN:
    def __init__(self, plasma_obj, psin_vals, wavelengths):
        self.world = plasma_obj.world
        self.wavelengths = wavelengths
        self.psin_vals = psin_vals
        rmin, rmax = plasma_obj.equilibrium.r_range
        zmin, zmax = plasma_obj.equilibrium.z_range
        mag_axis_r = plasma_obj.equilibrium.magnetic_axis[0]
        mag_axis_z = plasma_obj.equilibrium.magnetic_axis[1]
        yc = rmax * np.sin(np.arccos(plasma_obj.equilibrium.magnetic_axis[0] / rmax))
        rgrid, zgrid = np.linspace(rmin, rmax, 200), np.linspace(zmin, zmax, 200)
        psi_n_r_func = np.vectorize(lambda r: plasma_obj.equilibrium.psi_normalised(r, mag_axis_z))
        angles = []
        rvals = psi_n_r_func(rgrid)
        # print(rvals.min(), rvals.max())
        print()
        for psin in psin_vals:
            spline = UnivariateSpline(rgrid, psi_n_r_func(rgrid) - psin, s = 0)
            r_crossings = spline.roots()
            print(r_crossings)
            if len(r_crossings) == 2:
                r_outboard = float(r_crossings[1])
            elif len(r_crossings) == 1:
                r_outboard = float(r_crossings[0])
            else:
                print("r_crossings does not have length of 1 or 2 -> Why?")
            theta = float(np.arctan((r_outboard - mag_axis_r) / yc))
            angles.append(theta)
        self.angles = np.array(angles)
        self.angles_deg = np.rad2deg(self.angles)
        self.position = translate(mag_axis_r, -yc, 0)
        filters = []
        for wl in wavelengths:
            f = TrapezoidalFilter(
                central_wavelength= wl,
                window = 3.0,
                flat_top = 1.0,
                name = f"{wl} nm"

            )
            filters.append(f)
        pc = Polychromator(
            filters
        )
        self.sightlines = []
        for deg in angles:
            forward = Vector3D(np.sin(deg), np.cos(deg), 0)
            rot = rotate_basis(forward, Vector3D(0, 0, 1))
            s1 = FibreOptic(
                parent = self.world,
                transform = self.position * rot,
                min_wavelength = pc.min_wavelength,
                max_wavelength = pc.max_wavelength,
                spectral_bins = 50,
                pipelines = pc.create_pipelines(),
                pixel_samples = 100
            )
            self.sightlines.append(s1)


    def observe(self):
        for s in self.sightlines:
            s.observe()
    
    def get_data(self):
        
        # try:
        data = np.zeros((len(self.sightlines), len(self.wavelengths)))
        data_var = np.zeros_like(data)
        for i, sightline in enumerate(self.sightlines):
            # print(dir(sightline.pipelines[0].value))
            # input()
            for j, pipeline in enumerate(sightline.pipelines):
                val = pipeline.value
                data[i,j] = val.mean
                data_var[i,j] = val.error()
        data_df = pd.DataFrame(
            data = data,
            index = self.psin_vals,
            columns=self.wavelengths
        )
        data_var_df = pd.DataFrame(
            data = data_var,
            index = self.psin_vals,
            columns = self.wavelengths
        )
        return data_df, data_var_df
        # except Exception as e:
            # print(e)
            # pass



if __name__ == "__main__":
    import equilibriumDIIID
    psin = np.linspace(0, 1, 20)
    density = 1e21 * (1 - psin**2)
    temperature = 1e3 * (1 -psin**2)

    psin_c = np.linspace(0, 1, 20)
    density_c = 1e16 * psin_c**2
    temperature_c = 1e3 * (1 - psin_c**2) 

    ion_dict = {
        "D+" : {
            "PsiN": psin,
            "Temperature": temperature,
            "Density": density,
            "Element": elements.deuterium,
            "Charge State": 1
        },
        "C6+" : {
            "PsiN": psin_c,
            "Temperature": temperature_c,
            "Density" : density_c,
            "Element" : elements.carbon,
            "Charge State": 6
        }
    }

    # plasma_obj = exampleEquilibriumPlasmaModel.exampleEquilibriumPlasma(
    #     ion_dict= ion_dict,
    #     electron_temp_profile= temperature,
    #     electron_psin_points= psin
    # )
    plasma_obj = equilibriumDIIID.PlasmaModel(
        ion_dict=ion_dict,
        electron_temp_profile=temperature,
        electron_psin_points= psin
    )

    #now we can add emission models to the plasma 
    plasma_obj.plasma.models = [Bremsstrahlung()]

    vb = visualBremsstrahlungPsiN(plasma_obj=plasma_obj, 
                                  psin_vals= [0.01, 0.05, 0.15, 0.2],
                                   wavelengths=[523.5, 536.0])
    vb.observe()
    data, data_var = vb.get_data()
    # data.to_csv('test1.csv')
    # data_var.to_csv('testvar1.csv')
