import exampleEquilibriumPlasmaModel
import equilibriumDIIID
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import ion, ioff
from scipy.interpolate import UnivariateSpline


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

#first, build the plasma from the previous class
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

#geometry check for camera placement

print("R range:", plasma_obj.equilibrium.r_range)
print((plasma_obj.equilibrium.r_range[1] - plasma_obj.equilibrium.r_range[0]) / 2 + plasma_obj.equilibrium.r_range[0])
print("Z range:", plasma_obj.equilibrium.z_range)
print("Magnetic Axis:", plasma_obj.equilibrium.magnetic_axis)
print()
print(dir(cherab.tools.observers))

#need to calculate where on the midplane Psi = 0.25
eq = plasma_obj.equilibrium
rmin, rmax = eq.r_range
zmin, zmax = eq.z_range
target_psin = 0.25

rgrid, zgrid = np.linspace(rmin, rmax, 200), np.linspace(zmin, zmax, 200)
psi_n_r_func = np.vectorize(lambda r: eq.psi_normalised(r, 0))
spline = UnivariateSpline(rgrid, psi_n_r_func(rgrid) - target_psin, s = 0)
r_crossings = spline.roots()
print(r_crossings)
r_outboard = r_crossings[1]
mag_axis_r = plasma_obj.equilibrium.magnetic_axis[0]
yc = rmax * np.sin(np.arccos(plasma_obj.equilibrium.magnetic_axis[0] / rmax))
theta_max = np.arctan((r_outboard - plasma_obj.equilibrium.magnetic_axis[0]) / yc)

angle_array = np.linspace(0, theta_max, 5)
angle_array = np.append(angle_array, [np.pi / 4])
angle_array_deg = np.rad2deg(angle_array)
print(angle_array_deg)
# help(SpectralRadiancePipeline0D)
camera_position = translate(mag_axis_r, -yc, 0)
sightlines, pipelines = [], []

filter1 = TrapezoidalFilter(
    central_wavelength = 523.5,
    window = 3.0,
    flat_top = 1.0,
    name = "523.5 nm"
)

filter2 = TrapezoidalFilter(
    central_wavelength = 536,
    window = 3.0,
    flat_top = 1.0,
    name = "536.0 nm"
)

polychrom = Polychromator(
    [filter1, filter2]
)


for deg in angle_array:
    forward = Vector3D(np.sin(deg), np.cos(deg), 0)
    rot = rotate_basis(forward, Vector3D(0, 0, 1.0))
    # pipeline = RadiancePipeline0D(filter=filter)
    
    # s1 = FibreOptic(
    #     pipelines = [pipeline],
    #     acceptance_angle = 10,
    #     radius = 0.0005,
    #     min_wavelength = 400,
    #     max_wavelength = 700,
    #     pixel_samples = 50,
    #     parent = plasma_obj.world,
    #     transform = camera_position * rot
    # )
    s1 = FibreOptic(
        parent = plasma_obj.world,
        transform = camera_position * rot,
        min_wavelength = polychrom.min_wavelength,
        max_wavelength = polychrom.max_wavelength,
        spectral_bins = 50, #polychrom.spectral_bins,
        pipelines = polychrom.create_pipelines(),
        pixel_samples = 100
    )

    s1.observe()
    sightlines.append(s1)
    # pipelines.append(pipeline)

for i, (pipeline, deg) in enumerate(zip(pipelines, angle_array_deg)):
    # spectrum = pipeline.to_spectrum()
    total = pipeline.value.mean
    print(f"Angle={deg:.2f}deg  VB brightness: {total:.3e} W/m²/sr")



# fig, ax = plt.subplots(figsize=(8, 8))

# theta = np.linspace(0, 2*np.pi, 200)

# # outer and inner wall circles (top-down, X-Y plane)
# ax.plot(rmax * np.cos(theta), rmax * np.sin(theta), color='gray', lw=1.5, label='outer wall')
# ax.plot(rmin * np.cos(theta), rmin * np.sin(theta), color='gray', lw=1.5, label='inner wall')

# # psi_N = 0.25 surface, approximated as a circle of radius r_outboard in top-down view
# ax.plot(r_outboard * np.cos(theta), r_outboard * np.sin(theta),
#         color='teal', lw=1.5, linestyle='--', label='psi_N = 0.25')

# # magnetic axis
# ax.plot(mag_axis_r, 0, 'o', color='purple', label='magnetic axis')

# # camera position (your transform places it at x=mag_axis_r, y=-yc)
# cam_x, cam_y = mag_axis_r, -yc
# ax.plot(cam_x, cam_y, 's', color='coral', markersize=8, label='camera')

# # sightline rays
# chord_length = rmax * 1.5
# for deg in angle_array:
#     direction = np.array([np.sin(deg), np.cos(deg)])
#     end = np.array([cam_x, cam_y]) + direction * chord_length
#     ax.plot([cam_x, end[0]], [cam_y, end[1]], color='coral', alpha=0.6, lw=1)

# ax.set_xlabel("X (m)")
# ax.set_ylabel("Y (m)")
# ax.set_aspect('equal')
# ax.legend()
# plt.tight_layout()
# plt.show()


# R, Z = np.meshgrid(rgrid, zgrid)
# psi_n_function = np.vectorize(eq.psi_normalised)
# PSI_N = psi_n_function(R, Z)

# contour_set = plt.contour(R, Z, PSI_N, levels = [target_psin])
# path = contour_set.get_paths()[0]
# vertices = path.vertices

