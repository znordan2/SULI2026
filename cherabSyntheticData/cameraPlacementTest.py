import exampleEquilibriumPlasmaModel
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import ion, ioff

#raysect imports
from raysect.optical import World
from raysect.optical.observer import PinholeCamera, RGBPipeline2D, SpectralPowerPipeline2D, PowerPipeline0D, FibreOptic
from raysect.core.math import translate, rotate
from raysect.primitive import Cylinder
from raysect.core import Point3D, Vector3D
from raysect.core.math import rotate_basis


#cherab imports
from cherab.core.atomic import elements
from cherab.core.model import Bremsstrahlung


#first, build the plasma from the previous class
psin = np.linspace(0, 1, 20)
density = 1e21 * (1 - psin**2)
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
        "Element" : elements.tungsten,
        "Charge State": 40
    }
}

plasma_obj = exampleEquilibriumPlasmaModel.exampleEquilibriumPlasma(
    ion_dict= ion_dict,
    electron_temp_profile= temperature,
    electron_psin_points= psin
)

#now we can add emission models to the plasma 
plasma_obj.plasma.models = [Bremsstrahlung()]

#geometry check for camera placement

print("R range:", plasma_obj.equilibrium.r_range)
print("Z range:", plasma_obj.equilibrium.z_range)
print("Magnetic Axis:", plasma_obj.equilibrium.magnetic_axis)

#adding rgb pipeline to capture image
rgb = RGBPipeline2D(display_unsaturated_fraction=0.96)
# print(dir(rgb.xyz_frame))
camera = PinholeCamera(
    (64, 64),
    pipelines = [rgb],
    parent = plasma_obj.world,
    fov = 45
)


#orienting the camera correctly
camera_pos = Point3D(6,0,0)
look_at = Point3D(2, 0 ,0)
forward = camera_pos.vector_to(look_at).normalise()
up = Vector3D(1, 0, 0)
# camera.transform = translate(6, 0 ,0) * rotate(0 , 0 ,-90)
camera.transform = translate(6, 0 ,0) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0, 0, 1))
camera.min_wavelength = 400.0
camera.max_wavelength = 740.0
camera.pixel_samples = 5
camera.spectral_bins = 5


#adding a fibreoptic to see if VB radiation can be measured
p1 = PowerPipeline0D()
f1 = FibreOptic(
    [p1],
    acceptance_angle = 1,
    radius = 0.001,
    parent = plasma_obj.world,
    transform = translate(4, 0, -0.15) * rotate_basis(Vector3D(-1, 0, 0), Vector3D(0,0,1))
    )

f1.min_wavelength = 400
f1.max_wavelength = 700
f1.pixel_samples = 100
f1.spectral_bins = 20
f1.observe()

print(p1.value.mean)

# print(plasma_obj.plasma.geometry.transform)
# print(type(plasma_obj.plasma.geometry))
# print(plasma_obj.plasma.geometry.height)
# print()
# print(id(plasma_obj.plasma.geometry))
# # plasma_obj.plasma.geometry.transform = translate(0, 0, -3.0)
cyl = plasma_obj.plasma.geometry
print("Contains (2, 0, 0):", cyl.contains(Point3D(2, 0, 0)))    # should be True - inside plasma
print("Contains (2, 0, -1):", cyl.contains(Point3D(2, 0, -1)))  # should be True - negative Z
print("Contains (2, 0, 1):", cyl.contains(Point3D(2, 0, 1)))    # should be True - positive Z
print("Contains (2, 0, 3):", cyl.contains(Point3D(2, 0, 3)))    # should be False - outside
# # cyl.transform = translate(0, 0, -3.0)
# print(id(plasma_obj.plasma.geometry))
# print(plasma_obj.plasma.geometry.transform)
# print(dir(plasma_obj.plasma.geometry))
# # input()
ion()
p = 1
max_passes = 3
while not camera.render_complete and p <= max_passes:
    print(f"Rendering pass {p}...")
    camera.observe()
    p +=1

ioff()
rgb.display()
