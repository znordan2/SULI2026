import exampleEquilibriumPlasmaModel
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.pyplot import ion, ioff

#raysect imports
from raysect.optical import World
from raysect.optical.observer import PinholeCamera, RGBPipeline2D, SpectralPowerPipeline2D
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
camera_pos = Point3D(6,0,1.5)
look_at = Point3D(2, 0 ,0)
forward = camera_pos.vector_to(look_at).normalise()
up = Vector3D(0, 0, 1)
# camera.transform = translate(6, 0 ,0) * rotate(0 , 0 ,-90)
camera.transform = translate(6, 0 ,1.5) * rotate_basis(forward, up)
camera.min_wavelength = 400.0
camera.max_wavelength = 740.0
camera.pixel_samples = 5
camera.spectral_bins = 5

ion()
p = 1
max_passes = 3
while not camera.render_complete and p <= max_passes:
    print(f"Rendering pass {p}...")
    camera.observe()
    p +=1

ioff()
rgb.display()
