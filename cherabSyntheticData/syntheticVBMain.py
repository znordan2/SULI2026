import numpy as np
import matplotlib.pyplot as plt
from equilibriumDIIID import PlasmaModel
from dianosticConfiguration import visualBremsstrahlungPsiN

from cherab.core.atomic import elements
from cherab.core.model import Bremsstrahlung

    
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

plasma_obj = PlasmaModel(
    ion_dict = ion_dict,
    electron_temp_profile= temperature,
    electron_psin_points= psin
)
plasma_obj.plot_Zeff_psin()

plasma_obj.plasma.models = [Bremsstrahlung()]
vb = visualBremsstrahlungPsiN(plasma_obj, [0.01, 0.05, 0.15, 0.2], [523.5])
vb.observe()
data, data_variance = vb.get_data()

print(data)