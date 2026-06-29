import numpy as np
from d3ddata import d3dsignal
import pandas as pd
import matplotlib.pyplot as plt
from scipy.constants import elementary_charge, epsilon_0, electron_mass,Planck, speed_of_light
from scipy.interpolate import RectBivariateSpline
from scipy.integrate import cumtrapz
from 
shot_num = 200000
#using d3ddata to grab the zipfit data for the Te and ne data
#ask Gilson about rho vs psi
Te_sig = d3dsignal(shot_num, tag = "ETEMPFIT",verbose = True)
print(Te_sig.data.keys())
Te = Te_sig.data['data'] * 1e3
print(Te_sig.data["units"])
Te_rho = Te_sig.data['time'] # yes I know this is flipped, it is a mistake in d3dsignal
print(Te.shape)
print(Te_rho[0:3], Te_rho[-3:-1])
print("^^")
ne_sig = d3dsignal(shot_num, tag = "EDENSFIT", verbose = True)
ne = ne_sig.data['data'] * 1e19
ne_rho = ne_sig.data['time']
print()
print(ne_sig.data['units'])
print()
qpsi_sig = d3dsignal(shot_num, tag = 'QPSI', verbose = True)
qpsi = qpsi_sig.data['data']


R_grid = d3dsignal(shot_num, tag = "R").data['data']
print(f"R Grid Shape: {R_grid.shape}")
Z_grid = d3dsignal(shot_num, tag = "Z").data['data']
print(f"Z Grid Shape: {Z_grid.shape}")
print(f"R Grange:{R_grid.min(), R_grid.max()}")
print(f"Z Grange: {Z_grid.min(), Z_grid.max()}")

psin = d3dsignal(shot_num, tag = "PSIN").data['data']
print(psin.shape)
psirz = d3dsignal(shot_num, tag = "PSIRZ").data['data']
psi_axis = d3dsignal(shot_num, tag = "SSIMAG").data['data']
psi_bdry = d3dsignal(shot_num, tag = 'SSIBRY').data['data']
print(psi_axis.shape, psi_bdry.shape)
print(psirz.shape)
it = 0
psin_2d = (psirz[it] - psi_axis[it]) / (psi_bdry[it] - psi_axis[it])
print(psin_2d.shape)
print(psin_2d.min(), psin_2d.max())


# def ne_profile(psi, ne0 = 4e19, ne_ped = 0.5e19, ne_wall = 0.1e19, alpha = 1.5):
#     core_prof = np.where(psi <= 1.0, (ne0 - ne_ped) * (1 - psi**2) ** alpha, 0.0)
#     return core_prof + ne_ped * np.exp(-((psi - 1.0)**2 / 0.02)) + ne_wall
    
# def Te_profile(psi, te0 = 3e3, te_ped = .15e3, te_wall = 0.01e3, alpha =2):
#     core_prof = np.where(psi <= 1.0, (te0 - te_ped) * (1 - psi**alpha)**alpha, 0.0)
#     return core_prof + te_ped * np.exp(-((psi -1 )**2 )/ 0.02) + te_wall

def rho_tor_maker():
     TF = cumtrapz(np.abs(qpsi), psin,initial= 0, axis = 1)
     rho_tor = np.sqrt(TF / TF[:, [-1]])
     return rho_tor
rho_tor = rho_tor_maker()[it]
print(rho_tor.shape)
print(psin_2d.shape)
print("^")



def rhotor_to_psin(rho_input = []):
    rho_input = np.asarray(rho_input)
    rho_input = np.clip(rho_input, a_min = 0, a_max = 1)
    return np.interp(rho_input, rho_tor, psin)

def psin_to_rhotor(psin_input = []):
    psin_input = np.asarray(psin_input)
    return np.interp(psin_input, psin, rho_tor)

def Te_profile(psi):
     return np.interp(psi, Te_psin, Te[it])
def ne_profile(psi):
     return np.interp(psi, ne_psin, ne[it])

Te_psin = rhotor_to_psin(Te_rho)
ne_psin = rhotor_to_psin(ne_rho)
print("---------------")
print(np.diff(Te_psin))
print("-------------")

psi_interpolator = RectBivariateSpline(Z_grid, R_grid, psin_2d)
geo_df = pd.read_csv('vb_spatial_june_2023_jul_update.csv')
print(geo_df)


def vbCalc(wl, Te, ne, Zeff):
    front1 = (elementary_charge**2 / (np.pi * 4 * epsilon_0))**3
    front2 = 32 * np.pi **2 / (3 * np.sqrt(3) * electron_mass**2 * speed_of_light**3)
    front3 = np.sqrt(2 * electron_mass**3 / (np.pi * elementary_charge * Te))
    front4 = 10**9 * speed_of_light / (np.pi * 4 * wl**2) * ne
    gaunt = 1
    sum_term = ne * Zeff * gaunt
    end_term = np.exp(-10**9 * Planck * speed_of_light / (elementary_charge * Te * wl))
    return front1*front2*front3*front4*sum_term*end_term
    
b_list = []
r_tang_list =[]
for i in range(len(geo_df.loc[:, "Channel"])):
        r_start_vessel = geo_df.loc[i, "r_start_vessel"]/1000
        z_start_vessel = geo_df.loc[i, 'z_start_vessel']/1000
        r_tang = geo_df.loc[i, "r_tang"]/1000
        r_tang_list.append(r_tang)
        r_end = geo_df.loc[i, 'r_end'] / 1000
        z_end = geo_df.loc[i, 'z_end'] / 1000
        phi_start_vessel = geo_df.loc[i, "phi_start_vessel"]
        phi_end = geo_df.loc[i, 'phi_end']
        x_start = r_start_vessel * np.cos(np.deg2rad(phi_start_vessel))
        y_start = r_start_vessel * np.sin(np.deg2rad(phi_start_vessel))
        x_end = r_end * np.cos(np.deg2rad(phi_end))
        y_end = r_end * np.sin(np.deg2rad(phi_end))
        n = 1000
        points = np.linspace(0, 1, n)
        x_along_chord = x_start + points * (x_end - x_start)
        y_along_chord = y_start + points * (y_end - y_start)
        r_along_chord = np.sqrt(x_along_chord**2 + y_along_chord**2)
        z_along_chord = z_start_vessel + points * (z_end - z_start_vessel)
        dx = x_along_chord[1] - x_along_chord[0]
        dy = y_along_chord[1] - y_along_chord[0]
        dz = z_along_chord[1] - z_along_chord[0]
        dl = np.sqrt(dx**2 + dy**2 + dz**2)
        psi_along_chord = psi_interpolator(z_along_chord, r_along_chord, grid = False)
        ne_along_chord = ne_profile(psi_along_chord)
        Te_along_chord = Te_profile(psi_along_chord)
        vb_along_chord = vbCalc(523.5, Te_along_chord, ne_along_chord, 1)
        total_brightness = np.trapz(vb_along_chord, dx = dl)
        b_list.append(total_brightness)
plt.plot(r_tang_list, b_list)
plt.xlabel(r"$R_{tan}$ [m]")
plt.ylabel(r"$B_{tot}$")
plt.savefig("vb_test.png")

        
