from d3ddata import d3dsignal
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import scipy.interpolate
shot_num = 180000
sig = d3dsignal(shot_num, tag = "PSIRZ", verbose = True)
psirz = sig.data['data']
time = sig.data['time']

R_grid = d3dsignal(shot_num, tag = "R").data['data']
Z_grid = d3dsignal(shot_num, tag = "Z").data['data']
print(R_grid.min(), R_grid.max())
print(Z_grid.min(), Z_grid.max())
psi_axis = d3dsignal(shot_num, tag = 'SSIMAG').data['data']
psi_bdry = d3dsignal(shot_num, tag = 'SSIBRY').data['data']
def psiN_generator(psiRZ, psi_axis, psi_bndry, R_grid, Z_grid):
    axis = float(psi_axis[0])
    bdry = float(psi_bndry[0])
    #psi_n = (psiRZ[0, :, :] -float( psi_axis[0])) / (psi_bndry - psi_axis)#this is what is broken fix tomorrow asap #losing
    psi_n = (psiRZ[0] - axis) / (bdry - axis)
    fit = scipy.interpolate.RectBivariateSpline(R_grid, Z_grid, psi_n.T)
    return fit

fit = psiN_generator(psirz, psi_axis, psi_bdry, R_grid, Z_grid)



#basic distribution functions
def ne_profie(psi, ne0 = 4e19, ne_ped = 0.5e19, ne_wall = 0.1e19, alpha = 1.5):
    return (ne0 - ne_ped) * (1 - psi**2) ** alpha + ne_ped * np.exp(-((psi - 1.0)**2 / 0.02)) + ne_wall
def Te_profile(psi, te0 = 3e3, te_ped = .15e3, te_wall = 0.01e3, alpha = 2):
    return (te0 - te_ped) * (1 - psi**alpha)**alpha + te_ped * np.exp(-((psi -1 )**2) / 0.02) + te_wall



#geometry from vb_spatial_june_2023_jul_update.csv file

geo_df = pd.read_csv("vb_spatial_june_2023_jul_update.csv")
d3d_major_radius = 1.67 #m
d3d_minor_radius = 0.67 #m

def _convert_RZPhi_to_XYZ(R, Z, phi):
    # origin(x,y,z) = (0,0,0)
    X = R * np.cos(np.deg2rad(phi))
    Y = R * np.sin(np.deg2rad(phi))
    return X, Y, Z
def _convert_XYZ_to_RZPhi(X,Y,Z):
    R = np.sqrt(X**2 + Y**2)
    Phi = np.rad2deg(np.arctan(Y/X))
    return R, Z, Phi

x = 1
y = 1
z = 1
a= _convert_XYZ_to_RZPhi(x,y,z)
print(a)
for i in range(len(geo_df.loc[:, "Channel"])):
    (channel, r_start, r_start_vessel, r_end, r_tang,
    z_start, z_start_vessel, z_end, z_tang, 
    phi_start, phi_start_vessel, phi_end, 
    solid_angle, solid_angle_std, chord_length, 
    ellipse_a, ellipse_b) = geo_df.iloc[i, :]
    n = 1000
    dl = chord_length /n #mm
    
    r_dist_array = np.linspace(r_start_vessel, r_end,n) / 1000
    z_dist_array = np.linspace(z_start_vessel, z_end, n) /1000

    psin_array = fit.ev(r_dist_array, z_dist_array)
    print(psin_array)
    break


    

