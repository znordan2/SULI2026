# mantle_contribution_tester.py
#
# Tests reconstructions with and without channels that are primarly
# in the SOL (VB1 and VB2)

import os
import sys

sys.path.insert(0, os.pardir)
import matplotlib.pyplot as plt
import numpy as np

import classes.class_recon

shot = 190957

# KEY
# recon = recon with VB1 and VB2
# recon_no_sol = recon without VB1 and VB2

recon = classes.class_recon.Recon(shot, runner=True, config_file="config_general.yaml")


recon_no_sol = classes.class_recon.Recon(
    shot, runner=False, config_file="config_general.yaml"
)
recon_no_sol.info["IGNORED_CHANNELS"] = ["VB1", "VB2"]
recon_no_sol._runner()


zeff = recon.get_zeff()[:, 2:]
zeff_no_sol = recon_no_sol.get_zeff()

diff = np.abs(zeff - zeff_no_sol)
print(f"\nMaximum difference between reconstructions: {diff.max()}")


# plt.ion()
# f = plt.figure()
# ax = f.add_subplot(111)
# ax.plot(recon.get_zeff_time(), zeff[:, chan], color="orangered")
# ax.plot(recon_no_sol.get_zeff_time(), zeff_no_sol[:, chan], color="black")
# ax.plot(recon.get_zeff_time(), diff)
