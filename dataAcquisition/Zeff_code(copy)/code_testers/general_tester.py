# general_tester.py
# File used to do random testing of the code

# Fixes as of Nov 22
# 1. Time axis now changed correctly in signal._filter_data()
# 2. Program now correctly only grab time data for one channel
# 3. Program now correctly restores and loads processed data
# 4.


import os
import sys

sys.path.insert(0, os.pardir)
import matplotlib.pyplot as plt
import numpy as np

import classes.class_recon

shot = 164959

recon = classes.class_recon.Recon(shot, runner=False, config_file="config_general.yaml")
recon.info["IGNORED_CHANNELS"] = [
    "VB16",
    "VB15",
    "VB9",
    "VB13",
    "VB12",
    "VB1",
    "VB2",
    "VB11",
    "VB10",
    "VB8",
    "VB7",
    "VB6",
    "VB5",
    "VB4",
    "VB3",
]
recon._fetch_vb_data(filter=False)

# --- Putting the CER data into one array
if False:
    recon._fetch_cer_zeff_data()

    for key in recon.cer_zeff:
        print(key)
        print(key, recon.cer_zeff[key]["zeff"].shape, recon.cer_zeff[key]["r"].shape)

    # --- Find the data near 2000
    time = 2000
    dt = 50

    cer_zeff = []
    cer_r_tg = []
    cer_key = []
    for key in recon.cer_zeff:
        loc_zeff = np.abs(recon.cer_zeff[key]["zeff_time"] - time).argmin()
        if (recon.cer_zeff[key]["zeff_time"][loc_zeff] - time) < dt:
            cer_zeff.append(recon.cer_zeff[key]["zeff"][loc_zeff])
            loc_r = np.abs(recon.cer_zeff[key]["r_time"] - time).argmin()
            cer_r_tg.append(recon.cer_zeff[key]["r"][loc_zeff])
            cer_key.append(key)
