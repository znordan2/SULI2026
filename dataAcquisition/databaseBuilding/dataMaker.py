import numpy as np
import pandas as pd
import distributions
import emissions
import gaunt
import os
import json
from datetime import datetime
from tqdm import tqdm

Te_path = "../Te_profiles.npy"
ne_path = "../ne_profiles.npy"
Zeff_scalar_path = '../Zeff_scalar_vals.npy'

sightline_path = '../vb_spatial_june_2023_jul_update.csv'
geom_path = 'frozen_geometry'

info_dict = {
    "Te_ne_profiles": {
        'Make':True,
    },

    "Zeff_profiles": {
        'Make': True,
        'Scalar': True
    },

    "VB" : {
        "Make": True
    }
}

def make_data(n_samples, master_seed, info_dict, out_dir='synthetic', message='',
              wl=523.5, gauntFunc=gaunt.MaxwellianFreeFreeGauntFactor):
    starttime = datetime.now()
    rho = np.linspace(0, 1, 100)
    rng = np.random.default_rng(master_seed)
    te_ne_seed, zeff_seed = rng.integers(0, 2**32, size = 2)

    # arrays/metadata are built up incrementally, so only what info_dict
    # actually asks for ends up in the saved bundle
    arrays = {'rho': rho}
    metadata = {
        'n_samples': n_samples,
        'master_seed': int(master_seed),
        'info_dict': info_dict,
        'source_paths': {
            'Te_path': Te_path,
            'ne_path': ne_path,
            'Zeff_scalar_path': Zeff_scalar_path,
            'sightline_path': sightline_path,
            'geom_path': geom_path,
        },
        'message': message,
    }

    if info_dict['Te_ne_profiles']['Make'] == True:
        profd = distributions.profileDistribution(Te_path=Te_path, ne_path= ne_path)
    else:
        profd = None
    if info_dict['Zeff_profiles']['Make'] == True:
        if info_dict['Zeff_profiles']["Scalar"] == True:
            zeffd = distributions.zeffScalarDistribution(Zeff_scalar_path)
        else:
            zeffd = None # this gets replaced later with a spatial Zeff distribution or generator
    else:
        zeffd = None

    #sampling
    if profd:
        Te_samps, ne_samps = profd.sample_profiles(n_samples, te_ne_seed)
        arrays['Te'] = Te_samps
        arrays['ne'] = ne_samps
        metadata['te_ne_seed'] = int(te_ne_seed)
    if zeffd:
        zeff_samps = zeffd.sample_distribution(n_samples, zeff_seed)
        arrays['Zeff'] = zeff_samps
        metadata['zeff_seed'] = int(zeff_seed)
        metadata['zeff_source'] = type(zeffd).__name__

    #vb calc
    if info_dict['VB']["Make"] == True:
        if profd is None or zeffd is None:
            raise ValueError(
                "VB requires Te_ne_profiles and Zeff_profiles to also be made "
                "(info_dict['Te_ne_profiles']['Make'] and "
                "info_dict['Zeff_profiles']['Make'] must both be True)."
            )
        vb_em = emissions.visibleBremsstrahlung(
            sightline_path, geom_path, Te_samps[0], ne_samps[0], zeff_samps[0], rho
        )
        n_channels = len(vb_em.sight_lines_dict)
        vb_brightness = np.zeros((n_samples, n_channels))
        for i in tqdm(range(n_samples)):
            vb_em.set_profiles(Te_samps[i], ne_samps[i], zeff_samps[i], rho)
            vb_em.compute_all_channels(wl=wl, gauntFunc=gauntFunc)
            vb_brightness[i] = vb_em.get_integrated_brightness_df()['brightness'].to_numpy()
        arrays['vb'] = vb_brightness
        metadata['vb_channels'] = list(vb_em.sight_lines_dict.keys())
        metadata['wl'] = wl
        metadata['gaunt_func'] = gauntFunc.__name__

    #save
    now = datetime.now()
    metadata['timestamp'] = now.isoformat()
    metadata['generation_time_seconds'] = (now - starttime).total_seconds()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok = True)

    np.savez(os.path.join(run_dir, 'data.npz'), **arrays)
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent = 2)

    return run_dir



if __name__ == "__main__":

    n_samples = int(1e5)
    seed = 500
    out_dir = "synthetic_testing_data"
    message = '100K sample, first time using LowZGauntFactor which is in line with how the filterscopes are transmitting the brightness; changed time indexing for Zeff scalars'
    gauntFunc = gaunt.LowZGauntFactor
    make_data(n_samples, seed, info_dict, out_dir, message, gauntFunc=gauntFunc)
