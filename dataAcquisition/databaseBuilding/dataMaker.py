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
shot_nums_path = '../shot_nums.npy'
shot_splits_path = '../shot_splits.npz'

sightline_path = '../vb_spatial_june_2023_jul_update.csv'
geom_path = 'frozen_geometry'
geom_pool_path = '../../toksearch/frozen_geometry_v2'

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
    te_ne_seed, zeff_seed, pool_seed = rng.integers(0, 2**32, size = 3)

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
            'shot_nums_path': shot_nums_path,
            'shot_splits_path': shot_splits_path,
            'sightline_path': sightline_path,
            'geom_path': geom_path,
        },
        'message': message,
    }
    shot_nums = np.load(shot_nums_path)
    train_shots = np.load(shot_splits_path)['train_shots']
    train_mask = np.isin(shot_nums, train_shots) #added when time resolution was given to the data, splitting of training and test before seeing any synthetic data
    #basically, synthetic data is made only using a certain subset of shots with many held out
    metadata['n_train_shots'] = int(len(train_shots))
    metadata['n_train_rows_used'] = int(train_mask.sum())

    # Each row's weight = 1 / (that shot's total accepted time-slices), so
    # every shot contributes total weight 1 to the KDE fits regardless of how
    # many CPASMA-flattop slices it happened to yield -- otherwise shots with
    # long stable flattops would silently dominate the fitted distribution.
    _, inverse, counts = np.unique(shot_nums, return_inverse=True, return_counts=True)
    row_weights = 1.0 / counts[inverse]
    metadata['kde_weighted_by_shot'] = True

    if info_dict['Te_ne_profiles']['Make'] == True:
        profd = distributions.profileDistribution(Te_path=Te_path, ne_path= ne_path, shot_mask=train_mask, weights=row_weights)
    else:
        profd = None
    if info_dict['Zeff_profiles']['Make'] == True:
        if info_dict['Zeff_profiles']["Scalar"] == True:
            zeffd = distributions.zeffScalarDistribution(Zeff_scalar_path, shot_mask=train_mask, weights=row_weights)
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
        pool_shots = sorted(os.listdir(geom_pool_path))
        vb_em_pool = []
        equilibrium_pool = np.zeros((len(pool_shots), 3))
        for i, shot_dir in enumerate(pool_shots):
            geom_path_i = os.path.join(geom_pool_path, shot_dir)
            vb_em_pool.append(
                emissions.visibleBremsstrahlung(
                    sightline_path, geom_path_i, Te_samps[0], ne_samps[0], zeff_samps[0], rho
                )
            )
            equilibrium_pool[i] = [
                np.load(os.path.join(geom_path_i, 'kappa.npy')),
                np.load(os.path.join(geom_path_i, 'tritop.npy')),
                np.load(os.path.join(geom_path_i, 'tribot.npy'))
            ]
        # vb_em = emissions.visibleBremsstrahlung(
        #     sightline_path, geom_path, Te_samps[0], ne_samps[0], zeff_samps[0], rho
        # )

        pool_rng = np.random.default_rng(pool_seed)
        pool_idx = pool_rng.integers(0, len(vb_em_pool), size = n_samples)

        n_channels = len(vb_em_pool[0].sight_lines_dict)
        vb_brightness = np.zeros((n_samples, n_channels))
        equilibrium_samps = np.zeros((n_samples, 3))
        for i in tqdm(range(n_samples)):
            vb_em = vb_em_pool[pool_idx[i]]
            vb_em.set_profiles(Te_samps[i], ne_samps[i], zeff_samps[i], rho)
            vb_em.compute_all_channels(wl=wl, gauntFunc=gauntFunc)
            vb_brightness[i] = vb_em.get_integrated_brightness_df()['brightness'].to_numpy()
            equilibrium_samps[i] = equilibrium_pool[pool_idx[i]]
        arrays['vb'] = vb_brightness
        arrays['equilibrium'] = equilibrium_samps
        metadata['equilibrium_feature_names'] = ['KAPPA', 'TRITOP', 'TRIBOT']
        metadata['pool_dir'] = geom_pool_path
        metadata['n_pool_shots'] = len(pool_shots)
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
    message = 'NEW FEATURE! Now we are adding in 100 different shots equilibria to choose from, varying the geometry a bit'
    gauntFunc = gaunt.LowZGauntFactor
    make_data(n_samples, seed, info_dict, out_dir, message, gauntFunc=gauntFunc)
