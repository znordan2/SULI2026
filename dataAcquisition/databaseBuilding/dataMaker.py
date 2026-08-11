import sys
from pathlib import Path
# gaunt.py lives in dataAcquisition/, one level up -- same preamble emissions.py
# and equilibrium_geometry.py use. This used to happen by accident: importing
# emissions ran its copy of these lines as a side effect, so `import gaunt`
# resolved only as long as that import stayed above it.
sys.path.append(str(Path(__file__).resolve().parent.parent))
import ts_observation
import numpy as np
import pandas as pd
import distributions
import geometry_pool
import gaunt
import os
import json
from datetime import datetime
from tqdm import tqdm

Te_path = "../../toksearch/Te_profiles_v2.npy"
ne_path = "../../toksearch/ne_profiles_v2.npy"
Zeff_scalar_path = '../../toksearch/Zeff_scalar_vals_v2.npy'
shot_nums_path = '../../toksearch/shot_nums_v2.npy'
shot_splits_path = '../../toksearch/shot_splits_v2.npz'

sightline_path = '../vb_spatial_june_2023_jul_update.csv'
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
    },
    'Observation': {
        'Make' : False,
        'Model' : 'thomson',
        'Scale' : 1.0
    }
}

def make_data(n_samples, master_seed, info_dict, out_dir='synthetic', message='',
              wl=523.5, gauntFunc=gaunt.MaxwellianFreeFreeGauntFactor):
    starttime = datetime.now()
    rho = np.linspace(0, 1, 100)
    rng = np.random.default_rng(master_seed)
    te_ne_seed, zeff_seed, pool_seed, obs_seed = rng.integers(0, 2**32, size = 4)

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
            'geom_pool_path': geom_pool_path,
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
        # Restricted to train_shots: a pool geometry that has become a
        # val/test shot would put a held-out shot's exact shaping into the
        # synthetic training rows (and into X, via use_equilibrium_features).
        pool_shots, pool_shot_nums = geometry_pool.load_pool_dirs(
            geom_pool_path, train_shots
        )
        vb_em_pool = geometry_pool.build_pool(
            geom_pool_path, pool_shots, sightline_path,
            Te_samps[0], ne_samps[0], zeff_samps[0], rho
        )
        equilibrium_pool = geometry_pool.load_pool_features(geom_pool_path, pool_shots)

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

        if info_dict.get('Observation', {}).get('Make'):
            arrays['Te_true'] = arrays['Te']
            arrays['ne_true'] = arrays['ne']
            arrays['Te'], arrays['ne'] = ts_observation.observe_profiles(
                arrays['Te'], arrays['ne'], rho,
                rng = np.random.default_rng(obs_seed),
                scale = info_dict['Observation'].get('Scale', 1.0)
            )
            metadata['observation_model'] = info_dict['Observation']['Model']
            metadata['observation_scale'] = info_dict['Observation'].get('Scale', 1.0)
            metadata['observation_stats_path'] = ts_observation.STATS_PATH
            metadata['obs_seed'] = int(obs_seed)

        metadata['equilibrium_feature_names'] = ['KAPPA', 'TRITOP', 'TRIBOT']
        metadata['pool_dir'] = geom_pool_path
        metadata['n_pool_shots'] = len(pool_shots)
        # Both counts, so a run carries evidence of whether the pool was clean
        # at generation time rather than leaving it to be inferred later.
        metadata['n_pool_dirs_on_disk'] = len(os.listdir(geom_pool_path))
        metadata['pool_restricted_to'] = 'train_shots'
        metadata['pool_shot_nums'] = [int(s) for s in pool_shot_nums]
        metadata['vb_channels'] = list(vb_em_pool[0].sight_lines_dict.keys())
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

    n_samples = int(5e4)
    seed = int(3.67e4)
    out_dir = "synthetic_testing_data"
    message = 'smoke test batch of new perturbation sample'
    gauntFunc = gaunt.LowZGauntFactor
    info_dict['Observation']['Make'] = True
    make_data(n_samples, seed, info_dict, out_dir, message, gauntFunc=gauntFunc)
