from tqdm import tqdm
import emissions
import numpy as np
import gaunt
import os
import json
from datetime import datetime

Te_profile_path = '../Te_profiles.npy'
ne_profile_path = '../ne_profiles.npy'
Zeff_scalar_path = '../Zeff_scalar_vals.npy'
shot_num_path = '../shot_nums.npy'
shot_time_path = '../shot_times.npy'
geom_path = 'frozen_geometry'
sight_path = '../vb_spatial_june_2023_jul_update.csv'


def make_real_data(Te_path, ne_path, Zeff_path, shot_num_path, shot_time_path, sight_path, geom_path,
                    gauntFunc=gaunt.MaxwellianFreeFreeGauntFactor, wl=523.5,
                    out_dir='real_validation', message='', shot_filter=None):
    """shot_filter: optional array of shot numbers to restrict to (e.g. a
    shot_splits.npz split) -- membership-tested against shot_nums, applied
    before any computation so vb_em's profile-shape probe (Te_profs[0], etc)
    sees the filtered data.
    """
    start_time = datetime.now()
    Te_profs = np.load(Te_path)
    ne_profs = np.load(ne_path)
    Zeffs = np.load(Zeff_path)
    shot_nums = np.load(shot_num_path)
    shot_times = np.load(shot_time_path)

    if shot_filter is not None:
        keep = np.isin(shot_nums, shot_filter)
        Te_profs = Te_profs[keep]
        ne_profs = ne_profs[keep]
        Zeffs = Zeffs[keep]
        shot_nums = shot_nums[keep]
        shot_times = shot_times[keep]

    rho = np.linspace(0, 1, 100)
    vb_em = emissions.visibleBremsstrahlung(sightline_info_path=sight_path, geom_info_path=geom_path,
                                             Te=Te_profs[0], ne=ne_profs[0], Zeff=Zeffs[0], rho=rho)
    n_channels = len(vb_em.sight_lines_dict)
    n_samples = Te_profs.shape[0]
    vb_brightness = np.zeros((n_samples, n_channels))
    for i in tqdm(range(n_samples)):
        vb_em.set_profiles(Te_profs[i], ne_profs[i], Zeffs[i], rho)
        vb_em.compute_all_channels(wl=wl, gauntFunc=gauntFunc)
        vb_brightness[i] = vb_em.get_integrated_brightness_df()['brightness'].to_numpy()

    # save -- same data.npz/metadata.json schema as dataMaker.py, so
    # prepare_dataset.py's _load_runs can read this real run unchanged,
    # plus shot_nums for tracing a row back to a specific real shot.
    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    np.savez(
        os.path.join(run_dir, 'data.npz'),
        rho=rho, Te=Te_profs, ne=ne_profs, Zeff=Zeffs, vb=vb_brightness, shot_nums=shot_nums,
        snapshot_time_ms=shot_times,
    )

    metadata = {
        'n_samples': n_samples,
        'source_paths': {
            'Te_path': Te_path,
            'ne_path': ne_path,
            'Zeff_path': Zeff_path,
            'shot_num_path': shot_num_path,
            'shot_time_path': shot_time_path,
            'sight_path': sight_path,
            'geom_path': geom_path,
        },
        'vb_channels': list(vb_em.sight_lines_dict.keys()),
        'wl': wl,
        'gaunt_func': gauntFunc.__name__,
        'message': message,
        'generation_time_seconds': (now - start_time).total_seconds(),
        'timestamp': now.isoformat(),
    }
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    return run_dir


if __name__ == "__main__":
    splits = np.load('../shot_splits.npz')
    run_dir = make_real_data(
        Te_profile_path, ne_profile_path, Zeff_scalar_path, shot_num_path, shot_time_path, sight_path, geom_path,
        shot_filter=splits['train_shots'],
        message='rebuilt with no fix that give the outer chords more meaning by fixing inflated VB values.',
    )
    print('Saved to:', run_dir)
