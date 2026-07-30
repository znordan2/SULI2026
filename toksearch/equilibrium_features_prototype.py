#file to grab equilibria features for synthetic shot generation
import os
os.environ.setdefault('TDSVER', '7.0')
import numpy as np
import toksearch
from toksearch import Pipeline, MdsSignal
from scipy.integrate import cumulative_trapezoid

EQUILIBRIUM_TAGS = ['QPSI', 'R', 'Z', 'PSIN', 'PSIRZ', 'SSIMAG', 'SSIBRY', 'KAPPA', 'TRITOP', 'TRIBOT']

def fetch_shots(shots, num_workers = 16):
    pipe = Pipeline(shots)
    for tag in EQUILIBRIUM_TAGS:
        sig = MdsSignal(f'\\EFIT01::{tag}', 'EFIT01', 
                        location = 'remote://atlas.gat.com')
        pipe.fetch(tag, sig)
    pipe.keep(EQUILIBRIUM_TAGS)
    records = pipe.compute_multiprocessing(num_workers=num_workers)

    traces, n_errors = {}, 0
    for r in records:
        if r.errors:
            n_errors += 1
            continue
        traces[int(r.shot)] = {'time' : np.asarray(r[EQUILIBRIUM_TAGS[0]]['times'])}
        for tag in EQUILIBRIUM_TAGS: traces[int(r.shot)][f'{tag}_data'] = np.asarray(r[tag]['data'])
    print(f"{len(traces)}/{len(shots)} shots fetched, {n_errors} errors")
    return traces

def _reduce_shot(data_dict):
    """Collapses one shot's raw multi-timepoint fetch down to the single
    middle-time-slice geometry emissions.py's _make_rho_interpolator expects
    -- same math as equilibrium_geometry.py's _pull_frozen_geom, verified
    against shot 180000's existing frozen_geometry/ output.
    """
    qpsi = data_dict['QPSI_data']
    psin = data_dict['PSIN_data']
    psirz = data_dict['PSIRZ_data']
    psi_axis = data_dict['SSIMAG_data']
    psi_bdry = data_dict['SSIBRY_data']


    it = qpsi.shape[0] // 2
    TF = cumulative_trapezoid(np.abs(qpsi), psin, initial=0, axis=1)
    rho_tor = np.sqrt(TF / TF[:, [-1]])[it]
    psin_2d = (psirz[it] - psi_axis[it]) / (psi_bdry[it] - psi_axis[it])

    return {
        'R_grid': data_dict['R_data'],
        'Z_grid': data_dict['Z_data'],
        'psin': psin,
        'psin2d': psin_2d,
        'rho_tor': rho_tor,
        'kappa' : data_dict['KAPPA_data'][it],
        'tritop' : data_dict['TRITOP_data'][it],
        'tribot' : data_dict['TRIBOT_data'][it]
    }


def save_shots(traces):
    big_save_folder = 'frozen_geometry_v2'
    os.makedirs(big_save_folder, exist_ok= True)
    for shot, data_dict in traces.items():
        shot_path = os.path.join(big_save_folder, f'shot_{shot}')
        os.makedirs(shot_path, exist_ok=True)
        reduced = _reduce_shot(data_dict)
        for data_name, data in reduced.items():
            data_path = os.path.join(shot_path, data_name + '.npy')
            np.save(data_path, arr = data)


if __name__ == '__main__':
    shot_arr = np.load('shots_for_frozen_geom.npy')
    traces = fetch_shots(shot_arr)
    save_shots(traces)
    


    