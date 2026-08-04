import pandas as pd
import os
os.environ.setdefault('TDSVER', '7.0')
import numpy as np
import toksearch
from toksearch import MdsSignal, Pipeline
from toksearch.sql.mssql import connect_d3drdb
from tqdm import tqdm
from time import time

SHOT_MIN = 120000
SHOT_MAX = 190000
rho_common = np.linspace(0, 1, 100)
FLATTOP_DELTA_T = 100
ZEFF_TOLERANCE_MS = 30.0
EQUILIBRIUM_TAGS = ['KAPPA', 'TRITOP', 'TRIBOT']

def get_candidate_shots(shot_min = SHOT_MIN, shot_max = None, save_path = 'reccurentParams.csv'):
    """Candidate shots meeting the same real-plasma criteria shotStats.py's
    original query uses, so shotStatsV2 processes the same shot population.

    Also saves the full summaries row per shot to save_path (same columns as
    shotStats.py's shotParams.csv) -- validate_real.py's categorize_outliers
    merges against this file, so it needs to exist for that to keep working.
    Pass save_path=None to skip saving.

    shot_max=None (the default) leaves the upper bound off entirely, matching
    shotStats.py's original query -- pass an int to cap it instead.

    This is a copy of the get_candidate_shots from shotStatsV2 ported here for recurrent
    analysis
    """
    query = (
        'SELECT shot, time_of_shot, pulse_length, ip, ipmax, ip_flat, ip_flat_duration, '
        'btor, btormax, a, r, kappa, delta_u, delta_l, zmaxis, '
        'betanmax, poh, prad, pbeam, pech, plhmax, '
        'wtotmax, nemax_thomson, temax_thomson, temax_ece, nemax_co2, '
        'zeff, fbs, neutrons, gamma_n '
        f'FROM summaries WHERE shot >= {int(shot_min)} '
    )
    if shot_max is not None:
        query += f'AND shot <= {int(shot_max)} '
    query += 'AND pulse_length >= 4 and ip_flat >= 500000 and ip_flat_duration >= 500'
    with connect_d3drdb() as conn:
        df = pd.read_sql(query, conn)
    if save_path:
        df.to_csv(save_path)
        print(f"Saved {len(df)} rows to {save_path}")
    return sorted(df['shot'].to_list())

def fetch_raw_traces(shots, num_workers = 16):
    pipeline = Pipeline(shots)
    pipeline.fetch('cpasma', MdsSignal(r'\EFIT01::CPASMA', 'EFIT01', location = 'remote://atlas.gat.com'))
    pipeline.fetch('Te', MdsSignal(r'\ELECTRONS::ETEMPFIT', 'ELECTRONS', location = 'remote://atlas.gat.com',
                                    dims = ('rho', 'times'), data_order = ('times', 'rho')))
    pipeline.fetch('ne', MdsSignal(r'\ELECTRONS::EDENSFIT', 'ELECTRONS', location = 'remote://atlas.gat.com',
                                    dims = ('rho', 'times'), data_order = ('times', 'rho')))
    pipeline.fetch('Zeff', MdsSignal(r'\SPECTROSCOPY::ZEFF', 'SPECTROSCOPY', location = 'remote://atlas.gat.com',))
    for tag in EQUILIBRIUM_TAGS:
        pipeline.fetch(tag, MdsSignal(f'\\EFIT01::{tag}', 'EFIT01', location = 'remote://atlas.gat.com'))
    pipeline.keep(['cpasma', 'Te', 'ne', 'Zeff'] + EQUILIBRIUM_TAGS)
    records = pipeline.compute_multiprocessing(num_workers=num_workers)

    traces, n_errors = {}, 0
    for r in tqdm(records):
        if r.errors:
            n_errors += 1
            continue
        traces[int(r.shot)] = {'cpasma_time' : np.asarray(r['cpasma']['times']),
                               'cpasma_data': np.asarray(r['cpasma']['data']),
                               'Te_time': np.asarray(r['Te']['times']), 'Te_rho' : np.asarray(r['Te']['rho']),
                               'Te_data' : np.asarray(r['Te']['data']) * 1e3,  # keV -> eV
                               'ne_time': np.asarray(r['ne']['times']), 'ne_rho': np.asarray(r['ne']['rho']),
                               'ne_data' : np.asarray(r['ne']['data']) * 1e19,  # 10^19 m^-3 -> m^-3
                               'Zeff_time' : np.asarray(r['Zeff']['times']), 'Zeff_data': np.asarray(r['Zeff']['data'])
                               }
        for tag in EQUILIBRIUM_TAGS: traces[int(r.shot)][f'{tag}_data'] = np.asarray(r[tag]['data']) # shares cpasma_time
    print(f"{len(traces)}/{len(shots)} shots fetched, {n_errors} errors")
    return traces

def _subsample_times(available_times, flattop_delta_t):
    if len(available_times) == 0:
        return available_times
    used_times = [available_times[0]]
    for t in available_times[1:]:
        if t - used_times[-1] >= flattop_delta_t:
            used_times.append(t)
    return np.array(used_times)

def reduce_shot(trace, flattop_delta_t = FLATTOP_DELTA_T):
    cpasma_max = trace['cpasma_data'].max()
    mask = trace['cpasma_data'] >= 0.9 * cpasma_max
    available_times = trace['cpasma_time'][mask]
    used_times = _subsample_times(available_times, flattop_delta_t)
    rows = []
    for t in used_times:
        cpasma_idx = np.argmin(np.abs(trace['cpasma_time'] - t))
        te_idx = np.argmin(np.abs(trace['Te_time'] - t))
        ne_idx = np.argmin(np.abs(trace['ne_time'] - t))
        te_prof = np.interp(rho_common, trace['Te_rho'], trace['Te_data'][te_idx])
        ne_prof = np.interp(rho_common, trace['ne_rho'], trace['ne_data'][ne_idx])
        Zeff_idx = np.argmin(np.abs(trace['Zeff_time'] - t))
        if np.abs(trace['Zeff_time'][Zeff_idx] - t) > ZEFF_TOLERANCE_MS:
            continue
        Zeff_val = trace['Zeff_data'][Zeff_idx]
        snapshot_time = trace['Te_time'][te_idx]
        equilibrium_vals = tuple(trace[f'{tag}_data'][cpasma_idx] for tag in EQUILIBRIUM_TAGS)
        rows.append((te_prof, ne_prof, Zeff_val, snapshot_time, *equilibrium_vals))
    return rows
def save_arrays(all_rows, out_suffix='_reccurent'):
    """Flattens {shot: [(te_prof, ne_prof, zeff, time, *equilibrium_vals), ...]}
    into row-aligned arrays -- one row per accepted flattop time-slice, shot
    numbers repeated across however many rows that shot contributed -- and
    saves them with out_suffix appended, so this doesn't overwrite the real
    Te_profiles.npy/etc. until the output's been checked against it.
    """
    shot_nums, shot_times, Te_profiles, ne_profiles, Zeff_vals, equilibrium_vals = [], [], [], [], [], []
    for shot, rows in all_rows.items():
        for te_prof, ne_prof, zeff_val, snapshot_time, *eq_vals in rows:
            shot_nums.append(shot)
            shot_times.append(snapshot_time)
            Te_profiles.append(te_prof)
            ne_profiles.append(ne_prof)
            Zeff_vals.append(zeff_val)
            equilibrium_vals.append(eq_vals)

    shot_nums = np.array(shot_nums)
    shot_times = np.array(shot_times)
    Te_profiles = np.array(Te_profiles)
    ne_profiles = np.array(ne_profiles)
    Zeff_vals = np.array(Zeff_vals)
    equilibrium_features = np.array(equilibrium_vals)  # (n_rows, len(EQUILIBRIUM_TAGS))

    # same physical-plausibility gate as shotStats.py's _valid_row
    valid = np.isfinite(Zeff_vals) & (Zeff_vals >= 1.0) & (Zeff_vals <= 10.0)
    print(f"{valid.sum()}/{len(valid)} rows pass Zeff plausibility filter")

    np.save(f'Te_profiles{out_suffix}.npy', Te_profiles[valid])
    np.save(f'ne_profiles{out_suffix}.npy', ne_profiles[valid])
    np.save(f'Zeff_scalar_vals{out_suffix}.npy', Zeff_vals[valid])
    np.save(f'shot_nums{out_suffix}.npy', shot_nums[valid])
    np.save(f'shot_times{out_suffix}.npy', shot_times[valid])
    np.savez(f'equilibrium_features{out_suffix}.npz',
             features=equilibrium_features[valid], feature_names=np.array(EQUILIBRIUM_TAGS))
    print(f"Saved equilibrium_features{out_suffix}.npz with columns {EQUILIBRIUM_TAGS}")


def main():
    start_time = time()
    candidate_shot_df = get_candidate_shots(shot_min= SHOT_MIN, shot_max = SHOT_MAX)
    shot_traces = fetch_raw_traces(candidate_shot_df)
    all_rows = {shot: reduce_shot(trace) for shot, trace in shot_traces.items()}
    save_arrays(all_rows = all_rows)
    end_time = time()
    print(f'Elapsed Time: {end_time - start_time} seconds')

if __name__ == '__main__':
    main()
    


