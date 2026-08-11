"""Builds the real-shot database: one row per accepted flattop time-slice, with
Te/ne profiles from *both* ZIPFIT and raw Thomson scattering.

The two profile sources are emitted on the same rows -- same shots, same times,
same Zeff labels -- so a model can be trained on either and compared with
nothing else changing. The reason to want TS at all is that ZIPFIT is a
whole-shot fit: its profile at time t is informed by data from after t, so it
is not a quantity any real-time controller can have. TS at time t comes from
the laser pulse at time t.

Two structural facts about TS drive the design here:

  - The core system is a vertical chord at fixed R = 1.94 m. The magnetic axis
    sits near R = 1.75 m, so that chord never reaches it -- core TS bottoms out
    around rho = 0.3. Everything inside that comes from the tangential system,
    which is therefore mandatory, not optional. Slices without usable
    tangential data are dropped rather than emitted with a hollow core.
  - Channel counts are not constant over the shot range (core 44 -> 42 and
    tangential 10 -> 14 around shot ~203000), so raw channels cannot be fed to
    a fixed-width network. Everything is projected onto rho_common. The raw
    mapped channels are saved too, so the radial representation can be revised
    offline without re-running this pipeline, which is the expensive part.

Reduction happens *inside* the toksearch pipeline. That is not cosmetic: the
full TS time history is ~3 MB/shot and PSIRZ another ~4 MB, so collecting raw
traces for ~5,000 shots before reducing them would need tens of GB. Reducing
per-worker returns only the accepted slices, ~50 KB/shot.
"""

import os
os.environ.setdefault('TDSVER', '7.0')
import argparse
import numpy as np
from time import time
import toksearch
from toksearch import Pipeline, MdsSignal
import toksearch_d3d
from tqdm import tqdm
import pandas as pd
from scipy.interpolate import RectBivariateSpline
from toksearch.sql.mssql import connect_d3drdb




SHOT_MIN = 190000
# SHOT_MAX = None

rho_common = np.linspace(0, 1, 100)
FLATTOP_DELTA_T = 100
ZEFF_TOLERANCE_MS = 30.0
MIN_CORE_NE = 2e19 #m^-3
CORE_MASK = rho_common < 0.5
EQUILIBRIUM_TAGS = ['KAPPA', 'TRITOP', 'TRIBOT']

MDS_LOCATION = 'remote://atlas.gat.com'

# --- Thomson scattering ------------------------------------------------------
TS_REVISION = 'BLESSED'
TS_SYSTEMS = ('core', 'tangential')   # divertor sits outside the confined region
TS_SIGNALS = ('DENSITY', 'DENSITY_E', 'TEMP', 'TEMP_E', 'TIME', 'R', 'Z')
TS_MAX_CHANNELS = 64                  # pad width; covers 44 core + 14 tangential
TS_TIME_TOLERANCE_MS = 30.0           # TS sample -> requested slice time
EFIT_TIME_TOLERANCE_MS = 25.0         # TS sample -> EFIT slice (~20 ms cadence)
TS_MIN_VALID_CHANNELS = 10
TS_MIN_TANGENTIAL_CHANNELS = 3

# Quality cuts ported from quickfit's D3D/fetch_data.py load_ts, which encodes
# them in the sign of the error bar rather than dropping points outright.
TS_MIN_TE = 5.0            # eV; below this the fit is meaningless
TS_COLD_TE = 20.0          # eV; no genuinely cold TS inside TS_COLD_RHO
TS_COLD_RHO = 0.95
TS_INIT_NE = 1e19          # fit never moved off its initial guess
TS_INIT_TE = 100.0
TS_MAX_R = 2.2             # tangential pedestal measurements are unreliable

# Everything needed to map (R, Z) -> rho_tor. All live at the EFIT01 top level,
# but they are per-shot grids rather than per-slice scalars, so they are kept
# out of EQUILIBRIUM_TAGS -- that list becomes the columns of the saved
# equilibrium_features array.
EFIT_GEOMETRY_SIGNALS = {
    'psirz': r'\EFIT01::PSIRZ',
    'ssimag': r'\EFIT01::SSIMAG',
    'ssibry': r'\EFIT01::SSIBRY',
    'rgrid': r'\EFIT01::R',
    'zgrid': r'\EFIT01::Z',
    'rhovn': r'\EFIT01::RHOVN',
    'gtime': r'\EFIT01::GTIME',
}

REQUIRED_FIELDS = (['cpasma', 'Te', 'ne', 'Zeff'] + EQUILIBRIUM_TAGS
                   + list(EFIT_GEOMETRY_SIGNALS)
                   + [f'ts_{sys}_{sig}' for sys in TS_SYSTEMS for sig in TS_SIGNALS])


def get_candidate_shots(shot_min = SHOT_MIN, shot_max = None, save_path = 'shotParams_v2.csv'):
    """Candidate shots meeting the same real-plasma criteria shotStats.py's
    original query uses, so shotStatsV2 processes the same shot population.

    Also saves the full summaries row per shot to save_path (same columns as
    shotStats.py's shotParams.csv) -- validate_real.py's categorize_outliers
    merges against this file, so it needs to exist for that to keep working.
    Pass save_path=None to skip saving.

    shot_max=None (the default) leaves the upper bound off entirely, matching
    shotStats.py's original query -- pass an int to cap it instead.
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
    query += 'AND pulse_length >= 5 and ip_flat >= 500000 and ip_flat_duration >= 500'
    with connect_d3drdb() as conn:
        df = pd.read_sql(query, conn)
    if save_path:
        df.to_csv(save_path)
        print(f"Saved {len(df)} rows to {save_path}")
    return sorted(df['shot'].to_list())


def _signal(expression, treename, **kwargs):
    return MdsSignal(expression, treename, location = MDS_LOCATION, **kwargs)


def _ts_node(system, signal):
    return f'\\ELECTRONS::TOP.TS.{TS_REVISION}.{system}:{signal}'


def build_pipeline(shots):
    """Fetch and reduce in one pass. The heavy fields (PSIRZ, raw TS) are
    dropped by the final keep(), so only accepted slices cross the process
    boundary.
    """
    pipeline = Pipeline(shots)
    pipeline.fetch('cpasma', _signal(r'\EFIT01::CPASMA', 'EFIT01'))
    pipeline.fetch('Te', _signal(r'\ELECTRONS::ETEMPFIT', 'ELECTRONS',
                                 dims = ('rho', 'times'), data_order = ('times', 'rho')))
    pipeline.fetch('ne', _signal(r'\ELECTRONS::EDENSFIT', 'ELECTRONS',
                                 dims = ('rho', 'times'), data_order = ('times', 'rho')))
    pipeline.fetch('Zeff', _signal(r'\SPECTROSCOPY::ZEFF', 'SPECTROSCOPY'))
    for tag in EQUILIBRIUM_TAGS:
        pipeline.fetch(tag, _signal(f'\\EFIT01::{tag}', 'EFIT01'))

    # dims = () because TS stores its time base and channel geometry as sibling
    # nodes, not as dimensions of the data. Units are skipped: nothing here uses
    # them, and a node without a units record would otherwise error the field.
    for name, expression in EFIT_GEOMETRY_SIGNALS.items():
        pipeline.fetch(name, _signal(expression, 'EFIT01', dims = (), fetch_units = False))
    for system in TS_SYSTEMS:
        for signal in TS_SIGNALS:
            pipeline.fetch(f'ts_{system}_{signal}',
                           _signal(_ts_node(system, signal), 'ELECTRONS',
                                   dims = (), fetch_units = False))

    pipeline.map(reduce_record)
    pipeline.keep(['rows', 'reject'])
    return pipeline


def fetch_and_reduce(shots, num_workers = 16):
    """Returns ({shot: [row dicts]}, {reject reason: count}).

    Note this checks REQUIRED_FIELDS rather than r.errors: a fetch failure on
    any single field would otherwise discard the shot, and roughly 4% of shots
    are missing at least one optional TS node.
    """
    records = build_pipeline(shots).compute_multiprocessing(num_workers=num_workers)

    all_rows, rejects = {}, {}
    def reject(reason):
        rejects[reason] = rejects.get(reason, 0) + 1

    for r in tqdm(records):
        reason = r.get('reject', None)
        if reason is None and r.errors:
            # reduce_record raised instead of returning a reason
            reason = 'error:' + sorted(r.errors)[0]
        if reason is not None:
            reject(reason)
            continue
        rows = r.get('rows', None)
        if not rows:
            reject('no_accepted_slices')
            continue
        all_rows[int(r.shot)] = rows

    n_rows = sum(len(v) for v in all_rows.values())
    print(f"{len(all_rows)}/{len(shots)} shots kept, {n_rows} rows")
    for reason, count in sorted(rejects.items(), key=lambda kv: -kv[1]):
        print(f"  rejected {count:5d}  {reason}")
    return all_rows, rejects


def reduce_record(record):
    """Pipeline map step: full time histories in, accepted slices out."""
    record['rows'] = None
    record['reject'] = None

    missing = [f for f in REQUIRED_FIELDS if record.get(f, None) is None]
    if missing:
        # A shot missing the tangential system has no measurement at all inside
        # rho ~ 0.3, so it is dropped rather than half-filled.
        record['reject'] = 'missing:' + missing[0]
        return

    record['rows'] = reduce_shot(assemble_trace(record))


def assemble_trace(record):
    """Flatten a fetched record into the plain-array trace reduce_shot wants.

    Kept separate from reduce_record so reduce_shot can be exercised against a
    hand-built trace without standing up a pipeline.
    """
    trace = {'cpasma_time' : np.asarray(record['cpasma']['times']),
             'cpasma_data': np.asarray(record['cpasma']['data']),
             'Te_time': np.asarray(record['Te']['times']), 'Te_rho' : np.asarray(record['Te']['rho']),
             'Te_data' : np.asarray(record['Te']['data']) * 1e3,  # keV -> eV
             'ne_time': np.asarray(record['ne']['times']), 'ne_rho': np.asarray(record['ne']['rho']),
             'ne_data' : np.asarray(record['ne']['data']) * 1e19,  # 10^19 m^-3 -> m^-3
             'Zeff_time' : np.asarray(record['Zeff']['times']),
             'Zeff_data': np.asarray(record['Zeff']['data'])
             }
    for tag in EQUILIBRIUM_TAGS:
        trace[f'{tag}_data'] = np.asarray(record[tag]['data'])  # shares cpasma_time

    efit = {k: np.asarray(record[k]['data']) for k in EFIT_GEOMETRY_SIGNALS}
    trace['efit'] = efit

    # TS is already in eV / m^-3 / ms -- unlike ZIPFIT it needs no rescaling,
    # and unlike quickfit's load_ts the time base is left in ms to match the
    # rest of this pipeline.
    trace['ts'] = {}
    for system in TS_SYSTEMS:
        get = lambda sig: np.asarray(record[f'ts_{system}_{sig}']['data'])
        R, Z, t = get('R'), get('Z'), get('TIME')
        trace['ts'][system] = {'R': R, 'Z': Z, 'time': t,
                               'ne': get('DENSITY'), 'ne_err': get('DENSITY_E'),
                               'Te': get('TEMP'), 'Te_err': get('TEMP_E'),
                               'rho': ts_rho(R, Z, t, efit)}
    return trace


def ts_rho(R_chan, Z_chan, t_chan, efit):
    """Map TS channel (R, Z) onto rho_tor at every TS sample time.

    Returns (n_time, n_channel). Entries are NaN where the channel falls outside
    the LCFS, or where the sample falls outside EFIT's reconstructed window --
    TS runs from about -1.5 s to 13 s while EFIT covers only the shot proper.

    RHOVN is normalised toroidal flux on a uniform psi_norm grid, i.e. the same
    coordinate ZIPFIT's rho dimension uses, so no conversion is needed. Cross-
    checked against quickfit's eqm.rz2rho: agreement is within 0.004 in rho
    outside rho = 0.2, degrading to ~0.02 near the axis where rho_tor goes like
    sqrt(psi_norm) and quickfit integrates q rather than reading RHOVN.
    """
    rho = np.full((len(t_chan), len(R_chan)), np.nan)
    gtime, rhovn = efit['gtime'], efit['rhovn']
    if gtime.size == 0 or rhovn.ndim != 2:
        return rho

    psin_grid = np.linspace(0, 1, rhovn.shape[1])
    nearest = np.argmin(np.abs(t_chan[:, None] - gtime[None, :]), axis=1)
    covered = np.abs(t_chan - gtime[nearest]) <= EFIT_TIME_TOLERANCE_MS

    # PSIRZ is stored [time, Z, R] -- confirmed against quickfit's map_equ,
    # which transposes it and then indexes [R, Z, time].
    for it in np.unique(nearest[covered]):
        span = efit['ssibry'][it] - efit['ssimag'][it]
        if not np.isfinite(span) or span == 0:
            continue
        spline = RectBivariateSpline(efit['zgrid'], efit['rgrid'], efit['psirz'][it])
        psi_norm = (spline.ev(Z_chan, R_chan) - efit['ssimag'][it]) / span
        rho[covered & (nearest == it)] = np.interp(psi_norm, psin_grid, rhovn[it],
                                                   left=0.0, right=np.nan)
    return rho


def _ts_valid(sample):
    """quickfit's load_ts quality cuts, as a boolean mask over channels."""
    Te, Te_err = sample['Te'], sample['Te_err']
    ne, ne_err = sample['ne'], sample['ne_err']
    rho = sample['rho']

    valid = np.isfinite(Te_err) & np.isfinite(ne_err) & (Te_err > 0) & (ne_err > 0)
    valid &= (Te > TS_MIN_TE) & (ne > 0)
    valid &= ~((Te < TS_COLD_TE) & (rho < TS_COLD_RHO))
    valid &= ~((ne == TS_INIT_NE) | (Te == TS_INIT_TE))
    valid &= sample['R'] <= TS_MAX_R
    valid &= np.isfinite(rho)          # inside the LCFS and inside EFIT's window
    return valid


def _ts_sample(system, t):
    """Nearest TS sample to time t, or None if the nearest one is too far off.

    Each TS system runs on its own clock, so core and tangential land a couple
    of ms apart even at the same requested time.
    """
    if system['time'].size == 0:
        return None
    j = int(np.argmin(np.abs(system['time'] - t)))
    dt = float(system['time'][j] - t)
    if abs(dt) > TS_TIME_TOLERANCE_MS:
        return None
    return {'dt': dt, 'R': system['R'], 'rho': system['rho'][j],
            'Te': system['Te'][:, j], 'Te_err': system['Te_err'][:, j],
            'ne': system['ne'][:, j], 'ne_err': system['ne_err'][:, j]}


def ts_slice(ts, t):
    """Merge the TS systems into one radial profile at time t.

    Returns None when the slice is unusable -- no tangential coverage, and so
    no core measurement, or too few valid channels overall. Returns both the
    raw mapped channels and their projection onto rho_common.
    """
    parts, dt = {}, {}
    for name, system in ts.items():
        sample = _ts_sample(system, t)
        if sample is None:
            continue
        keep = _ts_valid(sample)
        if not keep.any():
            continue
        parts[name] = {k: np.asarray(sample[k])[keep]
                       for k in ('rho', 'Te', 'Te_err', 'ne', 'ne_err')}
        dt[name] = sample['dt']

    tangential = parts.get('tangential', None)
    if tangential is None or tangential['rho'].size < TS_MIN_TANGENTIAL_CHANNELS:
        return None

    fields = ('rho', 'Te', 'Te_err', 'ne', 'ne_err')
    merged = {k: np.concatenate([p[k] for p in parts.values()]) for k in fields}
    order = np.argsort(merged['rho'])
    merged = {k: v[order] for k, v in merged.items()}

    n_valid = merged['rho'].size
    if n_valid < TS_MIN_VALID_CHANNELS:
        return None

    out = {'ts_n_valid': n_valid,
           'ts_rho_min': float(merged['rho'][0]),
           'ts_rho_max': float(merged['rho'][-1]),
           'ts_max_gap': float(np.diff(merged['rho']).max()) if n_valid > 1 else np.nan,
           'ts_dt_core': dt.get('core', np.nan),
           'ts_dt_tangential': dt.get('tangential', np.nan)}

    # Sorted linear interpolation, deliberately unsmoothed: fitting here would
    # reintroduce exactly the modelling step that motivated moving off ZIPFIT.
    # np.interp holds the endpoint value beyond the measured span, matching the
    # edge behaviour of the ZIPFIT path in reduce_shot.
    out['ts_Te_prof'] = np.interp(rho_common, merged['rho'], merged['Te'])
    out['ts_ne_prof'] = np.interp(rho_common, merged['rho'], merged['ne'])

    # float32 halves ts_channels on disk (~250 MB over the full database) and
    # is well inside TS's precision.
    n_pad = min(n_valid, TS_MAX_CHANNELS)
    for k in fields:
        padded = np.full(TS_MAX_CHANNELS, np.nan, dtype=np.float32)
        padded[:n_pad] = merged[k][:n_pad]
        out[f'ts_ch_{k}'] = padded
    return out


def _subsample_times(available_times, flattop_delta_t):
    if len(available_times) == 0:
        return available_times
    used_times = [available_times[0]]
    for t in available_times[1:]:
        if t - used_times[-1] >= flattop_delta_t:
            used_times.append(t)
    return np.array(used_times)

def reduce_shot(trace, flattop_delta_t = FLATTOP_DELTA_T):
    """One row per accepted flattop time-slice.

    The existing accept/reject gates are unchanged and still evaluated on
    ZIPFIT, so the ZIPFIT and TS profiles come out on identical rows and the
    two are directly comparable. The only added gates are TS's hard
    requirements (tangential present, enough valid channels); the soft quality
    metrics -- rho span, max gap, valid count -- are recorded per row rather
    than filtered on, so thresholds can be picked after seeing their spread.
    """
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
        if ne_prof[CORE_MASK].mean() <= MIN_CORE_NE:
            continue
        Zeff_val = trace['Zeff_data'][Zeff_idx]
        if Zeff_val >= 7.5:
            continue
        if Zeff_val <= 1.005:
            continue
        snapshot_time = trace['Te_time'][te_idx]
        ts = ts_slice(trace['ts'], snapshot_time)
        if ts is None:
            continue
        row = {'Te_prof': te_prof, 'ne_prof': ne_prof, 'Zeff': Zeff_val,
               'time': snapshot_time,
               'equilibrium': np.array([trace[f'{tag}_data'][cpasma_idx]
                                        for tag in EQUILIBRIUM_TAGS])}
        row.update(ts)
        rows.append(row)
    return rows

def save_arrays(all_rows, out_suffix='_v3'):
    """Flattens {shot: [row dicts]} into row-aligned arrays -- one row per
    accepted flattop time-slice, shot numbers repeated across however many rows
    that shot contributed.

    Defaults to _v3 rather than _v2 deliberately: requiring usable tangential
    TS makes this row set a strict subset of the v2 arrays, and much of the repo
    reads those. Nothing here overwrites them.

    Three groups come out:
      Te_profiles/ne_profiles      -- ZIPFIT, same as v2
      Te_profiles_ts/ne_profiles_ts -- TS on the same rows, the drop-in swap
      ts_channels/ts_quality       -- raw mapped channels + per-row diagnostics
    """
    shot_nums, rows = [], []
    for shot, shot_rows in all_rows.items():
        for row in shot_rows:
            shot_nums.append(shot)
            rows.append(row)

    shot_nums = np.array(shot_nums)
    column = lambda key: np.array([r[key] for r in rows])

    shot_times = column('time')
    Te_profiles, ne_profiles = column('Te_prof'), column('ne_prof')
    Zeff_vals = column('Zeff')
    equilibrium_features = column('equilibrium')  # (n_rows, len(EQUILIBRIUM_TAGS))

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

    np.save(f'Te_profiles_ts{out_suffix}.npy', column('ts_Te_prof')[valid])
    np.save(f'ne_profiles_ts{out_suffix}.npy', column('ts_ne_prof')[valid])
    np.savez(f'ts_channels{out_suffix}.npz',
             **{k: column(f'ts_ch_{k}')[valid]
                for k in ('rho', 'Te', 'Te_err', 'ne', 'ne_err')})
    quality_keys = ('ts_n_valid', 'ts_rho_min', 'ts_rho_max', 'ts_max_gap',
                    'ts_dt_core', 'ts_dt_tangential')
    np.savez(f'ts_quality{out_suffix}.npz', **{k: column(k)[valid] for k in quality_keys})
    print(f"Saved TS arrays: {valid.sum()} rows, "
          f"median {np.median(column('ts_n_valid')[valid]):.0f} valid channels, "
          f"median max-gap {np.nanmedian(column('ts_max_gap')[valid]):.3f} in rho")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Build the real-shot database (ZIPFIT + TS)')
    parser.add_argument('--max-shots', type=int, default=None,
                        help='process only the first N candidate shots (staged runs)')
    parser.add_argument('--out-suffix', default='_v3')
    parser.add_argument('--num-workers', type=int, default=16)
    args = parser.parse_args()

    start_time = time()
    # a staged run is not the full population, so it must not overwrite shotParams_v2.csv
    shots = get_candidate_shots(SHOT_MIN,
                                save_path=None if args.max_shots else 'shotParams_v2.csv')
    if args.max_shots:
        shots = shots[:args.max_shots]
        print(f'Staged run: {len(shots)} shots')
    all_rows, _ = fetch_and_reduce(shots, num_workers=args.num_workers)
    save_arrays(all_rows=all_rows, out_suffix=args.out_suffix)
    end_time = time()
    print(f'Elapsed Time: {end_time - start_time} seconds')
