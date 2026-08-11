"""Clones a realVBMaker.py run with the ZIPFIT profiles swapped for raw Thomson.

The point is a controlled comparison. A validation run bundles Te/ne/Zeff/vb
into one data.npz, so "same validation set, different profiles" cannot be
expressed by pointing validate_real at the same directory twice -- it needs a
second run whose vb, Zeff and rows are byte-identical and whose Te/ne come from
TS instead. Deriving that from an existing run rather than re-fetching
guarantees the two share rows exactly, so any metric difference is attributable
to the profile source and nothing else. It also means the measured VB is pulled
from MDSplus once, however many profile variants you end up comparing.

    python ts_profile_variant.py real_validation_rawvb/run_20260807_162512

The source run's rows are a subset of the shotStatsV2 _v3 rows (it drops shots
below MIN_CALIBRATABLE_SHOT and any whose VB fetch failed), so the TS profiles
are matched back by (shot, snapshot_time_ms) rather than by position.
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np

TOKSEARCH_DIR = os.path.join('..', '..', 'toksearch')

# Row-aligned _v3 arrays. The TS profiles sit on the same rho_common grid, in
# the same units, as the ZIPFIT ones -- that is what makes this a drop-in swap.
V3_SHOT_NUMS = 'shot_nums_v3.npy'
V3_SHOT_TIMES = 'shot_times_v3.npy'
V3_TS_TE = 'Te_profiles_ts_v3.npy'
V3_TS_NE = 'ne_profiles_ts_v3.npy'


def _v3_row_index(shot_nums, snapshot_time_ms, toksearch_dir=TOKSEARCH_DIR):
    """Maps each (shot, time) pair of a validation run onto its _v3 row.

    Both sides go through .tolist() so the float32 times compare as identical
    Python floats -- matching on raw numpy scalars is fragile, and an exact
    match is available here because both arrays descend from the same
    shotStatsV2 snapshot_time values.
    """
    v3_shots = np.load(os.path.join(toksearch_dir, V3_SHOT_NUMS))
    v3_times = np.load(os.path.join(toksearch_dir, V3_SHOT_TIMES))

    lookup = {key: i for i, key in enumerate(zip(v3_shots.tolist(), v3_times.tolist()))}
    rows = np.array([lookup.get(key, -1)
                     for key in zip(shot_nums.tolist(), snapshot_time_ms.tolist())])

    missing = int((rows < 0).sum())
    if missing:
        raise SystemExit(
            f'{missing}/{len(rows)} run rows have no matching _v3 row. The run was '
            f'probably built from a different shotStatsV2 output than the _v3 arrays '
            f'on disk -- rebuild one or the other rather than dropping rows, since '
            f'dropping would break the row-for-row comparison this exists for.')
    return rows


def make_ts_variant(source_run, out_dir='real_validation_rawvb_ts',
                    toksearch_dir=TOKSEARCH_DIR, message=''):
    """Writes a copy of source_run with Te/ne replaced by the TS profiles.

    Everything else -- vb, Zeff, shot_nums, snapshot_time_ms, rho -- is carried
    over untouched, so the two runs differ in exactly one thing.

    Returns:
        Path to the saved run directory.
    """
    source = np.load(os.path.join(source_run, 'data.npz'))
    rows = _v3_row_index(source['shot_nums'], source['snapshot_time_ms'], toksearch_dir)

    ts_Te = np.load(os.path.join(toksearch_dir, V3_TS_TE))[rows]
    ts_ne = np.load(os.path.join(toksearch_dir, V3_TS_NE))[rows]

    assert ts_Te.shape == source['Te'].shape, f'{ts_Te.shape} != {source["Te"].shape}'
    assert ts_ne.shape == source['ne'].shape, f'{ts_ne.shape} != {source["ne"].shape}'
    # prepare_dataset log-transforms Te/ne, so a non-positive value would become
    # NaN and propagate silently through every layer. Linear interpolation of
    # positive channels cannot undershoot, but a spline can -- this is the
    # tripwire for that change.
    assert ts_Te.min() > 0 and ts_ne.min() > 0, 'non-positive TS profile values'

    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    np.savez(
        os.path.join(run_dir, 'data.npz'),
        rho=source['rho'],
        Te=ts_Te,
        ne=ts_ne,
        Zeff=source['Zeff'],
        vb=source['vb'],
        shot_nums=source['shot_nums'],
        snapshot_time_ms=source['snapshot_time_ms'],
    )

    # Carry the source metadata forward: prepare_dataset._load_runs reads
    # vb_channels/n_channels to check merged runs agree on channel ordering,
    # and the fetch counts still describe how these rows were selected.
    with open(os.path.join(source_run, 'metadata.json')) as f:
        metadata = json.load(f)
    metadata.update({
        'profile_source': 'thomson_ts_v3',
        'profile_arrays': [V3_TS_TE, V3_TS_NE],
        'derived_from': os.path.abspath(source_run),
        'derived_message': message,
        'derived_timestamp': now.isoformat(),
    })
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f'{len(rows)} rows over {len(np.unique(source["shot_nums"]))} shots -> {run_dir}')
    print(f'  Te  ZIPFIT [{source["Te"].min():.4g}, {source["Te"].max():.4g}]  '
          f'->  TS [{ts_Te.min():.4g}, {ts_Te.max():.4g}]')
    print(f'  ne  ZIPFIT [{source["ne"].min():.4g}, {source["ne"].max():.4g}]  '
          f'->  TS [{ts_ne.min():.4g}, {ts_ne.max():.4g}]')
    print('  vb, Zeff, shot_nums, snapshot_time_ms carried over unchanged')
    return run_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source_run', help='a realVBMaker.py run directory (measured VB)')
    parser.add_argument('-o', '--out-dir', default='real_validation_rawvb_ts')
    parser.add_argument('-m', '--message', default='')
    args = parser.parse_args()

    make_ts_variant(args.source_run, out_dir=args.out_dir, message=args.message)
