import sys
sys.path.insert(0, '../Zeff_code(copy)')
from classes.class_signal import VBSignal
import MDSplus
import numpy as np
import os
import json
from datetime import datetime
from functools import partial
from concurrent.futures import ProcessPoolExecutor
from tqdm import tqdm

# Shots below this need calibration/vb_setup.xlsx + a PMT calibration folder,
# neither of which exists in this checkout -- every channel fails calibration
# identically, so every shot below this threshold would be dropped by
# min_valid_channels anyway. Skipping them up front avoids wasted MDSplus
# round-trips and the resulting error spam.
MIN_CALIBRATABLE_SHOT = 197761


def fetch_shot_vb_channels(shot, n_channels=16):
    """Pulls the raw, calibrated, baseline-corrected VB time-series for every
    channel of one shot, ONCE -- the measured OBSERVED signal, not the
    vbCalc forward-model estimate.

    A shot's raw VB signal is one continuous time-series regardless of how
    many snapshot times get sampled out of it, so this is fetched a single
    time per shot and windowed locally (see _window_average) for every
    snapshot time that shot has, instead of re-fetching the whole waveform
    per snapshot.

    Returns:
        List of length n_channels; element ch-1 is (time, observed) for that
        channel, or None if the channel wasn't error-free / had no data.
    """
    conn = MDSplus.Connection('atlas.gat.com')
    channels = [None] * n_channels
    vb_time = None
    try:
        conn.openTree('SPECTROSCOPY', shot)
        for ch in range(1, n_channels + 1):
            sig = VBSignal(shot=shot, channel=ch)
            vb_time = sig.grab_d3d_data(conn, vb_time)
            sig.filter_data()
            if sig.info['ERROR_FREE'] and len(sig.get_observed()) > 0:
                channels[ch - 1] = (sig.get_time(), sig.get_observed())
    finally:
        try:
            conn.closeTree('SPECTROSCOPY', shot)
        except Exception:
            pass
    return channels


def _window_average(channels, snapshot_time_ms, window_ms, n_channels):
    """Averages each channel's pre-fetched time-series over
    [snapshot_time_ms - window_ms/2, snapshot_time_ms + window_ms/2] --
    window_ms should match the effective averaging window of the Te/ne/Zeff
    tags this is being paired with, so all of Te/ne/vb/Zeff represent the
    same timescale and real per-sample noise gets averaged down instead of
    sampled once."""
    half_window = window_ms / 2
    brightness = np.full(n_channels, np.nan)
    for ch_idx, chan in enumerate(channels):
        if chan is None:
            continue
        time_arr, observed = chan
        mask = np.abs(time_arr - snapshot_time_ms) <= half_window
        if mask.sum() > 0:
            brightness[ch_idx] = observed[mask].mean()
    return brightness


def _fetch_one_shot(shot_and_times, n_channels, window_ms):
    """Fetches one shot's VB channels once, then windows them at every
    snapshot time that shot has.

    Args:
        shot_and_times: (shot, times) -- times is a list of snapshot times
            (ms) for this shot, in the order they should be returned in.

    Returns:
        (shot, list of brightness arrays, one per time in `times`) on
        success, or (shot, None) if the whole shot's fetch failed.
    """
    shot, times = shot_and_times
    try:
        channels = fetch_shot_vb_channels(shot, n_channels=n_channels)
        vb_rows = [_window_average(channels, t, window_ms, n_channels) for t in times]
        return shot, vb_rows
    except Exception as e:
        print(f"Skipping shot {shot}: {e}")
        return shot, None


def make_real_vb_data(shot_nums, snapshot_times, Te_profiles, ne_profiles, Zeff_vals,
                       n_channels=16, window_ms=20.0, min_valid_channels=4, max_workers=16,
                       out_dir='real_validation_rawvb', message=''):
    """Pulls real (measured) VB brightness for each shot and saves a
    data.npz/metadata.json in the same schema as realDataMaker.py -- except
    vb is the measured OBSERVED signal instead of the vbCalc forward-model
    output, so a trained model can be validated against real diagnostic
    noise/calibration instead of just real Te/ne/Zeff.

    Args:
        shot_nums, snapshot_times: Aligned per-shot arrays -- shot number and
            the profile-snapshot time (ms) to sample the VB signal at.
        Te_profiles, ne_profiles, Zeff_vals: Aligned per-shot arrays (same
            order/length as shot_nums), as saved by shotStats.py.
        n_channels: Number of VB channels to fetch per shot.
        window_ms: Total width (ms) of the window each channel's brightness
            is averaged over, centered on the shot's snapshot time (see
            _window_average).
        min_valid_channels: Minimum finite channels required to keep a shot
            (matches the Recon class's own >=4/16 threshold).
        max_workers: Process pool size. A *process* pool rather than a thread
            pool because only ~45% of per-shot time is the MDSplus round-trips
            (290 of them per shot); the other ~55% is GIL-bound numpy -- the
            2001-point Hamming filter in VBSignal.filter_data plus
            calibrate_signal, per channel. Threads therefore saturate at ~16
            workers (measured 0.223 s/shot at 8, 0.160 at 16, 0.167 at 32),
            while processes escape the GIL and reach 0.127 s/shot at 16.
            Each worker opens its own MDSplus.Connection inside
            fetch_shot_vb_channels, so nothing is shared across processes.
        out_dir: Parent directory the timestamped output run is saved under.
        message: Free-text note saved into metadata.json.

    Returns:
        Path to the saved run directory.
    """
    start_time = datetime.now()

    shot_nums = np.asarray(shot_nums)
    snapshot_times = np.asarray(snapshot_times)
    Te_profiles = np.asarray(Te_profiles)
    ne_profiles = np.asarray(ne_profiles)
    Zeff_vals = np.asarray(Zeff_vals)

    calibratable = shot_nums >= MIN_CALIBRATABLE_SHOT
    n_pre_skipped = int((~calibratable).sum())
    shot_nums_run = shot_nums[calibratable]
    snapshot_times_run = snapshot_times[calibratable]
    Te_run = Te_profiles[calibratable]
    ne_run = ne_profiles[calibratable]
    Zeff_run = Zeff_vals[calibratable]

    # Group rows by shot, preserving each row's original index and time, so
    # a shot's raw VB channels are fetched once regardless of how many
    # snapshot times (rows) that shot has.
    shot_to_rows = {}
    for i, (shot, t) in enumerate(zip(shot_nums_run, snapshot_times_run)):
        shot_to_rows.setdefault(shot, []).append((i, t))
    unique_shots = list(shot_to_rows.keys())
    shot_times_list = [[t for _, t in shot_to_rows[shot]] for shot in unique_shots]

    worker = partial(_fetch_one_shot, n_channels=n_channels, window_ms=window_ms)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        shot_results = list(tqdm(
            executor.map(worker, zip(unique_shots, shot_times_list)),
            total=len(unique_shots),
        ))

    # Expand each shot's per-time results back out to per-row brightness,
    # aligned with Te_run/ne_run/Zeff_run's original row order.
    vb_by_row = [None] * len(shot_nums_run)
    for shot, vb_rows in shot_results:
        if vb_rows is None:
            continue
        row_indices = [i for i, _ in shot_to_rows[shot]]
        for row_idx, vb in zip(row_indices, vb_rows):
            vb_by_row[row_idx] = vb

    kept_shots, kept_vb, kept_idx = [], [], []
    n_failed = 0
    for i, vb in enumerate(vb_by_row):
        if vb is None:
            n_failed += 1
            continue
        if np.isfinite(vb).sum() >= min_valid_channels:
            kept_shots.append(shot_nums_run[i])
            kept_vb.append(vb)
            kept_idx.append(i)

    kept_idx = np.array(kept_idx, dtype=int)
    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    np.savez(
        os.path.join(run_dir, 'data.npz'),
        # rho isn't used to compute anything here (vb is measured, not
        # forward-modelled) but it's part of the run schema dataMaker.py and
        # realDataMaker.py both write, and prepare_dataset._load_runs reads it
        # to check that merged runs share a profile grid. Without it this run
        # can't be used as training data, only as a validation target.
        rho=np.linspace(0, 1, Te_run.shape[1]),
        Te=Te_run[kept_idx],
        ne=ne_run[kept_idx],
        Zeff=Zeff_run[kept_idx],
        vb=np.array(kept_vb),
        shot_nums=np.array(kept_shots),
        snapshot_time_ms = snapshot_times_run[kept_idx]
    )

    metadata = {
        # Same reason as rho above -- _load_runs checks channel ordering
        # agrees across merged runs.
        'vb_channels': [f'vb{i + 1}' for i in range(n_channels)],
        'n_samples_total': int(len(shot_nums)),
        'n_samples_skipped_uncalibratable': n_pre_skipped,
        'n_samples_attempted': int(len(shot_nums_run)),
        'n_unique_shots_fetched': int(len(unique_shots)),
        'n_samples_failed': n_failed,
        'n_samples_kept': int(len(kept_shots)),
        'n_channels': n_channels,
        'window_ms': window_ms,
        'min_valid_channels': min_valid_channels,
        'min_calibratable_shot': MIN_CALIBRATABLE_SHOT,
        'message': message,
        'generation_time_seconds': (now - start_time).total_seconds(),
        'timestamp': now.isoformat(),
    }
    with open(os.path.join(run_dir, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"Kept {len(kept_shots)}/{len(shot_nums)} shots "
          f"({n_pre_skipped} skipped below shot {MIN_CALIBRATABLE_SHOT}, {n_failed} failed outright)")
    return run_dir


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='Pull measured VB for one shot split, on the _v3 row set')
    # Which split to fetch used to be a hardcoded constant, which is how the
    # val run ended up built from _v2 rows and the test run from _v3 -- the two
    # were then not comparable, and ts_profile_variant.py refused the val one.
    parser.add_argument('--split', default='test', choices=('train', 'val', 'test'),
                        help='shot split to fetch (default test)')
    parser.add_argument('-m', '--message', default=None, help='override the run message')
    args = parser.parse_args()

    # _v3, not _v2: these rows are restricted to slices with usable tangential
    # TS, which is what ts_profile_variant.py matches against. A run built from
    # _v2 has rows that do not exist in _v3 and cannot be twinned.
    tok = os.path.join('..', '..', 'toksearch')
    Te_profiles = np.load(os.path.join(tok, 'Te_profiles_v3.npy'))
    ne_profiles = np.load(os.path.join(tok, 'ne_profiles_v3.npy'))
    Zeff_vals = np.load(os.path.join(tok, 'Zeff_scalar_vals_v3.npy'))
    shot_nums = np.load(os.path.join(tok, 'shot_nums_v3.npy'))
    shot_times = np.load(os.path.join(tok, 'shot_times_v3.npy'))

    splits = np.load(os.path.join(tok, 'shot_splits_v2.npz'))
    split_mask = np.isin(shot_nums, splits[f'{args.split}_shots'])

    message = args.message or (
        f'Real VB from {args.split} shots ({datetime.now():%Y-%m-%d}), _v3 rows '
        f'(slices with usable tangential TS)')
    run_dir = make_real_vb_data(
        shot_nums[split_mask], shot_times[split_mask], Te_profiles[split_mask],
        ne_profiles[split_mask], Zeff_vals[split_mask], message=message,
    )
    print('Saved to:', run_dir)
