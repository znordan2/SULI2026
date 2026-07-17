import sys
sys.path.insert(0, '../Zeff_code(copy)')
from classes.class_signal import VBSignal
import MDSplus
import numpy as np
import os
import json
from datetime import datetime
from functools import partial
from concurrent.futures import ThreadPoolExecutor
from tqdm import tqdm

# Shots below this need calibration/vb_setup.xlsx + a PMT calibration folder,
# neither of which exists in this checkout -- every channel fails calibration
# identically, so every shot below this threshold would be dropped by
# min_valid_channels anyway. Skipping them up front avoids wasted MDSplus
# round-trips and the resulting error spam.
MIN_CALIBRATABLE_SHOT = 197761


def fetch_raw_vb(shot, snapshot_time_ms, n_channels=16, window_ms=20.0):
    """Pulls calibrated, baseline-corrected VB brightness for one shot,
    one value per channel -- the measured OBSERVED signal, not the vbCalc
    forward-model estimate.

    Each channel's value is the mean of its (filtered, baseline-corrected)
    signal over [snapshot_time_ms - window_ms/2, snapshot_time_ms + window_ms/2],
    rather than a single interpolated point -- window_ms should match the
    effective averaging window of the Te/ne/Zeff tags this is being paired
    with, so all of Te/ne/vb/Zeff represent the same timescale and real
    per-sample noise gets averaged down instead of sampled once.
    """
    conn = MDSplus.Connection('atlas.gat.com')
    brightness = np.full(n_channels, np.nan)
    vb_time = None
    half_window = window_ms / 2
    try:
        conn.openTree('SPECTROSCOPY', shot)
        for ch in range(1, n_channels + 1):
            sig = VBSignal(shot=shot, channel=ch)
            vb_time = sig.grab_d3d_data(conn, vb_time)
            sig.filter_data()
            if sig.info['ERROR_FREE'] and len(sig.get_observed()) > 0:
                mask = np.abs(sig.get_time() - snapshot_time_ms) <= half_window
                if mask.sum() > 0:
                    brightness[ch - 1] = sig.get_observed()[mask].mean()
    finally:
        try:
            conn.closeTree('SPECTROSCOPY', shot)
        except Exception:
            pass
    return brightness


def _fetch_one(shot_and_time, n_channels, window_ms):
    shot, t = shot_and_time
    try:
        return shot, fetch_raw_vb(shot, t, n_channels=n_channels, window_ms=window_ms)
    except Exception as e:
        print(f"Skipping shot {shot}: {e}")
        return shot, None


def make_real_vb_data(shot_nums, snapshot_times, Te_profiles, ne_profiles, Zeff_vals,
                       n_channels=16, window_ms=20.0, min_valid_channels=4, max_workers=8,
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
            fetch_raw_vb).
        min_valid_channels: Minimum finite channels required to keep a shot
            (matches the Recon class's own >=4/16 threshold).
        max_workers: Thread pool size for concurrent MDSplus fetches (same
            pattern as shotStats.py -- these are I/O-bound network calls).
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

    worker = partial(_fetch_one, n_channels=n_channels, window_ms=window_ms)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        results = list(tqdm(
            executor.map(worker, zip(shot_nums_run, snapshot_times_run)),
            total=len(shot_nums_run),
        ))

    kept_shots, kept_vb, kept_idx = [], [], []
    n_failed = 0
    for i, (shot, vb) in enumerate(results):
        if vb is None:
            n_failed += 1
            continue
        if np.isfinite(vb).sum() >= min_valid_channels:
            kept_shots.append(shot)
            kept_vb.append(vb)
            kept_idx.append(i)

    kept_idx = np.array(kept_idx, dtype=int)
    now = datetime.now()
    run_dir = os.path.join(out_dir, f"run_{now.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(run_dir, exist_ok=True)

    np.savez(
        os.path.join(run_dir, 'data.npz'),
        Te=Te_run[kept_idx],
        ne=ne_run[kept_idx],
        Zeff=Zeff_run[kept_idx],
        vb=np.array(kept_vb),
        shot_nums=np.array(kept_shots),
    )

    metadata = {
        'n_samples_total': int(len(shot_nums)),
        'n_samples_skipped_uncalibratable': n_pre_skipped,
        'n_samples_attempted': int(len(shot_nums_run)),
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
    Te_profiles = np.load('../Te_profiles.npy')
    ne_profiles = np.load('../ne_profiles.npy')
    Zeff_vals = np.load('../Zeff_scalar_vals.npy')
    shot_nums = np.load('../shot_nums.npy')
    shot_times = np.load('../shot_times.npy')

    run_dir = make_real_vb_data(
        shot_nums, shot_times, Te_profiles, ne_profiles, Zeff_vals,
        message='Real (measured) VB brightness dataset, for validating trained models against real diagnostic signals.',
    )
    print('Saved to:', run_dir)
