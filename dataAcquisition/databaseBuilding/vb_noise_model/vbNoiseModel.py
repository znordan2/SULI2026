import os
import json
from datetime import datetime
import numpy as np
import pandas as pd

# TODO: fill in with the run directories produced by realDataMaker.py and
# realVBMaker.py's train_shots-restricted reruns.
real_data_run = 'run_20260730_103035'
real_data_run_rawvb = 'run_20260728_175404'


calc_vb_data = np.load(os.path.join('..', 'real_validation', real_data_run, 'data.npz'))
raw_vb_data = np.load(os.path.join('..', 'real_validation_rawvb', real_data_run_rawvb, 'data.npz'))

# Match on (shot, snapshot_time_ms) rather than shot alone -- both sides now
# carry multiple snapshots per shot (time-resolved sampling), and matching
# by shot number only (e.g. via np.intersect1d) would silently pair a
# measured brightness at one snapshot time against a computed brightness
# from a different, arbitrary time for the same shot. Both snapshot_time_ms
# columns trace back to the same shot_times.npy values, so an exact-float
# merge lines up correctly.
calc_df = pd.DataFrame({
    'shot': calc_vb_data['shot_nums'],
    'snapshot_time_ms': calc_vb_data['snapshot_time_ms'],
    'calc_idx': np.arange(len(calc_vb_data['shot_nums'])),
})
raw_df = pd.DataFrame({
    'shot': raw_vb_data['shot_nums'],
    'snapshot_time_ms': raw_vb_data['snapshot_time_ms'],
    'raw_idx': np.arange(len(raw_vb_data['shot_nums'])),
})
matched = calc_df.merge(raw_df, on=['shot', 'snapshot_time_ms'], how='inner')

calc_vb_aligned = calc_vb_data['vb'][matched['calc_idx'].to_numpy()]
raw_vb_aligned = raw_vb_data['vb'][matched['raw_idx'].to_numpy()]
common_shots = matched['shot'].to_numpy()
common_times = matched['snapshot_time_ms'].to_numpy()

# NaN/-inf where measured vb was missing or non-positive (baseline correction
# can push a near-zero real signal slightly negative). Left in rather than
# dropping the whole shot, since each channel's residual distribution will
# later be characterized independently -- consumers should use nan-aware
# reductions (np.nanmean/np.nanstd) or filter per-channel before sampling.
with np.errstate(invalid='ignore', divide='ignore'):
    log_residuals = np.log(raw_vb_aligned) - np.log(calc_vb_aligned)

now = datetime.now()
run_string = f"run_{now.strftime('%Y%m%d_%H%M%S')}"
os.makedirs(run_string, exist_ok=True)
save_path = os.path.join(run_string, 'data')
np.savez(save_path, shot_nums=common_shots, snapshot_time_ms=common_times, vb_residuals=log_residuals)

metadata = {
    'source_computed_run': real_data_run,
    'source_measured_run': real_data_run_rawvb,
    'n_rows_aligned': int(len(matched)),
    'n_shots_aligned': int(len(np.unique(common_shots))),
    'n_channels': int(log_residuals.shape[1]),
    'n_nan_or_inf_entries': int(np.count_nonzero(~np.isfinite(log_residuals))),
    'timestamp': now.isoformat(),
}
with open(os.path.join(run_string, 'metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"Aligned {len(matched)} rows across {len(np.unique(common_shots))} shots, saved to {run_string}")
