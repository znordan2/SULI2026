import os
import json
from datetime import datetime
import numpy as np

real_data_run = 'run_20260710_135725'
real_data_run_rawvb = 'run_20260713_164326'


calc_vb_data = np.load(os.path.join('..', 'real_validation', real_data_run, 'data.npz'))
raw_vb_data = np.load(os.path.join('..', 'real_validation_rawvb', real_data_run_rawvb, 'data.npz'))

# Match by shot number explicitly rather than relying on both runs happening
# to preserve the same relative order -- np.isin only checks membership, not
# position, and that order only lines up today because neither pipeline has
# reordered shots yet. intersect1d + return_indices gives index arrays into
# each side that are correct regardless of either array's internal order.
common_shots, calc_idx, raw_idx = np.intersect1d(
    calc_vb_data['shot_nums'], raw_vb_data['shot_nums'], return_indices=True
)
calc_vb_aligned = calc_vb_data['vb'][calc_idx]
raw_vb_aligned = raw_vb_data['vb'][raw_idx]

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
np.savez(save_path, shot_nums=common_shots, vb_residuals=log_residuals)

metadata = {
    'source_computed_run': real_data_run,
    'source_measured_run': real_data_run_rawvb,
    'n_shots_aligned': int(len(common_shots)),
    'n_channels': int(log_residuals.shape[1]),
    'n_nan_or_inf_entries': int(np.count_nonzero(~np.isfinite(log_residuals))),
    'timestamp': now.isoformat(),
}
with open(os.path.join(run_string, 'metadata.json'), 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"Aligned {len(common_shots)} shots, saved to {run_string}")
