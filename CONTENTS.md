# SULI2026 — Repository Contents

This is a table of contents for the repository, kept separate from `README.md`
(which describes the project's goals/narrative). Its job is to say, for every
important file and directory, what it is and how it fits together — useful
once the repo has grown past what fits in your head at once.

The project has two halves that don't share code: an **older exploratory
half** (`cherabSyntheticData/`, `freeGS/`, `plasmaProfileGeneration/`) from
early synthetic-data experiments, and the **active pipeline**
(`dataAcquisition/` + `nn/`) that produces and trains on the current
synthetic + real DIII-D datasets. The active pipeline is documented in depth
below; the older directories get a short pointer each.

---

## Active pipeline: `dataAcquisition/` + `nn/`

The end-to-end flow is:

```
real DIII-D shots (MDSplus)
        |
        v
dataAcquisition/shotStats.py          -- pull real Te/ne/Zeff profiles + snapshot times
        |
        v
dataAcquisition/databaseBuilding/
    distributions.py + dataMaker.py   -- sample synthetic Te/ne/Zeff, compute synthetic VB
    realDataMaker.py                  -- compute VB for *real* profiles (forward model)
    realVBMaker.py                    -- pull *measured* VB for real shots (MDSplus)
        |
        v
nn/prepare_dataset.py                -- filter/split/normalize synthetic data for training
nn/train.py                          -- train MLP on synthetic data
nn/evaluate.py                       -- score on synthetic test split
nn/validate_real.py                  -- score trained model against real shot data
```

### `dataAcquisition/` — top level

Pulls and characterizes real DIII-D shot data, and provides the physics
building blocks (VB forward model, Gaunt factor, MDSplus access) used by
`databaseBuilding/`.

| File | Purpose |
|---|---|
| `d3ddata.py` | `d3dsignal` class — the core MDSplus data-fetch wrapper (falls back to PTdata automatically). Nearly everything else that talks to MDSplus goes through this. |
| `d3d_db.py` | `db_query()` — runs SQL queries against the D3DRDB shot-summary database (requires a `.sybase_login` credentials file). |
| `shotStats.py` | Pulls the real shot-parameter table (via `d3d_db.py`) and, per shot, real Te/ne profiles + scalar Zeff + the snapshot time those were taken at (via `d3ddata.py`). Saves `Te_profiles.npy`, `ne_profiles.npy`, `Zeff_scalar_vals.npy`, `shot_nums.npy`, `shot_times.npy` — all row-aligned. Also produces the shot-distribution plots (`shot_distributions.png`, `geometry_pairplot.png`, `profile_distributions.png`). |
| `analyticVB.py` | Original scratch derivation of the chord-integrated VB brightness calculation (`vbCalc`) for a single shot — superseded by the reusable `databaseBuilding/emissions.py`, kept for reference/history. |
| `gaunt.py` | Maxwellian-averaged free-free Gaunt factor lookup (`MaxwellianFreeFreeGauntFactor`), built from a cached grid in `gaunt.json`. Used by both the synthetic (`emissions.py`) and real (`realVBMaker.py`'s upstream `dataMaker.py`) VB calculations. |
| `distributionSampling.py` | Early exploration of fitting distributions (Gaussian/KDE) to shot-parameter columns from `shotParams.csv` — precursor to `databaseBuilding/distributions.py`. |
| `mdsTest1.py`, `omfitProfiles.py` | One-off scratch/test scripts for exploring MDSplus tags and OMFIT profile classes. Not part of the pipeline. |
| `vb_spatial_june_2023_jul_update.csv` | VB sightline/chord geometry (16 channels) — the single source of truth for chord positions, used by both the synthetic forward model (`emissions.py`) and the real VB puller (`realVBMaker.py`, via a copy placed under `Zeff_code(copy)/calibration/spatial/`). |
| `shotParams.csv` | Cached output of `shotStats.py`'s SQL query (shot-level scalar parameters). |
| `Te_profiles.npy`, `ne_profiles.npy`, `Zeff_scalar_vals.npy`, `shot_nums.npy`, `shot_times.npy` | Row-aligned real-shot arrays produced by `shotStats.py` — the input to `databaseBuilding/realDataMaker.py` and `realVBMaker.py`. |
| `notes.md` | Short scratch notes pointing at `Zeff_code(copy)` and chord positions. |

### `dataAcquisition/databaseBuilding/` — synthetic + real dataset construction

| File | Purpose |
|---|---|
| `distributions.py` | `scalarDistribution`/profile-sampling classes — fits Gaussian-KDE models to real shot parameters and Te/ne profiles (from `shotStats.py`'s output), then samples synthetic profiles from them. |
| `equilibrium_geometry.py` | Builds a single frozen reference plasma equilibrium (R/Z grid, psi_n, rho_tor mapping) from one real shot, saved under `frozen_geometry/`. All synthetic and real VB chord mapping uses this one frozen equilibrium rather than refetching one per shot. |
| `frozen_geometry/` | Output of `equilibrium_geometry.py` — `R_grid.npy`, `Z_grid.npy`, `psin.npy`, `psin2d.npy`, `rho_tor.npy`, `shot_num.txt`. |
| `emissions.py` | `visibleBremsstrahlung` class — the reusable VB forward model. Maps each of the 16 sightlines (from `vb_spatial_...csv`) onto the frozen equilibrium, then integrates Maxwellian-averaged bremsstrahlung emissivity (`vbCalc`, ported from `analyticVB.py`) along the chord using given Te/ne/Zeff(rho) profiles + `gaunt.py`. |
| `dataMaker.py` | Samples synthetic Te/ne/Zeff profiles (via `distributions.py`) and runs them through `emissions.py` to build a synthetic (Te, ne, Zeff, vb) dataset. Output: `synthetic_testing_data/run_<timestamp>/{data.npz, metadata.json}`. |
| `probe_zeff_fit.py` | One-off check of whether real shots have a Zeff profile already reconstructed in the MDSplus tree (`\ZEFF_FIT`/`\ZEFF`) — informs whether Zeff needs the full `Zeff_code(copy)` reconstruction pipeline or can be pulled directly. |
| `realDataMaker.py` | Takes real Te/ne/Zeff (`shotStats.py`'s output) and runs them through the *same* `emissions.py` forward model as `dataMaker.py`, producing a **computed** (simulated) VB brightness for real shots. Output: `real_validation/run_<timestamp>/{data.npz, metadata.json}` — same schema as `dataMaker.py`, so it's a drop-in for `prepare_dataset.py`/`validate_real.py`. |
| `realVBMaker.py` | Pulls the **measured** VB brightness (not computed) for real shots directly from MDSplus, via the `Zeff_code(copy)` `VBSignal` class (calibrated, baseline-corrected). Skips shots below shot 197761 (need calibration files this repo doesn't have) and parallelizes fetches with a thread pool. Output: `real_validation_rawvb/run_<timestamp>/{data.npz, metadata.json}` — same schema, but `vb` is genuine diagnostic signal instead of a forward-model estimate. This is what makes real validation a real generalization test rather than a near-tautology. |
| `real_validation/`, `real_validation_rawvb/` | Output run directories from `realDataMaker.py` / `realVBMaker.py` respectively. |
| `synthetic_testing_data/` | Output run directories from `dataMaker.py`. |
| `data_check.ipynb` | Scratch notebook for sanity-checking a `data.npz` run (e.g. counting NaN VB channels). |

### `dataAcquisition/Zeff_code(copy)/` — legacy VB/Zeff reconstruction codebase

A copied-in (not authored here) codebase for the full VB → Zeff reconstruction
pipeline used historically at DIII-D. Only a small slice of it (`VBSignal` in
`classes/class_signal.py`, for pulling+calibrating raw VB signal) is used by
the active pipeline (via `realVBMaker.py`); the rest (`class_recon.py`'s full
Tikhonov-regularized Zeff inversion, `mock_generators/`, `plotting_routines/`,
`code_testers/`) is reference material, not wired into `nn/`. Two things were
patched here to make `VBSignal` usable from this checkout:
- `general_files/utilities.py::get_parent_directory()` — was hardcoded to
  find a `"VB_d3d"` folder name from the original repo; fixed to resolve
  structurally instead.
- `calibration/spatial/vb_spatial_june_2023_jul_update.txt` — recreated from
  `dataAcquisition/vb_spatial_june_2023_jul_update.csv` (same columns), since
  the calibration folder was never copied over.

Note: shots between 181150–197760 additionally need `calibration/vb_setup.xlsx`
and a PMT calibration folder that still don't exist here — `realVBMaker.py`
works around this by skipping that shot range rather than needing those files.

### `nn/` — model training pipeline

| File | Purpose |
|---|---|
| `prepare_dataset.py` | Loads one or more `dataMaker.py`-style synthetic runs, drops physically-implausible samples (Te/ne/Zeff outside percentile bounds from the real shot database), splits train/val/test, subsamples the Te/ne rho-grid to a fixed set of columns, log-transforms + z-scores Te/ne/vb (fitting stats on train only), and saves everything (including the frozen normalization stats) to `prepared_data/run_<timestamp>/`. |
| `train.py` | Trains a model from the registry (`models/`) on a `prepare_dataset.py` run; checkpoints best-val-loss weights, supports early stopping, saves loss curves + full config to `trained_models/run_<timestamp>/`. |
| `evaluate.py` | Scores a trained model on its own synthetic test split; saves predicted-vs-true / residuals / loss-curve plots and `eval_metrics.json` under `trained_models/run_.../plots/`. |
| `validate_real.py` | Scores a trained model against **real** shot data instead of the synthetic test split — loads the model's frozen normalization stats (must come from the exact `prepared_data` run it trained on), transforms real Te/ne/vb the same way, and reports MAE/RMSE/bias/R². Filters out shots with any missing (NaN) or non-positive VB channel first (`_filter_complete_channels`), since either would silently propagate to NaN through the log-transform. Works against either `real_validation/` (computed vb) or `real_validation_rawvb/` (measured vb) runs. Saves to `trained_models/run_.../real_validation/`. |
| `runnerNN.py` | Glues the above into one call (`run_nn_pipeline`: prepare → train → evaluate) and a `sweep_hyperparams()` helper for grid search. |
| `paramSweep.py` | Runs `sweep_hyperparams()` over MLP architecture/dropout/activation grids, saving results to `sweeps/sweep_<timestamp>.json`. |
| `analyze_sweep.py` | Loads a sweep JSON, ranks by RMSE, and prints grouped stats by dropout/activation to pick the best hyperparameters. |
| `models/mlp.py` | The `MLP` model — configurable hidden dims, dropout, and activation (`relu`/`leaky_relu`/`tanh`/`gelu`). |
| `models/__init__.py` | Model registry (`registry_dict`, `get_model()`) — currently just `'mlp'`. |
| `prepared_data/` | Output run directories from `prepare_dataset.py` (`data.npz` with train/val/test splits + frozen normalization stats, `metadata.json` with filter/split provenance). |
| `trained_models/` | Output run directories from `train.py` (`best_model.pt`, `metadata.json`, and after `evaluate.py`/`validate_real.py` run, `plots/` and `real_validation/`). |
| `sweeps/` | Output JSON files from `paramSweep.py`. |
| `real_val_plots/` | Early scratch output from a manual `validate_real.py` run (plots only, predates `real_metrics.json` saving). |

**Key thing to know when validating against real data:** a trained model's
frozen `vb_mean`/`vb_std`/`Te_mean`/etc. live in the *specific*
`prepared_data/run_...` it was trained on (check `trained_models/run_.../metadata.json`'s
`data_run` field) — using a different run's stats will silently transform
real data incorrectly.

---

## Older / exploratory directories (not part of the active pipeline)

| Directory | Purpose |
|---|---|
| `cherabSyntheticData/` | Early synthetic-VB-data pipeline built on the Cherab fusion spectroscopy modeling code — camera/diagnostic placement tests, an example equilibrium+plasma model, and test plots. Superseded by `dataAcquisition/databaseBuilding/emissions.py`'s lighter-weight forward model. |
| `freeGS/` | FreeGS Grad-Shafranov equilibrium solver experiments — generating/scanning DIII-D EFIT equilibria (`equilibriumSampling.py`), plus a Zeff/bremsstrahlung demo (`zeff_brem_demo.py`) and a library of test `.geqdsk` equilibrium files. |
| `plasmaProfileGeneration/` | Just `mtanhFunc.py` — a modified-tanh profile parameterization function, likely for generating Te/ne profile shapes. |

---

## Everything else at the top level

| Item | Purpose |
|---|---|
| `README.md` | Project narrative/goals (kept separate from this file). |
| `.gitignore`, `.vscode/`, `.claude/` | Editor/tooling config, not project content. |
