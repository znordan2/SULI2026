# SULI2026 — Repository Contents

This is a table of contents for the repository, kept separate from `README.md`
(which describes the project's goals/narrative). Its job is to say, for every
important file and directory, what it is and how it fits together — useful
once the repo has grown past what fits in your head at once.

Two companions: `RESULTS.md` records what has been measured and ruled out, and
`NEXT_STEPS.md` records what to pursue next — chiefly the prediction-slope
(attenuation) problem, which is the largest open issue and is not written up
anywhere else.

The project has two halves that don't share code: an **older exploratory
half** (`cherabSyntheticData/`, `freeGS/`, `plasmaProfileGeneration/`) from
early synthetic-data experiments, and the **active pipeline**
(`dataAcquisition/` + `nn/`) that produces and trains on the current
synthetic + real DIII-D datasets. The active pipeline is documented in depth
below; the older directories get a short pointer each.

---

## Active pipeline: `toksearch/` + `dataAcquisition/` + `nn/`

The end-to-end flow is:

```
real DIII-D shots (MDSplus)
        |
        v
toksearch/shotStatsV2.py              -- pull real Te/ne/Zeff profiles + snapshot times
                                         (writes the *_v2 arrays; supersedes
                                          dataAcquisition/shotStats.py)
dataAcquisition/databaseBuilding/shotSplitting.py
                                      -- leak-free per-shot train/val/test split
                                         (writes toksearch/shot_splits_v2.npz)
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

### `toksearch/` — the real-shot profile database (current source of truth)

Rebuilds the real-shot arrays using the `toksearch` framework instead of the
per-shot MDSplus loop in `shotStats.py`. The key difference is **time
resolution**: `shotStats.py` took one snapshot per shot, while `shotStatsV2.py`
emits one row per accepted flattop time-slice (≥100 ms apart), so a shot
contributes many rows and `shot_nums_v2.npy` repeats. Every consumer in
`dataAcquisition/databaseBuilding/` and `nn/` reads these `_v2` files.

| File | Purpose |
|---|---|
| `shotStatsV2.py` | The v1 replacement. Fetches CPASMA/Te/ne/Zeff + EFIT shaping (KAPPA/TRITOP/TRIBOT) over a `toksearch` pipeline, subsamples flattop times, and writes the row-aligned arrays below plus `shotParams_v2.csv`. Also fetches **raw Thomson scattering** (core + tangential) and maps it to `rho_tor` via EFIT `PSIRZ`/`RHOVN`, emitting TS profiles on the *same rows* as ZIPFIT — see "ZIPFIT vs TS" below. Reduction runs inside the pipeline (`reduce_record` as a `map` step) rather than over collected traces, because the raw TS + `PSIRZ` history is ~7 MB/shot and would need tens of GB across the shot population. `--max-shots N` runs a staged subset. |
| `Te_profiles_v2.npy`, `ne_profiles_v2.npy`, `Zeff_scalar_vals_v2.npy`, `shot_nums_v2.npy`, `shot_times_v2.npy` | Row-aligned real-shot arrays (194,933 rows over 5,324 unique shots) — the input to `dataMaker.py`, `realDataMaker.py`, `realVBMaker.py`, `perturbation_calibrate.py`, and `nn/prepare_dataset.py`. |
| `shot_splits_v2.npz`, `shot_splits_v2.json` | Per-shot train/val/test split (3155/675/675 unique shots) written by `databaseBuilding/shotSplitting.py`. Split is on *shot number*, not row, so time-slices from one shot can't straddle the boundary. **Which split a run's shots came from is not visible in its directory name** — `validate_real.py` now records a `split_composition` in every metrics json, after the runs behind RESULTS.md §10–11 turned out to be test shots described as validation (see §12). |
| `equilibrium_features_v2.npz` | Per-row KAPPA/TRITOP/TRIBOT, aligned to the arrays above. Used by `prepare_dataset.py`'s `use_equilibrium_features` and `validate_real.py`. |
| `shotParams_v2.csv` | Shot-level scalar summary table — merged against by `validate_real.py::categorize_outliers`. |
| `frozen_geometry_v2/` | Per-shot frozen equilibria (100 shots chosen by `filter_for_frozen_geom.py`) for per-sample geometry in `dataMaker.py`. |
| `Te_profiles_ts_v3.npy`, `ne_profiles_ts_v3.npy` | Raw-TS profiles on `rho_common`, row-aligned with the `_v3` arrays above — drop-in replacements for the ZIPFIT profiles. |
| `ts_channels_v3.npz` | Per-row raw mapped TS channels (`rho`, `Te`, `Te_err`, `ne`, `ne_err`), padded to 64 and NaN-filled, float32 (~250 MB full-database). Kept so the radial representation can be revised offline without re-running the pipeline. |
| `ts_quality_v3.npz` | Per-row TS diagnostics — valid-channel count, rho span, max rho gap, and per-system time offset from the slice. Recorded, not filtered on. |
| `ts_vs_zipfit_viewer.py` | Builds a self-contained HTML viewer for one shot (`python ts_vs_zipfit_viewer.py 190012`). Runs `shotStatsV2`'s own pipeline for that shot (~1 s) so it shows exactly what the database build produces, then embeds every accepted slice for client-side scrubbing — no display, server, or extra packages needed. Plots TS channels with error bars over the interpolated line against ZIPFIT, plus a TS/ZIPFIT ratio panel. |
| `reccurentShotsCollect.py`, `find_flattop_shots.py`, `filter_for_frozen_geom.py`, `pairplotMake.py`, `equilibrium_features_prototype.py`, `reference_shot_fetch.py` | Supporting collection/selection/plotting scripts. |

#### ZIPFIT vs TS

`shotStatsV2.py` emits both profile sources on identical rows so a model can be
trained on either with nothing else changing. The motivation is causality:
ZIPFIT is a whole-shot fit, so its profile at time *t* is informed by data from
after *t* and cannot exist at runtime. TS at time *t* comes from the laser pulse
at time *t*.

Two facts about TS shape the implementation:

- The **core** system is a vertical chord at fixed R = 1.94 m and the magnetic
  axis sits near R = 1.75 m, so it never reaches the axis — core TS bottoms out
  near rho ≈ 0.3. Everything inside that comes from the **tangential** system,
  which is therefore required; slices without it are dropped rather than emitted
  with a hollow core. Tangential is present for ~96% of shots.
- Channel counts change over the shot range (core 44 → 42, tangential 10 → 14
  around shot ~203000), so raw channels can't feed a fixed-width network.
  Everything is projected onto `rho_common` by **sorted linear interpolation,
  deliberately unsmoothed** — fitting here would reintroduce the modelling step
  that motivated leaving ZIPFIT.

Quality cuts are ported from `quickfit/D3D/fetch_data.py::load_ts`, which encodes
them in the *sign* of the error bar rather than dropping points. The rho mapping
was cross-checked against `quickfit`'s `eqm.rz2rho`: within 0.004 in rho outside
rho = 0.2 (`rho_common` bin width is 0.0101), degrading to ~0.02 near the axis
where rho_tor ∝ √ψ_norm is ill-conditioned and quickfit integrates *q* instead of
reading `RHOVN`.

Outputs use a `_v3` suffix, not `_v2`: requiring usable tangential TS makes the
row set a strict subset of the `_v2` arrays, which much of the repo still reads.
Nothing overwrites them.

### `dataAcquisition/` — top level

Pulls and characterizes real DIII-D shot data, and provides the physics
building blocks (VB forward model, Gaunt factor, MDSplus access) used by
`databaseBuilding/`.

| File | Purpose |
|---|---|
| `d3ddata.py` | `d3dsignal` class — the core MDSplus data-fetch wrapper (falls back to PTdata automatically). Nearly everything else that talks to MDSplus goes through this. |
| `d3d_db.py` | `db_query()` — runs SQL queries against the D3DRDB shot-summary database (requires a `.sybase_login` credentials file). |
| `shotStats.py` | **Superseded by `toksearch/shotStatsV2.py`** — no pipeline script reads its output any more. Pulls the real shot-parameter table (via `d3d_db.py`) and, per shot, real Te/ne profiles + scalar Zeff + the snapshot time those were taken at (via `d3ddata.py`). Saves `Te_profiles.npy`, `ne_profiles.npy`, `Zeff_scalar_vals.npy`, `shot_nums.npy`, `shot_times.npy` — all row-aligned. Also produces the shot-distribution plots (`shot_distributions.png`, `geometry_pairplot.png`, `profile_distributions.png`). |
| `analyticVB.py` | Original scratch derivation of the chord-integrated VB brightness calculation (`vbCalc`) for a single shot — superseded by the reusable `databaseBuilding/emissions.py`, kept for reference/history. |
| `gaunt.py` | Maxwellian-averaged free-free Gaunt factor lookup (`MaxwellianFreeFreeGauntFactor`), built from a cached grid in `gaunt.json`. Used by both the synthetic (`emissions.py`) and real (`realVBMaker.py`'s upstream `dataMaker.py`) VB calculations. |
| `distributionSampling.py` | Early exploration of fitting distributions (Gaussian/KDE) to shot-parameter columns from `shotParams.csv` — precursor to `databaseBuilding/distributions.py`. |
| `mdsTest1.py`, `omfitProfiles.py` | One-off scratch/test scripts for exploring MDSplus tags and OMFIT profile classes. Not part of the pipeline. |
| `vb_spatial_june_2023_jul_update.csv` | VB sightline/chord geometry (16 channels) — the single source of truth for chord positions, used by both the synthetic forward model (`emissions.py`) and the real VB puller (`realVBMaker.py`, via a copy placed under `Zeff_code(copy)/calibration/spatial/`). |
| `shotParams.csv` | Cached output of `shotStats.py`'s SQL query (shot-level scalar parameters). |
| `Te_profiles.npy`, `ne_profiles.npy`, `Zeff_scalar_vals.npy`, `shot_nums.npy`, `shot_times.npy`, `shot_splits.npz`, `shotParams.csv` | **Stale v1 copies, no longer read by anything.** The pipeline now consumes the `_v2` arrays under `toksearch/` (see below). Kept only as the output location of the superseded `shotStats.py`. |
| `notes.md` | Short scratch notes pointing at `Zeff_code(copy)` and chord positions. |

### `dataAcquisition/databaseBuilding/` — synthetic + real dataset construction

| File | Purpose |
|---|---|
| `distributions.py` | `scalarDistribution`/profile-sampling classes — fits Gaussian-KDE models to real shot parameters and Te/ne profiles (from `shotStats.py`'s output), then samples synthetic profiles from them. |
| `equilibrium_geometry.py` | Builds a single frozen reference plasma equilibrium (R/Z grid, psi_n, rho_tor mapping) from one real shot, saved under `frozen_geometry/`. All synthetic and real VB chord mapping uses this one frozen equilibrium rather than refetching one per shot. |
| `frozen_geometry/` | Output of `equilibrium_geometry.py` — `R_grid.npy`, `Z_grid.npy`, `psin.npy`, `psin2d.npy`, `rho_tor.npy`, `shot_num.txt`. |
| `emissions.py` | `visibleBremsstrahlung` class — the reusable VB forward model. Maps each of the 16 sightlines (from `vb_spatial_...csv`) onto the frozen equilibrium, then integrates Maxwellian-averaged bremsstrahlung emissivity (`vbCalc`, ported from `analyticVB.py`) along the chord using given Te/ne/Zeff(rho) profiles + `gaunt.py`. |
| `dataMaker.py` | Samples synthetic Te/ne/Zeff profiles (via `distributions.py`) and runs them through `emissions.py` to build a synthetic (Te, ne, Zeff, vb) dataset. Output: `synthetic_testing_data/run_<timestamp>/{data.npz, metadata.json}`. With `info_dict['Observation']['Make']` on, applies an observation model (`ts_observation.py`) **after** VB is computed, replacing `Te`/`ne` with degraded copies and keeping the originals as `Te_true`/`ne_true`. That ordering is load-bearing: VB must come from truth so the model's inputs and its brightness disagree the way they do on real shots — degrading before the VB block makes them self-consistent again and the model learns a deterministic inverse with no uncertainty signal. |
| `probe_zeff_fit.py` | One-off check of whether real shots have a Zeff profile already reconstructed in the MDSplus tree (`\ZEFF_FIT`/`\ZEFF`) — informs whether Zeff needs the full `Zeff_code(copy)` reconstruction pipeline or can be pulled directly. |
| `realDataMaker.py` | Takes real Te/ne/Zeff (`shotStats.py`'s output) and runs them through the *same* `emissions.py` forward model as `dataMaker.py`, producing a **computed** (simulated) VB brightness for real shots. Output: `real_validation/run_<timestamp>/{data.npz, metadata.json}` — same schema as `dataMaker.py`, so it's a drop-in for `prepare_dataset.py`/`validate_real.py`. |
| `realVBMaker.py` | Pulls the **measured** VB brightness (not computed) for real shots directly from MDSplus, via the `Zeff_code(copy)` `VBSignal` class (calibrated, baseline-corrected). Skips shots below shot 197761 (need calibration files this repo doesn't have) and parallelizes fetches with a thread pool. Output: `real_validation_rawvb/run_<timestamp>/{data.npz, metadata.json}` — same schema, but `vb` is genuine diagnostic signal instead of a forward-model estimate. This is what makes real validation a real generalization test rather than a near-tautology. `--split {train,val,test}` picks which split to fetch, and it reads the `_v3` arrays so the output can be twinned by `ts_profile_variant.py` — both were hardcoded, which is how the val and test runs ended up built from different row sets and stopped being comparable. |
| `ts_profile_variant.py` | Clones a `realVBMaker.py` run with Te/ne swapped for the raw-Thomson profiles (`Te_profiles_ts_v3.npy`), matched back by `(shot, snapshot_time_ms)`. `vb`, `Zeff` and the row set carry over byte-identical, so scoring a model against both runs isolates the profile source as the only variable — and the measured VB is fetched from MDSplus once no matter how many profile variants get compared. Output: `real_validation_rawvb_ts/run_<timestamp>/`. |
| `ts_observation.py`, `ts_observation_stats.npz` | Observation model for raw TS — same contract as `perturbations.py` (truth in, what-the-diagnostic-would-report out) but modelling TS instead of ZIPFIT, so `dataMaker.py` can generate training data whose *inputs* look like TS while VB is still computed from truth. Models `log(TS/ZIPFIT)` as a Gaussian process in rho with the mean and covariance measured off 14,700 paired slices — **test-split shots**, which is why the reporting split had to move (§12) — rather than a parametric offset/common-mode/field decomposition — that decomposition does not close, because the per-slice median cannot separate common-mode from a correlated field (see the module docstring). `build_stats()` re-measures; rerun it if `ts_slice`'s interpolation changes. |
| `ts_vs_truth_viewer.py` | Builds a self-contained HTML viewer of what the observation model did to one `dataMaker.py` run (`python ts_vs_truth_viewer.py` takes the latest TS-mode run). The comparison is *paired within the run* — `Te`/`ne` are the network's inputs, `Te_true`/`ne_true` are what VB was computed from — which is the only exact way to do it, since two separately generated runs are not row-aligned even at the same master seed. Shows per-sample truth/observed overlays, the realized log-ratio mean and scatter against the target implied by `ts_observation_stats.npz` (a gap inside rho ~ 0.9 means generation did not do what was asked), the shift at exactly the rho columns `prepare_dataset.py` keeps, and a first-order estimate of the resulting VB inconsistency. A toggle restricts every panel to the core, where the rho > 0.9 endpoint artefact no longer flattens the scale. |
| `perturbations.py`, `perturbation_calibrate.py` | The ZIPFIT-error counterpart to `ts_observation.py`: a smooth edge-weighted random field in rho, whose amplitudes are *fitted* against the measured VB residual spread rather than measured directly (ZIPFIT publishes no error bars). `perturbation_calibrate.py --model fitted` runs that sweep; `--model ts` instead evaluates `ts_observation.py`, which has nothing to fit — so for that mode the *level* of the predicted/measured ratio is a real prediction rather than an absorbable free parameter. Note `perturbations.py` is still not wired into `dataMaker.py`; the hook there currently calls `ts_observation`. |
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
| `validate_real.py` | Scores a trained model against **real** shot data instead of the synthetic test split — loads the model's frozen normalization stats (must come from the exact `prepared_data` run it trained on), transforms real Te/ne/vb the same way, and reports MAE/RMSE/bias/R². Filters out shots with any missing (NaN) or non-positive VB channel first (`_filter_complete_channels`), since either would silently propagate to NaN through the log-transform. Works against either `real_validation/` (computed vb) or `real_validation_rawvb/` (measured vb) runs. Saves to `save_dir`, defaulting to `trained_models/run_.../real_validation/` — pass something distinct when scoring one model against several real runs, since the default path carries no record of which run produced it and a second call overwrites the first. Every metrics json records `real_run_dir`, `n_rows`, `split_composition` (computed against `shot_splits_v2.npz` at scoring time) and `sigma_scale_applied`. `fit_sigma_scale()` fits the single factor the predicted sigma is too small by, jointly across the four confidence levels, and with `freeze=True` writes it into the model's `metadata.json` as `sigma_scale` for every later pass to pick up — fit it on shots you are willing to burn, not the ones you report on (RESULTS.md §12.5). |
| `compare_profile_sources.py` | Scores one model against a ZIPFIT run and its `ts_profile_variant.py` twin, **paired**: identical vb/Zeff/rows mean every row has both residuals, so the comparison supports per-row tests and attribution rather than just two aggregate MAEs. Breaks the gap down by TS max rho-gap, rho coverage and valid-channel count. Note `validate_real`'s `save_dir` is hardcoded, so this calls it with `make_plots=False` and uses the returned dicts. Saves to `trained_models/run_.../profile_source_comparison/`. |
| `zeff_trace_viewer.py` | Builds a self-contained HTML viewer of Zeff against time for **every** shot in a validation run, from its `all_predictions.csv` — so it needs no model, no torch and no MDSplus, and works against any `validate_real` output directory. Answers what the aggregate metrics and the predicted-vs-true scatter cannot: whether the model *tracks* a shot or sits flat through a real Zeff rise. Shots are ranked (MAE, \|bias\|, coverage, mean Zeff, slice count, or shot number) on a clickable strip, with arrow keys to sweep worst-to-best; each shot shows the measured/predicted traces with the calibrated 95% band, a residual-vs-time panel, and per-shot chips including the fraction of slices inside the band. `--compare <other_run>` matches a second run on `(shot, time)` and draws it as a third line — intended for the paired ZIPFIT/TS runs from `ts_profile_variant.py`, where truth and row set are identical so the gap between the two predicted lines is directly readable in time. |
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
