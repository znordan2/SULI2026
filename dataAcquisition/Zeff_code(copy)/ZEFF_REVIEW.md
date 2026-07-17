# Zeff Code Review

> Written from a Claude Code conversation on 2026-07-16, reviewing how Zeff is
> calculated and stored in this legacy `Zeff_code(copy)` codebase, in the
> context of validating the Zeff-prediction NN pipeline in `nn/` against real
> DIII-D shots.

## How Zeff is calculated

The core method (`Recon._preform_recon`, `classes/class_recon.py:1108-1181`,
credited to "T. Odstrcil" per the file header) is a **Tikhonov-regularized SVD
inversion**, run once per time slice:

1. `_generate_Zeff1VB` (`class_recon.py:1273-1364`) builds a forward-model
   matrix — the VB brightness that *would* result from Zeff=1 everywhere,
   given that time slice's Te/ne profiles along each chord and the chord
   geometry.
2. A "halo correction" (`class_recon.py:1337-1360`) adds an
   exponentially-decaying emission term outside the separatrix — an ad-hoc
   edge/SOL correction, not a separately measured quantity. **`HALO_CORRECTION`
   is never set in any of the 4 config YAMLs**, so it silently defaults to
   `True` always.
3. `_preform_recon` solves for the radial Zeff(R) profile via a banded-matrix
   Tikhonov regularization + SVD, with `REGULARIZATION_LEVEL` (`0.7` in every
   config) controlling the bias/variance tradeoff.

**Inputs**: per-channel VB brightness + uncertainty, ZIPFIT Te/ne profiles
(`\ELECTRONS::ETEMPFIT`/`EDENSFIT`), EFIT equilibrium geometry
(`\<EFIT_RUN>::*`, e.g. `EFIT01`). **Outputs**: `Zeff_fit[time, R]` (a
200-point radial profile, `nr=200` set in `_generator_r_values`,
`class_recon.py:1230-1242`), plus a core-averaged scalar `Zeff`/`Zeff_err`
(`_recon_populate_zeff`, `class_recon.py:1411-1456`).

## Where it's stored

`_write_to_tree` (`class_recon.py:913-1016`) writes into the **`SPECTROSCOPY`
MDSplus tree**, populating pre-existing nodes: `\ZEFF` (scalar), `\ZEFF_FIT`
(radial profile), `\ZEFF_USER`, and per-channel `\ZEFF_XX`/`\VBXX` tags. This
only runs when `SAVE_TO_TREE: True` — **only one of the four configs
(`config_bt_shot_runner.yaml`) sets that to `True`**; the other three
(including `config_general.yaml`, the apparent default) leave it `False`.
There are also two local, non-tree save paths (`save_zeff_h5`,
`save_reconstructions`, both h5 files via `flammkuchen`/`h5py`).

## Ground-truth provenance — resolved (mostly)

The `nn/` pipeline's `shotStats.py::fetch_scalar_Zeff` uses `\ZEFF` as the
training label. Since this repo's own `class_recon.py` writes to that exact
tag name, there was a real question: is `\ZEFF` an independent DIII-D
measurement, or could it be self-referentially populated by ad-hoc runs of
*this* reconstruction code?

**Ran `probe_zeff_fit.py` against 11 shots spanning the full range** (early:
190000-190002, middle: 200680-200683, late: 208266-208270):

```
ZEFF_FIT: found for 11/11 sampled shots
ZEFF:     found for 11/11 sampled shots
```

`\ZEFF`/`\ZEFF_FIT` are populated for *every* sampled shot across years of
operation — strongly inconsistent with "someone occasionally ran this repo's
code with `SAVE_TO_TREE: True`" (only 1 of 4 configs even sets that). This
pattern is much more consistent with `\ZEFF`/`\ZEFF_FIT` being part of DIII-D's
standard, official between-shots analysis pipeline, not this repo's code.

**One nuance left unresolved**: confirming the tag is routinely populated
doesn't tell us *which diagnostic* the official pipeline used. DIII-D
typically has independent VB-based and CER-based (charge-exchange
spectroscopy) ways to estimate Zeff. If the official `\ZEFF` also happens to
be VB-derived, there'd still be a mild circularity in using it as a label for
a VB-input model — just not the specific circularity of "this exact copied
code populated its own training labels." Settling that needs DIII-D
documentation/domain knowledge outside this repo.

A small aside: the `units` field on `\ZEFF`/`\ZEFF_FIT` is empty (`''`) for
the earliest sampled shots (190000-190002) but reads `'Zeff'` from shot 200680
onward — suggests a convention/software change somewhere in that range on the
writing side. Doesn't affect the `nn/` pipeline (no unit conversion is done),
but worth knowing if precision/format ever needs checking.

## Config summary

| File | RECON_TIME_RANGE | REGULARIZATION_LEVEL | EFIT_RUN | SAVE_TO_TREE | IGNORED_CHANNELS |
|---|---|---|---|---|---|
| `config_general.yaml` | [1000, 8000] | 0.7 | EFIT01 | False | ["VB16"] |
| `config_save_shot.yaml` | [1000, 4500] | 0.7 | EFIT01 | False | [] |
| `config_load_shot.yaml` | [1000, 4500] | 0.7 | EFIT01 | False | ["VB16","VB15","VB14"] |
| `config_bt_shot_runner.yaml` | [400, 9000] | 0.7 | EFIT01 | **True** | ["VB14","VB15","VB16"] |

## Input ingestion (`classes/class_signal.py`)

`_grab_zipfit_d3d` (`class_signal.py:1087-1103`) reads ZIPFIT Te/ne from the
`ELECTRONS` tree. `_grab_efit_d3d` (`class_signal.py:1272-1311`) reads EFIT
quantities from `\<EFIT_RUN>::*`. Both dispatched from `_fetch_profile_signal`
(`class_recon.py:504-578`). Same upstream profile source (ZIPFIT/EFIT01) as
what `shotStats.py` pulls independently for the `nn/` training pipeline.

## Minor code issues noticed (not part of the `nn/` pipeline, informational)

- `run_one_shot_save_zeff.py:55` references the module-level `args.save_dir`
  inside `runner()` instead of its own `save_dir` parameter — works only
  because it's always invoked from `__main__`, would break if imported and
  called with a different `save_dir`.
- `HALO_CORRECTION` defaults silently to `True` in every config (never set
  explicitly) — nobody's verified that edge correction is actually wanted for
  every one of the four use cases; it's just always on by omission.

## Follow-up: `\ZEFF_FIT`'s spatial axis is not self-describing

While investigating spatial-Zeff feasibility (see conversation), a direct
MDSplus query on `\ZEFF_FIT` for shot 208270 (`shape=(293, 200)`) found that
`dim_of(_sig, 1)` — the axis that should carry the 200 spatial (R) grid
values — instead returns a plain index array of the *wrong* length (293,
matching the time axis, not 200), with no units. So the spatial grid is **not
recoverable directly from the tag's own MDSplus dimension metadata**. This
matches a clue already in `class_recon.py`: `save_reconstructions` explicitly
saves `Zeff_fit` paired with a separate `R_grid` array (`class_recon.py:1682-
1707`), implying the R grid was always meant to be tracked independently
rather than read off the tag. Anyone wanting to use `\ZEFF_FIT` as a real
spatial profile needs to independently reconstruct the same R-grid
`_generator_r_values` (`class_recon.py:1230-1242`) builds, not assume it's
self-described in the tree.
