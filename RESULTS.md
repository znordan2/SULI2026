# Results and findings — status as of 2026-08-03

Consolidated record of what has been measured, what has been ruled out, and
what remains open. Companion to `README.md` (project narrative) and
`CONTENTS.md` (repository map).

Every metric below is **per-shot MAE / R² on held-out validation shots**
(`real_validation_rawvb/run_20260723_151230`, 535 val shots, *measured* VB),
unless stated otherwise. Per-shot means predictions and truth are averaged
within each shot before scoring, so a shot with many accepted time-slices
doesn't dominate.

---

## 1. Headline

| configuration | per-shot MAE | per-shot R² |
|---|---|---|
| Starting point: 5-member heteroscedastic ensemble | 0.1595 | 0.8538 |
| MLP, synthetic training data, post-forward-model fix | 0.1277 ± 0.0013 | 0.8663 ± 0.0072 |
| **GBM, measured-VB training data** | **0.1014 ± 0.0005** | **0.9211 ± 0.0004** |

A 36% reduction in MAE from the starting point. Two caveats attach to that
comparison: the GBM row uses a different training-data path (measured rather
than forward-modelled VB), which is a strategic choice rather than a tuning
win; and the middle row differs from the first in three ways at once
(equilibrium features off, single model rather than ensemble, post-fix data).
The direction is not in doubt; the precise attribution is.

**No number here is a test-set number.** See §7.

---

## 2. Forward-model fix: emission outside the LCFS

### The bug

`emissions.py::_make_rho_interpolator` mapped chord points to a flux-surface
label via `np.interp(psin_pts, psin, rho_tor)`. The frozen equilibrium's 2-D
`psin2d` reaches **2.72**, but the 1-D `psin`→`rho_tor` table only spans 0→1,
so `np.interp` *clamped*. Every point in the scrape-off layer, the private
flux region, and the vacuum between the plasma and the viewing port was
assigned `rho = 1.0` and given the profile's edge Te/ne values — then
integrated as if it were emitting plasma.

### Magnitude, measured before the fix

Fraction of each chord's computed brightness originating in the clamped
(fictitious) region:

| ch | vb1 | vb2 | vb3 | vb4 | vb7 | vb12 | vb16 |
|---|---|---|---|---|---|---|---|
| spurious fraction | 0.615 | 0.312 | 0.240 | 0.199 | 0.087 | 0.033 | 0.031 |

### Confirmation

Predicted post-fix shift is `−log(1−f)`. Observed shift tracked it across all
16 channels at 85–92% of prediction, monotonically:

| ch | vb1 | vb2 | vb3 | vb4 | vb7 | vb12 | vb16 |
|---|---|---|---|---|---|---|---|
| predicted | 0.955 | 0.374 | 0.274 | 0.222 | 0.091 | 0.034 | 0.031 |
| observed | 0.880 | 0.305 | 0.215 | 0.172 | 0.073 | 0.031 | 0.027 |

### Consequences

Per-channel **bias** improved for the mid-outer channels (vb3 −0.404 →
−0.189, vb4 −0.325 → −0.153) but aggregate mean |bias| rose 0.124 → 0.168,
driven entirely by vb1 going +0.092 → +0.972.

vb1 is not a regression — it is two errors that had been cancelling. Its
chord never penetrates past **ρ = 0.96** and only 23% of its path lies inside
the LCFS; it is a SOL-grazing chord whose true brightness is mostly SOL
emission. Zeroing that emission is a lower bound, and vb1 shows the bound is
far from tight. Channels vb1–vb4 cannot be modelled correctly without an SOL
emission model.

**Scatter was unchanged: 0.532 → 0.539.** The fix corrected biases, not
scatter, and scatter is what limits the model.

### Side effect: 2.3× faster generation

The (R,Z)→ρ mapping depends only on geometry but was being recomputed on
every `set_profiles` call. Hoisted into `_map_chord_to_rho`, called once from
`__init__`. Output bit-identical (max relative difference 0.0).

```
set_profiles          3.25 → 0.34 ms/sample
total per sample      4.76 → 2.05 ms/sample     (1e5 samples: ~476 s → ~205 s)
```

---

## 3. Ruled out

These are negative results. Each cost one controlled experiment and closed a
direction that would otherwise have absorbed days.

### 3.1 Matching the real joint distribution p(Te, ne, Zeff) — makes it worse

`dataMaker.py` samples Zeff from a marginal KDE, independent of the Te/ne
profiles it pairs it with. The hypothesis was that installing the correct
joint would close the sim-to-real gap. Three arms, three seeds each,
equilibrium features off in all:

| arm | training data | per-shot MAE | per-shot R² |
|---|---|---|---|
| A | synthetic (independent Zeff) | **0.1319 ± 0.0038** | 0.8524 ± 0.0045 |
| B | real triples (exact joint) | 0.1500 ± 0.0053 | 0.8157 ± 0.0126 |
| C | both concatenated | 0.1462 ± 0.0111 | 0.8265 ± 0.0186 |

Installing the correct joint distribution made the model **worse**, and
mixing it in degraded A in proportion to how much was added.

Interpretation: arm A's independent sampling covers (Te, ne, Zeff)
combinations that never occur in reality, giving much broader coverage. That
matters because validation inputs are measured VB, displaced 0.25–0.5 (log)
from the computed VB every arm trains on. Broad coverage absorbs that
displacement; a tight real manifold means extrapolating the moment inputs
move off-distribution. Arm B's effective sample size is also far below its
row count — 94,806 rows from ~3,728 shots at ~36 near-duplicate slices each.

**Coverage beats distribution-matching under domain shift.** The useful
sampling knob is therefore *broadening*, not correlation.

Supporting measurement: at shot level, Zeff correlates with density at only
**r = −0.145** — there was little linear correlation to install. (An earlier
claim in this project that Zeff and density are "strongly anti-correlated"
was overstated.)

### 3.2 Adding VB channels — hurts

Motivated by the observation that *removing* vb10 costs ~8%. Adding two more
core-viewing chords (vb13, vb15) does not symmetrically help. Single seed
(seed 5), so read with §7.1 in mind:

| configuration | per-shot MAE | per-shot R² |
|---|---|---|
| 6 channels (7–12) + relu | **0.1267** | 0.8563 |
| 8 channels (7–13, 15) + relu | 0.1445 | 0.8440 |
| 8 channels + leaky_relu | 0.1542 | 0.8247 |

The two effects are almost exactly additive (+0.0178 channels, +0.0097
activation, +0.0275 combined).

Channel scatter does not predict channel value in either direction: vb10 has
the worst scatter of the current six (σ = 0.678) and is load-bearing, while
vb15 has mid-pack scatter (0.273) and hurts. The likely mechanism is
redundancy — vb13 and vb15 sit close in tangency radius to vb12 (1.46, 1.35,
1.19 m), so each adds little information while importing its own
forward-model error.

**Current best channel set remains `range(7,13)`, with `relu`.**

### 3.3 The calibration failure is the domain gap, not the UQ method

Two independent uncertainty methods produce near-identical overconfidence:

| nominal | ensemble (Gaussian NLL) | GBM quantile, synthetic-trained | GBM quantile, measured-trained |
|---|---|---|---|
| 50% | 32.5% | 30.3% | 42.2% |
| 68% | 45.2% | 40.3% | 57.0% |
| 80% | 55.0% | 48.7% | 68.2% |
| 95% | 72.5% | 73.9% | **86.7%** |

Removing the domain shift recovers most of the gap. Both methods estimate
spread *within their training distribution*, which understates real-world
error whenever training and deployment distributions differ. The residual gap
at 86.7% is likely within-shot correlation inflating effective sample size,
plus quantile regression's usual tail underestimation — the part a post-hoc
scaling factor would address.

---

## 4. Model class flips under domain shift

Same feature matrix, same rows, same normalization; only the model differs.

| training data | MLP | GBM |
|---|---|---|
| synthetic (computed VB) | **0.1277 ± 0.0013** | 0.1529 ± 0.0016 |
| real (measured VB) | 0.1180 ± 0.0053 | **0.1014 ± 0.0005** |

The GBM loses by 20% when crossing the sim-to-real gap and wins by 14% when
not crossing it.

Mechanism: trees are piecewise-constant with axis-aligned splits learned in
the training distribution's coordinates. When inputs shift, samples land in
the wrong leaves and receive a constant from the wrong region — no graceful
degradation. The MLP's smooth global function degrades more gently.

Corroborated by the bias column: under shift the GBM is *more* biased than
the MLP (+0.069…+0.077 vs +0.043…+0.057); without shift it is essentially
unbiased (+0.001…+0.002 vs −0.032…+0.002). Seed stability is also ~10×
better (±0.0005 vs ±0.0053).

**This is reportable on its own** — it is a general statement about model
selection under simulation-to-reality transfer, not a fact about this dataset.

---

## 5. Error budget

### 5.1 VB forward-model residual, `log(measured / computed)`, channels 7–12

| ch | vb7 | vb8 | vb9 | vb10 | vb11 | vb12 |
|---|---|---|---|---|---|---|
| total σ | 0.246 | 0.390 | 0.308 | 0.678 | 0.292 | 0.333 |

Decomposed: **between-shot σ = 0.444, within-shot σ = 0.311 → ~67% of the
variance is a per-shot constant.**

Critically, it is **not common-mode across channels**. Per-shot residuals
correlate only 0.04–0.35 between channels, and removing a single per-shot
scale factor reduces between-shot σ from just 0.415 to 0.362.

That rules things in and out:

- **A global density-calibration error is excluded.** VB ∝ ne² identically
  for every chord, so an ne scale error would be common-mode. It is not.
- **What survives is per-shot, per-channel error** — most plausibly the
  equilibrium geometry (`realDataMaker.py` computes all 135k rows against a
  single frozen equilibrium, though every shot had its own, so each chord's
  ρ mapping is wrong differently but consistently within a shot), or profile
  *shape* error weighting each chord differently.

### 5.2 Sensitivities at core conditions

```
dlog(VB)/dlog(ne)   = +2.00     <- dominant
dlog(VB)/dlog(Zeff) = +1.00
dlog(VB)/dlog(Te)   = -0.35     <- minor
```

The photon-energy term `exp(-hc/λTe)` is ≈0.999 for core temperatures at
523.5 nm, so Te enters only through `Te^0.15 / Te^0.5`. Effort spent on Te
accuracy will not pay.

### 5.3 Zeff residual, and what a sequence model could recover

Zeff residual decomposes as **62.9% between-shot** (σ 0.2267) / 37.1%
within-shot (σ 0.1741) — nearly the same split as the VB residual, almost
certainly the same systematic propagating through.

Within-shot residual autocorrelation vs lag:

| lag | 1 | 3 | 8 | 20 |
|---|---|---|---|---|
| Δt (ms) | 100 | 300 | 800 | 2000 |
| autocorr | 0.770 | 0.728 | 0.683 | 0.604 |

A constant per-shot offset gives a flat curve; genuine dynamics decay. The
floor at long lag (0.604) is essentially the between-shot fraction (0.629),
and the **excess at short lag, ≈0.14, is real temporal structure decaying
over ~1 s**.

So for a recurrent model: ~23% of residual variance is white noise already
handled by per-shot averaging (per-row 0.135 → per-shot 0.128, a 5.6% gain
that is the infinite-smoothing limit); ~14% is exploitable temporal
structure; and the **63% per-shot constant cannot be removed without an
anchor** that pins the absolute level, since offset and true Zeff are
otherwise degenerate.

### 5.4 Where the predictive information lives

GBM feature ablation on real measured VB (separate ad-hoc pipeline, *not*
routed through `prepare_dataset` — treat as indicative):

| features | per-shot R² |
|---|---|
| Te + ne only, no VB | 0.708 |
| VB only | 0.389 |
| ne + VB | 0.872 |
| Te + ne + VB | 0.919 |

**~71% of the Zeff variance is predictable with no bremsstrahlung
measurement at all.** Any claim about the diagnostic value of VB should be
quoted as improvement over the Te/ne-only baseline, not as raw R².

Related: PCA compression of the profiles retains

| components | 3 | 5 | 8 | raw 10-point |
|---|---|---|---|---|
| R² of Zeff from scores | 0.494 | 0.563 | 0.574 | 0.523 |

so `component_count=3` in `distributions.py` discards ~14% of the available
prior; 5 is saturated.

### 5.5 Per-shot correlations (5,324 shots)

Zeff against each scalar, ranked by |r|:

```
Te_core   +0.264     ne_bar   -0.142
TRITOP    +0.158     KAPPA    +0.105
ne_core   -0.145     TRIBOT   -0.050
```

Also: `ne_core`↔`ne_bar` = 0.970 (redundant); `KAPPA`↔`TRITOP` = 0.558,
`KAPPA`↔`TRIBOT` = 0.571 — the three equilibrium model inputs carry
appreciably less than three dimensions of information.

Note these are *linear, scalar* correlations. Te/ne profiles predict Zeff at
R² ≈ 0.5–0.7 (§5.4), far above what these suggest, because the structure
lives in profile shape and multivariate combinations a pairwise r cannot see.

---

## 6. Code changes

| file | change |
|---|---|
| `emissions.py` | LCFS mask (§2); `_map_chord_to_rho` hoist for 2.3× speedup |
| `prepare_dataset.py` | `use_equilibrium_features` wired up (was accepted and ignored, with a latent `NameError` behind it); `_split_samples` refactored to split indices rather than five positional arrays; VB validity filter (NaN / ≤0 in selected channels); `equilibrium_features` metadata field |
| `realVBMaker.py` | now saves `rho` and `vb_channels`, so its runs can be used as training data and not only as validation targets |
| `run_diagnostic.py` | new — multi-arm prepare/train/validate driver with per-arm overrides and seed replication |
| `gbm_baseline.py` | new — tree baseline on identical features, plus quantile calibration |
| `toksearch/pairplotMake.py` | new — equilibrium/profile correlation and pairplot |
| `.gitignore` | added `nn/diagnostics/`, `nn/gbm_baseline/` |

---

## 7. Known issues

### 7.1 Training is not reproducible — affects how §3 and §4 should be read

`train.py::_train_one_epoch` samples VB noise with `np.random.choice`, which
uses the **unseeded global numpy RNG**. `train_model` calls
`torch.manual_seed(seed)` but never seeds numpy, so identical configs at
identical seeds give different results:

```
                 diag run 1    diag run 2
A_synthetic s5      0.1280        0.1267
A_synthetic s60     0.1307        0.1295
A_synthetic s3000   0.1371        0.1269
```

Run-to-run drift reaches 0.010 — **larger than the within-run seed spread
quoted throughout this document**. Consequences:

- Differences **> ~0.015** are established: A vs B (0.018), GBM vs MLP on
  either data path (0.025, 0.017), 6ch vs 8ch (0.018).
- Differences **≈ 0.010** are tentative: dropping vb10 (0.011), MLP arm A vs
  arm D (0.010).

Fix: seed numpy (or use a seeded `np.random.default_rng`) inside
`train_model`. Everything marginal should be re-run afterwards.

### 7.2 Uncertainty estimates are overconfident

95% intervals cover 72.5% (ensemble) / 73.9% (GBM quantile). Contributing
factor beyond §3.3: VB noise augmentation is applied to training batches but
**not** in `_evaluate`, so val residuals are systematically smaller than
train residuals, and checkpoint selection on val NLL prefers the epoch with
the smallest σ. Fix by applying the same augmentation in `_evaluate`, or
selecting on val MSE and calibrating σ post-hoc.

### 7.3 Label circularity

The target is `\ZEFF` from the DIII-D spectroscopy tree, itself reconstructed
from measured visible bremsstrahlung by the Tikhonov inversion in
`Zeff_code(copy)/classes/class_recon.py`. The model therefore learns a fast
surrogate for an existing inversion, not the underlying physics, and inherits
that inversion's biases. This is a legitimate goal for real-time control but
must be stated explicitly.

### 7.4 Repository size

`.git` is 849 MB. Fifteen `.npy`/`.npz` files exceed GitHub's 100 MB
per-file push limit, including the tracked-and-modified
`dataAcquisition/Te_profiles.npy` and `ne_profiles.npy` (149 MB each). Needs
git-lfs, or ignoring the data and documenting regeneration.

### 7.5 SOL emission is modelled as zero

Correct as a lower bound but leaves vb1–vb4 unusable and imposes a systematic
positive bias (+0.04…+0.06) on every synthetic-trained configuration. The
principled fix is an exponentially-decaying SOL profile beyond the
separatrix, with λ_Te and λ_ne fitted against measured VB on train shots.

---

## 8. Not done

1. **No test-shot number exists.** Every result here is on val shots, which
   have now informed the hyperparameter sweep, the LCFS-fix evaluation, the
   training-data arm choice, the channel choice, and the model-class choice.
   `real_validation_rawvb/run_20260721_112414` covers the 531 test shots but
   predates the `snapshot_time_ms` field that `validate_real._load_real_run`
   requires, so it needs regenerating. The reported number must come from one
   pass over that set, run once, after the configuration is frozen.
2. **Te/ne-only baseline is not in the repo** as a permanent reference line,
   though §5.4 shows it is the number against which the diagnostic's value
   should be quoted.
3. **Zeff profiles** — the stated project goal — remain unaddressed; the
   target is still a scalar. `emissions.py` already accepts a `Zeff(rho)`
   array and `shotStats.py::fetch_profile_Zeff` exists, so the machinery is
   partly in place.
4. **Per-shot equilibrium geometry** in `realDataMaker.py`, the leading
   candidate for the between-shot systematic in §5.1, is untested.
