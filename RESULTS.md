# Results and findings — status as of 2026-08-04

Consolidated record of what has been measured, what has been ruled out, and
what remains open. Companion to `README.md` (project narrative) and
`CONTENTS.md` (repository map).

Every metric below is **per-shot MAE / R² on held-out shots**
(`real_validation_rawvb/run_20260723_151230`, 535 shots, *measured* VB),
unless stated otherwise. Per-shot means predictions and truth are averaged
within each shot before scoring, so a shot with many accepted time-slices
doesn't dominate.

> **Provenance warning (2026-08-12).** That run is described above as validation
> shots and was one under the split in force when it was made, but
> `shot_splits_v2.npz` was regenerated on 2026-08-04 and the file was never
> tracked in git, so the original assignment is unrecoverable. Under the current
> split the run is 61.6% *train* rows, and 79 of its 535 shots are in no split
> at all. Sections 1–8 should be read as "held-out at the time, unverifiable
> now". Sections 10–11 have a separate and more serious problem. Both are
> documented in **section 12**, along with the clean numbers that replace them.

---

## 1. Headline

| configuration | per-shot MAE | per-shot R² |
|---|---|---|
| Starting point: 5-member heteroscedastic ensemble | 0.1595 | 0.8538 |
| MLP, synthetic training data, post-forward-model fix | 0.1356 ± 0.0014 | 0.8547 ± 0.0083 |
| MLP, measured-VB training data | 0.1262 ± 0.0039 | 0.9057 ± 0.0040 |
| **GBM, measured-VB training data** | **0.1014 ± 0.0005** | **0.9211 ± 0.0004** |

A 36% reduction in MAE from the starting point. Two caveats attach to that
comparison: the GBM row uses a different training-data path (measured rather
than forward-modelled VB), which is a strategic choice rather than a tuning
win; and the second row differs from the first in three ways at once
(equilibrium features off, single model rather than ensemble, post-fix data).
The direction is not in doubt; the precise attribution is.

All MLP numbers above are from the **reseeded** runs (see §8.1) and are ~0.008
higher than the figures this document originally carried, which were produced
before the RNG bug was fixed. Relative orderings were unaffected. GBM numbers
are unchanged, since the tree path never used the VB noise augmentation where
the bug lived.

**No number here is a test-set number.** See §9.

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
(seed 5), and run before the RNG fix, so treat the exact sizes as approximate:

| configuration | per-shot MAE | per-shot R² |
|---|---|---|
| 6 channels (7–12) + relu | **0.1267** | 0.8563 |
| 8 channels (7–13, 15) + relu | 0.1445 | 0.8440 |
| 8 channels + leaky_relu | 0.1542 | 0.8247 |

The two effects are almost exactly additive (+0.0178 channels, +0.0097
activation, +0.0275 combined). Both exceed the ~0.010 run-to-run drift the
unseeded RNG was producing, so the signs are trustworthy even though the
magnitudes are not precise.

The companion result — that *dropping* vb10 hurts — was re-run after the RNG
fix across three seeds: 0.1356 ± 0.0014 with vb10 against 0.1430 ± 0.0061
without. A gap of 0.0074 at roughly 2σ on the paired difference: consistent in
sign, weaker than the 8% originally claimed.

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

| training data | MLP (reseeded) | GBM |
|---|---|---|
| synthetic (computed VB) | **0.1356 ± 0.0014** | 0.1529 ± 0.0016 |
| real (measured VB) | 0.1262 ± 0.0039 | **0.1014 ± 0.0005** |

The GBM loses by 13% when crossing the sim-to-real gap and wins by 20% when
not crossing it. (The RNG fix moved the MLP column up by ~0.008 and left the
GBM column untouched, so the crossover is slightly *wider* than originally
recorded, not narrower.)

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

## 6. Profile error's share of the VB residual

`perturbations.py` models ZIPFIT profile error as a smooth, edge-weighted
random field in rho, applied multiplicatively in log space. Its parameters are
not chosen by hand: `perturbation_calibrate.py` computes the per-channel
spread the perturbation induces in log(VB) and fits it against the measured
`log(VB_measured / VB_computed)` spread from `vb_noise_model/`.

The design is pinned by §5.1: a scalar multiplier would be common-mode across
chords, but the measured per-shot residuals correlate only 0.04–0.35 between
channels, so the perturbation needs a finite correlation length. Amplitude
rises toward the separatrix because that is where ZIPFIT is least constrained.

### 6.1 Which parameter controls what

Not what was initially assumed. Across the grid, the channel-to-channel
gradient correlates with

```
correlation length   r = -0.862      <- the lever
edge/core ratio      r = +0.319      <- weak
```

The physical reason: *every* chord crosses the edge — an inner chord runs from
rho=1 to the axis and back out — so raising the edge amplitude lifts every
channel and mostly moves the overall level. What differs between chords is the
rho-span they average over: vb1 turns around at rho=0.96 and spans ~0.04, while
vb16 spans ~2.0. Averaging a field of correlation length L over a span S
suppresses its variance by roughly L/S, so a short correlation length
suppresses long chords hard and short chords barely, producing the gradient.

### 6.2 It reproduces the outer chords and not the inner ones

Best fit on the smooth, monotonic region (vb1–vb7), at
`corr_length = 0.02`, `ne_sigma_core = 0.048`, `ne_sigma_edge = 0.559`:

| ch | vb1 | vb2 | vb3 | vb4 | vb5 | vb6 | vb7 |
|---|---|---|---|---|---|---|---|
| measured | 0.915 | 0.849 | 0.634 | 0.542 | 0.450 | 0.348 | 0.246 |
| predicted | 1.005 | 0.744 | 0.610 | 0.541 | 0.417 | 0.350 | 0.285 |
| ratio | 1.10 | 0.88 | 0.96 | 1.00 | 0.93 | 1.01 | 1.16 |

Flat to ±13% across a region where the measured sigma varies by a factor of
3.7. On the inner chords the same parameters predict far too little:

```
vb8 0.47   vb9 0.45   vb10 0.16   vb13 0.42   vb15 0.69   vb16 0.18
```

A sigma ratio of ~0.45 is a *variance* share of ~20%.

**So profile error dominates the VB residual for chords that mostly see edge
plasma, and accounts for only ~20% of the variance for chords that see the
core.** Since the model currently uses channels 7–12, most of its inputs fall
in the regime profile error does *not* explain — which points back at the
per-shot, per-channel, non-common-mode term identified in §5.1, i.e. the
frozen-equilibrium geometry mismatch.

### 6.3 Caveats on the fitted parameters

The amplitudes are physically reasonable: 5% core density error rising to 56%
at the separatrix is a fair description of ZIPFIT, which is well constrained by
Thomson in the core and poorly constrained at the edge.

The correlation length is the weak point. 0.02 in rho is ~1.2 cm at DIII-D,
shorter than Thomson channel spacing — and a spline fit's error should not
decorrelate faster than the data constraining it. It is partly defensible
because the amplitude is edge-concentrated (11.7:1) and pedestal structures do
live on ~1 cm scales, but it should be reported as a caveat rather than a
result. `corr_length = 0.02` was also the shortest value in the grid, so this
is a bounded search, not a converged optimum.

### 6.4 What this implies for the noise model

The three-part error model now has each piece measurable:

| component | covers | calibration |
|---|---|---|
| per-channel bias | forward-model systematic offset | mean log-residual per channel |
| profile perturbation | edge-dominated profile error | fitted above |
| residual per-channel noise | everything else | measured sigma minus what the perturbation produces |

The third term stops being a fudge factor and becomes interpretable as the
**non-profile** error: near zero for vb1–vb7, and ~80% of the variance for
vb8–vb13.

Not yet wired into `dataMaker.py`.

---

## 7. Code changes

| file | change |
|---|---|
| `emissions.py` | LCFS mask (§2); `_map_chord_to_rho` hoist for 2.3× speedup |
| `prepare_dataset.py` | `use_equilibrium_features` wired up (was accepted and ignored, with a latent `NameError` behind it); `_split_samples` refactored to split indices rather than five positional arrays; VB validity filter (NaN / ≤0 in selected channels); `equilibrium_features` metadata field |
| `realVBMaker.py` | now saves `rho` and `vb_channels`, so its runs can be used as training data and not only as validation targets |
| `run_diagnostic.py` | new — multi-arm prepare/train/validate driver with per-arm overrides and seed replication |
| `gbm_baseline.py` | new — tree baseline on identical features, plus quantile calibration |
| `train.py` | seeded `np.random.default_rng` threaded through `_train_one_epoch` (§8.1) |
| `toksearch/pairplotMake.py` | new — equilibrium/profile correlation and pairplot |
| `perturbations.py` | new — smooth edge-weighted profile-error field (§6) |
| `perturbation_calibrate.py` | new — fits its parameters against measured per-channel VB spread |
| `.gitignore` | added `nn/diagnostics/`, `nn/gbm_baseline/` |

---

## 8. Known issues

### 8.1 Training reproducibility — FIXED, and it moved the numbers

`train.py::_train_one_epoch` sampled VB noise with `np.random.choice`, using
the **unseeded global numpy RNG**. `train_model` seeded torch but never numpy,
so identical configs at identical seeds gave different results — about 410,000
unseeded draws per epoch, injected directly into the model's inputs:

```
                 diag run 1    diag run 2
A_synthetic s5      0.1280        0.1267
A_synthetic s60     0.1307        0.1295
A_synthetic s3000   0.1371        0.1269
```

Run-to-run drift reached 0.010, **larger than the within-run seed spread**,
because the seed controlled only weight initialization and shuffle order while
the noise draws varied freely. Every ± quoted before the fix understated true
variance by roughly 2–8×.

Fixed by threading a seeded `np.random.default_rng(seed)` through
`_train_one_epoch`. Verified: two runs at identical settings now give
bit-identical train loss, test loss, and shot MAE.

Consequences after re-running the diagnostic:

- **Absolute numbers rose ~0.008 across all arms**, and orderings held.
- **MLP arm A vs arm D** (measured-VB training): 0.1356 vs 0.1262, ~4σ on the
  paired difference. Now established.
- **Dropping vb10**: 0.1356 vs 0.1430, ~2σ. Consistent in sign, weaker than
  the 8% originally claimed.
- A useful side effect: arms sharing a seed now share a noise realization, so
  cross-arm comparisons at matched seed are **paired**, which lowers variance
  on the difference — the quantity that actually matters in an A/B test.

### 8.2 Uncertainty estimates are overconfident — largely addressed, see §11.2

95% intervals cover 72.5% (ensemble) / 73.9% (GBM quantile). Contributing
factor beyond §3.3: VB noise augmentation is applied to training batches but
**not** in `_evaluate`, so val residuals are systematically smaller than
train residuals, and checkpoint selection on val NLL prefers the epoch with
the smallest σ. Fix by applying the same augmentation in `_evaluate`, or
selecting on val MSE and calibrating σ post-hoc.

§11.2 confirms the diagnosis and largely closes it: giving the model realistic
*input* degradation during training takes 95% coverage from 50.8% to 90.5% on
TS profiles, and what remains is a uniform 17% under-scaling of σ rather than a
structural failure — i.e. exactly the post-hoc scaling this entry proposes,
now with a measured factor.

### 8.3 Label circularity

The target is `\ZEFF` from the DIII-D spectroscopy tree, itself reconstructed
from measured visible bremsstrahlung by the Tikhonov inversion in
`Zeff_code(copy)/classes/class_recon.py`. The model therefore learns a fast
surrogate for an existing inversion, not the underlying physics, and inherits
that inversion's biases. This is a legitimate goal for real-time control but
must be stated explicitly.

### 8.4 Repository size

`.git` is 849 MB. Fifteen `.npy`/`.npz` files exceed GitHub's 100 MB
per-file push limit, including the tracked-and-modified
`dataAcquisition/Te_profiles.npy` and `ne_profiles.npy` (149 MB each). Needs
git-lfs, or ignoring the data and documenting regeneration.

### 8.5 SOL emission is modelled as zero

Correct as a lower bound but leaves vb1–vb4 unusable and imposes a systematic
positive bias (+0.04…+0.06) on every synthetic-trained configuration. The
principled fix is an exponentially-decaying SOL profile beyond the
separatrix, with λ_Te and λ_ne fitted against measured VB on train shots.

---

## 9. Not done

1. **No test-shot number exists.** Every result here is on val shots, which
   have now informed the hyperparameter sweep, the LCFS-fix evaluation, the
   training-data arm choice, the channel choice, and the model-class choice.
   `real_validation_rawvb/run_20260721_112414` covers the 531 test shots but
   predates the `snapshot_time_ms` field that `validate_real._load_real_run`
   requires, so it needs regenerating. The reported number must come from one
   pass over that set, run once, after the configuration is frozen.

   **Superseded, and backwards from what actually happened — see §12.** From
   §10 onward the *test* shots were the ones being scored against, and it was
   the val shots that went unused. The discipline this item asks for was then
   applied on 2026-08-12, on val, since test had been consumed.
2. **Te/ne-only baseline is not in the repo** as a permanent reference line,
   though §5.4 shows it is the number against which the diagnostic's value
   should be quoted.
3. **Zeff profiles** — the stated project goal — remain unaddressed; the
   target is still a scalar. `emissions.py` already accepts a `Zeff(rho)`
   array and `shotStats.py::fetch_profile_Zeff` exists, so the machinery is
   partly in place.
4. **Per-shot equilibrium geometry** in `realDataMaker.py`, the leading
   candidate for the between-shot systematic in §5.1, is untested — and §6.2
   strengthens the case, since profile error leaves ~80% of the inner-chord
   variance unexplained.
5. **The profile-error model is calibrated but not deployed.** §6 fits its
   parameters; wiring it into `dataMaker.py` and running it as an arm against
   the reseeded baseline (0.1356 ± 0.0014) is the immediate next step. Judge it
   on the **calibration table**, not MAE — §3.3 puts the coverage gain from
   closing the domain gap at 73.9% → 86.7%, while §4's ceiling analysis puts
   the MAE gain at ~8%.

   **Partly done.** `dataMaker.py` now has the hook (§11), but it is wired to
   `ts_observation.py`, not `perturbations.py` — so the ZIPFIT-error arm this
   item asks for is still unrun. The prediction held: the gain came in the
   calibration table (50.8% → 90.5% at nominal 95%) and not in MAE
   (0.2030 → 0.2027).

---

## 10. Raw Thomson scattering as a profile source (2026-08-10)

Motivation: ZIPFIT is a whole-shot fit, so its profile at time *t* is informed
by data from after *t* and cannot exist at runtime. Raw TS at time *t* comes
from the laser pulse at time *t*. The question was whether a model can be fed
TS instead.

**Conclusion: yes, once the model is trained on TS-shaped inputs. See §11.**

This section originally concluded the opposite — that the ZIPFIT-derived label
made the comparison unwinnable for TS by construction. That framing was wrong,
and the correction matters enough to state plainly. `\ZEFF` is the *accepted
post-processing value*, and reproducing it in real time from inputs available
in real time is the actual deliverable. On that reading the label is the target,
not a contaminant, and the density offset in §10.2 is a systematic part of the
mapping a model can be trained to invert. §10.5's mechanism is all correct; only
the verdict drawn from it was not.

### 10.1 What was built

`shotStatsV2.py` now fetches raw TS (core + tangential) alongside ZIPFIT and
maps it to rho_tor via EFIT `PSIRZ`/`RHOVN`, emitting both profile sources on
identical rows. Reduction moved inside the toksearch pipeline — raw TS plus
`PSIRZ` is ~7 MB/shot, which the previous collect-then-reduce structure could
not hold across 5,000 shots.

- Mapping cross-checked against quickfit's `eqm.rz2rho`: within 0.004 in rho
  outside rho = 0.2 (grid spacing is 0.0101), degrading to ~0.02 inside
  rho = 0.2 where rho_tor goes like sqrt(psi_norm).
- Core TS is a vertical chord at fixed R = 1.94 m and never reaches the axis
  (R_axis ~ 1.75 m); it bottoms out near rho = 0.3. Everything inside that
  comes from the **tangential** system, which is therefore mandatory.
- `_v3` arrays: 159,897 rows over 4,405 shots — 97.8% of `_v2`, the loss being
  slices without usable tangential data.
- Channel counts are not constant (core 44 -> 42, tangential 10 -> 14 around
  shot ~203000), so raw channels cannot feed a fixed-width network. Everything
  is projected onto `rho_common` by sorted linear interpolation, unsmoothed.

### 10.2 TS vs ZIPFIT profiles

Median ratio over the 13,502 paired rows (test shots, see §12), **flat in rho**:

| | rho<0.9 mean | std across rho |
|---|---|---|
| ne_TS / ne_ZIPFIT | 1.0445 | 0.0078 |
| Te_TS / Te_ZIPFIT | 1.0149 | — |

The flatness rules out a rho-mapping error (which would vary with the local
logarithmic gradient) and a per-system problem (which would step where core and
tangential hand over near rho 0.3–0.5). A flat multiplicative factor is the
signature of a calibration scale.

### 10.3 Paired model validation — TS loses

One model (`trained_models/run_20260805_122052`) scored against two validation
runs with **byte-identical vb, Zeff and rows**, differing only in profile
source (`ts_profile_variant.py` derives the TS twin from the ZIPFIT run).
13,502 rows, 426 shots:

| | ZIPFIT | TS | delta |
|---|---|---|---|
| per-row MAE | 0.1307 | 0.2538 | +0.1231 |
| per-row R² | 0.8857 | 0.6311 | −0.2546 |
| per-row bias | +0.0095 | −0.1769 | −0.1865 |

TS closer on 27.0% of rows; residual correlation 0.650.

**The gap does not track interpolation strain.** Mean Δ|residual| across
max-rho-gap quintiles: +0.156, +0.125, +0.091, +0.094, +0.151 — no trend. Same
for rho coverage and valid-channel count. **Splining the TS interpolation would
not have fixed this.**

Nearly all of the MAE gap is the bias term, and the bias is quantitatively
explained by the density offset. With VB ~ ne^2 · Zeff / sqrt(Te), holding
measured VB fixed gives dZeff ~ Zeff·(−2·dln(ne) + 0.5·dln(Te)):

```
naive VB-scaling prediction of the shift:  -0.1870
observed shift:                            -0.1865
per-row correlation:                        0.858
```

### 10.4 The density offset is real, and ZIPFIT is the outlier

Line-integrating both profile sources along the CO2 interferometer chords and
comparing to the measured signal (36 shots, quickfit's geometry and
fringe-jump rejection):

| | mean | 95% CI | vs 1.0 |
|---|---|---|---|
| TS / CO2 | 0.9964 | [0.9823, 1.0104] | 0.5σ |
| ZIPFIT / CO2 | 0.9771 | [0.9688, 0.9853] | **5.5σ** |

TS is unbiased against the interferometer; ZIPFIT sits 2.3% below it. Paired
t-test between them: p = 0.014.

Two caveats. The line-integrated TS/ZIPFIT ratio is 2.0% while the
profile-space offset is 4.4% — only about half the offset is reconciled, likely
chord-path vs uniform-in-rho weighting. And **unbiased is not accurate**: TS
scatter against CO2 is 4.3% vs ZIPFIT's 2.5%, and ZIPFIT is closer to CO2 on
17/36 shots. TS is better centred but noisier.

Separately, quickfit's `co2_correction` was tested as a candidate cause and
**ruled out**: its scale factors centre on 1.00 (n = 36, mean 0.9941), not the
1.044 required. Applying it would add ±5.5% per-shot scatter and remove no
systematic offset.

### 10.5 Root cause: the label is ZIPFIT-derived (extends §8.3)

§8.3 records that `\ZEFF` is a Tikhonov inversion of measured VB. The missing
detail is **which profiles that inversion consumes**.

`\ZEFF` resolves to `\SPECTROSCOPY::TOP.VB.ZEFF:ZEFF` — inside the **VB**
subtree, beside `CHORD01`–`CHORD24` and per-chord `ZEFF_01`–`ZEFF_12`. That is
structural proof it is the visible-bremsstrahlung Zeff, resolving the question
`ZEFF_REVIEW.md` left open ("doesn't tell us which diagnostic"). A VB inversion
needs ne and Te, and `ZEFF_REVIEW.md` states this repo's implementation of the
same method uses ZIPFIT `ETEMPFIT`/`EDENSFIT`.

So the label is a deterministic function of (VB_measured, ne_ZIPFIT, Te_ZIPFIT).
Feeding the model TS density against that label produces a bias by
construction, whichever density is physically correct:

```
-2 · Zeff · ln(1.044) = -2 × 1.824 × 0.0431 = -0.154   (predicted)
                                              -0.187   (observed)
```

**Consequence for §10.3: that comparison measures the label's density
calibration, not the profile source.** It is not evidence against TS — it is a
measurement of how much systematic correction a TS-fed model has to learn.
§11 shows a model trained on TS-shaped inputs learns exactly that correction:
the bias goes from −0.123 to +0.050.

**Consequence for the existing validation:** `CONTENTS.md` describes measured VB
as what makes real validation "a real generalization test rather than a
near-tautology," but the tautology re-enters through the label, which is an
inversion of that same measured VB using the same ZIPFIT profiles the model
receives. The model is not fitting the label directly (it trains on synthetic
data), so R² = 0.886 means *two independent implementations of the same forward
physics agree given identical inputs* — real, but not accuracy against
independent ground truth.

### 10.6 CER as an alternative label — viable, not a drop-in

`\IONS::TOP.IMPDENS.CERAUTO:ZEFFT*`/`ZEFFV*` is charge-exchange based, with no
bremsstrahlung in it. 18 shots checked:

- Present on 15/18 (83%), cadence 2–20 ms (fine against 100 ms slice spacing).
- No systematic offset vs VB-Zeff: medians 1.797 vs 1.802, ratio CI
  [0.895, 1.078]. Notable because the two depend on ne with different exponents
  (1/ne² vs ~1/ne), so a large density calibration error should have shown up
  here and did not.
- **But only 5/18 (~28%) have ≥4 chords**, and it is per-chord, not a scalar.
  Using it needs chord→rho geometry from the `IONS` tree and a decision about
  core-averaging vs comparing against `ZEFF_FIT` at matched rho.
- Unverified: whether `CERAUTO` also leans on ZIPFIT ne. If it does, it fixes
  the circularity defect but not the calibration one.

### 10.7 Open

Items 1 and 3 are **resolved** — see §10. What remains:

1. Reconcile the 2.0% vs 4.4% offset discrepancy (§10.4). Line-integrated and
   profile-space measurements of the same TS/ZIPFIT density offset disagree by
   a factor of two, most likely chord-path versus uniform-in-rho weighting.
   About half the offset is still unaccounted for.
2. Fix the rho = 1.0 endpoint artifact: TS's last channel sits near rho 0.986
   and `np.interp` holds flat to 1.0, giving ratios of 1.36 (ne) and 1.58 (Te)
   in the final bin. This now propagates into training data through
   `ts_observation`'s covariance, so `build_stats()` must be rerun if it is
   fixed. Does not currently reach the model, whose inputs stop at rho 0.71.
3. CER (§10.6) is no longer needed to make the TS comparison fair, but remains
   the only route to a validation number that means *accuracy* rather than
   consistency with the official inversion.

### 10.8 Incidental

`quickfit`'s `data_loader.__init__` takes `raw=Tree()` as a **mutable default
argument**, so every loader built without an explicit `raw` shares one cache
across a process. Looping over shots silently returns the first shot's data for
all subsequent ones. Pass `raw=Tree()` explicitly.

---

## 11. Training on TS-shaped inputs (2026-08-11)

§9 established that raw TS underperforms ZIPFIT when fed to a ZIPFIT-trained
model, and that essentially the whole gap is a systematic density offset. This
section closes that: a model trained on TS-shaped inputs learns the correction,
and both the accuracy and the calibration move substantially.

### 11.1 Headline

Same architecture, same VB noise model, same held-out shots, same paired
validation runs. Only the training-data observation model differs.
Per-shot, on **TS profiles**:

| | ZIPFIT-trained | TS-trained | delta |
|---|---|---|---|
| R² | 0.6788 | **0.7515** | +0.0727 |
| MAE | 0.2030 | 0.2027 | −0.0003 |
| RMSE | 0.3086 | 0.2714 | −0.0372 |
| bias | −0.1228 | **+0.0497** | +0.1725 |
| sigma | 0.2831 | 0.2668 | −0.0163 |
| 95% coverage | **50.8%** | **90.5%** | +39.7 pts |

Three things establish this is more than a recalibration:

- **It beat the recalibration bar.** Optimal affine rescaling of the
  ZIPFIT-trained model's outputs reaches only 0.7302; the trained model reaches
  0.7515. Its own affine ceiling is 0.7603, so recalibration is now nearly
  exhausted.
- **Sigma fell as well as bias.** 0.2831 → 0.2668. A pure bias correction
  leaves sigma untouched.
- **TS now wins 58.6% of paired rows** (was 27.0%), and the max-rho-gap
  breakdown flattened to ±0.03 with no trend — the failure mode that tracked
  interpolation strain is gone.

### 11.2 The calibration result

Coverage on the same TS validation set, three models:

| model | 50% | 68% | 80% | 95% |
|---|---|---|---|---|
| `run_20260805_122052` ZIPFIT-trained, full rho | 26.7% | 37.6% | 46.6% | 63.0% |
| `run_20260810_141620` ZIPFIT-trained, core-only | 20.5% | 29.2% | 36.6% | 50.8% |
| `run_20260811_155931` **TS-trained, core-only** | **42.4%** | **60.4%** | **73.7%** | **90.5%** |

Note the core-only ZIPFIT-trained model is the *worst* calibrated of the three
despite the best R² of the two ZIPFIT-trained rows — it became more confident
while still being biased.

**What remains is a pure scale error.** Fitting a single factor k, on the model
that predicted sigma is uniformly too small by k, reproduces all four levels:

| nominal | empirical | k = 1.17 model | residual |
|---|---|---|---|
| 50% | 0.4238 | 0.4357 | −0.0119 |
| 68% | 0.6043 | 0.6046 | −0.0003 |
| 80% | 0.7369 | 0.7266 | +0.0104 |
| 95% | 0.9054 | 0.9061 | −0.0007 |

RMS residual 0.008 for a one-parameter fit. This is a far better failure mode
than §8.2's: the model has the right *structure* of its uncertainty and is
under-scaling it by 17%. Fitting that scalar on validation shots and freezing it
alongside the normalization stats would give near-nominal coverage with no
retraining -- the same logic as temperature scaling for classifiers.

Two candidate causes for the 17%. `ts_observation` reproduces the measured
TS/ZIPFIT statistics to ~1% but injects Gaussian noise where the real log-ratio
distribution is skewed and heavier-tailed, so training noise is slightly too
tame. Or a real error source is missing from training entirely -- geometry
mismatch is the candidate §6.2 already points at.

### 11.3 Cost: it is a TS model, not a general one

On **ZIPFIT** profiles the same model degrades badly:

| | ZIPFIT-trained | TS-trained |
|---|---|---|
| R² | 0.8645 | 0.7415 |
| MAE | 0.1247 | 0.2273 |
| bias | +0.0430 | +0.2030 |

The bias flips sign and roughly matches the density offset the model was trained
to expect (+4.9% in ne, ~2x through VB ~ ne²). Fed ZIPFIT profiles it
over-corrects. This is not one artefact serving both sources; training on a mix
would be a separate decision.

### 11.4 The observation model

`ts_observation.py` models `log(TS/ZIPFIT)` as a Gaussian process in rho, with
mean and covariance measured off 14,700 paired slices — **test** shots, which is
the leak §12 is about, not validation as originally written here. It does
**not** follow `perturbations.py`'s structure, for a specific reason recorded
here because the failure is instructive.

The first implementation used that structure -- systematic offset, per-slice
common-mode scalar, smooth random field -- with each term measured separately.
It does not close. The estimator that separates common-mode from field (the
per-slice median over rho) cannot do so cleanly: a correlated field has a
non-zero median of its own, which leaks into the common-mode term. For Te the
leak alone (0.049) exceeds the measured common-mode (0.030), so no parameter
choice reproduces the measurements. Modelling the covariance directly removes
the decomposition entirely.

Measured parameters, for reference:

| | ne | Te |
|---|---|---|
| systematic offset | 1.0488 | 1.0184 |
| per-slice common-mode sigma (log) | 0.0561 | 0.0297 |
| residual sigma, rho 0 → 1 | 0.047 → 0.082 | 0.053 → 0.149 |
| radial correlation length | 0.061 | 0.071 |

One measurement ruled out the obvious bottom-up alternative: the per-channel
sigma TS itself reports (1.9% ne, 4.1% Te inside rho <= 0.71) is **3x and 2x too
small** to explain the observed residual scatter (5.9%, 8.8%). The TS/ZIPFIT
difference is mostly genuine profile-shape disagreement between two
reconstructions, not TS measurement noise -- so sampling real channel positions
and adding the reported sigmas would have under-modelled it about threefold.

Checked against the measured VB residual spread via
`perturbation_calibrate.py --model ts`: shape flat (spread 0.067), level 0.343,
i.e. ~12% of the VB residual variance. Comparable to the ~20% §6.2 attributes to
ZIPFIT's own profile error on core-viewing chords, which is the right order --
TS's *additional* error should be similar in size to ZIPFIT's own, not larger.

### 11.5 Restricting inputs to the core

Before the observation model, a separate change: cutting profile inputs to
rho <= 0.71 (8 columns) and dropping the gradient features.

| | ZIPFIT | TS |
|---|---|---|
| full rho, gradients on | 0.8676 | 0.6521 |
| rho <= 0.71, gradients off | 0.8645 | **0.6788** |

**ZIPFIT paid nothing** (−0.003 R², MAE actually improved) while **TS gained
+0.027**. The asymmetry is what §10.2 predicts: TS/ZIPFIT disagreement runs ~4%
through the core but 28.8% at rho = 0.95, quickfit hard-rejects tangential TS at
R > 2.2 m in the pedestal, and the endpoint artefact lives in the final bins.

Two caveats. Three things changed at once (rho range, column count 10 → 8,
gradient features), so the +0.027 is not attributable to the rho cut alone --
the clean control would be 10 columns over the full range with gradients off.
And ZIPFIT losing nothing from dropping the gradient features is itself a
finding: they appear to carry no signal this model needed, which §6 and §5.4
treat as useful.

### 11.6 Open

1. **Freeze the sigma scale factor.** One number, fitted on validation shots,
   applied at inference. Highest value per unit effort of anything here.
2. Ablation: `--scale 0` in the observation model applies the systematic offset
   with no scatter, separating "learned the bias correction" from "learned to
   handle noise". Both moved, but their shares are unmeasured.
3. Ablation: TS observation on, VB noise model off. §6 attributes ~20% of the VB
   residual to profile error, so there is potential double-counting between the
   two; unchanged R² would show they are independent.
4. `prepare_dataset` records `source_run_metadata` but did not carry
   `observation_model` through into it -- provenance had to be read from the
   `dataMaker` run directly. Worth fixing so a trained model records what
   observation model produced its data.

---

## 12. Provenance correction and the clean reporting pass (2026-08-12)

Sections 10 and 11 describe their real-shot numbers as validation. They are
**test** shots. The observation model that shapes the TS training data was also
measured on those same test shots, so the headline result was not clean. This
section records what was wrong, what replaces it, and what survived.

### 12.1 What was wrong

`profile_source_comparison/comparison.json` on both §11 models points at
`real_validation_rawvb/run_20260807_162512` and its TS twin
`run_20260807_163954`. Against `shot_splits_v2.npz` those runs are **100% test
shots, 0% val**. The 2026-08-04 runs make the intent unambiguous — a clean trio,
one per split:

| run | shots | composition |
|---|---|---|
| `run_20260804_162400` | 2166 | 100% train |
| `run_20260804_162453` | 450 | 100% val |
| `run_20260804_162554` | 446 | 100% test |
| `run_20260807_162512` | 431 | 100% test — what §10/§11 used |

The naming is most likely `validate_real.py`'s name bleeding into prose. The
substantive problem is separate and worse: `ts_observation_stats.npz` was
measured on that same test pair, so the +4.9% density offset a TS-trained model
is credited with learning to correct (§11.1) was **measured on the reporting
set**. The leak is distributional rather than per-row — a mean profile and a
covariance over 14,700 slices — but it lands on precisely the quantity the
headline claims.

### 12.2 The fix: the splits swapped roles

Val is the untouched set. It informed neither the observation model nor the
ρ ≤ 0.71 cut, the channel choice or the model class — all of which were decided
on test-pair scores. Test has de facto become the development set. So the
reporting split moved to val rather than retraining, which would have burned
val to rescue test.

Two new runs, both 100% val:

| run | rows | shots |
|---|---|---|
| `real_validation_rawvb/run_20260812_114713` | 15,328 | 437 |
| `real_validation_rawvb_ts/run_20260812_114743` | 15,328 | 437 |

The val run had to be rebuilt rather than reused: `run_20260804_162453` was
built from `_v2` rows while the test run used `_v3`, so 474 of its rows have no
TS counterpart and `ts_profile_variant.py` correctly refused to twin it.

### 12.3 The clean numbers

`run_20260811_155931` (TS-trained, core-only) on **TS profiles**, 14,154 paired
rows over 433 shots after channel filtering:

| | dev (test shots) | val (clean) |
|---|---|---|
| per-row MAE | 0.2186 | **0.2055** |
| per-row bias | 0.0326 | **0.0320** |
| per-row R² | 0.7412 | **0.6662** |
| per-shot MAE | 0.2027 | **0.2067** |
| per-shot bias | 0.0497 | **0.0516** |
| per-shot R² | 0.7515 | **0.4243** |
| TS win rate | 58.6% | **59.4%** |

And the §11.1 comparison, rebuilt on val (per-shot, on TS profiles):

| | ZIPFIT-trained | TS-trained |
|---|---|---|
| R² | 0.3753 | **0.4243** |
| MAE | 0.2156 | **0.2067** |
| bias | −0.1216 | **+0.0516** |
| TS win rate | 27.9% | **59.4%** |

**What survived.** Every leak-sensitive claim transfers almost exactly. The
bias correction — the thing the observation model could have leaked — moves
−0.1216 → +0.0516 on val against −0.1228 → +0.0497 on dev, a difference of
0.002. The TS win rate moves 27.9% → 59.4% against 27.0% → 58.6%. MAE and
per-row metrics are stable. **The §11 conclusion holds on data the observation
model never saw.**

**What did not.** Per-shot R² fell 0.7515 → 0.4243. That is an outlier artefact,
not a generalization failure — see §12.4.

### 12.4 Per-shot R² is fragile at ~430 shots

On val, per-shot residual sigma (0.3773) *exceeds* per-row sigma (0.3350),
which only happens when a few shots carry large within-shot-correlated errors.
Dropping shots by residual, worst first:

| dropped | val per-shot R² | dev per-shot R² |
|---|---|---|
| none | 0.4243 | 0.7515 |
| 1 | 0.6254 | 0.7436 |
| 5 | 0.7491 | 0.7514 |
| 10 | 0.7895 | 0.7726 |

One shot moves val by 0.20; five recover the dev value. Dev has no comparable
cluster. The offenders are structured, not random: **207088, 207090, 207092,
207093** are consecutive shots from one run session, all predicted ≈1.4 against
true 3.2–3.5, and **198525** is predicted 7.52 against true 2.80 on 9 rows.
Both look like real failure modes worth diagnosing rather than noise.

Two consequences. Quote **per-row** as the headline: it is stable, and the
outlier shots carry 9–13 rows each so per-row weighting handles them naturally,
where per-shot gives a 9-row shot the same weight as a 37-row one. And note
that the drop-*k* table above is **not** a reportable number — selecting
outliers by the residual being evaluated is circular. A legitimate robust
variant needs a model-independent rule (TS quality flags, or a Zeff envelope
fixed from training data).

### 12.5 The frozen sigma scale

§11.6's top item is done. `validate_real.fit_sigma_scale()` fits the single
factor predicted sigma is too small by, jointly across all four confidence
levels, and with `freeze=True` writes it into the model's `metadata.json` as
`sigma_scale`, where every later scoring pass picks it up automatically.

Fitted on the **dev** pair (test shots, already burned): **k = 1.170**,
reproducing §11.2's value exactly. Applied to val:

| nominal | val, k = 1 | val, k = 1.170 |
|---|---|---|
| 50% | 45.5% | 52.8% |
| 68% | 64.3% | 72.1% |
| 80% | 76.5% | 83.5% |
| 95% | 92.2% | **95.2%** |

RMS deviation from nominal improves 0.0368 → 0.0305. Smaller than the dev fit
implied, because val was better calibrated to begin with, and k slightly
over-corrects the lower levels. It is still a net gain for one frozen number
and no retraining. Note the estimator matters: the std of the z-scores gives
1.45, pulled by the heavy tail, against 1.170 from the coverage fit — and
coverage is what is being claimed.

### 12.6 The wider damage, which is worse

`shot_splits_v2.npz` was regenerated on 2026-08-04 and **was never tracked in
git**. The pre-regeneration assignment is therefore unrecoverable, and every
number in §1–§8 rests on a split that can no longer be verified.
`run_20260723_151230`, named at the top of this document as the source of those
metrics, is 61.6% train rows under the current split, with 79 of its 535 shots
in no split at all. The `_v2` arrays were regenerated too: 163,503 rows over
4,505 shots now, against the 194,933 / 5,324 `CONTENTS.md` documents.

The likeliest reading is benign — those runs were genuinely held-out under the
split in force at the time, and the regeneration reshuffled membership
afterwards. But it cannot be demonstrated, which for a reported number is the
same as not being true.

Three things follow:

1. **Commit `shot_splits_v2.npz` and `shot_splits_v2.json`.** 36 KB. Nothing
   else makes a reported split reproducible, and the file is currently
   untracked rather than gitignored, so this is a one-line fix.
2. **Re-score §1's headline configurations** against
   `real_validation_rawvb/run_20260812_114713`. The models still exist; this is
   the only way those numbers become quotable again.
3. Regenerating a split should be treated as invalidating every real-shot
   number that preceded it, and should be rare.

### 12.7 Code changes

- `validate_real.py` — `save_dir` is now a parameter rather than a hardcoded
  path. `compare_profile_sources.compare()` was writing both arms to that one
  path, so the TS pass silently overwrote the ZIPFIT pass, and either would
  overwrite an earlier scoring of the same model against a different split.
  Each arm now gets its own subdirectory.
- `validate_real.py` — every metrics json now records `real_run_dir`,
  `n_rows`, `split_composition` and `sigma_scale_applied`. The split
  composition is computed against `shot_splits_v2.npz` at scoring time, so a
  run's split can no longer be a matter of inference. Nothing in the saved
  output would have caught this error.
- `validate_real.fit_sigma_scale()` — new, §12.5.
- `realVBMaker.py` — `--split {train,val,test}` instead of a hardcoded
  constant, and `_v3` paths made explicit. The hardcoded split is how the val
  run ended up built from `_v2` rows and the test run from `_v3`.
- `ts_observation.py` — docstring corrected; it claimed validation slices.
- `ts_vs_truth_viewer.py` — new, and unrelated to the above: a self-contained
  HTML viewer of what the observation model does to a training set, paired
  within one `dataMaker` run (`Te`/`ne` against `Te_true`/`ne_true`).
