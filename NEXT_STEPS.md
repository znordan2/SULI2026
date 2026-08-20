# Next steps — written 2026-08-17, updated 2026-08-19

Things worth pursuing after the presentation, with the evidence that motivates
them so none of it has to be reconstructed from memory. Companion to
`RESULTS.md`, which holds the open lists per topic (§9.1, §10.7, §11.6, §12.6);
this file is the cross-cutting view plus the one problem that has not been
written down anywhere else.

---

## 1. The prediction slope — the main open problem

The model systematically **under-predicts high Zeff and over-predicts low Zeff**,
pivoting near the population mean. On the clean val set:

| | slope | crossing | bias at Zeff 1.0–1.5 | bias at Zeff 4+ |
|---|---|---|---|---|
| synthetic test split | 0.882 | 1.62 | +0.059 | −0.281 |
| real val (TS profiles) | **0.766** | 1.95 | +0.147 | **−0.878** |

### What it is not

**Not high-Zeff scarcity in the training data.** That was the first hypothesis
and the data rejects it — the synthetic training pool is *enriched* relative to
the validation set at every threshold:

| | synthetic pool | real val |
|---|---|---|
| Zeff > 3 | 6.58% | 4.35% |
| Zeff > 4 | 1.71% | 0.71% |
| Zeff > 5 | 0.38% | 0.13% |

A model starved of high-Zeff examples would be biased low *everywhere*. The sign
flip about the mean is the signature of something else.

### What it is

**Attenuation from noisy inputs** — errors-in-variables. When predictors carry
noise, the loss-optimal prediction is pulled toward the prior mean, by roughly

```
slope ≈ Var(signal) / [Var(signal) + Var(noise)]
```

So 0.766 implies about 30% noise variance relative to the Zeff-relevant signal.
Two pieces of evidence:

1. It is **already present on synthetic held-out data** (slope 0.882), where the
   label and inputs are consistent by construction and the Zeff distribution is
   the training distribution. The only noise there is what `ts_observation`
   deliberately injects into the inputs while VB and the label come from truth —
   exactly the errors-in-variables setup.
2. It **worsens on real data** (0.882 → 0.766) because real inputs carry noise
   the training does not model: measured VB noise, TS/EFIT mapping error, and
   the profile-error share of §6.

This is not a defect introduced anywhere. Shrinkage is the correct response to
uncertain inputs; the model is doing what the loss asks. The work is about
giving it better-conditioned information.

### Why the post-hoc correction is not the answer

Tried on 2026-08-17. Fitting `pred = a + b·true` on the development shots gives
`b = 0.7379`, `a = +0.5103` (transfers well — val's own slope is 0.766), then
applying `(pred − a)/b` to val:

| | MAE | bias | R² | slope |
|---|---|---|---|---|
| uncorrected | **0.2055** | +0.032 | **0.666** | 0.766 |
| slope-corrected | 0.2526 | **−0.004** | 0.492 | **1.038** |

Per-band bias improves greatly where it matters (Zeff 4+: −0.878 → −0.243, and
3–4: −0.398 → −0.043) but **MAE degrades 23% and R² falls to 0.492**, because
dividing by 0.738 inflates the residual spread by ~1.36×. Coverage also drifts
(68% → 0.766, over-covering), so `sigma_scale` would need refitting after.

That is the bias–variance trade made explicit, not a failed implementation. It
may still be the right choice for a *detection* application — a systematically
low reading near an impurity limit is worse than a noisier unbiased one — but it
is the wrong default for a reported point estimate. Nothing was frozen into the
model; `validate_real` and the model metadata are untouched.

### What to do instead, in order

**1. Measure the attenuation budget first.** Cheap, and it decides everything
else. Evaluate the existing model on synthetic test data with the observation
noise *removed* (feed `Te_true`/`ne_true`) to find the ceiling; two other points
are already known (0.882 synthetic-with-noise, 0.766 real). Then peel back real
noise sources one at a time — wider VB averaging window, tighter TS quality cuts
— and watch the slope move. If the ceiling is 0.98 the structural fix below is
worth building; if it is 0.88, input noise is the whole story and the effort
belongs elsewhere.

**2. Give the network the physics as a feature.** Emissivity goes as
`n_e² Z_eff g_ff / √T_e`, so for a chord

```
Z_eff ≈ B_i / ∫ (n_e² g_ff / √T_e) dl
```

and the denominator is computable from the TS profiles plus the chord geometry
already in hand (`geometry_pool.py`, the frozen equilibria). Feeding that
*ratio* instead of raw brightness and raw profiles makes the input nearly linear
in Zeff, so the network learns a correction rather than the whole inversion and
attenuation applies to a much smaller residual — a slope gain with no variance
penalty. It also reframes the model as *correcting the classical inversion*,
which is an easier claim to defend than replacing it.

The input ablation supports this framing: the model has already discovered the
physical dependence structure on its own (see §2 below), so handing it the
combination explicitly should be a shortcut rather than a fight.

> **A cheap version of this was tried on 2026-08-19 and failed instructively.**
> `nn/physics_features_experiment.py` replaces the VB block with
> `log(B_i) − log(mean(n_e² T_e^−0.35))` — the same relation, but with the
> denominator taken as a **profile average over the subsampled core radii rather
> than a chord integral**, because the prepared run keeps only the 8 rho columns
> and the per-sample geometry is not stored. Same architecture, same
> hyperparameters, same rows and splits.
>
> | | synthetic test | real val |
> |---|---|---|
> | baseline (raw VB) | MAE 0.173, R² 0.878 | MAE 0.206, R² 0.666 |
> | physics feature | **MAE 0.162, R² 0.894** | **MAE 1.117, R² −24.2** |
>
> Better on synthetic, catastrophic on real: bias **+1.06**, over-predicting by
> about one Zeff unit almost everywhere. The slope *did* go to **1.013** — the
> attenuation this was meant to fix is gone — but swamped by an offset an order
> of magnitude larger than the problem.
>
> The cause is not a units or normalization bug; that was checked. The feature
> distributions agree closely between synthetic and real (mean log-ratio shift
> +0.024, per-channel shifts ≤ 0.4 z-units). The cause is that in the synthetic
> data VB was *computed* from Te, ne and Zeff through exactly this relation, so
> the feature is nearly `log(Zeff) + const` by construction and the network
> learns to read Zeff straight off it. That is why synthetic performance
> improved — and it is exactly what makes it fragile, because any real
> brightness discrepancy now passes into the answer undamped. Measured VB runs
> **12–18% below the forward model** on the used chords (see §3), the profile
> average is not the chord integral, and the geometry is matched rather than
> exact. The baseline, forced to learn a messier mapping, absorbed all of it.
>
> Same lesson as §3.1 in a new form: encoding the simulator's exact structure
> into the inputs makes the model better at the simulator and worse at reality.
>
> **What this implies for the proper version.** The feature has to be computed
> from the *real chord integral through each sample's own equilibrium*, not from
> the forward model's approximations, or it inherits precisely the sim-to-real
> gap it was supposed to bypass. That means storing the pool index per synthetic
> sample (dataMaker does not currently save it) and using each real shot's own
> EFIT rather than a matched pool geometry. More expensive — and this experiment
> is the argument for why the cheap version is not a substitute.

**3. Reduce input noise directly.** The VB averaging window is currently 20 ms
against 100 ms slice spacing, so there is room to widen it — noise falls as
~1/√N at the cost of time resolution. Same for the profile side; §6's finding
that profile error contributes ~20% suggests the TS quality cuts are worth
revisiting. Every bit of noise variance removed raises the slope for free.

**4. Change what the loss optimizes, not the output.** Importance-weighting the
rare high-Zeff samples shifts the prior the predictions are pulled toward, and
unlike post-hoc division it lets the network decide *where* to be confident from
the inputs rather than applying a blanket `1/b`. Mechanically just a
`sample_weight` in the Gaussian NLL. Also cheap to try: predicting `log Zeff`
instead of `Zeff`, since compression in log space distorts the high end far less.

---

## 2. Input ablation — what the model actually uses

Measured 2026-08-17 with `nn/ablate_vb_channels.py` over all 14,154 val rows.
Each input set to its training-set mean in turn; baseline MAE 0.2055, R² 0.6662.

| input | ΔMAE when removed |
|---|---|
| `ne(rho=0.20)` | **+0.122** |
| `vb12` | +0.108 |
| `vb11` | +0.092 |
| `ne(rho=0.40)` | +0.065 |
| `vb10` | +0.049 |
| … | |
| `vb8` | **−0.003** |
| every `Te(rho=·)` | ≤ +0.004 |

Three consequences:

- **`vb8` is inert** — removing it leaves MAE marginally better. `train.py`'s
  current config already drops `vb7`; this says drop `vb8` too and re-check.
- **Te contributes almost nothing.** All eight Te columns together matter less
  than `ne(rho=0.20)` alone — consistent with `ε ∝ n_e² Z_eff / √T_e`, where
  density enters quadratically and temperature as an inverse square root. The
  model learned the right dependence structure without being told the forward
  model. It also means the Te half of the TS observation model was nearly free;
  the density offset was the part worth modelling.
- Worth re-running the §3.2 channel-selection reasoning with this tool. That
  experiment retrained without a channel and let the network compensate; this
  measures what the trained model leans on. They answer different questions and
  the rankings disagree.

**Caveat to carry with any of these numbers:** inference-time ablation on a fixed
network is not the same experiment as retraining without an input.

### The no-VB control — all the skill comes from the bremsstrahlung

Run 2026-08-19. A model trained on **Te and ne only** (VB columns sliced out of
the same prepared run, so rows, splits and profile normalization are identical;
same architecture and hyperparameters, `input_dim` 16, VB noise augmentation
disabled since there is nothing to augment). Scored on the val TS run:

| | with VB | Te + ne only |
|---|---|---|
| MAE | 0.2055 | 0.4508 |
| R² | 0.6662 | **0.0106** |
| slope | 0.766 | **0.010** |
| within 15% | 74.4% | 36.2% |

Not degraded — **predicting a near-constant**. Given only profiles the network
emits roughly the training mean for every slice. Its uncertainty widens
accordingly (58.7% coverage at nominal 50%), which is the correct response to
having no signal.

This rules out the obvious confound: the profiles are **not** smuggling Zeff in
through database correlations. They are needed to *interpret* the brightness
(the `n_e²/√T_e` denominator), not to predict Zeff on their own. Worth keeping
as a headline control — it answers "how do you know it uses the diagnostic
rather than correlations in your database?" with one number.
Model: `trained_models/run_20260819_171235`.

### Train/held-out gap is essentially zero

Scored over every shot with measured VB — 95,833 rows, 2,924 shots — after
building the missing train-shot VB run (`run_20260819_110746`) and its TS twin
(`run_20260819_110855`):

| split | rows | shots | MAE | bias | R² | slope |
|---|---|---|---|---|---|---|
| train | 68,108 | 2,065 | 0.2043 | +0.0321 | 0.7313 | 0.761 |
| val | 14,154 | 433 | 0.2055 | +0.0320 | 0.6662 | 0.766 |
| test | 13,571 | 426 | 0.2186 | +0.0326 | 0.7412 | 0.738 |

A 0.001 MAE difference between train and val, and identical bias to three
decimals. The model never saw a real shot — only synthetic data whose KDE was
fit on train-shot profiles — and that derivation turns out to be worth nothing
measurable. The R² spread tracks each split's Zeff variance, not model quality.

The binned bias-vs-Zeff curves lie on top of each other across all three splits,
which independently confirms the §1 diagnosis: the shrinkage is attenuation from
input noise, not a data-coverage effect. If coverage were the cause, train would
look better. **This is a diagnostic, not an evaluation** — train rows are not
held out, so the combined number must never be quoted as a headline.

---

## 3. Other open items

**Diagnose the outlier shots.** Seven shots — under 1% of rows — separate a
per-row R² of 0.666 from 0.768. Four of them (**207088, 207090, 207092,
207093**) are one consecutive run session, all predicted ≈1.4 against true
3.2–3.5; **198525** is predicted 7.52 against true 2.80. No available TS quality
metric identifies them: the session shots have the *best* channel coverage in
the dataset (53 valid channels, 98.8th percentile) and the smallest radial gaps
(0.0–2.1st percentile). So the failure is physical rather than diagnostic, and
unexplained. A model-independent exclusion rule is what would make a filtered
number quotable; selecting by residual is circular and cannot be reported.

**Reversed plasma current is silently excluded.** `shotStatsV2.reduce_shot`
defines flattop as `cpasma >= 0.9 * cpasma.max()`, which assumes positive Ip. On
a negative-Ip shot every sample is below `0.9 × max`, the mask selects nothing,
and the shot is dropped as `no_accepted_slices` with no indication why. Found via
shot 192694: 0 slices as-is, **11 slices** (t = 1120–2120 ms, Zeff 2.34–4.21)
once the sign is handled. The fix is one line — compare on `np.abs(cpasma)` —
but it changes which slices the pipeline accepts, so it means rebuilding
`_v2`/`_v3`, the splits, the synthetic data and the model. How many shots this
affects is unknown: the SQL summary reports `ip` as a magnitude, so it cannot be
counted without re-reducing. `nn/investigate_shot.py` corrects it locally
(`--no-abs-current` disables) without touching the database.

**Re-score §1's headline table on the clean val run.** §1–§8 rest on a split
that can no longer be verified (§12.6). Blocked only on identifying which
`trained_models/run_*` directories those four rows correspond to.

**Missing VB calibration files.** `dataAcquisition/Zeff_code(copy)/calibration/`
holds only `spatial/`; `vb_setup.xlsx` and the PMT calibration folder are absent,
which is why `MIN_CALIBRATABLE_SHOT = 197761` exists. Obtaining them from the
original `Zeff_code` would open every pre-197761 shot to measured VB — including
192694, whose Zeff reaches 4.2, in exactly the regime the model handles worst.

**Zeff profiles rather than a scalar** — the original project goal (§9.3), still
unaddressed. And **CER as an independent label** (§10.6), still the only route to
a validation number meaning *accuracy* rather than agreement with the official
inversion.

---

## 4. Reference numbers

Frozen configuration as of the presentation, for comparison against anything
tried later. Model `trained_models/run_20260811_155931`, val pair
`real_validation_rawvb{,_ts}/run_20260812_11471{3,4743}`, 14,154 rows / 433
shots, `sigma_scale = 1.1701`.

| | per-row | per-shot |
|---|---|---|
| MAE | 0.2055 | 0.2067 |
| bias | +0.0320 | +0.0516 |
| R² | 0.6662 | 0.4243 |
| within 15% | 74.4% | — |

Coverage 52.8 / 72.1 / 83.5 / 95.2% against nominal 50 / 68 / 80 / 95%.
Inference 68 µs median, 86 µs p99, single CPU thread.
