"""Builds a self-contained HTML viewer for what the TS observation model did to
a synthetic training set.

A `dataMaker.py` run generated with `info_dict['Observation']['Make'] = True`
carries both halves of the comparison in one file: `Te`/`ne` are what the network
is handed ("TS mode") and `Te_true`/`ne_true` are the profiles VB was computed
from ("truth mode"). They are row-aligned by construction, so every statistic
here is *paired* -- sample i against itself, not one distribution against
another. That matters: two separately generated runs are not row-aligned even
when they share a master seed, because the KDE resample in `distributions.py`
draws a different sequence for a different `n_samples`.

    python ts_vs_truth_viewer.py                             # latest TS-mode run
    python ts_vs_truth_viewer.py synthetic_testing_data/run_20260811_155355
    python ts_vs_truth_viewer.py <run> -n 500 -o /tmp/obs.html

Aggregates are computed over every row in the run; the per-sample scrubber
embeds a random subset (`-n`, default 300) so the page stays a few MB. It needs
no display, no server and no packages beyond numpy.

Three things the page is built to answer:

  - **Did generation reproduce the intended statistics?** The mean and sigma of
    log(observed/truth) are drawn against the mean and sigma implied by
    `ts_observation_stats.npz`. They should coincide inside rho <= 0.9 and
    separate beyond it, where `observe_profiles`' `clip_sigma` bites into the
    np.interp endpoint artefact the measured covariance carries.
  - **How big is the shift where the model actually looks?** Everything is also
    reported at the eight rho columns `prepare_dataset.py` subsamples
    (`--columns`), since the network never sees the other 92.
  - **How inconsistent are the inputs with the VB label?** VB comes from truth,
    deliberately (see `dataMaker.py`), so the observed profiles do not reproduce
    it. The last panel estimates by how much.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parent))
import ts_observation

# prepare_dataset.py's __main__ subsamples np.arange(0, 74, 10) off the 100-point
# rho grid -- the columns the network is actually given.
DEFAULT_COLUMNS = list(range(0, 74, 10))
CORE_RHO = 0.71        # the core cut RESULTS.md sec 11.5 settled on
N_SHOW = 300


def find_latest_run(root='synthetic_testing_data'):
    """Most recent run directory under `root` that has an observation model."""
    root = Path(root)
    if not root.is_dir():   # so the no-argument form works from any cwd
        root = Path(__file__).resolve().parent / root
    runs = sorted(root.glob('run_*'))
    for run in reversed(runs):
        try:
            with np.load(run / 'data.npz') as f:
                if 'Te_true' in f.files:
                    return str(run)
        except (FileNotFoundError, OSError):
            continue
    raise SystemExit(f'no TS-mode run found under {root}/ -- generate one with '
                     f"dataMaker.py and info_dict['Observation']['Make'] = True")


def load_run(run_dir):
    """Loads a run's arrays + metadata, refusing runs with no observation model."""
    npz = os.path.join(run_dir, 'data.npz')
    with np.load(npz) as f:
        if 'Te_true' not in f.files:
            raise SystemExit(
                f'{npz} has no Te_true/ne_true, so it is a truth-mode run and there '
                f'is nothing paired to compare. Regenerate with '
                f"info_dict['Observation']['Make'] = True -- dataMaker keeps the "
                f'originals as Te_true/ne_true and the comparison becomes exact.')
        d = {k: f[k] for k in f.files}
    meta_path = os.path.join(run_dir, 'metadata.json')
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as fh:
            meta = json.load(fh)
    return d, meta


def clean(a, digits):
    """Rounds for page size and makes NaN/inf JSON-legal by sending null."""
    a = np.asarray(a, dtype=float).ravel()
    return [None if not np.isfinite(v) else round(float(v), digits) for v in a]


def bands(L, digits=4):
    """Per-rho mean/sigma and percentile envelope of a log-ratio field."""
    p5, p25, p50, p75, p95 = np.percentile(L, [5, 25, 50, 75, 95], axis=0)
    return {
        'mean': clean(L.mean(axis=0), digits), 'sd': clean(L.std(axis=0), digits),
        'p5': clean(p5, digits), 'p25': clean(p25, digits), 'p50': clean(p50, digits),
        'p75': clean(p75, digits), 'p95': clean(p95, digits),
    }


def envelope(arr, digits, scale=1.0):
    """Per-rho median and 10-90% spread of a profile population, for the marginals."""
    p10, p50, p90 = np.percentile(arr, [10, 50, 90], axis=0) * scale
    return {'p10': clean(p10, digits), 'p50': clean(p50, digits), 'p90': clean(p90, digits)}


def hist(v, nbins=41, digits=5):
    """Histogram with the extreme 0.2% folded into the end bins, so one outlier
    cannot flatten the whole distribution into a single column."""
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    lo, hi = np.percentile(v, [0.2, 99.8])
    pad = (hi - lo) * 0.05 or 1e-6
    edges = np.linspace(lo - pad, hi + pad, nbins + 1)
    counts, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
    return {'edges': clean(edges, digits), 'counts': [int(c) for c in counts],
            'mean': round(float(v.mean()), digits), 'sd': round(float(v.std()), digits)}


def model_target(rho, scale):
    """The mean/sigma `ts_observation` was asked for, for overlay against what
    the run actually realized. Returns None if the stats file is on another grid."""
    try:
        s = ts_observation.load_stats()
    except (FileNotFoundError, OSError):
        return None
    if len(s['rho']) != len(rho):
        return None
    out = {'rho': clean(s['rho'], 4), 'n_slices': int(s['n_slices']),
           'stats_path': ts_observation.STATS_PATH, 'scale': scale}
    for name in ('Te', 'ne'):
        A = s[f'{name}_A']
        out[name] = {'mu': clean(s[f'{name}_mu'], 4),
                     # A A^T is the covariance, so its diagonal is the per-rho
                     # variance the field is drawn with (before clip_sigma)
                     'sd': clean(scale * np.sqrt((A ** 2).sum(axis=1)), 4)}
    return out


def implied_vb_offset(L_Te, L_ne, Te_true, ne_true):
    """First-order estimate of how far the observed profiles are from reproducing
    the VB the label was computed with.

    Bremsstrahlung emissivity goes as ne^2 * Zeff * g_ff / sqrt(Te) (the
    exp(-hc/lambda*Te) factor is ~1 at 523.5 nm and keV temperatures), so
    dlog(eps) = 2*dlog(ne) - 0.5*dlog(Te) with the Gaunt factor's own weak Te
    dependence dropped. Averaged over rho with weight ne^2/sqrt(Te) -- a radial
    proxy for emission weighting, *not* a chord integral through the real
    geometry, so read this as an order of magnitude and not as a channel-level
    prediction. Only `emissions.py` gives the latter.
    """
    w = ne_true ** 2 / np.sqrt(np.clip(Te_true, 1e-3, None))
    w = w / w.sum(axis=1, keepdims=True)
    return (w * (2.0 * L_ne - 0.5 * L_Te)).sum(axis=1)


def column_table(L_Te, L_ne, rho, columns):
    """Per-column shift at exactly the rho columns prepare_dataset keeps."""
    rows = []
    for c in columns:
        rows.append({
            'col': int(c), 'rho': round(float(rho[c]), 4),
            'Te_ratio': round(float(np.exp(L_Te[:, c].mean())), 4),
            'Te_sd': round(float(L_Te[:, c].std()), 4),
            'ne_ratio': round(float(np.exp(L_ne[:, c].mean())), 4),
            'ne_sd': round(float(L_ne[:, c].std()), 4),
        })
    return rows


def collect(run_dir, n_show=N_SHOW, seed=0, columns=DEFAULT_COLUMNS):
    """Packs one TS-mode run into a JSON-ready payload."""
    d, meta = load_run(run_dir)
    rho = d['rho']
    Te, ne, Te_t, ne_t = d['Te'], d['ne'], d['Te_true'], d['ne_true']
    n_rows = Te.shape[0]
    columns = [c for c in columns if 0 <= c < len(rho)]

    # everything downstream is this pair of log-ratio fields
    L_Te = np.log(Te / Te_t)
    L_ne = np.log(ne / ne_t)
    core = rho <= CORE_RHO

    rng = np.random.default_rng(seed)
    n_show = min(int(n_show), n_rows)
    idx = np.sort(rng.choice(n_rows, size=n_show, replace=False))

    # the scrubber reconstructs observed = truth * exp(L) client-side, which
    # halves the embedded payload at no cost in fidelity
    samples = [{
        'i': int(j),
        'zeff': round(float(d['Zeff'][j]), 3) if 'Zeff' in d else None,
        'Te': clean(Te_t[j], 1),
        'ne': clean(ne_t[j] / 1e19, 4),
        'lTe': clean(L_Te[j], 4),
        'lne': clean(L_ne[j], 4),
        'core_rTe': round(float(np.exp(L_Te[j, core].mean())), 4),
        'core_rne': round(float(np.exp(L_ne[j, core].mean())), 4),
    } for j in idx]

    scale = float(meta.get('observation_scale', 1.0))
    vb_off = implied_vb_offset(L_Te, L_ne, Te_t, ne_t)

    return {
        'run': os.path.basename(os.path.normpath(run_dir)),
        'run_path': str(run_dir),
        'n_rows': int(n_rows),
        'n_show': n_show,
        'rho': clean(rho, 4),
        'columns': [int(c) for c in columns],
        'core_rho': CORE_RHO,
        'meta': {
            'model': meta.get('observation_model'),
            'scale': scale,
            'obs_seed': meta.get('obs_seed'),
            'master_seed': meta.get('master_seed'),
            'timestamp': meta.get('timestamp'),
            'message': meta.get('message'),
            'stats_path': meta.get('observation_stats_path'),
            'n_pool_shots': meta.get('n_pool_shots'),
        },
        'samples': samples,
        'agg': {
            'Te': bands(L_Te), 'ne': bands(L_ne),
            'Te_truth': envelope(Te_t, 1), 'Te_obs': envelope(Te, 1),
            'ne_truth': envelope(ne_t, 4, 1e-19), 'ne_obs': envelope(ne, 4, 1e-19),
            'Te_core_hist': hist(L_Te[:, core].mean(axis=1)),
            'ne_core_hist': hist(L_ne[:, core].mean(axis=1)),
            'vb_hist': hist(vb_off),
        },
        'summary': {
            'Te_core_ratio': round(float(np.exp(L_Te[:, core].mean())), 4),
            'ne_core_ratio': round(float(np.exp(L_ne[:, core].mean())), 4),
            'Te_core_sd': round(float(L_Te[:, core].std()), 4),
            'ne_core_sd': round(float(L_ne[:, core].std()), 4),
            'vb_mean_pct': round(float(100 * (np.exp(vb_off.mean()) - 1)), 2),
            'vb_sd_pct': round(float(100 * vb_off.std()), 2),
        },
        'table': column_table(L_Te, L_ne, rho, columns),
        'target': model_target(rho, scale),
    }


PAGE = r"""<title>TS mode vs truth mode &mdash; __RUN__</title>
<style>
  :root {
    color-scheme: light;
    --surface:      #fcfcfb;
    --plane:        #f9f9f7;
    --ink:          #0b0b0b;
    --ink-2:        #52514e;
    --muted:        #898781;
    --grid:         #e1e0d9;
    --axis:         #c3c2b7;
    --hairline:     rgba(11,11,11,0.10);
    --obs:          #2a78d6;
    --truth:        #eb6834;
    --target:       #0ca30c;
    --warning:      #fab219;
    --chip:         rgba(11,11,11,0.04);
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --surface:  #1a1a19;  --plane: #0d0d0d;  --ink: #ffffff;  --ink-2: #c3c2b7;
      --muted:    #898781;  --grid:  #2c2c2a;  --axis: #383835;
      --hairline: rgba(255,255,255,0.10);
      --obs:      #3987e5;  --truth: #d95926;  --target: #34b334;
      --chip:     rgba(255,255,255,0.06);
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --surface:  #1a1a19;  --plane: #0d0d0d;  --ink: #ffffff;  --ink-2: #c3c2b7;
    --muted:    #898781;  --grid:  #2c2c2a;  --axis: #383835;
    --hairline: rgba(255,255,255,0.10);
    --obs:      #3987e5;  --truth: #d95926;  --target: #34b334;
    --chip:     rgba(255,255,255,0.06);
  }

  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--plane); color: var(--ink);
    font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
    font-size: 15px; line-height: 1.5;
    font-variant-numeric: tabular-nums;
  }
  .wrap { max-width: 1180px; margin: 0 auto; padding: 28px 20px 56px; display: flex; flex-direction: column; gap: 20px; }

  header { display: flex; flex-wrap: wrap; align-items: baseline; gap: 8px 16px; }
  h1 { font-size: 21px; font-weight: 600; margin: 0; letter-spacing: -0.01em; }
  h2 { font-size: 13px; font-weight: 600; margin: 14px 0 0; letter-spacing: 0.08em;
       text-transform: uppercase; color: var(--muted); }
  .sub { color: var(--ink-2); font-size: 13.5px; }
  .eyebrow { font-size: 11px; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); }

  .panel { background: var(--surface); border: 1px solid var(--hairline); border-radius: 10px; padding: 16px 18px; }

  .chips { display: flex; flex-wrap: wrap; gap: 8px; }
  .chip {
    display: inline-flex; align-items: baseline; gap: 7px;
    background: var(--chip); border-radius: 999px; padding: 4px 12px; font-size: 13px;
  }
  .chip .k { color: var(--muted); font-size: 11px; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; }
  .chip .v { font-weight: 600; }
  .chip.flag { box-shadow: inset 0 0 0 1.5px var(--warning); }

  .scrub { display: flex; flex-direction: column; gap: 12px; }
  .scrub-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; }
  .tnow { font-size: 26px; font-weight: 600; letter-spacing: -0.02em; }
  .tnow small { font-size: 14px; font-weight: 500; color: var(--ink-2); margin-left: 4px; }
  input[type=range] { width: 100%; accent-color: var(--obs); height: 26px; }
  input[type=range]:focus-visible { outline: 2px solid var(--obs); outline-offset: 3px; }
  .hint { color: var(--muted); font-size: 12.5px; }
  button {
    font: inherit; font-size: 13px; color: var(--ink); background: var(--chip);
    border: 1px solid var(--hairline); border-radius: 7px; padding: 3px 11px; cursor: pointer;
  }
  button:hover { border-color: var(--axis); }

  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 20px; }

  figure { margin: 0; display: flex; flex-direction: column; gap: 10px; }
  figcaption { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; }
  .ftitle { font-size: 14px; font-weight: 600; }
  .legend { display: flex; gap: 14px; font-size: 12.5px; color: var(--ink-2); flex-wrap: wrap; }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
  .swatch.line { height: 3px; border-radius: 2px; width: 15px; }
  .swatch.dash { height: 0; width: 15px; border-top: 3px dashed currentColor; border-radius: 0; }
  .swatch.band { opacity: 0.30; }
  svg { display: block; width: 100%; height: auto; overflow: visible; }
  .chartbox { position: relative; }

  .tip {
    position: absolute; pointer-events: none; opacity: 0; transition: opacity .09s;
    background: var(--surface); border: 1px solid var(--hairline); border-radius: 7px;
    padding: 7px 10px; font-size: 12.5px; white-space: nowrap;
    box-shadow: 0 3px 14px rgba(0,0,0,0.14); z-index: 5;
  }
  .tip .r { color: var(--muted); font-size: 11px; letter-spacing: 0.04em; text-transform: uppercase; }
  .tip .row { display: flex; justify-content: space-between; gap: 14px; }
  .tip .row b { font-weight: 600; }

  table { border-collapse: collapse; width: 100%; font-size: 12.5px; }
  th, td { text-align: right; padding: 5px 8px; border-bottom: 1px solid var(--grid); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-size: 11px; font-weight: 600; letter-spacing: 0.05em; text-transform: uppercase; }
  details summary { cursor: pointer; color: var(--ink-2); font-size: 13px; }
  details[open] summary { margin-bottom: 12px; }
  .scroller { overflow-x: auto; }
  @media (prefers-reduced-motion: reduce) { * { transition: none !important; } }
</style>

<div class="wrap">
  <header>
    <h1>TS mode vs truth mode &mdash; <span id="runname"></span></h1>
    <span class="sub" id="sub"></span>
  </header>

  <section class="panel">
    <div class="chips" id="runchips"></div>
    <div class="scrub-head" style="margin-top:10px">
      <div class="hint" id="runmsg"></div>
      <button id="xtoggle"></button>
    </div>
  </section>

  <h2>Per-sample</h2>

  <section class="panel scrub">
    <div class="scrub-head">
      <div>
        <div class="eyebrow">Sample (row index in the run)</div>
        <div class="tnow"><span id="snow">&mdash;</span><small id="scount"></small></div>
      </div>
      <div class="chips" id="chips"></div>
    </div>
    <input type="range" id="slider" min="0" value="0" step="1" aria-label="Sample">
    <div class="chartbox"><svg id="strip" viewBox="0 0 900 54" preserveAspectRatio="none" aria-label="Core density ratio across embedded samples"></svg></div>
    <div class="scrub-head">
      <div class="hint">Drag, or use &larr; &rarr; to step. The strip is each embedded sample's core n<sub>e</sub> ratio; the dashed line is 1.0.</div>
      <button id="rand">Random sample</button>
    </div>
  </section>

  <div class="grid">
    <figure class="panel">
      <figcaption>
        <span class="ftitle">Electron temperature</span>
        <span class="legend">
          <span><i class="swatch line" style="background:var(--truth)"></i>truth (VB computed from this)</span>
          <span><i class="swatch line" style="background:var(--obs)"></i>observed (model input)</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="cTe" viewBox="0 0 620 330"></svg><div class="tip" id="tipTe"></div></div>
    </figure>

    <figure class="panel">
      <figcaption>
        <span class="ftitle">Electron density</span>
        <span class="legend">
          <span><i class="swatch line" style="background:var(--truth)"></i>truth</span>
          <span><i class="swatch line" style="background:var(--obs)"></i>observed</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="cne" viewBox="0 0 620 330"></svg><div class="tip" id="tipne"></div></div>
    </figure>
  </div>

  <figure class="panel">
    <figcaption>
      <span class="ftitle">Observed / truth, this sample</span>
      <span class="legend">
        <span><i class="swatch line" style="background:var(--obs)"></i>T<sub>e</sub></span>
        <span><i class="swatch line" style="background:var(--truth)"></i>n<sub>e</sub></span>
      </span>
    </figcaption>
    <div class="chartbox"><svg id="cRatio" viewBox="0 0 1260 300"></svg><div class="tip" id="tipRatio"></div></div>
    <div class="hint">Vertical dotted lines mark the rho columns <code>prepare_dataset.py</code> keeps &mdash; the network sees the profile only there.</div>
  </figure>

  <h2>Aggregate &mdash; all <span id="nrows2"></span> rows</h2>

  <div class="grid">
    <figure class="panel">
      <figcaption>
        <span class="ftitle">log(observed / truth) &mdash; T<sub>e</sub></span>
        <span class="legend">
          <span><i class="swatch band" style="background:var(--obs)"></i>5&ndash;95%</span>
          <span><i class="swatch line" style="background:var(--obs)"></i>mean</span>
          <span style="color:var(--target)"><i class="swatch dash"></i>model target</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="aTe" viewBox="0 0 620 330"></svg><div class="tip" id="tipATe"></div></div>
    </figure>

    <figure class="panel">
      <figcaption>
        <span class="ftitle">log(observed / truth) &mdash; n<sub>e</sub></span>
        <span class="legend">
          <span><i class="swatch band" style="background:var(--truth)"></i>5&ndash;95%</span>
          <span><i class="swatch line" style="background:var(--truth)"></i>mean</span>
          <span style="color:var(--target)"><i class="swatch dash"></i>model target</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="ane" viewBox="0 0 620 330"></svg><div class="tip" id="tipAne"></div></div>
    </figure>
  </div>

  <figure class="panel">
    <figcaption>
      <span class="ftitle">Realized vs intended scatter</span>
      <span class="legend">
        <span><i class="swatch line" style="background:var(--obs)"></i>T<sub>e</sub> realized</span>
        <span><i class="swatch line" style="background:var(--truth)"></i>n<sub>e</sub> realized</span>
        <span style="color:var(--target)"><i class="swatch dash"></i>from <code>ts_observation_stats.npz</code></span>
      </span>
    </figcaption>
    <div class="chartbox"><svg id="aSd" viewBox="0 0 1260 300"></svg><div class="tip" id="tipASd"></div></div>
    <div class="hint" id="sdhint"></div>
  </figure>

  <div class="grid">
    <figure class="panel">
      <figcaption>
        <span class="ftitle">T<sub>e</sub> marginal, truth vs observed</span>
        <span class="legend">
          <span><i class="swatch band" style="background:var(--truth)"></i>truth 10&ndash;90%</span>
          <span><i class="swatch band" style="background:var(--obs)"></i>observed 10&ndash;90%</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="mTe" viewBox="0 0 620 330"></svg><div class="tip" id="tipMTe"></div></div>
    </figure>

    <figure class="panel">
      <figcaption>
        <span class="ftitle">n<sub>e</sub> marginal, truth vs observed</span>
        <span class="legend">
          <span><i class="swatch band" style="background:var(--truth)"></i>truth 10&ndash;90%</span>
          <span><i class="swatch band" style="background:var(--obs)"></i>observed 10&ndash;90%</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="mne" viewBox="0 0 620 330"></svg><div class="tip" id="tipMne"></div></div>
    </figure>
  </div>

  <div class="grid">
    <figure class="panel">
      <figcaption>
        <span class="ftitle">Per-sample core shift, &rho; &le; <span class="corev"></span></span>
        <span class="legend">
          <span><i class="swatch" style="background:var(--obs)"></i>T<sub>e</sub></span>
          <span><i class="swatch" style="background:var(--truth)"></i>n<sub>e</sub></span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="hCore" viewBox="0 0 620 300"></svg><div class="tip" id="tipHCore"></div></div>
      <div class="hint">Mean log-ratio over the core columns, one value per sample. A spread here is a per-sample bias the network cannot distinguish from a real profile difference.</div>
    </figure>

    <figure class="panel">
      <figcaption>
        <span class="ftitle">Implied VB inconsistency</span>
        <span class="legend"><span><i class="swatch" style="background:var(--target)"></i>d log(brightness)</span></span>
      </figcaption>
      <div class="chartbox"><svg id="hVb" viewBox="0 0 620 300"></svg><div class="tip" id="tipHVb"></div></div>
      <div class="hint">First-order: 2&middot;dlog n<sub>e</sub> &minus; 0.5&middot;dlog T<sub>e</sub>, weighted by n<sub>e</sub><sup>2</sup>/&radic;T<sub>e</sub> over &rho;. A radial proxy, not a chord integral &mdash; order of magnitude only. Nonzero by design: VB is computed from truth so the label stays honest.</div>
    </figure>
  </div>

  <details class="panel">
    <summary>Shift at the training columns</summary>
    <div class="scroller"><table id="tbl"></table></div>
  </details>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("payload").textContent);
  const RHO = D.rho, S = D.samples, A = D.agg, T = D.target;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const M = { l: 60, r: 14, t: 12, b: 38 };
  let XMAX = 1;   // every rho chart honours this; toggled by #xtoggle

  function scale(lo, hi, a, b) {
    if (!(hi > lo)) { hi = lo + 1; }
    return (v) => a + (v - lo) * (b - a) / (hi - lo);
  }
  function nice(lo, hi) {
    if (!isFinite(lo) || !isFinite(hi) || hi <= lo) return [0, 1];
    const pad = (hi - lo) * 0.08;
    return [lo - pad, hi + pad];
  }
  function el(tag, attrs, parent) {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function ticks(lo, hi, n) {
    const out = [], step = (hi - lo) / n;
    for (let i = 0; i <= n; i++) out.push(lo + i * step);
    return out;
  }
  function fmt(v) {
    if (v == null) return "—";
    const a = Math.abs(v);
    if (a >= 1000) return Math.round(v).toLocaleString();
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    if (a >= 0.01) return v.toFixed(3);
    return v.toFixed(4);
  }

  // One chart engine for every rho-axis panel: filled bands under lines, an
  // optional dashed baseline, optional log y, and the training-column marks.
  // Honours the global rho range (XMAX) -- autoscaling only over what is shown,
  // which is the whole point of the core toggle: the endpoint artefact beyond
  // rho ~ 0.9 is an order of magnitude larger than anything in the core and
  // flattens it otherwise.
  function drawXY(svg, tip, opts) {
    svg.textContent = "";
    const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
    const x0 = M.l, x1 = W - M.r, y0 = H - M.b, y1 = M.t;
    const lg = !!opts.logY, tf = lg ? Math.log10 : ((v) => v);
    const xmax = opts.xmax == null ? XMAX : opts.xmax;
    let imax = RHO.length - 1;
    while (imax > 1 && RHO[imax] > xmax) imax--;

    let lo = Infinity, hi = -Infinity;
    const see = (v) => { if (v == null || !isFinite(v)) return;
                         if (lg && v <= 0) return;
                         if (v < lo) lo = v; if (v > hi) hi = v; };
    const scan = (arr) => { for (let i = 0; i <= imax; i++) see(arr[i]); };
    (opts.lines || []).forEach(L => scan(L.y));
    (opts.bands || []).forEach(B => { scan(B.lo); scan(B.hi); });
    if (opts.baseline != null) see(opts.baseline);
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    let ylo, yhi;
    if (lg) { const p = (tf(hi) - tf(lo)) * 0.08; ylo = tf(lo) - p; yhi = tf(hi) + p; }
    else { [ylo, yhi] = nice(lo, hi); }
    // Te and ne cannot go negative, so padding must not invent an axis that says
    // they can
    if (!lg && opts.floorAt != null && ylo < opts.floorAt) ylo = opts.floorAt;

    const sx = scale(0, xmax, x0, x1), syRaw = scale(ylo, yhi, y0, y1);
    const sy = (v) => syRaw(tf(v));

    ticks(ylo, yhi, 4).forEach(t => {
      const yv = lg ? Math.pow(10, t) : t;
      el("line", { x1: x0, x2: x1, y1: syRaw(t), y2: syRaw(t), stroke: css("--grid"), "stroke-width": 1 }, svg);
      const n = el("text", { x: x0 - 9, y: syRaw(t) + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, svg);
      n.textContent = fmt(yv);
    });
    ticks(0, xmax, 5).forEach(v => {
      const n = el("text", { x: sx(v), y: y0 + 20, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, svg);
      n.textContent = v.toFixed(2);
    });
    el("line", { x1: x0, x2: x1, y1: y0, y2: y0, stroke: css("--axis"), "stroke-width": 1 }, svg);
    const xl = el("text", { x: (x0 + x1) / 2, y: H - 4, "text-anchor": "middle", fill: css("--muted"), "font-size": 11.5 }, svg);
    xl.textContent = "ρ (normalised toroidal flux)";
    const yl = el("text", { x: 12, y: (y0 + y1) / 2, fill: css("--muted"), "font-size": 11.5, "text-anchor": "middle",
                            transform: "rotate(-90 12 " + ((y0 + y1) / 2) + ")" }, svg);
    yl.textContent = opts.ylabel;

    if (opts.marks) {
      D.columns.forEach(c => {
        if (RHO[c] > xmax) return;
        el("line", { x1: sx(RHO[c]), x2: sx(RHO[c]), y1: y1, y2: y0, stroke: css("--axis"),
                     "stroke-width": 1.2, "stroke-dasharray": "2 4" }, svg);
      });
    }
    if (opts.baseline != null) {
      el("line", { x1: x0, x2: x1, y1: sy(opts.baseline), y2: sy(opts.baseline),
                   stroke: css("--muted"), "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
    }

    (opts.bands || []).forEach(B => {
      let up = "", dn = [];
      B.lo.slice(0, imax + 1).forEach((v, i) => {
        const h = B.hi[i];
        if (v == null || h == null) return;
        up += (up ? "L" : "M") + sx(RHO[i]).toFixed(2) + " " + sy(h).toFixed(2) + " ";
        dn.push(sx(RHO[i]).toFixed(2) + " " + sy(v).toFixed(2));
      });
      if (!up) return;
      const d = up + "L" + dn.reverse().join("L") + "Z";
      el("path", { d: d, fill: B.color, opacity: B.opacity == null ? 0.22 : B.opacity, stroke: "none" }, svg);
    });

    (opts.lines || []).forEach(L => {
      let d = "", pen = false;
      L.y.slice(0, imax + 1).forEach((v, i) => {
        if (v == null || !isFinite(v) || (lg && v <= 0)) { pen = false; return; }
        d += (pen ? "L" : "M") + sx(RHO[i]).toFixed(2) + " " + sy(v).toFixed(2) + " ";
        pen = true;
      });
      const a = { d: d, fill: "none", stroke: L.color, "stroke-width": L.width || 2,
                  "stroke-linejoin": "round", "stroke-linecap": "round" };
      // a wide gap, so a target line drawn over a realized one that it matches
      // does not simply hide it
      if (L.dash) a["stroke-dasharray"] = "5 6";
      el("path", a, svg);
    });

    const hair = el("line", { y1: y1, y2: y0, stroke: css("--muted"), "stroke-width": 1,
                              "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const hit = el("rect", { x: x0, y: y1, width: x1 - x0, height: y0 - y1, fill: "transparent" }, svg);
    hit.style.cursor = "crosshair";
    hit.addEventListener("mousemove", (ev) => {
      const box = svg.getBoundingClientRect();
      const px = (ev.clientX - box.left) * W / box.width;
      const r = Math.min(1, Math.max(0, (px - x0) / (x1 - x0)));
      const i = Math.round(r * imax);
      hair.setAttribute("x1", sx(RHO[i])); hair.setAttribute("x2", sx(RHO[i]));
      hair.setAttribute("opacity", 1);
      let html = '<div class="r">ρ = ' + RHO[i].toFixed(2) + "</div>";
      (opts.lines || []).forEach(L => {
        if (L.quiet) return;
        html += '<div class="row"><span>' + L.name + "</span><b>" +
                fmt(L.y[i]) + (opts.unit || "") + "</b></div>";
      });
      (opts.bands || []).forEach(B => {
        if (!B.name) return;
        html += '<div class="row"><span>' + B.name + "</span><b>" +
                fmt(B.lo[i]) + " … " + fmt(B.hi[i]) + "</b></div>";
      });
      tip.innerHTML = html;
      tip.style.opacity = 1;
      const localX = (sx(RHO[i]) / W) * box.width;
      tip.style.left = Math.min(box.width - tip.offsetWidth - 6, Math.max(0, localX + 12)) + "px";
      tip.style.top = "10px";
    });
    hit.addEventListener("mouseleave", () => { hair.setAttribute("opacity", 0); tip.style.opacity = 0; });
  }

  // Overlaid histograms sharing one x axis, drawn as outlined step columns.
  function drawHist(svg, tip, series, opts) {
    svg.textContent = "";
    const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
    const x0 = M.l, x1 = W - M.r, y0 = H - M.b, y1 = M.t;

    let lo = Infinity, hi = -Infinity, cmax = 0;
    series.forEach(s => {
      lo = Math.min(lo, s.h.edges[0]); hi = Math.max(hi, s.h.edges[s.h.edges.length - 1]);
      s.h.counts.forEach(c => { if (c > cmax) cmax = c; });
    });
    const sx = scale(lo, hi, x0, x1), sy = scale(0, cmax * 1.08, y0, y1);

    ticks(0, cmax * 1.08, 4).forEach(v => {
      el("line", { x1: x0, x2: x1, y1: sy(v), y2: sy(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      const n = el("text", { x: x0 - 9, y: sy(v) + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, svg);
      n.textContent = v >= 1000 ? (v / 1000).toFixed(1) + "k" : Math.round(v);
    });
    ticks(lo, hi, 5).forEach(v => {
      const n = el("text", { x: sx(v), y: y0 + 20, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, svg);
      n.textContent = fmt(v);
    });
    el("line", { x1: x0, x2: x1, y1: y0, y2: y0, stroke: css("--axis"), "stroke-width": 1 }, svg);
    const xl = el("text", { x: (x0 + x1) / 2, y: H - 4, "text-anchor": "middle", fill: css("--muted"), "font-size": 11.5 }, svg);
    xl.textContent = opts.xlabel;
    const yl = el("text", { x: 12, y: (y0 + y1) / 2, fill: css("--muted"), "font-size": 11.5, "text-anchor": "middle",
                            transform: "rotate(-90 12 " + ((y0 + y1) / 2) + ")" }, svg);
    yl.textContent = "samples";

    // zero marks where "no shift at all" would sit -- only when it is on screen,
    // which it need not be (a scale=0 ablation puts the whole distribution on
    // the systematic offset)
    if (lo <= 0 && hi >= 0) {
      el("line", { x1: sx(0), x2: sx(0), y1: y1, y2: y0, stroke: css("--muted"),
                   "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
    }

    series.forEach(s => {
      let d = "";
      s.h.counts.forEach((c, i) => {
        const a = sx(s.h.edges[i]), b = sx(s.h.edges[i + 1]), y = sy(c);
        d += (i ? "L" : "M") + a.toFixed(2) + " " + sy(0).toFixed(2) + "L" + a.toFixed(2) + " " + y.toFixed(2) +
             "L" + b.toFixed(2) + " " + y.toFixed(2) + "L" + b.toFixed(2) + " " + sy(0).toFixed(2) + " ";
      });
      el("path", { d: d, fill: s.color, opacity: 0.26, stroke: "none" }, svg);
      el("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 1.6, "stroke-linejoin": "round" }, svg);
    });

    let html = "";
    series.forEach(s => {
      html += '<div class="row"><span>' + s.name + "</span><b>" +
              s.h.mean.toFixed(4) + " ± " + s.h.sd.toFixed(4) + "</b></div>";
    });
    const box = el("rect", { x: x0, y: y1, width: x1 - x0, height: y0 - y1, fill: "transparent" }, svg);
    box.addEventListener("mousemove", (ev) => {
      const r = svg.getBoundingClientRect();
      tip.innerHTML = '<div class="r">mean ± sd</div>' + html;
      tip.style.opacity = 1;
      tip.style.left = Math.min(r.width - tip.offsetWidth - 6, ev.clientX - r.left + 12) + "px";
      tip.style.top = "10px";
    });
    box.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
  }

  /* ---------- static header ---------- */

  document.getElementById("runname").textContent = D.run;
  document.getElementById("sub").textContent =
    D.n_rows.toLocaleString() + " rows · " + D.n_show + " embedded for scrubbing";
  document.getElementById("nrows2").textContent = D.n_rows.toLocaleString();
  document.getElementById("scount").textContent = " / " + D.n_rows.toLocaleString();
  Array.prototype.forEach.call(document.getElementsByClassName("corev"),
                               (n) => { n.textContent = D.core_rho; });

  (function () {
    const m = D.meta, s = D.summary;
    const items = [
      ["model", m.model || "—", false],
      ["scale", m.scale, m.scale !== 1],
      ["obs seed", m.obs_seed == null ? "—" : m.obs_seed, false],
      ["core T<sub>e</sub> ratio", s.Te_core_ratio.toFixed(4), false],
      ["core n<sub>e</sub> ratio", s.ne_core_ratio.toFixed(4), false],
      ["core σ T<sub>e</sub>", s.Te_core_sd.toFixed(4), false],
      ["core σ n<sub>e</sub>", s.ne_core_sd.toFixed(4), false],
      ["implied VB", (s.vb_mean_pct > 0 ? "+" : "") + s.vb_mean_pct + "% ± " + s.vb_sd_pct + "%", true],
    ];
    document.getElementById("runchips").innerHTML = items.map(
      ([k, v, flag]) => '<span class="chip' + (flag ? " flag" : "") + '"><span class="k">' +
                        k + '</span><span class="v">' + v + "</span></span>").join("");
    const bits = [];
    if (m.timestamp) bits.push("generated " + m.timestamp.replace("T", " ").slice(0, 19));
    if (m.master_seed != null) bits.push("master seed " + m.master_seed);
    if (m.message) bits.push('“' + m.message + '”');
    bits.push(D.run_path);
    document.getElementById("runmsg").textContent = bits.join(" · ");
  })();

  /* ---------- per-sample ---------- */

  const slider = document.getElementById("slider");
  slider.max = S.length - 1;

  function drawStrip(k) {
    const svg = document.getElementById("strip");
    svg.textContent = "";
    const W = 900, H = 54, pad = 4;
    const vals = S.map(s => s.core_rne);
    const lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
    const sy = scale(Math.min(lo, 1), Math.max(hi, 1), H - 8, 6);
    const sx = scale(0, S.length - 1, pad, W - pad);
    S.forEach((s, i) => {
      el("rect", { x: sx(i) - 1.2, y: Math.min(sy(s.core_rne), sy(1)), width: 2.4,
                   height: Math.max(1, Math.abs(sy(s.core_rne) - sy(1))), rx: 1,
                   fill: i === k ? css("--obs") : css("--grid") }, svg);
    });
    el("line", { x1: pad, x2: W - pad, y1: sy(1), y2: sy(1), stroke: css("--axis"),
                 "stroke-width": 1, "stroke-dasharray": "4 4" }, svg);
    el("line", { x1: sx(k), x2: sx(k), y1: 2, y2: H - 4, stroke: css("--obs"),
                 "stroke-width": 1.5, opacity: 0.45, "stroke-dasharray": "3 3" }, svg);
  }

  function chips(s) {
    const worstTe = Math.max.apply(null, s.lTe.map(v => Math.abs(v || 0)));
    const worstne = Math.max.apply(null, s.lne.map(v => Math.abs(v || 0)));
    const items = [
      ["Z<sub>eff</sub>", s.zeff == null ? "—" : s.zeff.toFixed(3), false],
      ["core T<sub>e</sub> ratio", s.core_rTe.toFixed(4), Math.abs(Math.log(s.core_rTe)) > 0.15],
      ["core n<sub>e</sub> ratio", s.core_rne.toFixed(4), Math.abs(Math.log(s.core_rne)) > 0.15],
      ["max |log| T<sub>e</sub>", worstTe.toFixed(3), false],
      ["max |log| n<sub>e</sub>", worstne.toFixed(3), false],
    ];
    document.getElementById("chips").innerHTML = items.map(
      ([k, v, flag]) => '<span class="chip' + (flag ? " flag" : "") + '"><span class="k">' +
                        k + '</span><span class="v">' + v + "</span></span>").join("");
  }

  const obs = (truth, L) => truth.map((v, i) => (v == null || L[i] == null) ? null : v * Math.exp(L[i]));

  function renderSample(k) {
    const s = S[k];
    document.getElementById("snow").textContent = s.i.toLocaleString();
    chips(s); drawStrip(k);

    drawXY(document.getElementById("cTe"), document.getElementById("tipTe"), {
      ylabel: "Tₑ [eV]", unit: " eV", marks: true, floorAt: 0,
      lines: [{ name: "truth", y: s.Te, color: css("--truth") },
              { name: "observed", y: obs(s.Te, s.lTe), color: css("--obs") }],
    });
    drawXY(document.getElementById("cne"), document.getElementById("tipne"), {
      ylabel: "nₑ [10¹⁹ m⁻³]", marks: true, floorAt: 0,
      lines: [{ name: "truth", y: s.ne, color: css("--truth") },
              { name: "observed", y: obs(s.ne, s.lne), color: css("--obs") }],
    });
    drawXY(document.getElementById("cRatio"), document.getElementById("tipRatio"), {
      ylabel: "observed / truth", baseline: 1, marks: true,
      lines: [{ name: "Tₑ", y: s.lTe.map(v => v == null ? null : Math.exp(v)), color: css("--obs") },
              { name: "nₑ", y: s.lne.map(v => v == null ? null : Math.exp(v)), color: css("--truth") }],
    });
  }

  /* ---------- aggregate ---------- */

  function renderAgg() {
    [["aTe", "tipATe", "Te", "--obs"], ["ane", "tipAne", "ne", "--truth"]].forEach(
      ([id, tid, q, colvar]) => {
        const b = A[q], color = css(colvar);
        const lines = [{ name: "mean", y: b.mean, color: color },
                       { name: "median", y: b.p50, color: color, width: 1.2, dash: true, quiet: true }];
        if (T) lines.push({ name: "model mean", y: T[q].mu, color: css("--target"), dash: true });
        drawXY(document.getElementById(id), document.getElementById(tid), {
          ylabel: "log(obs / truth)", baseline: 0, marks: true, lines: lines,
          bands: [{ name: "5–95%", lo: b.p5, hi: b.p95, color: color, opacity: 0.16 },
                  { name: "25–75%", lo: b.p25, hi: b.p75, color: color, opacity: 0.26 }],
        });
      });

    const sdLines = [
      { name: "Tₑ realized", y: A.Te.sd, color: css("--obs") },
      { name: "nₑ realized", y: A.ne.sd, color: css("--truth") },
    ];
    if (T) {
      sdLines.push({ name: "Tₑ intended", y: T.Te.sd, color: css("--target"), dash: true });
      sdLines.push({ name: "nₑ intended", y: T.ne.sd, color: css("--target"), dash: true, width: 1.3 });
    }
    drawXY(document.getElementById("aSd"), document.getElementById("tipASd"), {
      ylabel: "σ of log(obs / truth)", marks: true, lines: sdLines,
    });
    document.getElementById("sdhint").textContent = T
      ? ("Intended curves are the diagonal of the measured covariance in " + T.stats_path +
         " (" + T.n_slices.toLocaleString() + " paired real slices), times scale " + T.scale +
         ". Realized falling below intended beyond ρ ≈ 0.9 is observe_profiles' clip_sigma trimming the " +
         "np.interp endpoint artefact; a gap inside ρ ≈ 0.9 would mean generation did not do what was asked.")
      : "No matching stats file on this rho grid, so only the realized scatter is shown.";

    [["mTe", "tipMTe", "Te", "Tₑ [eV]"], ["mne", "tipMne", "ne", "nₑ [10¹⁹ m⁻³]"]].forEach(
      ([id, tid, q, ylab]) => {
        drawXY(document.getElementById(id), document.getElementById(tid), {
          ylabel: ylab, logY: q === "Te", marks: true, floorAt: 0,
          lines: [{ name: "truth median", y: A[q + "_truth"].p50, color: css("--truth") },
                  { name: "observed median", y: A[q + "_obs"].p50, color: css("--obs") }],
          bands: [{ lo: A[q + "_truth"].p10, hi: A[q + "_truth"].p90, color: css("--truth"), opacity: 0.18 },
                  { lo: A[q + "_obs"].p10, hi: A[q + "_obs"].p90, color: css("--obs"), opacity: 0.18 }],
        });
      });

    drawHist(document.getElementById("hCore"), document.getElementById("tipHCore"),
             [{ name: "Tₑ", h: A.Te_core_hist, color: css("--obs") },
              { name: "nₑ", h: A.ne_core_hist, color: css("--truth") }],
             { xlabel: "mean log(obs / truth) over ρ ≤ " + D.core_rho });
    drawHist(document.getElementById("hVb"), document.getElementById("tipHVb"),
             [{ name: "d log VB", h: A.vb_hist, color: css("--target") }],
             { xlabel: "estimated d log(brightness) from the input shift" });
  }

  (function table() {
    let h = "<thead><tr><th>col</th><th>&rho;</th><th>T<sub>e</sub> obs/truth</th><th>&sigma; log T<sub>e</sub></th>" +
            "<th>n<sub>e</sub> obs/truth</th><th>&sigma; log n<sub>e</sub></th></tr></thead><tbody>";
    D.table.forEach(r => {
      h += "<tr><td>" + r.col + "</td><td>" + r.rho.toFixed(3) + "</td><td>" + r.Te_ratio.toFixed(4) +
           "</td><td>" + r.Te_sd.toFixed(4) + "</td><td>" + r.ne_ratio.toFixed(4) +
           "</td><td>" + r.ne_sd.toFixed(4) + "</td></tr>";
    });
    document.getElementById("tbl").innerHTML = h + "</tbody>";
  })();

  function renderAll() { renderSample(+slider.value); renderAgg(); }

  const xtoggle = document.getElementById("xtoggle");
  function setXmax(v) {
    XMAX = v;
    xtoggle.textContent = XMAX === 1 ? "ρ range: full — show core only"
                                     : "ρ range: core ≤ " + D.core_rho + " — show full";
    renderAll();
  }
  xtoggle.addEventListener("click", () => setXmax(XMAX === 1 ? D.core_rho : 1));

  slider.addEventListener("input", () => renderSample(+slider.value));
  document.getElementById("rand").addEventListener("click", () => {
    slider.value = Math.floor(Math.random() * S.length);
    renderSample(+slider.value);
  });
  window.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    slider.value = Math.min(S.length - 1, Math.max(0, +slider.value + (e.key === "ArrowRight" ? 1 : -1)));
    renderSample(+slider.value);
    e.preventDefault();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", renderAll);
  setXmax(1);
})();
</script>
"""

STANDALONE = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
              '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
              '{head}\n</head>\n<body>\n{body}\n</body>\n</html>\n')


def build_page(payload, bare=False):
    page = PAGE.replace('__RUN__', str(payload['run']))
    # the JSON goes inside a <script> element, so the only sequence that can
    # break out of it is a literal closing tag
    page = page.replace('__DATA__', json.dumps(payload, separators=(',', ':')).replace('</', '<\\/'))
    if bare:
        return page
    head, body = page.split('</style>', 1)
    return STANDALONE.format(head=head + '</style>', body=body)


def main():
    p = argparse.ArgumentParser(
        description='TS-mode vs truth-mode viewer for one dataMaker run')
    p.add_argument('run', nargs='?', default=None,
                   help='run directory (default: latest TS-mode run under synthetic_testing_data/)')
    p.add_argument('-n', '--samples', type=int, default=N_SHOW,
                   help=f'samples embedded for scrubbing (default {N_SHOW}); '
                        f'aggregates always use every row')
    p.add_argument('--seed', type=int, default=0, help='seed for choosing those samples')
    p.add_argument('--columns', default=None,
                   help='comma-separated rho column indices the network is given '
                        f'(default {DEFAULT_COLUMNS[0]},{DEFAULT_COLUMNS[1]},...,{DEFAULT_COLUMNS[-1]})')
    p.add_argument('-o', '--out', default=None, help='output .html (default ts_vs_truth_<run>.html)')
    p.add_argument('--bare', action='store_true',
                   help='emit without the html/head/body wrapper, for embedding')
    args = p.parse_args()

    run = args.run or find_latest_run()
    columns = ([int(c) for c in args.columns.split(',') if c.strip() != '']
               if args.columns else DEFAULT_COLUMNS)
    payload = collect(run, n_show=args.samples, seed=args.seed, columns=columns)

    out = args.out or f'ts_vs_truth_{payload["run"]}.html'
    with open(out, 'w') as fh:
        fh.write(build_page(payload, bare=args.bare))
    s = payload['summary']
    print(f'{payload["run"]}: {payload["n_rows"]:,} rows, {payload["n_show"]} embedded')
    print(f'  core Te x{s["Te_core_ratio"]:.4f} (sigma {s["Te_core_sd"]:.4f}), '
          f'core ne x{s["ne_core_ratio"]:.4f} (sigma {s["ne_core_sd"]:.4f})')
    print(f'  implied VB inconsistency {s["vb_mean_pct"]:+.2f}% +/- {s["vb_sd_pct"]:.2f}%')
    print(f'  -> {out} ({os.path.getsize(out)/1e3:.0f} kB)')


if __name__ == '__main__':
    main()
