"""Builds a self-contained HTML viewer for Zeff against time, every shot in a
validation run.

`plot_best_worst_shot_traces` draws the two extremes; this draws all of them and
lets you sweep. The aggregate metrics say how well a model does, and the
predicted-vs-true scatter says where it does it, but neither says whether the
model *tracks* a shot -- whether it follows a real rise in Zeff or sits flat
through it. That is a per-shot time series question, and the only way to answer
it is to look at a lot of them quickly.

    python zeff_trace_viewer.py trained_models/run_.../real_validation_val_TS
    python zeff_trace_viewer.py <dir> --compare <other_dir> -a TS -b ZIPFIT

Input is `validate_real`'s `all_predictions.csv`, so this needs no model, no
MDSplus and no torch -- and it works against any validation run, not just the
one it was written for. Every row is embedded (~14k rows is well under a MB
once rounded), so nothing is subsampled away.

With `--compare`, a second run's predictions are matched on (shot, time) and
drawn as a third line. The intended use is the paired ZIPFIT/TS runs
`ts_profile_variant.py` produces, where truth and row set are identical by
construction and the profile source is the only difference -- which makes the
gap between the two predicted lines directly readable, in time.
"""

import argparse
import json
import os

import numpy as np
import pandas as pd

Z95 = 1.959963985


def _load(path):
    """Accepts a validate_real save_dir or the csv inside it."""
    csv = path if path.endswith('.csv') else os.path.join(path, 'all_predictions.csv')
    if not os.path.exists(csv):
        raise SystemExit(f'no all_predictions.csv at {csv} -- point this at a '
                         f'validate_real save_dir (it writes one on every pass)')
    df = pd.read_csv(csv)
    meta_path = os.path.join(os.path.dirname(csv), 'real_metrics.json')
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    return df, meta


def _clean(a, digits):
    a = np.asarray(a, dtype=float)
    return [None if not np.isfinite(v) else round(float(v), digits) for v in a]


def _shot_stats(g, pred_col='pred_zeff', sigma_col='pred_sigma'):
    """Per-shot summary. Coverage is included because it is the statistic the
    aggregate hides: a run can sit at 95% overall while individual shots are at
    0%, which is the difference between 'uncertain and wrong' and 'confident
    and wrong'."""
    resid = g[pred_col].to_numpy() - g['true_zeff'].to_numpy()
    out = {
        'mae': round(float(np.abs(resid).mean()), 4),
        'bias': round(float(resid.mean()), 4),
        'zeff': round(float(g['true_zeff'].mean()), 3),
        'span': round(float(g['true_zeff'].max() - g['true_zeff'].min()), 3),
    }
    if sigma_col in g:
        s = g[sigma_col].to_numpy()
        out['cov'] = round(float((np.abs(resid) <= Z95 * s).mean()), 4)
        out['sigma'] = round(float(s.mean()), 4)
    return out


def collect(path, compare=None, label_a='predicted', label_b='compare'):
    df, meta = _load(path)
    has_sigma = 'pred_sigma' in df.columns

    df_b = None
    if compare:
        other, meta_b = _load(compare)
        # Matched on (shot, time) rather than position: the two runs are only
        # guaranteed row-for-row identical when one was derived from the other,
        # and silently mismatched rows would look like a model difference.
        key = ['shot', 'snapshot_time_ms']
        cols = key + ['pred_zeff'] + (['pred_sigma'] if 'pred_sigma' in other else [])
        df_b = other[cols].rename(columns={'pred_zeff': 'pred_b', 'pred_sigma': 'sigma_b'})
        df = df.merge(df_b, on=key, how='left')
        n_missing = int(df['pred_b'].isna().sum())
        if n_missing:
            print(f'warning: {n_missing}/{len(df)} rows have no match in the compare run')

    shots = []
    for shot, g in df.groupby('shot'):
        g = g.sort_values('snapshot_time_ms')
        rec = {
            'shot': int(shot),
            'n': int(len(g)),
            't': _clean(g['snapshot_time_ms'], 1),
            'y': _clean(g['true_zeff'], 4),
            'p': _clean(g['pred_zeff'], 4),
            's': _clean(g['pred_sigma'], 4) if has_sigma else None,
        }
        rec.update(_shot_stats(g))
        if df_b is not None:
            rec['p2'] = _clean(g['pred_b'], 4)
            rec['s2'] = _clean(g['sigma_b'], 4) if 'sigma_b' in g else None
            valid = g.dropna(subset=['pred_b'])
            if len(valid):
                b = _shot_stats(valid, pred_col='pred_b', sigma_col='sigma_b')
                rec.update({f'{k}2': v for k, v in b.items()})
        shots.append(rec)

    resid = df['pred_zeff'] - df['true_zeff']
    overall = {
        'mae': round(float(resid.abs().mean()), 4),
        'bias': round(float(resid.mean()), 4),
        'rmse': round(float(np.sqrt((resid ** 2).mean())), 4),
    }
    if has_sigma:
        overall['cov'] = round(float((resid.abs() <= Z95 * df['pred_sigma']).mean()), 4)

    return {
        'run': os.path.basename(os.path.normpath(path)),
        'run_path': str(path),
        'compare_path': str(compare) if compare else None,
        'labels': {'a': label_a, 'b': label_b},
        'n_rows': int(len(df)),
        'n_shots': len(shots),
        'has_sigma': bool(has_sigma),
        'paired': df_b is not None,
        'overall': overall,
        'meta': {
            'real_run_dir': meta.get('real_run_dir'),
            'split_composition': meta.get('split_composition'),
            'sigma_scale_applied': meta.get('sigma_scale_applied'),
            'n_shots_recorded': meta.get('n_shots'),
        },
        'shots': shots,
    }


PAGE = r"""<title>Z_eff traces &mdash; __RUN__</title>
<style>
  :root {
    color-scheme: light;
    --surface:#fcfcfb; --plane:#f9f9f7; --ink:#0b0b0b; --ink-2:#52514e;
    --muted:#898781; --grid:#e1e0d9; --axis:#c3c2b7;
    --hairline:rgba(11,11,11,0.10);
    --truth:#1f5fa9; --pred:#c0392b; --pred2:#0ca30c;
    --warning:#fab219; --chip:rgba(11,11,11,0.04);
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --surface:#1a1a19; --plane:#0d0d0d; --ink:#fff; --ink-2:#c3c2b7;
      --muted:#898781; --grid:#2c2c2a; --axis:#383835;
      --hairline:rgba(255,255,255,0.10);
      --truth:#4a90e2; --pred:#e05c47; --pred2:#34b334;
      --chip:rgba(255,255,255,0.06);
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --surface:#1a1a19; --plane:#0d0d0d; --ink:#fff; --ink-2:#c3c2b7;
    --muted:#898781; --grid:#2c2c2a; --axis:#383835;
    --hairline:rgba(255,255,255,0.10);
    --truth:#4a90e2; --pred:#e05c47; --pred2:#34b334;
    --chip:rgba(255,255,255,0.06);
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--plane); color:var(--ink);
         font-family:system-ui,-apple-system,"Segoe UI",sans-serif;
         font-size:15px; line-height:1.5; font-variant-numeric:tabular-nums; }
  .wrap { max-width:1180px; margin:0 auto; padding:28px 20px 56px;
          display:flex; flex-direction:column; gap:20px; }
  header { display:flex; flex-wrap:wrap; align-items:baseline; gap:8px 16px; }
  h1 { font-size:21px; font-weight:600; margin:0; letter-spacing:-0.01em; }
  .sub { color:var(--ink-2); font-size:13.5px; }
  .eyebrow { font-size:11px; font-weight:600; letter-spacing:0.08em;
             text-transform:uppercase; color:var(--muted); }
  .panel { background:var(--surface); border:1px solid var(--hairline);
           border-radius:10px; padding:16px 18px; }
  .chips { display:flex; flex-wrap:wrap; gap:8px; }
  .chip { display:inline-flex; align-items:baseline; gap:7px; background:var(--chip);
          border-radius:999px; padding:4px 12px; font-size:13px; }
  .chip .k { color:var(--muted); font-size:11px; font-weight:600;
             letter-spacing:0.05em; text-transform:uppercase; }
  .chip .v { font-weight:600; }
  .chip.flag { box-shadow: inset 0 0 0 1.5px var(--warning); }
  .row { display:flex; flex-wrap:wrap; justify-content:space-between;
         align-items:baseline; gap:8px 14px; }
  .tnow { font-size:26px; font-weight:600; letter-spacing:-0.02em; }
  .tnow small { font-size:14px; font-weight:500; color:var(--ink-2); margin-left:6px; }
  button, select { font:inherit; font-size:13px; color:var(--ink); background:var(--chip);
                   border:1px solid var(--hairline); border-radius:7px;
                   padding:3px 10px; cursor:pointer; }
  button:hover, select:hover { border-color:var(--axis); }
  button[aria-pressed="true"] { box-shadow: inset 0 0 0 1.5px var(--truth); }
  .hint { color:var(--muted); font-size:12.5px; }
  figure { margin:0; display:flex; flex-direction:column; gap:10px; }
  figcaption { display:flex; justify-content:space-between; align-items:baseline;
               gap:12px; flex-wrap:wrap; }
  .ftitle { font-size:14px; font-weight:600; }
  .legend { display:flex; gap:14px; font-size:12.5px; color:var(--ink-2); flex-wrap:wrap; }
  .legend span { display:inline-flex; align-items:center; gap:6px; }
  .swatch { width:11px; height:11px; border-radius:3px; display:inline-block; }
  .swatch.line { height:3px; border-radius:2px; width:15px; }
  .swatch.band { opacity:0.30; }
  svg { display:block; width:100%; height:auto; overflow:visible; }
  .chartbox { position:relative; }
  #strip { cursor:pointer; }
  .tip { position:absolute; pointer-events:none; opacity:0; transition:opacity .09s;
         background:var(--surface); border:1px solid var(--hairline); border-radius:7px;
         padding:7px 10px; font-size:12.5px; white-space:nowrap;
         box-shadow:0 3px 14px rgba(0,0,0,0.14); z-index:5; }
  .tip .r { color:var(--muted); font-size:11px; letter-spacing:0.04em;
            text-transform:uppercase; }
  .tip .l { display:flex; justify-content:space-between; gap:14px; }
  @media (prefers-reduced-motion: reduce) { * { transition:none !important; } }
</style>

<div class="wrap">
  <header>
    <h1>Z<sub>eff</sub> traces &mdash; <span id="runname"></span></h1>
    <span class="sub" id="sub"></span>
  </header>

  <section class="panel">
    <div class="chips" id="runchips"></div>
    <div class="hint" style="margin-top:10px" id="runmsg"></div>
  </section>

  <section class="panel" style="display:flex; flex-direction:column; gap:12px;">
    <div class="row">
      <div>
        <div class="eyebrow">Shot</div>
        <div class="tnow"><span id="snow">&mdash;</span><small id="srank"></small></div>
      </div>
      <div class="chips" id="chips"></div>
    </div>
    <div class="row">
      <div class="hint">Click the strip, or use &larr; &rarr; to step in the current order.</div>
      <div style="display:flex; gap:8px; align-items:center;">
        <label class="hint" for="sortby">order</label>
        <select id="sortby">
          <option value="mae">worst MAE first</option>
          <option value="bias">worst |bias| first</option>
          <option value="cov">worst coverage first</option>
          <option value="zeff">highest mean Z_eff first</option>
          <option value="n">most slices first</option>
          <option value="shot">shot number</option>
        </select>
        <button id="best">Jump to best</button>
      </div>
    </div>
    <div class="chartbox"><svg id="strip" viewBox="0 0 1160 70" preserveAspectRatio="none"></svg><div class="tip" id="tipStrip"></div></div>
    <div class="hint" id="striphint"></div>
  </section>

  <figure class="panel">
    <figcaption>
      <span class="ftitle">Z<sub>eff</sub> against time</span>
      <span class="legend" id="legend"></span>
    </figcaption>
    <div class="chartbox"><svg id="trace" viewBox="0 0 1160 420"></svg><div class="tip" id="tipTrace"></div></div>
  </figure>

  <figure class="panel">
    <figcaption>
      <span class="ftitle">Residual (predicted &minus; measured)</span>
      <span class="legend"><span><i class="swatch line" style="background:var(--pred)"></i>residual</span>
      <span><i class="swatch band" style="background:var(--pred)"></i>&plusmn;1.96&sigma;</span></span>
    </figcaption>
    <div class="chartbox"><svg id="resid" viewBox="0 0 1160 240"></svg><div class="tip" id="tipResid"></div></div>
    <div class="hint">A flat line on zero is an unbiased shot. A trend is a systematic the per-shot MAE averages away, and residuals outside the band are slices the model was confident and wrong about.</div>
  </figure>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("payload").textContent);
  const S = D.shots, L = D.labels;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const M = { l: 62, r: 16, t: 14, b: 40 };
  let order = S.map((s, i) => i), cur = 0, sortKey = "mae";

  const el = (tag, attrs, parent) => {
    const n = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  };
  const scale = (lo, hi, a, b) => {
    if (!(hi > lo)) hi = lo + 1;
    return (v) => a + (v - lo) * (b - a) / (hi - lo);
  };
  // Round tick values (1/2/5 x 10^k), so an axis reads 0.5, 1.0, 1.5 rather
  // than 0.487, 0.994, 1.501 -- the data range is arbitrary, the labels
  // shouldn't be.
  function ticks(lo, hi, n) {
    const raw = (hi - lo) / n;
    if (!(raw > 0)) return [lo];
    const mag = Math.pow(10, Math.floor(Math.log10(raw)));
    const norm = raw / mag;
    const step = (norm < 1.5 ? 1 : norm < 3 ? 2 : norm < 7 ? 5 : 10) * mag;
    const out = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(v);
    out.decimals = Math.max(0, -Math.floor(Math.log10(step) + 1e-9));
    return out;
  }
  function fmt(v, d) {
    if (v == null || !isFinite(v)) return "—";
    if (d != null) return v.toFixed(d);
    const a = Math.abs(v);
    if (a >= 1000) return Math.round(v).toLocaleString();
    if (a >= 10) return v.toFixed(1);
    if (a >= 1) return v.toFixed(2);
    return v.toFixed(3);
  }

  // One time-axis chart: shaded bands under lines, optional zero baseline.
  function draw(svg, tip, o) {
    svg.textContent = "";
    const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
    const x0 = M.l, x1 = W - M.r, y0 = H - M.b, y1 = M.t;
    const T = o.t;

    let lo = Infinity, hi = -Infinity;
    const see = (v) => { if (v == null || !isFinite(v)) return;
                         if (v < lo) lo = v; if (v > hi) hi = v; };
    (o.lines || []).forEach(l => l.y.forEach(see));
    (o.bands || []).forEach(b => { b.lo.forEach(see); b.hi.forEach(see); });
    if (o.baseline != null) see(o.baseline);
    if (!isFinite(lo)) { lo = 0; hi = 1; }
    const pad = (hi - lo) * 0.10 || 0.1;
    const ylo = lo - pad, yhi = hi + pad;
    const tlo = T[0], thi = T[T.length - 1];
    const sx = scale(tlo, thi, x0, x1), sy = scale(ylo, yhi, y0, y1);

    const yt = ticks(ylo, yhi, 4);
    yt.forEach(v => {
      el("line", { x1: x0, x2: x1, y1: sy(v), y2: sy(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      el("text", { x: x0 - 9, y: sy(v) + 4, "text-anchor": "end", fill: css("--muted"),
                   "font-size": 11 }, svg).textContent = v.toFixed(yt.decimals);
    });
    ticks(tlo, thi, 6).forEach(v => {
      el("text", { x: sx(v), y: y0 + 20, "text-anchor": "middle", fill: css("--muted"),
                   "font-size": 11 }, svg).textContent = Math.round(v);
    });
    el("line", { x1: x0, x2: x1, y1: y0, y2: y0, stroke: css("--axis"), "stroke-width": 1 }, svg);
    el("text", { x: (x0 + x1) / 2, y: H - 5, "text-anchor": "middle", fill: css("--muted"),
                 "font-size": 11.5 }, svg).textContent = "time [ms]";
    el("text", { x: 13, y: (y0 + y1) / 2, fill: css("--muted"), "font-size": 11.5,
                 "text-anchor": "middle",
                 transform: "rotate(-90 13 " + ((y0 + y1) / 2) + ")" }, svg).textContent = o.ylabel;

    if (o.baseline != null) {
      el("line", { x1: x0, x2: x1, y1: sy(o.baseline), y2: sy(o.baseline),
                   stroke: css("--muted"), "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
    }
    (o.bands || []).forEach(b => {
      let up = "", dn = [];
      b.lo.forEach((v, i) => {
        const h = b.hi[i];
        if (v == null || h == null) return;
        up += (up ? "L" : "M") + sx(T[i]).toFixed(2) + " " + sy(h).toFixed(2) + " ";
        dn.push(sx(T[i]).toFixed(2) + " " + sy(v).toFixed(2));
      });
      if (up) el("path", { d: up + "L" + dn.reverse().join("L") + "Z", fill: b.color,
                           opacity: 0.18, stroke: "none" }, svg);
    });
    (o.lines || []).forEach(l => {
      let d = "", pen = false;
      l.y.forEach((v, i) => {
        if (v == null || !isFinite(v)) { pen = false; return; }
        d += (pen ? "L" : "M") + sx(T[i]).toFixed(2) + " " + sy(v).toFixed(2) + " ";
        pen = true;
      });
      el("path", { d: d, fill: "none", stroke: l.color, "stroke-width": 2.2,
                   "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
      l.y.forEach((v, i) => {
        if (v == null || !isFinite(v)) return;
        el("circle", { cx: sx(T[i]), cy: sy(v), r: 2.8, fill: l.color,
                       stroke: css("--surface"), "stroke-width": 1.2 }, svg);
      });
    });

    const hair = el("line", { y1: y1, y2: y0, stroke: css("--muted"), "stroke-width": 1,
                              "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const hit = el("rect", { x: x0, y: y1, width: x1 - x0, height: y0 - y1, fill: "transparent" }, svg);
    hit.style.cursor = "crosshair";
    hit.addEventListener("mousemove", (ev) => {
      const box = svg.getBoundingClientRect();
      const px = (ev.clientX - box.left) * W / box.width;
      let i = 0, bd = Infinity;
      T.forEach((t, j) => { const d = Math.abs(sx(t) - px); if (d < bd) { bd = d; i = j; } });
      hair.setAttribute("x1", sx(T[i])); hair.setAttribute("x2", sx(T[i]));
      hair.setAttribute("opacity", 1);
      let html = '<div class="r">t = ' + Math.round(T[i]) + " ms</div>";
      (o.lines || []).forEach(l => {
        html += '<div class="l"><span>' + l.name + "</span><b>" + fmt(l.y[i]) + "</b></div>";
      });
      tip.innerHTML = html;
      tip.style.opacity = 1;
      const lx = (sx(T[i]) / W) * box.width;
      tip.style.left = Math.min(box.width - tip.offsetWidth - 6, Math.max(0, lx + 12)) + "px";
      tip.style.top = "8px";
    });
    hit.addEventListener("mouseleave", () => { hair.setAttribute("opacity", 0); tip.style.opacity = 0; });
  }

  function sortShots() {
    const key = sortKey;
    order = S.map((s, i) => i);
    order.sort((a, b) => {
      const A = S[a], B = S[b];
      if (key === "shot") return A.shot - B.shot;
      if (key === "bias") return Math.abs(B.bias) - Math.abs(A.bias);
      if (key === "cov") return (A.cov == null ? 1 : A.cov) - (B.cov == null ? 1 : B.cov);
      if (key === "zeff") return B.zeff - A.zeff;
      if (key === "n") return B.n - A.n;
      return B.mae - A.mae;
    });
  }

  function drawStrip() {
    const svg = document.getElementById("strip");
    svg.textContent = "";
    const W = 1160, H = 70, pad = 3;
    const vals = order.map(i => S[i].mae);
    const mx = Math.max.apply(null, vals);
    const sx = scale(0, order.length - 1, pad, W - pad);
    const bw = Math.max(1, (W - 2 * pad) / order.length - 0.6);
    // sqrt height: MAE spans ~100x across shots, so on a linear scale the
    // worst shot is the only visible bar and the structure among the rest --
    // which is what you are scanning for -- flattens to nothing.
    order.forEach((si, k) => {
      const h = Math.sqrt(S[si].mae / mx) * (H - 14);
      el("rect", { x: sx(k) - bw / 2, y: H - 8 - h, width: bw, height: Math.max(1, h),
                   fill: k === cur ? css("--truth") : css("--grid") }, svg);
    });
    el("line", { x1: pad, x2: W - pad, y1: H - 7, y2: H - 7, stroke: css("--axis"), "stroke-width": 1 }, svg);

    const tip = document.getElementById("tipStrip");
    const hit = el("rect", { x: 0, y: 0, width: W, height: H, fill: "transparent" }, svg);
    const pick = (ev) => {
      const box = svg.getBoundingClientRect();
      const px = (ev.clientX - box.left) * W / box.width;
      return Math.max(0, Math.min(order.length - 1, Math.round((px - pad) / (W - 2 * pad) * (order.length - 1))));
    };
    hit.addEventListener("mousemove", (ev) => {
      const k = pick(ev), s = S[order[k]];
      tip.innerHTML = '<div class="r">rank ' + (k + 1) + " of " + order.length + "</div>" +
        '<div class="l"><span>shot</span><b>' + s.shot + "</b></div>" +
        '<div class="l"><span>MAE</span><b>' + fmt(s.mae, 3) + "</b></div>";
      tip.style.opacity = 1;
      const box = svg.getBoundingClientRect();
      tip.style.left = Math.min(box.width - tip.offsetWidth - 6, (ev.clientX - box.left) + 12) + "px";
      tip.style.top = "4px";
    });
    hit.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
    hit.addEventListener("click", (ev) => { cur = pick(ev); render(); });
    document.getElementById("striphint").textContent =
      "Bar height is each shot's MAE on a square-root scale, in the selected order (" +
      order.length + " shots).";
  }

  function chips(s) {
    const items = [
      ["MAE", fmt(s.mae, 3), s.mae > 0.5],
      ["bias", (s.bias >= 0 ? "+" : "") + fmt(s.bias, 3), Math.abs(s.bias) > 0.5],
      ["slices", s.n, false],
      ["mean Z", fmt(s.zeff, 2), false],
      ["range", fmt(s.span, 2), false],
    ];
    if (s.cov != null) items.push(["95% cov", (100 * s.cov).toFixed(0) + "%", s.cov < 0.5]);
    if (D.paired && s.mae2 != null) items.push([L.b + " MAE", fmt(s.mae2, 3), false]);
    document.getElementById("chips").innerHTML = items.map(
      ([k, v, flag]) => '<span class="chip' + (flag ? " flag" : "") + '"><span class="k">' +
                        k + '</span><span class="v">' + v + "</span></span>").join("");
  }

  function render() {
    const s = S[order[cur]];
    document.getElementById("snow").textContent = s.shot;
    document.getElementById("srank").textContent = " · rank " + (cur + 1) + " / " + order.length;
    chips(s); drawStrip();

    const bands = [], lines = [];
    if (s.s) {
      bands.push({ lo: s.p.map((v, i) => v - 1.96 * s.s[i]),
                   hi: s.p.map((v, i) => v + 1.96 * s.s[i]), color: css("--pred") });
    }
    lines.push({ name: "measured", y: s.y, color: css("--truth") });
    lines.push({ name: L.a, y: s.p, color: css("--pred") });
    if (D.paired && s.p2) lines.push({ name: L.b, y: s.p2, color: css("--pred2") });
    draw(document.getElementById("trace"), document.getElementById("tipTrace"),
         { t: s.t, ylabel: "Z_eff", lines: lines, bands: bands });

    const resid = s.p.map((v, i) => v - s.y[i]);
    const rbands = s.s ? [{ lo: s.s.map(v => -1.96 * v), hi: s.s.map(v => 1.96 * v),
                            color: css("--pred") }] : [];
    const rlines = [{ name: L.a, y: resid, color: css("--pred") }];
    if (D.paired && s.p2) rlines.push({ name: L.b, y: s.p2.map((v, i) => v == null ? null : v - s.y[i]),
                                        color: css("--pred2") });
    draw(document.getElementById("resid"), document.getElementById("tipResid"),
         { t: s.t, ylabel: "residual", lines: rlines, bands: rbands, baseline: 0 });
  }

  (function header() {
    document.getElementById("runname").textContent = D.run;
    document.getElementById("sub").textContent =
      D.n_rows.toLocaleString() + " rows · " + D.n_shots + " shots";
    const o = D.overall, m = D.meta;
    const items = [["overall MAE", fmt(o.mae, 4), false], ["bias", (o.bias >= 0 ? "+" : "") + fmt(o.bias, 4), false],
                   ["RMSE", fmt(o.rmse, 4), false]];
    if (o.cov != null) items.push(["95% coverage", (100 * o.cov).toFixed(1) + "%", false]);
    if (m.sigma_scale_applied != null) items.push(["sigma scale", m.sigma_scale_applied, m.sigma_scale_applied !== 1]);
    if (m.split_composition) {
      const sp = Object.entries(m.split_composition).filter(([, v]) => v > 0)
                       .map(([k, v]) => k + " " + (100 * v).toFixed(0) + "%").join(", ");
      items.push(["split", sp, false]);
    }
    document.getElementById("runchips").innerHTML = items.map(
      ([k, v, flag]) => '<span class="chip' + (flag ? " flag" : "") + '"><span class="k">' +
                        k + '</span><span class="v">' + v + "</span></span>").join("");
    const bits = [];
    if (m.real_run_dir) bits.push(m.real_run_dir);
    bits.push(D.run_path);
    if (D.compare_path) bits.push(L.b + ": " + D.compare_path);
    document.getElementById("runmsg").textContent = bits.join(" · ");

    let lg = '<span><i class="swatch line" style="background:var(--truth)"></i>measured</span>' +
             '<span><i class="swatch line" style="background:var(--pred)"></i>' + L.a + "</span>";
    if (D.paired) lg += '<span><i class="swatch line" style="background:var(--pred2)"></i>' + L.b + "</span>";
    if (D.has_sigma) lg += '<span><i class="swatch band" style="background:var(--pred)"></i>95% interval</span>';
    document.getElementById("legend").innerHTML = lg;
  })();

  document.getElementById("sortby").addEventListener("change", (e) => {
    sortKey = e.target.value; cur = 0; sortShots(); render();
  });
  document.getElementById("best").addEventListener("click", () => {
    cur = order.length - 1; render();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    cur = Math.min(order.length - 1, Math.max(0, cur + (e.key === "ArrowRight" ? 1 : -1)));
    render(); e.preventDefault();
  });
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", render);
  sortShots(); render();
})();
</script>
"""

STANDALONE = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
              '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
              '{head}\n</head>\n<body>\n{body}\n</body>\n</html>\n')


def build_page(payload, bare=False):
    page = PAGE.replace('__RUN__', str(payload['run']))
    page = page.replace('__DATA__', json.dumps(payload, separators=(',', ':')).replace('</', '<\\/'))
    if bare:
        return page
    head, body = page.split('</style>', 1)
    return STANDALONE.format(head=head + '</style>', body=body)


def main():
    p = argparse.ArgumentParser(description='Per-shot Zeff-vs-time viewer for a validation run')
    p.add_argument('run', help='a validate_real save_dir (or its all_predictions.csv)')
    p.add_argument('--compare', default=None,
                   help='a second run, matched on (shot, time) and drawn as a third line')
    p.add_argument('-a', '--label-a', default='predicted', help='label for the primary run')
    p.add_argument('-b', '--label-b', default='compare', help='label for the compare run')
    p.add_argument('-o', '--out', default=None, help='output .html')
    p.add_argument('--bare', action='store_true', help='emit without the html/head/body wrapper')
    args = p.parse_args()

    payload = collect(args.run, compare=args.compare,
                      label_a=args.label_a, label_b=args.label_b)
    out = args.out or f'zeff_traces_{payload["run"]}.html'
    with open(out, 'w') as fh:
        fh.write(build_page(payload, bare=args.bare))
    print(f'{payload["n_shots"]} shots, {payload["n_rows"]:,} rows -> {out} '
          f'({os.path.getsize(out)/1e3:.0f} kB)')


if __name__ == '__main__':
    main()
