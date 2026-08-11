"""Builds a self-contained HTML viewer comparing raw TS against ZIPFIT for one shot.

Runs shotStatsV2's own pipeline for a single shot -- about a second -- so what
you look at is exactly what the database build produces, not a re-derivation.
Every accepted flattop slice becomes a frame; the page embeds them all and
scrubs client-side, so it needs no display, no server and no packages.

    python ts_vs_zipfit_viewer.py 190012
    python ts_vs_zipfit_viewer.py 190012 -o /tmp/shot.html

The TS channels are drawn as points with error bars on top of the interpolated
line, which is the quickest way to see whether the rho mapping is sane: a bad
mapping shows up as points that do not lie along a smooth profile, and a
straining interpolation shows up as a long flat run between distant points.
"""

import argparse
import json
import os

import numpy as np

import shotStatsV2 as S


def collect_frames(shot, num_workers=1):
    """Run the pipeline for one shot and pack its slices into JSON-ready dicts."""
    all_rows, rejects = S.fetch_and_reduce([int(shot)], num_workers=num_workers)
    rows = all_rows.get(int(shot))
    if not rows:
        raise SystemExit(f'shot {shot} produced no accepted slices: {rejects}')

    def clean(a, digits):
        """Round for size, and make NaN/inf JSON-legal by sending null."""
        a = np.asarray(a, dtype=float)
        return [None if not np.isfinite(v) else round(float(v), digits) for v in a]

    frames = []
    for row in rows:
        n = int(row['ts_n_valid'])
        keep = slice(0, min(n, S.TS_MAX_CHANNELS))
        frames.append({
            't': round(float(row['time']), 1),
            'zeff': round(float(row['Zeff']), 3),
            'n_valid': n,
            'max_gap': round(float(row['ts_max_gap']), 4),
            'rho_min': round(float(row['ts_rho_min']), 4),
            'rho_max': round(float(row['ts_rho_max']), 4),
            'dt_core': round(float(row['ts_dt_core']), 2),
            'dt_tang': round(float(row['ts_dt_tangential']), 2),
            'ch_rho': clean(row['ts_ch_rho'][keep], 4),
            'ch_Te': clean(row['ts_ch_Te'][keep], 1),
            'ch_Te_err': clean(row['ts_ch_Te_err'][keep], 1),
            'ch_ne': clean(np.asarray(row['ts_ch_ne'][keep]) / 1e19, 4),
            'ch_ne_err': clean(np.asarray(row['ts_ch_ne_err'][keep]) / 1e19, 4),
            'ts_Te': clean(row['ts_Te_prof'], 1),
            'ts_ne': clean(np.asarray(row['ts_ne_prof']) / 1e19, 4),
            'zip_Te': clean(row['Te_prof'], 1),
            'zip_ne': clean(np.asarray(row['ne_prof']) / 1e19, 4),
        })

    return {'shot': int(shot), 'rho': clean(S.rho_common, 4), 'frames': frames,
            'ts_revision': S.TS_REVISION, 'systems': list(S.TS_SYSTEMS)}


PAGE = r"""<title>TS vs ZIPFIT &mdash; shot __SHOT__</title>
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
    --ts:           #2a78d6;
    --zipfit:       #eb6834;
    --good:         #0ca30c;
    --warning:      #fab219;
    --chip:         rgba(11,11,11,0.04);
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      color-scheme: dark;
      --surface:  #1a1a19;  --plane: #0d0d0d;  --ink: #ffffff;  --ink-2: #c3c2b7;
      --muted:    #898781;  --grid:  #2c2c2a;  --axis: #383835;
      --hairline: rgba(255,255,255,0.10);
      --ts:       #3987e5;  --zipfit: #d95926;
      --chip:     rgba(255,255,255,0.06);
    }
  }
  :root[data-theme="dark"] {
    color-scheme: dark;
    --surface:  #1a1a19;  --plane: #0d0d0d;  --ink: #ffffff;  --ink-2: #c3c2b7;
    --muted:    #898781;  --grid:  #2c2c2a;  --axis: #383835;
    --hairline: rgba(255,255,255,0.10);
    --ts:       #3987e5;  --zipfit: #d95926;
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
  .chip.flag .v::after { content: " !"; color: var(--warning); font-weight: 700; }

  .scrub { display: flex; flex-direction: column; gap: 12px; }
  .scrub-head { display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 8px; }
  .tnow { font-size: 26px; font-weight: 600; letter-spacing: -0.02em; }
  .tnow small { font-size: 14px; font-weight: 500; color: var(--ink-2); margin-left: 4px; }
  input[type=range] { width: 100%; accent-color: var(--ts); height: 26px; }
  input[type=range]:focus-visible { outline: 2px solid var(--ts); outline-offset: 3px; }
  .hint { color: var(--muted); font-size: 12.5px; }

  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 20px; }

  figure { margin: 0; display: flex; flex-direction: column; gap: 10px; }
  figcaption { display: flex; justify-content: space-between; align-items: baseline; gap: 12px; flex-wrap: wrap; }
  .ftitle { font-size: 14px; font-weight: 600; }
  .legend { display: flex; gap: 14px; font-size: 12.5px; color: var(--ink-2); }
  .legend span { display: inline-flex; align-items: center; gap: 6px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
  .swatch.line { height: 3px; border-radius: 2px; width: 15px; }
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
    <h1>Shot __SHOT__ &mdash; Thomson scattering vs ZIPFIT</h1>
    <span class="sub" id="sub"></span>
  </header>

  <section class="panel scrub">
    <div class="scrub-head">
      <div>
        <div class="eyebrow">Slice time</div>
        <div class="tnow"><span id="tnow">&mdash;</span><small>ms</small></div>
      </div>
      <div class="chips" id="chips"></div>
    </div>
    <input type="range" id="slider" min="0" value="0" step="1" aria-label="Time slice">
    <div class="chartbox"><svg id="strip" viewBox="0 0 900 54" preserveAspectRatio="none" aria-label="Valid TS channels across the shot"></svg></div>
    <div class="hint">Drag, or use &larr; &rarr; to step slices. The strip shows valid TS channel count for every slice in the shot.</div>
  </section>

  <div class="grid">
    <figure class="panel">
      <figcaption>
        <span class="ftitle">Electron temperature</span>
        <span class="legend">
          <span><i class="swatch" style="background:var(--ts)"></i>TS channels</span>
          <span><i class="swatch line" style="background:var(--ts)"></i>TS interp</span>
          <span><i class="swatch line" style="background:var(--zipfit)"></i>ZIPFIT</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="cTe" viewBox="0 0 620 330"></svg><div class="tip" id="tipTe"></div></div>
    </figure>

    <figure class="panel">
      <figcaption>
        <span class="ftitle">Electron density</span>
        <span class="legend">
          <span><i class="swatch" style="background:var(--ts)"></i>TS channels</span>
          <span><i class="swatch line" style="background:var(--ts)"></i>TS interp</span>
          <span><i class="swatch line" style="background:var(--zipfit)"></i>ZIPFIT</span>
        </span>
      </figcaption>
      <div class="chartbox"><svg id="cne" viewBox="0 0 620 330"></svg><div class="tip" id="tipne"></div></div>
    </figure>
  </div>

  <figure class="panel">
    <figcaption>
      <span class="ftitle">TS / ZIPFIT ratio</span>
      <span class="legend">
        <span><i class="swatch line" style="background:var(--ts)"></i>T<sub>e</sub></span>
        <span><i class="swatch line" style="background:var(--zipfit)"></i>n<sub>e</sub></span>
      </span>
    </figcaption>
    <div class="chartbox"><svg id="cRatio" viewBox="0 0 1260 300"></svg><div class="tip" id="tipRatio"></div></div>
    <div class="hint">Agreement sits on 1.0. A systematic drift across rho points at the equilibrium mapping; spread confined to the pedestal is expected, since ZIPFIT smooths there and TS does not.</div>
  </figure>

  <details class="panel">
    <summary>Channel table for this slice</summary>
    <div class="scroller"><table id="tbl"></table></div>
  </details>
</div>

<script id="payload" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  const D = JSON.parse(document.getElementById("payload").textContent);
  const RHO = D.rho, F = D.frames;
  const css = (n) => getComputedStyle(document.documentElement).getPropertyValue(n).trim();

  document.getElementById("sub").textContent =
    F.length + " flattop slices · TS " + D.ts_revision + " · " + D.systems.join(" + ");

  const slider = document.getElementById("slider");
  slider.max = F.length - 1;

  const M = { l: 56, r: 14, t: 12, b: 38 };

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
    const a = Math.abs(v);
    if (a >= 1000) return Math.round(v).toLocaleString();
    if (a >= 10) return v.toFixed(0);
    if (a >= 1) return v.toFixed(1);
    return v.toFixed(2);
  }

  // A profile chart: rho on x, one or two lines, optional scatter with error bars.
  function drawProfile(svg, tip, opts) {
    svg.textContent = "";
    const W = svg.viewBox.baseVal.width, H = svg.viewBox.baseVal.height;
    const x0 = M.l, x1 = W - M.r, y0 = H - M.b, y1 = M.t;

    let lo = Infinity, hi = -Infinity;
    opts.lines.forEach(L => L.y.forEach(v => { if (v != null) { if (v < lo) lo = v; if (v > hi) hi = v; } }));
    if (opts.pts) opts.pts.y.forEach((v, i) => {
      if (v == null) return;
      const e = opts.pts.err[i] || 0;
      if (v - e < lo) lo = v - e;
      if (v + e > hi) hi = v + e;
    });
    if (opts.baseline != null) { lo = Math.min(lo, opts.baseline); hi = Math.max(hi, opts.baseline); }
    if (opts.zeroFloor && lo > 0) lo = 0;
    const [ylo, yhi] = nice(lo, hi);
    const sx = scale(0, 1, x0, x1), sy = scale(ylo, yhi, y0, y1);

    ticks(ylo, yhi, 4).forEach(v => {
      el("line", { x1: x0, x2: x1, y1: sy(v), y2: sy(v), stroke: css("--grid"), "stroke-width": 1 }, svg);
      const t = el("text", { x: x0 - 9, y: sy(v) + 4, "text-anchor": "end", fill: css("--muted"), "font-size": 11 }, svg);
      t.textContent = fmt(v);
    });
    ticks(0, 1, 5).forEach(v => {
      const t = el("text", { x: sx(v), y: y0 + 20, "text-anchor": "middle", fill: css("--muted"), "font-size": 11 }, svg);
      t.textContent = v.toFixed(1);
    });
    el("line", { x1: x0, x2: x1, y1: y0, y2: y0, stroke: css("--axis"), "stroke-width": 1 }, svg);
    const xl = el("text", { x: (x0 + x1) / 2, y: H - 4, "text-anchor": "middle", fill: css("--muted"), "font-size": 11.5 }, svg);
    xl.textContent = "ρ (normalised toroidal flux)";
    const yl = el("text", { x: 12, y: (y0 + y1) / 2, fill: css("--muted"), "font-size": 11.5, "text-anchor": "middle",
                            transform: "rotate(-90 12 " + ((y0 + y1) / 2) + ")" }, svg);
    yl.textContent = opts.ylabel;

    if (opts.baseline != null) {
      el("line", { x1: x0, x2: x1, y1: sy(opts.baseline), y2: sy(opts.baseline),
                   stroke: css("--muted"), "stroke-width": 1.5, "stroke-dasharray": "5 4" }, svg);
    }

    opts.lines.forEach(L => {
      let d = "", pen = false;
      L.y.forEach((v, i) => {
        if (v == null) { pen = false; return; }
        d += (pen ? "L" : "M") + sx(RHO[i]).toFixed(2) + " " + sy(v).toFixed(2) + " ";
        pen = true;
      });
      el("path", { d: d, fill: "none", stroke: L.color, "stroke-width": 2,
                   "stroke-linejoin": "round", "stroke-linecap": "round" }, svg);
    });

    if (opts.pts) {
      const P = opts.pts;
      P.x.forEach((rx, i) => {
        const v = P.y[i];
        if (rx == null || v == null) return;
        const e = P.err[i] || 0, X = sx(rx);
        if (e > 0) {
          el("line", { x1: X, x2: X, y1: sy(v - e), y2: sy(v + e),
                       stroke: P.color, "stroke-width": 1.5, opacity: 0.5 }, svg);
        }
        // 2px surface ring keeps overlapping points readable
        el("circle", { cx: X, cy: sy(v), r: 4, fill: P.color,
                       stroke: css("--surface"), "stroke-width": 2 }, svg);
      });
    }

    // crosshair + tooltip
    const hair = el("line", { y1: y1, y2: y0, stroke: css("--muted"), "stroke-width": 1,
                              "stroke-dasharray": "3 3", opacity: 0 }, svg);
    const hit = el("rect", { x: x0, y: y1, width: x1 - x0, height: y0 - y1, fill: "transparent" }, svg);
    hit.style.cursor = "crosshair";
    hit.addEventListener("mousemove", (ev) => {
      const box = svg.getBoundingClientRect();
      const px = (ev.clientX - box.left) * W / box.width;
      const rho = Math.min(1, Math.max(0, (px - x0) / (x1 - x0)));
      const i = Math.round(rho * (RHO.length - 1));
      hair.setAttribute("x1", sx(RHO[i])); hair.setAttribute("x2", sx(RHO[i]));
      hair.setAttribute("opacity", 1);
      let html = '<div class="r">ρ = ' + RHO[i].toFixed(2) + "</div>";
      opts.lines.forEach(L => {
        const v = L.y[i];
        html += '<div class="row"><span>' + L.name + "</span><b>" +
                (v == null ? "—" : fmt(v) + (opts.unit || "")) + "</b></div>";
      });
      tip.innerHTML = html;
      tip.style.opacity = 1;
      const localX = (sx(RHO[i]) / W) * box.width;
      tip.style.left = Math.min(box.width - tip.offsetWidth - 6, Math.max(0, localX + 12)) + "px";
      tip.style.top = "10px";
    });
    hit.addEventListener("mouseleave", () => { hair.setAttribute("opacity", 0); tip.style.opacity = 0; });
  }

  function drawStrip(idx) {
    const svg = document.getElementById("strip");
    svg.textContent = "";
    const W = 900, H = 54, pad = 4;
    const tmin = F[0].t, tmax = F[F.length - 1].t;
    const nmax = Math.max.apply(null, F.map(f => f.n_valid));
    const sx = scale(tmin, tmax, pad, W - pad);
    F.forEach((f, i) => {
      const h = (f.n_valid / nmax) * (H - 14);
      el("rect", { x: sx(f.t) - 1.5, y: H - 8 - h, width: 3, height: h, rx: 1.5,
                   fill: i === idx ? css("--ts") : css("--grid") }, svg);
    });
    el("line", { x1: pad, x2: W - pad, y1: H - 7, y2: H - 7, stroke: css("--axis"), "stroke-width": 1 }, svg);
    const cur = el("line", { x1: sx(F[idx].t), x2: sx(F[idx].t), y1: 2, y2: H - 4,
                             stroke: css("--ts"), "stroke-width": 1.5, opacity: 0.45 }, svg);
    cur.setAttribute("stroke-dasharray", "3 3");
  }

  function chips(f) {
    const flagGap = f.max_gap > 0.15, flagN = f.n_valid < 20;
    const flagDt = Math.max(Math.abs(f.dt_core), Math.abs(f.dt_tang)) > 10;
    const items = [
      ["Z<sub>eff</sub>", f.zeff.toFixed(3), false],
      ["Valid ch", f.n_valid, flagN],
      ["Max gap", f.max_gap.toFixed(3), flagGap],
      ["&rho; span", f.rho_min.toFixed(3) + "–" + f.rho_max.toFixed(3), false],
      ["Δt core", f.dt_core.toFixed(1) + " ms", flagDt],
      ["Δt tang", f.dt_tang.toFixed(1) + " ms", flagDt],
    ];
    document.getElementById("chips").innerHTML = items.map(
      ([k, v, flag]) => '<span class="chip' + (flag ? " flag" : "") +
                        '"><span class="k">' + k + '</span><span class="v">' + v + "</span></span>"
    ).join("");
  }

  function table(f) {
    let h = "<thead><tr><th>#</th><th>&rho;</th><th>T<sub>e</sub> [eV]</th><th>&plusmn;</th>" +
            "<th>n<sub>e</sub> [10<sup>19</sup>]</th><th>&plusmn;</th></tr></thead><tbody>";
    f.ch_rho.forEach((r, i) => {
      h += "<tr><td>" + i + "</td><td>" + (r == null ? "—" : r.toFixed(4)) + "</td><td>" +
           fmt(f.ch_Te[i]) + "</td><td>" + fmt(f.ch_Te_err[i]) + "</td><td>" +
           f.ch_ne[i].toFixed(3) + "</td><td>" + f.ch_ne_err[i].toFixed(3) + "</td></tr>";
    });
    document.getElementById("tbl").innerHTML = h + "</tbody>";
  }

  function render(idx) {
    const f = F[idx];
    document.getElementById("tnow").textContent = f.t.toFixed(0);
    chips(f); table(f); drawStrip(idx);

    drawProfile(document.getElementById("cTe"), document.getElementById("tipTe"), {
      ylabel: "Tₑ [eV]", unit: " eV", zeroFloor: true,
      lines: [{ name: "TS interp", y: f.ts_Te, color: css("--ts") },
              { name: "ZIPFIT", y: f.zip_Te, color: css("--zipfit") }],
      pts: { x: f.ch_rho, y: f.ch_Te, err: f.ch_Te_err, color: css("--ts") },
    });

    drawProfile(document.getElementById("cne"), document.getElementById("tipne"), {
      ylabel: "nₑ [10¹⁹ m⁻³]", unit: "", zeroFloor: true,
      lines: [{ name: "TS interp", y: f.ts_ne, color: css("--ts") },
              { name: "ZIPFIT", y: f.zip_ne, color: css("--zipfit") }],
      pts: { x: f.ch_rho, y: f.ch_ne, err: f.ch_ne_err, color: css("--ts") },
    });

    const ratio = (a, b) => a.map((v, i) => (v == null || !b[i]) ? null : v / b[i]);
    drawProfile(document.getElementById("cRatio"), document.getElementById("tipRatio"), {
      ylabel: "TS / ZIPFIT", unit: "", baseline: 1,
      lines: [{ name: "Tₑ", y: ratio(f.ts_Te, f.zip_Te), color: css("--ts") },
              { name: "nₑ", y: ratio(f.ts_ne, f.zip_ne), color: css("--zipfit") }],
    });
  }

  slider.addEventListener("input", () => render(+slider.value));
  window.addEventListener("keydown", (e) => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    slider.value = Math.min(F.length - 1, Math.max(0, +slider.value + (e.key === "ArrowRight" ? 1 : -1)));
    render(+slider.value);
    e.preventDefault();
  });
  const mq = window.matchMedia("(prefers-color-scheme: dark)");
  mq.addEventListener("change", () => render(+slider.value));
  render(0);
})();
</script>
"""

STANDALONE = ('<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
              '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
              '{head}\n</head>\n<body>\n{body}\n</body>\n</html>\n')


def build_page(payload, bare=False):
    page = PAGE.replace('__SHOT__', str(payload['shot']))
    # the JSON goes inside a <script> element, so the only sequence that can
    # break out of it is a literal closing tag
    page = page.replace('__DATA__', json.dumps(payload, separators=(',', ':')).replace('</', '<\\/'))
    if bare:
        return page
    head, body = page.split('</style>', 1)
    return STANDALONE.format(head=head + '</style>', body=body)


def main():
    parser = argparse.ArgumentParser(description='TS vs ZIPFIT viewer for one shot')
    parser.add_argument('shot', type=int)
    parser.add_argument('-o', '--out', default=None, help='output .html (default ts_vs_zipfit_<shot>.html)')
    parser.add_argument('--bare', action='store_true',
                        help='emit without the html/head/body wrapper, for embedding')
    args = parser.parse_args()

    payload = collect_frames(args.shot)
    out = args.out or f'ts_vs_zipfit_{args.shot}.html'
    with open(out, 'w') as fh:
        fh.write(build_page(payload, bare=args.bare))
    print(f'{len(payload["frames"])} slices -> {out} ({os.path.getsize(out)/1e3:.0f} kB)')


if __name__ == '__main__':
    main()
