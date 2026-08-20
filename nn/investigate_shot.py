"""Runs the trained model over one shot and plots Zeff against time beside a
gas-injection signal.

For shots that are not in the saved `_v2`/`_v3` arrays -- because they failed
shotStatsV2's SQL conditions, or because they simply were not part of the
database build -- everything has to come from MDSplus fresh. This does that:
profiles and the reference Zeff through shotStatsV2's own pipeline (so the
slices are gated exactly as the training database was), measured VB through
realVBMaker's fetch, then the model's frozen normalization stats and its
sigma_scale, so the prediction is identical to what validate_real would produce
on the same row.

    python investigate_shot.py 208080
    python investigate_shot.py 208080 --gas-signal gasb --profiles ts

The gas trace goes on a twin axis. It is plotted on its own scale and shares
only the time axis: the point is to see whether Zeff moves *when* the gas does,
not to compare magnitudes.

Note the reference Zeff is `\\SPECTROSCOPY::ZEFF`, itself an inversion of
measured VB using ZIPFIT profiles -- so on a shot where that inversion is
unreliable, the "truth" trace is as suspect as the prediction. Read
disagreements accordingly.
"""

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(_REPO, 'toksearch'))
sys.path.append(os.path.join(_REPO, 'dataAcquisition', 'databaseBuilding'))
# gaunt.py sits one level up from databaseBuilding, and emissions.py reaches it
# by the same append when run from there
sys.path.append(os.path.join(_REPO, 'dataAcquisition'))
# realVBMaker reaches the VBSignal class through a *relative* sys.path insert,
# which only resolves when the cwd is databaseBuilding. Added absolutely here so
# this script can run from nn/.
sys.path.append(os.path.join(_REPO, 'dataAcquisition', 'Zeff_code(copy)'))

import evaluate
import validate_real as vr

DEFAULT_MODEL = os.path.join('trained_models', 'run_20260811_155931')
# Matches realVBMaker's default: the VB average must span the same timescale as
# the Te/ne/Zeff tags it is paired with, or the inputs describe different
# instants of the shot.
VB_WINDOW_MS = 20.0
N_VB_CHANNELS = 16

TRUTH_COLOR = '#1f5fa9'
PRED_COLOR = '#c0392b'
GAS_COLOR = '#6a51a3'
ABLATE_COLOR = '#0ca30c'


def split_of(shot, splits_path=os.path.join('..', 'toksearch', 'shot_splits_v2.npz')):
    """Which split this shot belongs to, or None if it is in no split.

    Reported because a prediction on a *train* shot is not evidence of
    generalization, and the shot number alone does not say. RESULTS.md section
    12 is what happens when that goes unrecorded.
    """
    try:
        splits = np.load(splits_path)
    except (FileNotFoundError, OSError):
        return None
    for key in splits.files:
        if int(shot) in splits[key]:
            return key.replace('_shots', '')
    return None


def fetch_profiles(shot, num_workers=1, abs_current=True):
    """Runs shotStatsV2's pipeline for one shot and returns its accepted rows.

    abs_current works around a sign assumption in shotStatsV2.reduce_shot,
    which defines flattop as `cpasma >= 0.9 * cpasma.max()`. On a reversed-Ip
    shot every sample is negative, so 0.9 * max is *larger* than max, the mask
    selects nothing, and the shot is dropped as 'no_accepted_slices' with no
    indication that the current's sign was the reason.

    The correction flips the sign of the current before the existing gate runs,
    rather than reimplementing the gate here -- every other criterion (the Zeff
    time window, the density floor, the TS quality cuts) then applies exactly as
    it did when the database was built, so these rows are comparable to it.
    Nothing in toksearch/ is modified: the patch lives for this call only.
    """
    import shotStatsV2 as S

    original = S.reduce_record
    flipped = {'did': False}

    def sign_corrected(record):
        # toksearch's Record.get requires an explicit default
        cp = record.get('cpasma', None)
        if cp is not None:
            data = np.asarray(cp['data'])
            if np.nanmedian(data) < 0:
                cp['data'] = -data
                flipped['did'] = True
        return original(record)

    try:
        if abs_current:
            S.reduce_record = sign_corrected
        # Serial: the patch above has to be in force inside the worker, and one
        # shot does not need a pool.
        records = S.build_pipeline([int(shot)]).compute_serial()
    finally:
        S.reduce_record = original

    rejects = {}
    rows = None
    for r in records:
        reason = r.get('reject', None)
        if reason is None and r.errors:
            reason = 'error:' + sorted(r.errors)[0]
        if reason is not None:
            rejects[reason] = rejects.get(reason, 0) + 1
            continue
        rows = r.get('rows', None) or None
        if rows is None:
            rejects['no_accepted_slices'] = 1

    if flipped['did']:
        print('plasma current is negative on this shot; sign flipped so the '
              'flattop criterion applies (reversed-Ip shots are otherwise '
              'dropped silently)')
    if not rows:
        raise SystemExit(
            f'shot {shot} produced no accepted flattop slices: {rejects}\n'
            f'The per-slice gates are the same ones the training database used '
            f'(flattop CPASMA, a Zeff sample within {S.ZEFF_TOLERANCE_MS:g} ms, '
            f'core density above {S.MIN_CORE_NE:g}, usable tangential TS).')
    rows = sorted(rows, key=lambda r: r['time'])
    print(f'{len(rows)} accepted slices, '
          f't = {rows[0]["time"]:.0f}-{rows[-1]["time"]:.0f} ms')
    return rows


def fetch_vb(shot, times, n_channels=N_VB_CHANNELS, window_ms=VB_WINDOW_MS,
             allow_uncalibrated=False):
    """Measured VB brightness per channel, averaged in a window at each time."""
    import realVBMaker as R

    if int(shot) < R.MIN_CALIBRATABLE_SHOT and not allow_uncalibrated:
        raise SystemExit(
            f'shot {shot} is below MIN_CALIBRATABLE_SHOT ({R.MIN_CALIBRATABLE_SHOT}); '
            f'the VB calibration files for it are not in this repo, so measured '
            f'brightness cannot be produced. Pass --allow-uncalibrated to attempt '
            f'it anyway and see how many channels survive.')
    if int(shot) < R.MIN_CALIBRATABLE_SHOT:
        print(f'shot {shot} is below MIN_CALIBRATABLE_SHOT '
              f'({R.MIN_CALIBRATABLE_SHOT}); attempting the fetch anyway')
    channels = R.fetch_shot_vb_channels(int(shot), n_channels=n_channels)
    n_ok = sum(c is not None for c in channels)
    print(f'VB: {n_ok}/{n_channels} channels fetched error-free')
    return np.array([R._window_average(channels, t, window_ms, n_channels) for t in times])


def fetch_gas(shot, name):
    """Gas-injection trace. Tries ptdata first, then a few likely MDS nodes.

    The pointname is not fixed across the machine's history, so rather than
    guessing once and failing opaquely, each candidate is tried and the one
    that returns data is reported.
    """
    from toksearch import Pipeline, MdsSignal
    from toksearch_d3d import PtDataSignal

    candidates = [('ptdata', PtDataSignal(name)),
                  ('ptdata:upper', PtDataSignal(name.upper())),
                  (r'\D3D::' + name, MdsSignal(f'\\{name}', 'D3D')),
                  (r'\GAS::' + name, MdsSignal(f'\\{name}', 'GAS'))]
    for label, signal in candidates:
        try:
            pipe = Pipeline([int(shot)])
            pipe.fetch('gas', signal)
            pipe.keep(['gas'])
            rec = pipe.compute_serial()[0]
            gas = rec.get('gas', None)
            if gas is None or rec.errors:
                continue
            t = np.asarray(gas['times'], dtype=float)
            d = np.asarray(gas['data'], dtype=float)
            if t.size and d.size:
                print(f'gas signal "{name}" found via {label}: {t.size} samples, '
                      f't = {t.min():.0f}-{t.max():.0f} ms')
                return t, d
        except Exception as exc:
            print(f'  {label}: {type(exc).__name__}')
    print(f'gas signal "{name}" not found; the figure will omit it')
    return None, None


def predict(rows, vb, shot, model_run=DEFAULT_MODEL, data_dir='prepared_data',
            profiles='ts', ablate_vb=None):
    """Model prediction per slice, using the run's frozen stats and sigma_scale.

    profiles='ts' feeds the raw Thomson profiles, which is what this model was
    trained to receive and the only source available in real time. 'zipfit'
    feeds ZIPFIT instead, for the same comparison compare_profile_sources makes.
    """
    te_key, ne_key = (('ts_Te_prof', 'ts_ne_prof') if profiles == 'ts'
                      else ('Te_prof', 'ne_prof'))
    real = {
        'Te': np.array([r[te_key] for r in rows], dtype=float),
        'ne': np.array([r[ne_key] for r in rows], dtype=float),
        'Zeff': np.array([r['Zeff'] for r in rows], dtype=float),
        'vb': vb,
        'shot_nums': np.full(len(rows), int(shot)),
        'snapshot_time_ms': np.array([r['time'] for r in rows], dtype=float),
    }

    run = evaluate._load_trained_run(model_run, data_dir)
    stats = vr._load_frozen_stats(run['data_dir_path'])
    real, n_dropped = vr._filter_complete_channels(real, stats['selected_vb_channels'])
    if n_dropped:
        print(f'dropped {n_dropped} slices with a missing VB channel')
    if len(real['Zeff']) == 0:
        raise SystemExit('every slice lost a required VB channel; nothing to predict')

    X = vr._transform_real_data(real, stats)
    if ablate_vb is not None:
        # A literal raw zero is not expressible: _transform_real_data takes
        # log(vb), and _filter_complete_channels drops any slice whose selected
        # channels are not strictly positive -- a zeroed channel would remove
        # every row rather than degrade the input. Setting the *normalized*
        # feature to 0 substitutes the channel's training-set mean, which is the
        # well-defined version of "this channel tells the model nothing".
        selected = list(stats['selected_vb_channels'])
        if (ablate_vb - 1) not in selected:
            raise SystemExit(f'channel {ablate_vb} is not one the model uses '
                             f'({[c + 1 for c in selected]})')
        col = X.shape[1] - len(selected) + selected.index(ablate_vb - 1)
        X = X.copy()
        X[:, col] = 0.0
        print(f'ablated VB channel {ablate_vb} (input column {col}) '
              f'-> its training mean')
    mu, sigma = evaluate._predict(run['model'], torch.tensor(X).float())
    scale = float(run['metadata'].get('sigma_scale', 1.0) or 1.0)
    if sigma is not None and scale != 1.0:
        sigma = sigma * scale
    print(f'predicted {len(mu)} slices (sigma_scale {scale})')
    return real, mu, sigma


def plot(shot, real, mu, sigma, gas_t, gas_d, gas_name, out_path,
         band_sigmas=1.0, figsize=(11, 5.5), dpi=200, extra=()):
    t = real['snapshot_time_ms']
    fig, ax = plt.subplots(figsize=figsize)

    if sigma is not None:
        ax.fill_between(t, mu - band_sigmas * sigma, mu + band_sigmas * sigma,
                        color=PRED_COLOR, alpha=0.18, lw=0,
                        label=rf'predicted $\pm{band_sigmas:g}\sigma$')
    ax.plot(t, real['Zeff'], '-o', color=TRUTH_COLOR, lw=2, ms=4,
            label=r'$Z_{eff}$ (database)')
    ax.plot(t, mu, '-o', color=PRED_COLOR, lw=2, ms=4,
            label=r'$Z_{eff}$ (model)')
    for label, emu, color in extra:
        ax.plot(t, emu, '--s', color=color, lw=1.8, ms=3.5, label=label)
    ax.set_xlabel('time [ms]')
    ax.set_ylabel(r'$Z_{eff}$')
    ax.grid(alpha=0.15)
    ax.set_axisbelow(True)

    handles, labels = ax.get_legend_handles_labels()
    if gas_t is not None:
        ax2 = ax.twinx()
        # Restricted to the plotted window: the raw trace usually starts well
        # before the flattop and would otherwise set a time range in which the
        # slices occupy a sliver.
        m = (gas_t >= t.min() - 200) & (gas_t <= t.max() + 200)
        ax2.plot(gas_t[m], gas_d[m], '-', color=GAS_COLOR, lw=1.4, alpha=0.85,
                 label=gas_name.upper())
        ax2.set_ylabel(f'{gas_name.upper()} [a.u.]', color=GAS_COLOR)
        ax2.tick_params(axis='y', labelcolor=GAS_COLOR)
        ax2.set_zorder(ax.get_zorder() - 1)
        ax.patch.set_visible(False)
        h2, l2 = ax2.get_legend_handles_labels()
        handles += h2
        labels += l2

    ax.legend(handles, labels, fontsize=9, framealpha=0.9, loc='best')
    resid = mu - real['Zeff']
    title = (f'shot {shot} — MAE {np.abs(resid).mean():.3f}, '
             f'bias {resid.mean():+.3f}, {len(t)} slices')
    split = split_of(shot)
    if split:
        title += f'  [{split} shot]'
    ax.set_title(title, fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'saved {out_path}')


def ablation_sweep(rows, vb, shot, real, mu, model_run=DEFAULT_MODEL,
                   data_dir='prepared_data', profiles='ts', out_path=None,
                   figsize=(13, 5.5), dpi=200):
    """Ablates each VB channel the model uses, one at a time, and ranks them.

    Each channel is set to its training-set mean (normalized 0) while the other
    inputs are left alone, so the shift measures how much *this* model leans on
    that channel at inference. That is a different question from the §3.2
    training-time ablation, which retrained without the channel and let the
    network compensate through the others -- expect larger effects here.

    Sensitivity is per-shot. A channel that matters on this discharge may not on
    another, since the chord geometry weights differently depending on where the
    emission sits.
    """
    import evaluate as _ev
    run = _ev._load_trained_run(model_run, data_dir)
    stats = vr._load_frozen_stats(run['data_dir_path'])
    channels = [c + 1 for c in stats['selected_vb_channels']]

    results = []
    for ch in channels:
        _, mu_ab, _ = predict(rows, vb, shot, model_run=model_run,
                              data_dir=data_dir, profiles=profiles, ablate_vb=ch)
        d = mu_ab - mu
        results.append({'channel': ch, 'mu': mu_ab, 'mean': float(d.mean()),
                        'rms': float(np.sqrt((d ** 2).mean())),
                        'max_abs': float(np.abs(d).max())})

    order = sorted(results, key=lambda r: -r['rms'])
    print(f'\nVB channel sensitivity on shot {shot} '
          f'(each set to its training mean, one at a time):')
    print(f'  {"channel":>8}{"mean shift":>13}{"RMS shift":>12}{"max |shift|":>13}')
    for r in order:
        print(f'  {"vb" + str(r["channel"]):>8}{r["mean"]:+13.4f}'
              f'{r["rms"]:12.4f}{r["max_abs"]:13.4f}')
    print(f'  most influential: vb{order[0]["channel"]}   '
          f'least: vb{order[-1]["channel"]}')

    if out_path is None:
        return results

    t = real['snapshot_time_ms']
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize,
                                   gridspec_kw={'width_ratios': [2, 1]})
    colors = plt.get_cmap('tab10')(np.linspace(0, 1, 10))[:len(results)]

    ax1.plot(t, real['Zeff'], '-', color=TRUTH_COLOR, lw=2.4, zorder=5,
             label=r'$Z_{eff}$ (database)')
    ax1.plot(t, mu, '-', color=PRED_COLOR, lw=2.4, zorder=4,
             label=r'$Z_{eff}$ (model, all channels)')
    for r, c in zip(results, colors):
        ax1.plot(t, r['mu'], '--', color=c, lw=1.3, alpha=0.9,
                 label=f'no vb{r["channel"]}')
    ax1.set_xlabel('time [ms]')
    ax1.set_ylabel(r'$Z_{eff}$')
    ax1.grid(alpha=0.15)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=8, framealpha=0.9, ncol=2)
    ax1.set_title(f'shot {shot} — one VB channel removed at a time', fontsize=11)

    chans = [f'vb{r["channel"]}' for r in order][::-1]
    rms = [r['rms'] for r in order][::-1]
    cmap = {r['channel']: c for r, c in zip(results, colors)}
    ax2.barh(chans, rms, color=[cmap[r['channel']] for r in order][::-1])
    ax2.set_xlabel(r'RMS shift in predicted $Z_{eff}$')
    ax2.grid(alpha=0.15, axis='x')
    ax2.set_axisbelow(True)
    ax2.set_title('sensitivity, most influential at top', fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'saved {out_path}')
    return results


# Forward-model settings the synthetic training data was generated with
# (dataMaker run_20260811_155355). Anything different here would make the
# comparison a study of the settings rather than of the sim-to-real gap.
SYNTH_WL = 523.5
SIGHTLINE_CSV = os.path.join(_REPO, 'dataAcquisition', 'vb_spatial_june_2023_jul_update.csv')
GEOM_POOL = os.path.join(_REPO, 'toksearch', 'frozen_geometry_v2')
SPLITS_NPZ = os.path.join(_REPO, 'toksearch', 'shot_splits_v2.npz')


def synthetic_vb(rows, real):
    """Forward-model VB for these slices, exactly as the training data was made.

    Reproduces realDataMaker's path: each slice is matched to the closest pool
    geometry in standardized (KAPPA, TRITOP, TRIBOT) space -- the same pool, the
    same restriction to train shots, the same gaunt factor and wavelength that
    dataMaker used. The difference between this and the measured brightness is
    the sim-to-real gap the model has to absorb, not an artefact of settings.

    The chord geometry is a *matched* equilibrium, not this shot's own, because
    the frozen pool is what the synthetic data was built on. Shots whose shaping
    is far from anything in the pool will show extra disagreement for that reason
    alone; the match distance is printed so it can be judged.
    """
    import gaunt
    import geometry_pool
    import realDataMaker as RDM

    rho = np.linspace(0, 1, 100)
    train_shots = np.load(SPLITS_NPZ)['train_shots']
    pool_dirs, _ = geometry_pool.load_pool_dirs(GEOM_POOL, train_shots)
    pool = geometry_pool.build_pool(GEOM_POOL, pool_dirs, SIGHTLINE_CSV,
                                    real['Te'][0], real['ne'][0], real['Zeff'][0], rho)
    pool_features = geometry_pool.load_pool_features(GEOM_POOL, pool_dirs)

    feats = np.array([r['equilibrium'] for r in rows], dtype=float)
    # rows may have been filtered after fetch_profiles; realign on time
    keep = np.isin([r['time'] for r in rows], real['snapshot_time_ms'])
    feats = feats[keep]
    match_idx, match_dist, n_fallback = RDM._match_geometry(feats, pool_features)
    print(f'matched {len(match_idx)} slices to {len(pool_dirs)} pool geometries '
          f'(median distance {np.nanmedian(match_dist):.2f} sigma, {n_fallback} fallbacks)')

    n_ch = len(pool[0].sight_lines_dict)
    out = np.zeros((len(match_idx), n_ch))
    for i, gi in enumerate(match_idx):
        em = pool[gi]
        em.set_profiles(real['Te'][i], real['ne'][i], real['Zeff'][i], rho)
        em.compute_all_channels(wl=SYNTH_WL, gauntFunc=gaunt.LowZGauntFactor)
        out[i] = em.get_integrated_brightness_df()['brightness'].to_numpy()
    return out


def plot_vb_comparison(shot, measured, synth, used_channels, out_path,
                       figsize=(13, 5.5), dpi=200):
    """Per-channel measured vs forward-modelled brightness, and their ratio."""
    ch = np.arange(1, measured.shape[1] + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    for arr, color, name in ((measured, TRUTH_COLOR, 'measured (fed to model)'),
                             (synth, PRED_COLOR, 'forward model (training data)')):
        with np.errstate(invalid='ignore'):
            p10, p50, p90 = np.nanpercentile(arr, [10, 50, 90], axis=0)
        ax1.fill_between(ch, p10, p90, color=color, alpha=0.20, lw=0)
        ax1.plot(ch, p50, '-o', color=color, lw=2, ms=4, label=f'{name} (median, 10-90%)')
    ax1.set_yscale('log')
    ax1.set_xlabel('VB channel')
    ax1.set_ylabel('brightness')
    ax1.set_xticks(ch)
    ax1.grid(alpha=0.15)
    ax1.set_axisbelow(True)
    ax1.legend(fontsize=8.5, framealpha=0.9)
    ax1.set_title(f'shot {shot} — brightness per chord', fontsize=11)

    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = synth / measured
        r10, r50, r90 = np.nanpercentile(ratio, [10, 50, 90], axis=0)
    ax2.axhline(1.0, color='0.3', lw=1.4, ls='--')
    ax2.fill_between(ch, r10, r90, color=PRED_COLOR, alpha=0.20, lw=0)
    ax2.plot(ch, r50, '-o', color=PRED_COLOR, lw=2, ms=4)
    # The model only sees some chords; disagreement outside them costs nothing.
    for c in used_channels:
        ax2.axvspan(c - 0.5, c + 0.5, color=TRUTH_COLOR, alpha=0.10, lw=0)
    ax2.set_yscale('log')
    ax2.set_xlabel('VB channel')
    ax2.set_ylabel('forward model / measured')
    ax2.set_xticks(ch)
    ax2.grid(alpha=0.15)
    ax2.set_axisbelow(True)
    ax2.set_title('shaded: channels the model uses', fontsize=11)

    fig.tight_layout()
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    print(f'saved {out_path}')

    print(f'\n  {"ch":>4}{"measured":>13}{"forward":>13}{"ratio":>9}')
    for i, c in enumerate(ch):
        mark = ' *' if c in used_channels else ''
        print(f'  {c:>4}{np.nanmedian(measured[:, i]):13.4g}'
              f'{np.nanmedian(synth[:, i]):13.4g}{r50[i]:9.3f}{mark}')
    sel = [c - 1 for c in used_channels]
    print(f'  median ratio over the channels the model uses: '
          f'{np.nanmedian(r50[sel]):.3f}')


def main():
    p = argparse.ArgumentParser(description='Model vs database Zeff over one shot')
    p.add_argument('shot', type=int)
    p.add_argument('--model', default=DEFAULT_MODEL)
    p.add_argument('--profiles', default='ts', choices=('ts', 'zipfit'))
    p.add_argument('--gas-signal', default='gasb')
    p.add_argument('--no-abs-current', action='store_true',
                   help='do not sign-correct the flattop criterion (reversed-Ip '
                        'shots will then yield no slices)')
    p.add_argument('--allow-uncalibrated', action='store_true',
                   help='try the VB fetch below MIN_CALIBRATABLE_SHOT anyway')
    p.add_argument('--no-gas', action='store_true',
                   help='skip the gas trace and plot Zeff alone')
    p.add_argument('--band-sigmas', type=float, default=1.0)
    p.add_argument('--vb-compare', action='store_true',
                   help='plot measured VB against the forward-modelled VB the '
                        'training data uses, per chord')
    p.add_argument('--ablate-sweep', action='store_true',
                   help='ablate every VB channel in turn and rank them')
    p.add_argument('--ablate-vb', type=int, default=None, metavar='CH',
                   help='also predict with this VB channel set to its training '
                        'mean, and overlay the result (model uses 7-12)')
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('-o', '--out', default=None)
    args = p.parse_args()

    split = split_of(args.shot)
    print(f'shot {args.shot}: {split + " split" if split else "not in any split"}')
    rows = fetch_profiles(args.shot, num_workers=args.workers,
                          abs_current=not args.no_abs_current)
    times = [r['time'] for r in rows]
    vb = fetch_vb(args.shot, times, allow_uncalibrated=args.allow_uncalibrated)
    real, mu, sigma = predict(rows, vb, args.shot, model_run=args.model,
                              profiles=args.profiles)
    if args.vb_compare:
        import evaluate as _ev
        _run = _ev._load_trained_run(args.model, 'prepared_data')
        _stats = vr._load_frozen_stats(_run['data_dir_path'])
        used = [c + 1 for c in _stats['selected_vb_channels']]
        synth = synthetic_vb(rows, real)
        os.makedirs('poster_figures', exist_ok=True)
        plot_vb_comparison(args.shot, real['vb'], synth, used,
                           args.out or os.path.join(
                               'poster_figures', f'shot_{args.shot}_vb_sim_vs_real.png'))
        return

    if args.ablate_sweep:
        os.makedirs('poster_figures', exist_ok=True)
        ablation_sweep(rows, vb, args.shot, real, mu, model_run=args.model,
                       profiles=args.profiles,
                       out_path=args.out or os.path.join(
                           'poster_figures', f'shot_{args.shot}_vb_ablation_sweep.png'))
        return

    extra = []
    if args.ablate_vb is not None:
        _, mu_ab, _ = predict(rows, vb, args.shot, model_run=args.model,
                              profiles=args.profiles, ablate_vb=args.ablate_vb)
        d = mu_ab - mu
        print(f'ablation shift: mean {d.mean():+.4f}, max |shift| {np.abs(d).max():.4f}')
        extra.append((rf'$Z_{{eff}}$ (model, no vb{args.ablate_vb})', mu_ab, ABLATE_COLOR))
    gas_t, gas_d = (None, None) if args.no_gas else fetch_gas(args.shot, args.gas_signal)

    suffix = 'zeff' if args.no_gas else 'zeff_vs_gas'
    if args.ablate_vb is not None:
        suffix += f'_ablate_vb{args.ablate_vb}'
    out = args.out or os.path.join('poster_figures', f'shot_{args.shot}_{suffix}.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plot(args.shot, real, mu, sigma, gas_t, gas_d, args.gas_signal, out,
         band_sigmas=args.band_sigmas, extra=extra)


if __name__ == '__main__':
    main()
