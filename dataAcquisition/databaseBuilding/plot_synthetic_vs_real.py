"""Figure: do the KDE-sampled synthetic profiles reproduce the real ZIPFIT ones?

The sampler is a PCA + joint Gaussian KDE (distributions.profileDistribution),
which is fit on log-profiles and inverted back. That construction guarantees
positive profiles and preserves Te/ne correlation, but it does not by itself
guarantee that the sampled population has the right magnitude or the right
*shape* -- a KDE in a 6-D score space can smear beyond the manifold it was fit
on. This checks both, against the shots the KDE was actually fit on (train
only, matching dataMaker's shot_mask).

Compared against `Te_true`/`ne_true` rather than `Te`/`ne`: those are the raw
KDE draws, before ts_observation degrades them into TS-shaped inputs. Using the
observed copies would fold the observation model into a plot that is meant to
test the sampler.

    python plot_synthetic_vs_real.py                       # latest synthetic run
    python plot_synthetic_vs_real.py <run_dir> -o out.png
"""

import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

TOK = os.path.join('..', '..', 'toksearch')
REAL_TE = os.path.join(TOK, 'Te_profiles_v2.npy')
REAL_NE = os.path.join(TOK, 'ne_profiles_v2.npy')
SHOT_NUMS = os.path.join(TOK, 'shot_nums_v2.npy')
SPLITS = os.path.join(TOK, 'shot_splits_v2.npz')

REAL_C, SYN_C = '#1f5fa9', '#c0392b'
# Core / mid-radius ratio: a scalar that moves with profile *shape* and is
# invariant to overall magnitude, so it separates "right size" from "right
# shape" -- the two claims this figure has to make independently.
CORE, MID = 0.2, (0.6, 0.8)


def peaking(prof, rho):
    core = prof[:, rho < CORE].mean(axis=1)
    mid = prof[:, (rho >= MID[0]) & (rho <= MID[1])].mean(axis=1)
    return core / np.clip(mid, 1e-30, None)


def envelope(ax, rho, real, syn, ylabel, logy):
    """Median and 10-90% band for both populations."""
    for arr, color, name in ((real, REAL_C, 'real ZIPFIT'), (syn, SYN_C, 'synthetic')):
        p10, p50, p90 = np.percentile(arr, [10, 50, 90], axis=0)
        ax.fill_between(rho, p10, p90, color=color, alpha=0.20, lw=0)
        ax.plot(rho, p50, color=color, lw=2.2, label=f'{name} (median, 10–90%)')
    if logy:
        ax.set_yscale('log')
    ax.set_xlabel(r'$\rho$')
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1)
    ax.grid(alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, framealpha=0.9)


def hist(ax, real, syn, xlabel, logx=False):
    lo, hi = np.percentile(np.concatenate([real, syn]), [0.5, 99.5])
    bins = np.geomspace(max(lo, 1e-30), hi, 50) if logx else np.linspace(lo, hi, 50)
    for arr, color, name in ((real, REAL_C, 'real ZIPFIT'), (syn, SYN_C, 'synthetic')):
        ax.hist(np.clip(arr, bins[0], bins[-1]), bins=bins, density=True,
                color=color, alpha=0.35, label=name)
        ax.hist(np.clip(arr, bins[0], bins[-1]), bins=bins, density=True,
                color=color, histtype='step', lw=1.8)
    if logx:
        ax.set_xscale('log')
    ax.set_xlabel(xlabel)
    ax.set_ylabel('density')
    ax.grid(alpha=0.15)
    ax.set_axisbelow(True)
    ax.legend(fontsize=8, framealpha=0.9)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('run', nargs='?', default=None, help='a dataMaker run directory')
    p.add_argument('-o', '--out', default='synthetic_vs_real_profiles.png')
    p.add_argument('--layout', default='3x2', choices=('3x2', '2x3'),
                   help='3x2 = measures down, quantities across (portrait, '
                        'suits a poster column); 2x3 = the original landscape')
    args = p.parse_args()
    layout = args.layout

    run = args.run
    if run is None:
        runs = sorted(d for d in os.listdir('synthetic_testing_data') if d.startswith('run_'))
        run = os.path.join('synthetic_testing_data', runs[-1])

    with np.load(os.path.join(run, 'data.npz')) as f:
        rho = f['rho']
        # Te_true/ne_true exist only on runs generated with the observation
        # model on; without it Te/ne are already the raw draws.
        syn_Te = f['Te_true'] if 'Te_true' in f.files else f['Te']
        syn_ne = f['ne_true'] if 'ne_true' in f.files else f['ne']

    # Same population the KDE was fit on: train shots only. Comparing against
    # every row would score the sampler against shots it never saw.
    shot_nums = np.load(SHOT_NUMS)
    train_mask = np.isin(shot_nums, np.load(SPLITS)['train_shots'])
    real_Te = np.load(REAL_TE)[train_mask]
    real_ne = np.load(REAL_NE)[train_mask]

    # Two axes to the grid: the *measure* (what is being compared) and the
    # *quantity* (Te or ne). 3x2 puts measures down the page and quantities
    # across, which fits a poster column; 2x3 is the original landscape form.
    # panel() hides the transposition so the plotting calls below are identical
    # either way.
    if layout == '3x2':
        fig, axes = plt.subplots(3, 2, figsize=(11, 13.5))
        def panel(measure, quantity):
            return axes[measure][quantity]
    else:
        fig, axes = plt.subplots(2, 3, figsize=(16, 9))
        def panel(measure, quantity):
            return axes[quantity][measure]

    envelope(panel(0, 0), rho, real_Te, syn_Te, r'$T_e$ [eV]', logy=True)
    envelope(panel(0, 1), rho, real_ne / 1e19, syn_ne / 1e19,
             r'$n_e$ [$10^{19}$ m$^{-3}$]', logy=False)

    hist(panel(1, 0), real_Te[:, rho < CORE].mean(axis=1),
         syn_Te[:, rho < CORE].mean(axis=1), r'core $T_e$ [eV] ($\rho<0.2$)', logx=True)
    hist(panel(1, 1), real_ne[:, rho < CORE].mean(axis=1) / 1e19,
         syn_ne[:, rho < CORE].mean(axis=1) / 1e19,
         r'core $n_e$ [$10^{19}$ m$^{-3}$] ($\rho<0.2$)')

    hist(panel(2, 0), peaking(real_Te, rho), peaking(syn_Te, rho),
         r'$T_e$ peaking  (core / mid-radius)')
    hist(panel(2, 1), peaking(real_ne, rho), peaking(syn_ne, rho),
         r'$n_e$ peaking  (core / mid-radius)')

    measures = ('Magnitude and spread vs radius', 'Core magnitude',
                'Shape (magnitude-invariant)')
    if layout == '3x2':
        # Each row is one measure across both quantities, so the label goes on
        # every panel -- a title on the left one alone reads as applying only
        # to that panel.
        for m, name in enumerate(measures):
            for q, qty in enumerate((r'$T_e$', r'$n_e$')):
                panel(m, q).set_title(f'{qty} — {name}', fontsize=11)
    else:
        for m, name in enumerate(measures):
            panel(m, 0).set_title(name, fontsize=12)

    fig.suptitle(f'Synthetic profiles vs real ZIPFIT  —  {len(syn_Te):,} sampled '
                 f'against {int(train_mask.sum()):,} real train-shot slices', fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(args.out, dpi=200)
    print(f'{run} -> {args.out}')

    # Numbers for the caption: a figure claiming agreement should say how close.
    for name, r, s in (('Te core', real_Te[:, rho < CORE].mean(axis=1),
                        syn_Te[:, rho < CORE].mean(axis=1)),
                       ('ne core', real_ne[:, rho < CORE].mean(axis=1),
                        syn_ne[:, rho < CORE].mean(axis=1)),
                       ('Te peaking', peaking(real_Te, rho), peaking(syn_Te, rho)),
                       ('ne peaking', peaking(real_ne, rho), peaking(syn_ne, rho))):
        print(f'  {name:12s} median real {np.median(r):10.4g}  synthetic {np.median(s):10.4g}  '
              f'ratio {np.median(s)/np.median(r):.3f}')


if __name__ == '__main__':
    main()
