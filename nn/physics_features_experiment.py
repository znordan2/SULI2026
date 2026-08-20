"""Trains the same network on a physics-informed re-expression of the VB inputs.

The model currently receives log(brightness) and log(Te)/log(ne) separately and
has to learn how they combine. But the forward model says how:

    eps ~ n_e^2 Z_eff g_ff / sqrt(T_e),   g_ff = 1.35 T_e^0.15   (LowZGauntFactor)

so along a chord, brightness / integral(n_e^2 T_e^-0.35) is proportional to Zeff.
Feeding that ratio makes each VB input a per-chord *estimate of Zeff* rather than
a brightness the network must invert. The motivation is NEXT_STEPS.md section 1:
attenuation scales with input noise relative to signal, and a near-linear input
leaves the network a much smaller residual to fit.

The dataset is derived from an existing prepared_data run by inverting its
normalization, so the rows, splits, filters and Te/ne columns are identical to
the model being compared against and the VB block is the only thing that
changes.

**Approximation, stated plainly.** The denominator here is a profile average
over the subsampled core radii, not a real chord integral through the
equilibrium: the prepared run keeps only the 8 rho columns the model sees, and
the per-sample geometry is not stored. Every chord therefore gets the same
denominator, so what is captured is the n_e^2 T_e^-0.35 scaling, not the
chord-specific weighting. A full version would recompute the integral through
each sample's pool geometry -- more faithful, and much more expensive.

    python physics_features_experiment.py --build --train --score
"""

import argparse
import json
import os
from datetime import datetime

import numpy as np
import torch

import evaluate
import validate_real as vr

SRC_RUN = 'prepared_data/run_20260811_155605'
BASELINE_MODEL = os.path.join('trained_models', 'run_20260811_155931')
VAL_TS = os.path.join('..', 'dataAcquisition', 'databaseBuilding',
                      'real_validation_rawvb_ts', 'run_20260812_114743')

# n_e^2 * g_ff / sqrt(T_e) with g_ff = 1.35 T_e^0.15 collapses to n_e^2 T_e^-0.35.
TE_EXPONENT = -0.35


def emission_denominator(Te, ne):
    """Profile-averaged n_e^2 T_e^-0.35 -- the emission weight Zeff multiplies."""
    return np.mean(ne ** 2 * Te ** TE_EXPONENT, axis=1)


def _unnormalize(X, stats):
    """Recovers raw Te/ne/vb from a prepared run's normalized feature matrix."""
    n_te = len(stats['Te_mean'])
    n_ne = len(stats['ne_mean'])
    n_vb = len(stats['vb_mean'])
    Te = np.exp(X[:, :n_te] * stats['Te_std'] + stats['Te_mean'])
    ne = np.exp(X[:, n_te:n_te + n_ne] * stats['ne_std'] + stats['ne_mean'])
    vb = np.exp(X[:, -n_vb:] * stats['vb_std'] + stats['vb_mean'])
    return Te, ne, vb


def build(src=SRC_RUN, out_root='prepared_data'):
    d = dict(np.load(os.path.join(src, 'data.npz')))
    with open(os.path.join(src, 'metadata.json')) as f:
        meta = json.load(f)
    stats = {k: d[k] for k in ('Te_mean', 'Te_std', 'ne_mean', 'ne_std', 'vb_mean', 'vb_std')}

    ratios = {}
    for split in ('train', 'val', 'test'):
        Te, ne, vb = _unnormalize(d[f'X_{split}'], stats)
        K = emission_denominator(Te, ne)
        # log-space: log(B) - log(K) ~ log(Zeff) + const, so the feature is
        # already the quantity of interest rather than something to invert
        ratios[split] = np.log(vb) - np.log(K)[:, None]

    r_mean = ratios['train'].mean(axis=0)
    r_std = ratios['train'].std(axis=0)
    n_te = len(stats['Te_mean'])
    n_ne = len(stats['ne_mean'])
    for split in ('train', 'val', 'test'):
        profiles = d[f'X_{split}'][:, :n_te + n_ne]           # already normalized
        d[f'X_{split}'] = np.concatenate(
            [profiles, (ratios[split] - r_mean) / r_std], axis=1)

    d['ratio_mean'], d['ratio_std'] = r_mean, r_std
    dst = os.path.join(out_root, f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}_physfeat")
    os.makedirs(dst, exist_ok=True)
    np.savez(os.path.join(dst, 'data.npz'), **d)

    meta['derived_from'] = src
    meta['physics_features'] = {
        'description': 'VB block replaced by log(brightness) - log(mean(ne^2 Te^-0.35))',
        'te_exponent': TE_EXPONENT,
        'denominator': 'profile average over the subsampled core radii, not a chord integral',
    }
    meta['timestamp'] = datetime.now().isoformat()
    with open(os.path.join(dst, 'metadata.json'), 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'{dst}: X {d["X_train"].shape}')
    return dst


def transform_real(real, stats, ratio_mean, ratio_std):
    """The same feature construction, for a real validation run."""
    Te = real['Te'][:, stats['subsample_idx']]
    ne = real['ne'][:, stats['subsample_idx']]
    vb = real['vb'][:, stats['selected_vb_channels']]
    norm_Te = (np.log(Te) - stats['Te_mean']) / stats['Te_std']
    norm_ne = (np.log(ne) - stats['ne_mean']) / stats['ne_std']
    ratio = np.log(vb) - np.log(emission_denominator(Te, ne))[:, None]
    return np.concatenate([norm_Te, norm_ne, (ratio - ratio_mean) / ratio_std], axis=1)


def score(model_run, data_run, real_run=VAL_TS, data_dir='prepared_data'):
    run = evaluate._load_trained_run(model_run, data_dir)
    stats = vr._load_frozen_stats(run['data_dir_path'])
    d = np.load(os.path.join(data_dir, data_run, 'data.npz'))
    real = vr._load_real_run(real_run)
    real, n_dropped = vr._filter_complete_channels(real, stats['selected_vb_channels'])

    X = transform_real(real, stats, d['ratio_mean'], d['ratio_std'])
    mu, sigma = evaluate._predict(run['model'], torch.tensor(X).float())
    y = real['Zeff']
    r = mu - y
    out = {
        'n_rows': int(len(y)), 'n_shots': int(len(np.unique(real['shot_nums']))),
        'mae': float(np.abs(r).mean()), 'rmse': float(np.sqrt((r ** 2).mean())),
        'bias': float(r.mean()),
        'r2': float(1 - (r ** 2).sum() / ((y - y.mean()) ** 2).sum()),
        'slope': float(np.polyfit(y, mu, 1)[0]),
        'within_15pct': float(100 * np.mean(np.abs(r) / y <= 0.15)),
    }
    for lo, hi in ((1.0, 1.5), (2.5, 3.0), (3.0, 4.0), (4.0, 8.0)):
        m = (y >= lo) & (y < hi)
        if m.sum() > 20:
            out[f'bias_{lo}_{hi}'] = float(r[m].mean())
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--build', action='store_true')
    p.add_argument('--train', action='store_true')
    p.add_argument('--score', action='store_true')
    p.add_argument('--data-run', default=None)
    p.add_argument('--model-run', default=None)
    args = p.parse_args()

    data_run = args.data_run
    if args.build:
        data_run = os.path.basename(build())
    model_run = args.model_run
    if args.train:
        import train
        with open(os.path.join(BASELINE_MODEL, 'metadata.json')) as f:
            base = json.load(f)
        res = train.train_model(
            data_run=data_run, model_name=base['model_name'], loss_fn=base['loss_fn'],
            model_kwargs=base['model_kwargs'], batch_size=base['batch_size'],
            lr=base['lr'], weight_decay=base['weight_decay'],
            epoch_count=base['epoch_count'], patience=base['patience'],
            seed=base['seed'],
            # The VB noise pool is expressed in raw brightness; the inputs are
            # now log-ratios, so the augmentation no longer applies.
            vb_noise_model_dir=None)
        model_run = res if isinstance(res, str) else res.get('run_dir', res)
        print('trained:', model_run)
    if args.score:
        print(json.dumps(score(model_run, data_run), indent=2))


if __name__ == '__main__':
    main()
