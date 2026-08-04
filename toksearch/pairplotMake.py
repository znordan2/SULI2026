"""Relationship between EFIT shaping parameters and Te/ne profile scalars.

Builds a per-shot table of the three equilibrium features the model uses
(KAPPA/TRITOP/TRIBOT, from equilibrium_features_v2.npz) alongside scalar
summaries of the Te/ne profiles, then reports a correlation matrix and a
pairplot coloured by Zeff.

Every v2 array is row-aligned by construction -- shotStatsV2 and
equilibrium_features_prototype wrote them from the same reduced shot list --
so the columns below are just indexed together, with no merge on
(shot, time) needed.

Two choices worth knowing about:

  - Rows are averaged **per shot** before anything is plotted. The raw table
    has a median of ~38 flattop time-slices per shot, so a row-level plot
    would show within-shot clustering: visual density would reflect how long
    each shot's flattop was rather than how common a plasma condition is.
    That's the same bias dataMaker.py corrects for by weighting its KDE with
    1/(slices per shot). If you instead want *within*-shot behaviour (e.g.
    kappa ramping against density during a single discharge), drop the
    groupby and plot one shot at a time -- different question, different plot.

  - ne_core and ne_bar correlate at 0.97, so only ne_core is plotted. ne_bar
    is still built and still appears in the correlation matrix, so the
    redundancy stays visible rather than being silently assumed.
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_DIR = os.path.dirname(os.path.realpath(__file__))

# rho index of the pedestal-top sample, on the shared 100-point 0..1 grid.
PEDESTAL_IDX = 95

# Plotted subset -- ne_bar is deliberately excluded (see module docstring);
# log_ne_core rather than ne_core because density spans orders of magnitude
# and would otherwise squash into one corner of every panel.
PAIRPLOT_VARS = ['KAPPA', 'TRITOP', 'TRIBOT', 'Te_core', 'Te_ped', 'log_ne_core']


def build_table():
    """Assembles the per-shot table of equilibrium features and profile scalars.

    Returns:
        DataFrame indexed by shot number, one row per shot, holding the three
        equilibrium features, the Te/ne scalars, and Zeff -- each the mean over
        that shot's accepted flattop time-slices.
    """
    eq = np.load(os.path.join(DATA_DIR, 'equilibrium_features_v2.npz'))
    Te = np.load(os.path.join(DATA_DIR, 'Te_profiles_v2.npy'))
    ne = np.load(os.path.join(DATA_DIR, 'ne_profiles_v2.npy'))

    df = pd.DataFrame({
        'shot': np.load(os.path.join(DATA_DIR, 'shot_nums_v2.npy')),
        **{name: eq['features'][:, i] for i, name in enumerate(eq['feature_names'])},
        'Te_core': Te[:, 0],
        'Te_ped': Te[:, PEDESTAL_IDX],
        'ne_core': ne[:, 0],
        'ne_bar': ne.mean(axis=1),
        'Zeff': np.load(os.path.join(DATA_DIR, 'Zeff_scalar_vals_v2.npy')),
    })

    n_rows = len(df)
    df = df[np.isfinite(df).all(axis=1)]
    print(f"{len(df)}/{n_rows} rows finite across all columns")

    df = df.groupby('shot').mean()
    print(f"{len(df)} shots after per-shot averaging")

    # Non-positive Te/ne would make the log undefined, and the finite filter
    # above doesn't catch them -- 0 and negatives are perfectly finite.
    df = df[(df['ne_core'] > 0) & (df['Te_core'] > 0) & (df['Te_ped'] > 0)]
    df['log_ne_core'] = np.log10(df['ne_core'])
    return df


def report_correlations(df, save_path=None):
    """Prints the correlation matrix and the Zeff column ranked by |r|, and
    optionally saves a heatmap.

    The ranked Zeff column is the part worth reading: it says which scalars
    carry any *linear* relationship to the target. Weak values here don't mean
    a variable is uninformative -- Te/ne profiles predict Zeff far better than
    their core scalars' correlations suggest, because the structure lives in
    profile shape and multivariate combinations that a pairwise r can't see.

    Returns:
        The correlation DataFrame.
    """
    corr = df.corr(numeric_only=True)
    print('\nPer-shot correlations:')
    print(corr.round(3).to_string())
    print('\nZeff column, sorted by |r|:')
    print(corr['Zeff'].drop('Zeff').sort_values(key=abs, ascending=False).round(3).to_string())

    if save_path:
        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                    vmin=-1, vmax=1, square=True, ax=ax,
                    cbar_kws={'label': 'Pearson r'})
        ax.set_title('Equilibrium features vs Te/ne scalars (per shot)')
        fig.tight_layout()
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
        print(f"\nSaved {save_path}")
    return corr


def make_pairplot(df, save_path, vars_to_plot=PAIRPLOT_VARS):
    """Saves a corner pairplot of vars_to_plot, coloured by Zeff tercile.

    Zeff is binned rather than used as a continuous hue because seaborn's
    pairplot hue expects a categorical. Terciles keep the three groups equally
    populated, so overlap between them reflects genuinely overlapping
    distributions rather than one bin simply being sparse.
    """
    plot_df = df.copy()
    plot_df['zeff_bin'] = pd.qcut(plot_df['Zeff'], 3, labels=['low', 'mid', 'high'])

    grid = sns.pairplot(plot_df, vars=vars_to_plot, hue='zeff_bin', corner=True,
                        diag_kind='kde', plot_kws={'s': 8, 'alpha': 0.35})
    grid.figure.suptitle('Equilibrium shaping vs profile scalars, by Zeff tercile', y=1.01)
    grid.savefig(save_path, dpi=150)
    plt.close(grid.figure)
    print(f"Saved {save_path}")
    return grid


if __name__ == '__main__':
    table = build_table()
    report_correlations(table, save_path=os.path.join(DATA_DIR, 'equilibrium_profile_correlations.png'))
    make_pairplot(table, save_path=os.path.join(DATA_DIR, 'equilibrium_profile_pairplot.png'))
