"""Gaussian-KDE-based distributions for sampling synthetic scalar shot
parameters and Te/ne profiles from a database of DIII-D shots."""

import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.stats
from tqdm import tqdm
from sklearn.decomposition import PCA
from math import ceil


class scalarDistribution:
    """Fits an independent 1D Gaussian KDE to each numeric column of a shot
    parameter CSV, and supports sampling from / plotting those fits."""

    def __init__(self, parameter_csv_path):
        """Load the parameter CSV and fit a gaussian_kde to each numeric column.

        Args:
            parameter_csv_path: Path to a CSV of shot parameters, indexed by
                row 0. Columns named "shot" and "time_of_shot" are treated as
                non-numeric identifiers and skipped. Any other column with 10
                or fewer finite, non-NaN values is also skipped (too little
                data to fit a KDE) and reported via a printed message.
        """
        self.param_df = pd.read_csv(parameter_csv_path, index_col= 0)
        self.distribution_dict = {}        
        skip = ['shot', 'time_of_shot'] # non numerical parameteres that distributions are not fit over
        numeric_cols = [c for c in self.param_df.columns if c not in skip]
        for col in numeric_cols:
            data = self.param_df.loc[:, col].replace([np.inf, -np.inf], np.nan).dropna()
            if len (data) <= 10:
                print(f"Skipping {col}: only {len(data)} valid values")
                continue
            gaus = scipy.stats.gaussian_kde(np.array(data))
            self.distribution_dict[col] = gaus
    
    def get_scalar_names(self):
        """Print and return the column names that have a fitted KDE.

        Returns:
            A view of the dict keys naming every parameter that was
            successfully fit in __init__ (i.e. not skipped for low count).
        """
        print("Available Distributions")
        print(self.distribution_dict.keys())
        return self.distribution_dict.keys()
    def sample_distribution(self, name, n_samples, seed = None):
        """Draw samples from one parameter's fitted KDE.

        Args:
            name: Column name, as returned by get_scalar_names().
            n_samples: Number of samples to draw.
            seed: Optional seed forwarded to gaussian_kde.resample for
                reproducible draws.

        Returns:
            1D numpy array of length n_samples.
        """
        dist = self.distribution_dict[name]
        sample_array = dist.resample(n_samples, seed = seed).flatten()
        return sample_array
    def get_distribution_obj(self, name):
        """Return the underlying scipy.stats.gaussian_kde object for a column."""
        return self.distribution_dict[name]
    def plot_all_distributions(self, savepath = None):
        """Plot every fitted KDE against a histogram of its source data.

        Lays out one panel per parameter in a 4-column grid, each showing a
        density-normalized histogram of the raw data overlaid with the
        fitted KDE curve evaluated over that parameter's own data range.

        Args:
            savepath: If given, the figure is written to this path via
                fig.savefig. If None, the figure is only returned.

        Returns:
            (fig, axes) tuple: the matplotlib Figure and the flattened array
            of Axes (including any hidden/unused trailing axes).
        """
        n = len(self.distribution_dict)
        n_cols = 4
        n_rows = ceil(n / n_cols)
        sns.set_style('whitegrid')
        fig, axes= plt.subplots(n_rows, n_cols, figsize = (4 * n_cols, 3 * n_rows))
        axes = axes.flatten()
        for i, (name, dist) in enumerate(tqdm(self.distribution_dict.items()),):
            ax = axes[i]
            data = dist.dataset.flatten()
            x = np.linspace(data.min() * 0.9, data.max() * 1.1)
            sns.histplot(data, stat = 'density', ax = ax, alpha = 0.35, bins = 50)
            sns.lineplot(x=x, y= dist(x), ax = ax)
            ax.set_title(f"{name} (n = {len(data)})")
        for ax in axes[n:]:
            ax.set_visible(False)
        fig.tight_layout()
        if savepath is not None:
            fig.savefig(savepath)
        return fig, axes
    
class profileDistribution:
    """Fits a joint Gaussian KDE over PCA-reduced log(Te)/log(ne) profiles,
    so that synthetic Te/ne profile pairs can be sampled together (preserving
    their correlation) rather than sampled independently."""

    def __init__(self, Te_path, ne_path, component_count = 3, shot_mask = None, weights = None):
        """Fit PCA on log Te/ne profiles, then a KDE over the combined scores.

        Args:
            Te_path: Path to a .npy file of Te profiles, shape (n_shots, n_rho).
            ne_path: Path to a .npy file of ne profiles, shape (n_shots, n_rho),
                with rows aligned to the same shots/order as Te_path.
            component_count: Number of PCA components kept for each of Te and
                ne. The KDE is then fit in the resulting 2 * component_count
                dimensional space (Te scores concatenated with ne scores).
            weights: Optional per-row weights (same length/order as Te_path's
                rows, before shot_mask), forwarded to gaussian_kde -- e.g. one
                shot's rows all weighted 1/(that shot's row count), so a shot
                with many accepted time-slices doesn't get proportionally more
                say in the fitted density than a shot with only one. Sliced by
                shot_mask the same way Te_profiles/ne_profiles are.
        """
        self.Te_profiles = np.load(Te_path)
        self.ne_profiles = np.load(ne_path)
        if shot_mask is not None:
            self.Te_profiles = self.Te_profiles[shot_mask]
            self.ne_profiles = self.ne_profiles[shot_mask]
            if weights is not None:
                weights = weights[shot_mask]
        log_Te = np.log(self.Te_profiles)
        log_ne = np.log(self.ne_profiles)
        self.Te_pca = PCA(n_components = component_count)
        self.ne_pca = PCA(n_components = component_count)
        self.Te_pca.fit(log_Te)
        self.ne_pca.fit(log_ne)
        self.Te_scores = self.Te_pca.transform(log_Te)
        self.ne_scores = self.ne_pca.transform(log_ne)
        combined_scores = np.hstack([self.Te_scores, self.ne_scores])
        self.profile_kde = scipy.stats.gaussian_kde(combined_scores.T, weights=weights)

    def get_PCA_variance_ratios(self):
        """Return each PCA's explained_variance_ratio_, as (Te_ratios, ne_ratios).

        Useful for checking how much of the original profile variance is
        captured by component_count components.
        """
        return self.Te_pca.explained_variance_ratio_, self.ne_pca.explained_variance_ratio_
    def sample_profiles(self, n_samples, seed = None):
        """Sample synthetic, correlated Te/ne profile pairs from the joint KDE.

        Draws PCA-score vectors from the fitted KDE, splits them back into
        Te and ne components, and inverse-transforms (then exponentiates,
        undoing the log() taken in __init__) to recover profiles in the
        original Te/ne units.

        Args:
            n_samples: Number of profile pairs to draw.
            seed: Optional seed forwarded to gaussian_kde.resample for
                reproducible draws.

        Returns:
            (synth_Te, synth_ne) tuple, each of shape (n_samples, n_rho).
        """
        sampled_scores = self.profile_kde.resample(n_samples, seed = seed).T
        component_count = self.Te_pca.n_components_
        Te_sampled_scores = sampled_scores[:, :component_count]
        ne_sampled_scores = sampled_scores[:, component_count:]
        synth_Te = np.exp(self.Te_pca.inverse_transform(Te_sampled_scores))
        synth_ne = np.exp(self.ne_pca.inverse_transform(ne_sampled_scores))
        return(synth_Te, synth_ne)
    
class zeffScalarDistribution:
    """Fits a 1D Gaussian KDE to a table of scalar Zeff values (one per shot).

    Zeff isn't a queryable column in the shot-parameter summaries table (see
    shotStats.py), so it's fetched separately as its own array of one
    representative Zeff value per shot (shotStats.py::fetch_scalar_Zeff) and
    modeled here the same way scalarDistribution models each summaries column,
    just for this single array instead of a whole DataFrame.
    """

    def __init__(self, zeff_path, zeff_min=1.0, zeff_max=10.0, shot_mask = None, weights = None):
        """Load the scalar Zeff array and fit a gaussian_kde to it.

        Args:
            zeff_path: Path to a .npy file of scalar Zeff values, one per
                shot (e.g. Zeff_scalar_vals_v2.npy from shotStatsV2.py), shape
                (n_shots,). Values are cleaned of inf/NaN before fitting.
            zeff_min: Lower physical bound on Zeff (it can't be below 1 by
                definition). Values below this are dropped as fetch
                artifacts/glitches rather than real plasma measurements.
            zeff_max: Upper physical bound on Zeff. Values above this are
                similarly dropped as fetch artifacts/glitches.
            weights: Optional per-row weights (same length/order as
                zeff_path's rows, before shot_mask) -- see
                profileDistribution's weights arg. Sliced by shot_mask like
                zeff_vals, then re-aligned to whatever rows survive the
                zeff_min/zeff_max/NaN filtering below (a second, independent
                row drop), so weights stay matched to the exact rows that
                actually reach the KDE fit.
        """
        self.zeff_vals = np.load(zeff_path)
        if shot_mask is not None:
            self.zeff_vals = self.zeff_vals[shot_mask]
            if weights is not None:
                weights = weights[shot_mask]
        data = pd.Series(self.zeff_vals).replace([np.inf, -np.inf], np.nan).dropna()
        data = data[(data >= zeff_min) & (data <= zeff_max)]
        if weights is not None:
            weights = pd.Series(weights).loc[data.index].to_numpy()
        if len(data) <= 10:
            print(f"Skipping Zeff: only {len(data)} valid values")
            self.distribution = None
        else:
            self.distribution = scipy.stats.gaussian_kde(np.array(data), weights=weights)

    def sample_distribution(self, n_samples, seed=None):
        """Draw samples from the fitted Zeff KDE.

        Args:
            n_samples: Number of samples to draw.
            seed: Optional seed forwarded to gaussian_kde.resample for
                reproducible draws.

        Returns:
            1D numpy array of length n_samples.
        """
        return self.distribution.resample(n_samples, seed=seed).flatten()

    def get_distribution_obj(self):
        """Return the underlying scipy.stats.gaussian_kde object."""
        return self.distribution

    def plot_distribution(self, savepath=None):
        """Plot the fitted Zeff KDE against a histogram of its source data.

        Args:
            savepath: If given, the figure is written to this path via
                fig.savefig. If None, the figure is only returned.

        Returns:
            (fig, ax) tuple: the matplotlib Figure and Axes.
        """
        data = self.distribution.dataset.flatten()
        x = np.linspace(data.min() * 0.9, data.max() * 1.1)
        fig, ax = plt.subplots()
        sns.histplot(data, stat='density', ax=ax, alpha=0.35, bins=50)
        sns.lineplot(x=x, y=self.distribution(x), ax=ax)
        ax.set_title(f"Zeff (n = {len(data)})")
        fig.tight_layout()
        if savepath is not None:
            fig.savefig(savepath)
        return fig, ax


if __name__ == "__main__":
    sd = scalarDistribution("../../toksearch/shotParams_v2.csv")
    Te_path = '../../toksearch/Te_profiles_v2.npy'
    ne_path = '../../toksearch/ne_profiles_v2.npy'
    profd = profileDistribution(Te_path, ne_path)

    n_samps = 20
    seed = 55
    rho = np.linspace(0, 1, 100)
    fig, ax = plt.subplots(1, 2)
    Te_profs, ne_profs = profd.sample_profiles(n_samps, seed)
    for i in range(Te_profs.shape[0]):
        Te = Te_profs[i, :]
        ne = ne_profs[i, :]
        ax[0].plot(rho, Te)
        ax[1].plot(rho, ne)
    fig.savefig('gentest.png')
    zeffpath = '../../toksearch/Zeff_scalar_vals_v2.npy'
    zeff_arr = np.load(zeffpath)
    print(f"None Count: {np.equal(zeff_arr, None).sum()}")
    zeffd = zeffScalarDistribution(zeffpath)
    zeffd.plot_distribution('zeff_test.png')


