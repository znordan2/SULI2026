import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import scipy.stats
from tqdm import tqdm
from sklearn.decomposition import PCA
param_df = pd.read_csv("../toksearch/shotParams_v2.csv", index_col= 0)
skip = ['shot', 'time_of_shot']
numeric_cols = [c for c in param_df.columns if c not in skip]
gaus_dict = {}
for col in numeric_cols:
    data = param_df.loc[:, col].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) <= 10:
        print(f"Skipping {col}: only {len(data)} valid vals)")
        continue
    gaus = scipy.stats.gaussian_kde(np.array(data))
    gaus_dict[col] = gaus

Te_profiles = np.load("../toksearch/Te_profiles_v2.npy")
ne_profiles = np.load("../toksearch/ne_profiles_v2.npy")
log_Te = np.log(Te_profiles)
log_ne = np.log(ne_profiles)
print(f"Te Profile Array Shape: {Te_profiles.shape}")
component_count = 3
Te_pca = PCA(n_components = component_count)
ne_pca = PCA(n_components = component_count)
Te_pca.fit(log_Te)
ne_pca.fit(log_ne)
Te_scores = Te_pca.transform(log_Te)
ne_scores = ne_pca.transform(log_ne)
combined_scores = np.hstack([Te_scores, ne_scores])
print(f"Variance Ratios of PCA vals for Te decomp: {Te_pca.explained_variance_ratio_}")
profile_kde = scipy.stats.gaussian_kde(combined_scores.T)
Te_cov = np.cov(Te_scores.T)
Te_score_mean = np.mean(Te_scores, axis = 0)
ne_cov = np.cov(ne_scores.T)
ne_score_mean = np.mean(ne_scores, axis = 0)



def sample_profiles(n = 10, seed = 350):
    np.random.seed(seed)
    Te_dist = np.random.multivariate_normal(Te_score_mean, Te_cov, n)
    ne_dist = np.random.multivariate_normal(ne_score_mean, ne_cov, n)
    synth_Te = np.exp(Te_pca.inverse_transform(Te_dist))
    synth_ne = np.exp(ne_pca.inverse_transform(ne_dist))
    return (synth_Te, synth_ne)

def sample_profiles_multiariate_kde(n = 10, seed = 350):
    sampled_scores = profile_kde.resample(n, seed = seed).T
    Te_sampled_scores = sampled_scores[:, :component_count]
    ne_sampled_scores = sampled_scores[:, component_count:]
    synth_Te = np.exp(Te_pca.inverse_transform(Te_sampled_scores))
    synth_ne = np.exp(ne_pca.inverse_transform(ne_sampled_scores))
    return (synth_Te, synth_ne)

rho = np.linspace(0, 1 , 100)
# new_samples = sample_profiles(100, 200)
new_samples = sample_profiles_multiariate_kde(20, 200)
fig, axes = plt.subplots(1, 2, figsize = (12, 5))
for i in tqdm(range(new_samples[0].shape[0])):
    new_Te = new_samples[0][i, :]
    new_ne = new_samples[1][i, :]
    axes[0].plot(rho, new_Te)
    axes[1].plot(rho, new_ne)
    num = int(np.random.uniform(low = 0, high = len(Te_profiles) - 1))
    real_Te = Te_profiles[num]
    real_ne = ne_profiles[num]
    axes[0].plot(rho, real_Te, color = "k")
    axes[1].plot(rho, real_ne, color = 'k')


axes[0].set_xlabel(r"$\rho_{Tor}$")
axes[1].set_xlabel(r"$\rho_{Tor}$")
axes[0].set_ylabel(r"$T_e$ [eV]")
axes[1].set_ylabel(r"$n_e$ [m$^{-3}$]")
fig.tight_layout()
plt.savefig('test_synthetic_temperature_profile.png')