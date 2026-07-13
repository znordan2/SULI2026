import numpy as np
from d3d_db import db_query
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
from tqdm import tqdm
from d3ddata import d3dsignal
import os
from concurrent.futures import ThreadPoolExecutor

bypass = True

query = (
    "SELECT shot, time_of_shot, pulse_length, ip, ipmax, ip_flat, ip_flat_duration, "
    "btor, btormax, a, r, kappa, delta_u, delta_l, zmaxis, "
    "betanmax, poh, prad, pbeam, pech, plhmax, "
    "wtotmax, nemax_thomson, temax_thomson, temax_ece, nemax_co2, "
    "zeff, fbs, neutrons, gamma_n "
    "FROM summaries "
    "WHERE shot >= 190000 AND pulse_length >= 4"
)
df = db_query(query)
df.to_csv("shotParams.csv")
print(f"Fetched {len(df)} shots with {len(df.columns)} columns")
print(df.describe())

# Numeric columns to distribute (drop identifiers and timestamps)
SKIP = {'shot', 'time_of_shot'}
numeric_cols = [c for c in df.columns if c not in SKIP and pd.api.types.is_numeric_dtype(df[c])]

ncols = 5
nrows = math.ceil(len(numeric_cols) / ncols)
fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
axes = axes.flatten()

for i, col in enumerate(numeric_cols):
    data = df[col].dropna()
    sns.histplot(data, kde=True, ax=axes[i], bins=40)
    axes[i].set_title(col)
    axes[i].set_xlabel('')

# Hide unused subplots
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle('DIII-D Shot Parameter Distributions (shot ≥ 190000, pulse ≥ 4s)', y=1.01, fontsize=14)
plt.tight_layout()
plt.savefig('shot_distributions.png', dpi=150, bbox_inches='tight')
# plt.show()

# Geometry pairplot (kept from original)
sns.pairplot(df, vars=['a', 'r', 'kappa', 'ip'])
plt.savefig('geometry_pairplot.png')
# plt.show()


rho_common = np.linspace(0, 1, 100)
Te_profiles = []
ne_profiles = []
empty_shots = 0
'''
for shot in tqdm(df['shot']):
    try:
        Te_sig = d3dsignal(shot, tag='ETEMPFIT')
        if hasattr(Te_sig, 'data') and Te_sig.data.get('data') is not None:
            Te = Te_sig.data['data'] * 1e3  # eV
            rho = Te_sig.data['time']
            if rho is not None and Te.ndim == 2:
                Te_prof = Te[Te.shape[0] // 2]
                Te_profiles.append(np.interp(rho_common, rho, Te_prof))
    except Exception:
        pass

    try:
        ne_sig = d3dsignal(shot, tag='EDENSFIT')
        if hasattr(ne_sig, 'data') and ne_sig.data.get('data') is not None:
            ne = ne_sig.data['data'] * 1e19  # m^-3
            rho = ne_sig.data['time']
            if rho is not None and ne.ndim == 2:
                ne_prof = ne[ne.shape[0] // 2]
                ne_profiles.append(np.interp(rho_common, rho, ne_prof))
    except Exception:
        pass
'''
def fetch_shot(shot):
    Te_prof = None
    ne_prof = None
    time = None
    try:
        Te_sig = d3dsignal(shot, tag = 'ETEMPFIT')
        if hasattr(Te_sig, 'data') and Te_sig.data.get('data') is not None:
            Te = Te_sig.data['data'] * 1e3 #eV
            rho = Te_sig.data['time']
            if rho is not None and Te.ndim == 2:
                idx = Te.shape[0] // 2
                Te_prof = Te[idx]
                Te_prof = np.interp(rho_common, rho, Te_prof)
                time = Te_sig.data['y'][idx]

    except:
        pass 
    try:
        ne_sig = d3dsignal(shot, tag = 'EDENSFIT')
        if hasattr(ne_sig, 'data') and ne_sig.data.get('data') is not None:
            ne = ne_sig.data['data'] * 1e19 #m^-3
            rho = ne_sig.data['time']
            if rho is not None and ne.ndim ==2:
                idx = ne.shape[0]  // 2
                ne_prof = ne[idx]
                ne_prof = np.interp(rho_common, rho, ne_prof)
    except:
        pass
    Zeff_val = fetch_scalar_Zeff(shot)
    # Zeff_val = None
    if Te_prof is None or ne_prof is None:
        return (None, None, None, None)
    return (Te_prof, ne_prof, Zeff_val, time)

def fetch_scalar_Zeff(shot):
    Zeff_val = None
    try:
        Zeff_sig = d3dsignal(shot, tag = "ZEFF")
        Zeff = Zeff_sig.data['data']
        Zeff_val = Zeff[Zeff.shape[0] // 2]
    except:
        pass
    return Zeff_val 


def _valid_row(r, zeff_min=1.0, zeff_max=10.0):
    """True if a fetch_shot() result has usable Te/ne/Zeff -- Zeff must also
    be finite and physically plausible, not just non-None (the raw ZEFF tag
    can return NaN or nonsense outliers like Zeff=4220 for some shots)."""
    Te_prof, ne_prof, zeff_val, time = r
    if Te_prof is None or ne_prof is None or zeff_val is None:
        return False
    return np.isfinite(zeff_val) and zeff_min <= zeff_val <= zeff_max


if not os.path.exists('Te_profiles.npy') or not os.path.exists('ne_profiles.npy') or bypass:
    with ThreadPoolExecutor(max_workers= 8) as executor:
        results = list(tqdm(executor.map(fetch_shot, df['shot']), total = len(df['shot'])))

    # Filtered once, jointly, into a single (shot, result) list -- so
    # Te/ne/Zeff/shot_nums can't drift out of alignment with each other the
    # way independently-filtered arrays did before.
    kept = [(shot, r) for shot, r in zip(df['shot'], results) if _valid_row(r, zeff_max=22.0)]
    Te_profiles = np.array([r[0] for shot, r in kept])
    ne_profiles = np.array([r[1] for shot, r in kept])
    Zeff_vals = np.array([r[2] for shot, r in kept])
    shot_nums = np.array([shot for shot, r in kept])
    shot_times = np.array([r[3] for shot, r in kept])

    np.save(file = "Te_profiles.npy", arr = Te_profiles)
    np.save(file = 'ne_profiles.npy', arr = ne_profiles)
    np.save(file = 'Zeff_scalar_vals.npy', arr = Zeff_vals)
    np.save(file = "shot_nums.npy", arr = shot_nums)
    np.save(file = 'shot_times.npy', arr = shot_times)
else:
    Te_profiles = np.load('Te_profiles.npy')
    ne_profiles = np.load('ne_profiles.npy')
    Zeff_vals = np.load('Zeff_scalar_vals.npy')
    print(Te_profiles.shape)
    print(Zeff_vals.shape)



def plot_envelope(ax, x, profiles, ylabel, title):
    p5, p25, p50, p75, p95 = np.nanpercentile(profiles, [5, 25, 50, 75, 95], axis=0)
    ax.fill_between(x, p5,  p95, alpha=0.2, label='5–95%')
    ax.fill_between(x, p25, p75, alpha=0.4, label='25–75%')
    ax.plot(x, p50, label='Median')
    ax.set_xlabel(r'$\rho_{tor}$')
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend()

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
plot_envelope(ax1, rho_common, Te_profiles, 'Te [eV]', f'Electron Temperature ({len(Te_profiles)} shots)')
plot_envelope(ax2, rho_common, ne_profiles, 'ne [m⁻³]', f'Electron Density ({len(ne_profiles)} shots)')
plt.suptitle('DIII-D Profile Distributions (shot ≥ 190000, pulse ≥ 4s)', fontsize=13)
plt.tight_layout()
plt.savefig('profile_distributions.png', dpi=150, bbox_inches='tight')
