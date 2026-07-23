import numpy as np
from d3d_db import db_query
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import math
from tqdm import tqdm
from d3ddata import d3dsignal
import os
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor

bypass = True

query = (
    "SELECT shot, time_of_shot, pulse_length, ip, ipmax, ip_flat, ip_flat_duration, "
    "btor, btormax, a, r, kappa, delta_u, delta_l, zmaxis, "
    "betanmax, poh, prad, pbeam, pech, plhmax, "
    "wtotmax, nemax_thomson, temax_thomson, temax_ece, nemax_co2, "
    "zeff, fbs, neutrons, gamma_n "
    "FROM summaries "
    "WHERE shot >= 190000 AND pulse_length >= 4 AND ip_flat >= 500000 AND ip_flat_duration >= 500"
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
# ETEMPFIT/EDENSFIT time axes are always in ms and identical to each other
# (both are ZIPFIT-fit on a shared time base), but ZEFF is fit on its own,
# often shorter/later-starting time grid -- e.g. Te/ne can start at 300ms
# while ZEFF only starts at 1000ms. So ne can safely reuse Te's index, but
# Zeff needs its own nearest-time lookup against Te's chosen time.
MAX_ZEFF_TIME_DIFF_MS = 30.0

# Additional per-shot plausibility gate: real plasma current and density
# sustained for a real interval, not just a brief spike. ip and dssdenest
# are raw PTDATA time-series (not summaries-table columns), so this needs
# an actual time-domain check rather than a SQL WHERE clause.
IP_THRESHOLD_A = 500000.0      # 0.5 MA, in Amps (raw ip signal units)
DSSDENEST_THRESHOLD = 0.1      # raw dssdenest signal units
SUSTAINED_DURATION_MS = 500.0  # 0.5 s

def _has_sustained_window(sig_time, sig_data, threshold, duration_ms):
    """True if sig_data stays above threshold for at least one continuous
    stretch spanning duration_ms, using the signal's own (possibly
    non-uniform) time sampling."""
    above = sig_data > threshold
    if not np.any(above):
        return False
    edges = np.diff(above.astype(int))
    run_starts = np.where(edges == 1)[0] + 1
    run_ends = np.where(edges == -1)[0]
    if above[0]:
        run_starts = np.concatenate(([0], run_starts))
    if above[-1]:
        run_ends = np.concatenate((run_ends, [len(above) - 1]))
    for start, end in zip(run_starts, run_ends):
        if sig_time[end] - sig_time[start] >= duration_ms:
            return True
    return False


def _meets_ip_density_criteria(shot):
    """True if `shot` has ip > IP_THRESHOLD_A for a sustained
    SUSTAINED_DURATION_MS window, and dssdenest > DSSDENEST_THRESHOLD for a
    sustained SUSTAINED_DURATION_MS window -- checked independently, not
    necessarily the same time window."""
    try:
        ip_sig = d3dsignal(shot, tag='ip')
        if not (hasattr(ip_sig, 'data') and ip_sig.data.get('data') is not None):
            return False
        if not _has_sustained_window(ip_sig.data['time'], ip_sig.data['data'],
                                      IP_THRESHOLD_A, SUSTAINED_DURATION_MS):
            return False
    except:
        return False

    try:
        dens_sig = d3dsignal(shot, tag='dssdenest')
        if not (hasattr(dens_sig, 'data') and dens_sig.data.get('data') is not None):
            return False
        if not _has_sustained_window(dens_sig.data['time'], dens_sig.data['data'],
                                      DSSDENEST_THRESHOLD, SUSTAINED_DURATION_MS):
            return False
    except:
        return False

    return True

def _subsample_times(available_times, flattop_delta_t):
    if len(available_times) == 0:
        return available_times
    used_times = [available_times[0]]
    for t in available_times[1:]:
        if t-used_times[-1] >= flattop_delta_t:
            used_times.append(t)
    return np.array(used_times)


def fetch_shot(shot, flattop_delta_t = 100):
    # if not _meets_ip_density_criteria(shot):
    #     return (None, None, None, None)
    #currently using the table summaries to filter shots because fetching the ip signal massively slows this script down (7 hours time)
    Te_profs = []
    ne_profs = []
    Zeff_vals = []
    return_times = []
    try:
        cpasma_sig = d3dsignal(shot, tag = 'CPASMA')
        cpasma_max = cpasma_sig.data['data'].max()
        cpasma_mask = cpasma_sig.data['data'] >= (0.9 * cpasma_max) 
        available_times = cpasma_sig.data['time'][cpasma_mask]
        used_times = _subsample_times(available_times, flattop_delta_t)
        Te = None
        ne = None
    except:
        return []
    rho_Te = None
    time_Te = None
    try:
        Te_sig = d3dsignal(shot, tag = 'ETEMPFIT')
        if hasattr(Te_sig, 'data') and Te_sig.data.get('data') is not None:
            Te, rho_Te, time_Te = (
                Te_sig.data['data'] * 1e3,  # eV
                Te_sig.data['time'],
                Te_sig.data['y'],  # ms
            )
    except: pass
    if Te is None or rho_Te is None or time_Te is None:
        return []

    rho_ne = None
    time_ne = None
    try:
        ne_sig = d3dsignal(shot, tag = 'EDENSFIT')
        if hasattr(ne_sig, 'data') and ne_sig.data.get('data') is not None:
            ne, rho_ne, time_ne = (
                ne_sig.data['data'] * 1e19,  # m^-3
                ne_sig.data['time'],
                ne_sig.data['y'],  # ms
            )
    except: pass
    if ne is None or rho_ne is None or time_ne is None:
        return []
    
    try:
        Zeff_sig = d3dsignal(shot, tag = 'ZEFF')
    except: Zeff_sig = None

    for t in used_times:
        Te_time_idx = np.argmin(abs(time_Te - t))
        return_times.append(time_Te[Te_time_idx])
        Te_profs.append(np.interp(rho_common, rho_Te, Te[Te_time_idx]))
        ne_time_idx = np.argmin(abs(time_ne - t))
        ne_profs.append(np.interp(rho_common, rho_ne, ne[ne_time_idx]))
        Zeff_vals.append(fetch_scalar_Zeff(shot, t, Zeff_sig))

    return list(zip(Te_profs, ne_profs, Zeff_vals, return_times))
    # return (Te_profs, ne_profs, Zeff_vals, return_times)

    
'''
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
    if Te_prof is None:
        return (None, None, None, None)
    try:
        ne_sig = d3dsignal(shot, tag = 'EDENSFIT')
        if hasattr(ne_sig, 'data') and ne_sig.data.get('data') is not None:
            ne = ne_sig.data['data'] * 1e19 #m^-3
            rho = ne_sig.data['time']
            if rho is not None and ne.ndim == 2 and time is not None:
                ne_time = ne_sig.data['y']
                idx = int(np.argmin(np.abs(ne_time - time)))
                ne_prof = ne[idx]
                ne_prof = np.interp(rho_common, rho, ne_prof)
    except:
        pass
    if ne_prof is None:
        return (None, None, None, None)
    Zeff_val = fetch_scalar_Zeff(shot, time)
    return (Te_prof, ne_prof, Zeff_val, time)
'''

_ZEFF_SIG_NOT_PROVIDED = object()

def fetch_scalar_Zeff(shot, time, Zeff_sig = _ZEFF_SIG_NOT_PROVIDED):
    """Looks up the ZEFF value closest in time to `time` (the Te snapshot
    time, in ms). ZEFF is fit on its own time grid, not necessarily the same
    one Te/ne share, so this can't just reuse Te's index.

    Zeff_sig lets a batch caller (e.g. fetch_shot's per-time-slice loop)
    pass in an already-fetched signal so this doesn't hit MDSplus again per
    call. Passing Zeff_sig=None explicitly (as opposed to leaving it
    unset) means "already tried once and it failed" -- this returns None
    immediately instead of retrying the fetch, since a shot missing ZEFF
    won't suddenly have it two lines later.
    """
    Zeff_val = None
    if time is None:
        return None
    if Zeff_sig is None:
        return None
    try:
        if Zeff_sig is _ZEFF_SIG_NOT_PROVIDED:
            Zeff_sig = d3dsignal(shot, tag = "ZEFF")
        Zeff = Zeff_sig.data['data']
        Zeff_time = Zeff_sig.data['time']
        idx = int(np.argmin(np.abs(Zeff_time - time)))
        if abs(Zeff_time[idx] - time) <= MAX_ZEFF_TIME_DIFF_MS:
            Zeff_val = Zeff[idx]
    except:
        pass
    return Zeff_val

# \ZEFF_FIT's 200-point spatial axis isn't self-describing in MDSplus --
# dim_of(_sig, 1) returns a bare 0..N-1 index, not a real R grid (see
# ZEFF_REVIEW.md). _write_to_tree only declares a time dimension when
# building the signal, so the R axis was never stored. It's reconstructible
# from Zeff_code(copy)/classes/class_recon.py::_generator_r_values, which
# derives it purely from VB chord tangency radii (R_TANG, static calibration
# geometry, no MDSplus/shot dependence) -- using the same channel set
# (VB01-VB13, excluding VB14/15/16) as config_bt_shot_runner.yaml, the only
# config with SAVE_TO_TREE: True.
_ZEFF_FIT_VB_CALIBRATION_PATH = os.path.join(
    os.path.dirname(os.path.realpath(__file__)), 'Zeff_code(copy)', 'calibration',
    'spatial', 'vb_spatial_june_2023_jul_update.txt',
)
_ZEFF_FIT_INCLUDED_CHANNELS = 13  # VB01-VB13; VB14/15/16 ignored per config_bt_shot_runner.yaml
_ZEFF_FIT_NR = 200

def _build_zeff_fit_r_grid():
    """Reconstructs \\ZEFF_FIT's 200-point R grid (meters) from VB chord
    tangency-radius calibration data, mirroring class_recon.py's
    _generator_r_values (which the tree-write path never persists)."""
    vb_chords = pd.read_csv(_ZEFF_FIT_VB_CALIBRATION_PATH, delimiter=',')
    included = vb_chords.iloc[:_ZEFF_FIT_INCLUDED_CHANNELS]
    R_tg = included['r_tang'].values / 1000.0
    r_limits = [R_tg.min() - 0.05, (included['r_start_vessel'].values / 1000.0).max()]
    R_edge = np.linspace(r_limits[0], r_limits[1], _ZEFF_FIT_NR + 1)
    return (R_edge[1:] + R_edge[:-1]) / 2

ZEFF_FIT_R_GRID = _build_zeff_fit_r_grid()

def fetch_profile_Zeff(shot, time):
    """Looks up the Zeff(R) profile closest in time to `time` (the Te
    snapshot time, in ms). Returns (Zeff_prof, R_grid) or (None, None).

    ZEFF_FIT's shape/axis order isn't consistent across DIII-D's operational
    history: shots below ~200000 store it as (nr=50, nt) -- R first, time
    second -- while shots above use (nt, nr=200) -- time first, R second.
    We only have calibration geometry to reconstruct the nr=200 grid, so
    profiles with any other spatial length are treated as unavailable
    (returns (None, None)) rather than guessed at.

    R_grid is the reconstructed ZEFF_FIT_R_GRID (meters, not yet mapped to
    the rho_tor coordinate Te/ne profiles use -- that needs a separate
    EFIT-based R->rho conversion, per-channel, since VB chords aren't all
    at Z=0).
    """
    if time is None:
        return None, None
    try:
        Zeff_sig = d3dsignal(shot, tag = 'ZEFF_FIT')
        Zeff_data = np.asarray(Zeff_sig.data['data'])
        Zeff_time = Zeff_sig.data['time']
        nt = len(Zeff_time)
        if Zeff_data.ndim != 2 or nt not in Zeff_data.shape:
            return None, None
        # Time can be either axis depending on era -- move it to axis 0.
        if Zeff_data.shape[0] != nt:
            Zeff_data = Zeff_data.T
        if Zeff_data.shape[1] != _ZEFF_FIT_NR:
            return None, None
        idx = int(np.argmin(np.abs(Zeff_time - time)))
        if abs(Zeff_time[idx] - time) <= MAX_ZEFF_TIME_DIFF_MS:
            return Zeff_data[idx], ZEFF_FIT_R_GRID
    except:
        pass
    return None, None


# --- Mapping ZEFF_FIT_R_GRID (meters) onto rho_tor, so real Zeff profiles
# can be compared/combined with the Te/ne profiles (which are on rho_common).
# Reuses Zeff_code(copy)'s EFITSignal (R,Z->psi_n->rho via a per-time-slice
# spline fit) instead of reimplementing the equilibrium math -- imported
# lazily inside _get_efit_signal so this heavier dependency (and its own
# sys.path/MDSplus setup) can't affect anything that doesn't call it.
_ZEFF_CODE_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), 'Zeff_code(copy)')
_EFIT_RUN = 'EFIT01'
MAX_EFIT_TIME_DIFF_MS = 30.0

def _get_efit_signal(shot):
    """Fetches and psi-fits an EFITSignal for `shot` (one MDSplus connection,
    reused across all R->rho lookups for that shot)."""
    if _ZEFF_CODE_DIR not in sys.path:
        sys.path.append(_ZEFF_CODE_DIR)
    from classes.class_signal import EFITSignal
    from mdsthin import MDSplus

    conn = MDSplus.Connection('atlas.gat.com')
    try:
        conn.openTree(_EFIT_RUN, shot)
        efit = EFITSignal(efit_run=_EFIT_RUN, runner=False)
        efit._grab_efit_d3d(conn)
        efit._perform_psi_fits()
    finally:
        try:
            conn.closeTree(_EFIT_RUN, shot)
        except Exception:
            pass
    return efit


def _r_grid_to_rho(efit, R_grid, time):
    """Maps R_grid (meters) to rho_tor at the EFIT time closest to `time`,
    via EFITSignal's psi_n spline + psi_n_to_rho. VB chords aren't exactly at
    Z=0, but class_recon.py's own reconstruction already assumes horizontal
    LOS (see ZEFF_FIT_R_GRID's docstring), so Z=0 is used here too for
    consistency with how R_grid itself was defined.

    Returns None if the nearest EFIT time is more than MAX_EFIT_TIME_DIFF_MS
    away (no equilibrium close enough in time to trust).
    """
    efit_times = efit.get_time()
    t_idx = int(np.argmin(np.abs(efit_times - time)))
    if abs(efit_times[t_idx] - time) > MAX_EFIT_TIME_DIFF_MS:
        return None
    t0 = efit_times[t_idx]
    Z_grid = np.zeros_like(R_grid)
    psi_n = efit.data['PSI_FITS'][t0].ev(R_grid, Z_grid)
    return efit.psi_n_to_rho(psin=psi_n, time=time)


def _fold_profile_onto_rho_common(Zeff_prof, rho_of_r):
    """Folds a Zeff(R) profile that crosses the magnetic axis (so rho_of_r
    is double-valued -- once on the inboard side, once outboard) onto the
    single-sided rho_common grid Te/ne profiles use.

    Splits at the magnetic axis (the index of minimum rho), interpolates
    each branch onto rho_common separately, and averages the two where both
    have coverage -- Zeff should be ~constant on a flux surface, so both
    branches are just noisy estimates of the same underlying Zeff(rho).
    Where only one branch covers a given rho_common point, that branch is
    used alone; where neither does, the result is NaN.
    """
    axis_idx = int(np.argmin(rho_of_r))

    def _branch_interp(rho_branch, zeff_branch):
        order = np.argsort(rho_branch)
        return np.interp(rho_common, rho_branch[order], zeff_branch[order], left=np.nan, right=np.nan)

    inboard = _branch_interp(rho_of_r[:axis_idx + 1], Zeff_prof[:axis_idx + 1])
    outboard = _branch_interp(rho_of_r[axis_idx:], Zeff_prof[axis_idx:])

    with np.errstate(invalid='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', category=RuntimeWarning)
        return np.nanmean(np.stack([inboard, outboard]), axis=0)


def fetch_profile_Zeff_rho(shot, time, efit=None):
    """Returns the real Zeff(rho) profile (on rho_common) for `shot` at the
    time closest to `time`, or None if unavailable (nr!=200 era, no ZEFF_FIT,
    no close-enough EFIT slice, etc).

    `efit` lets a batch caller reuse one already-fetched EFITSignal across
    many time-snapshots of the same shot instead of paying for a fresh
    MDSplus connection on every call.
    """
    Zeff_prof, R_grid = fetch_profile_Zeff(shot, time)
    if Zeff_prof is None:
        return None
    try:
        if efit is None:
            efit = _get_efit_signal(shot)
        rho_of_r = _r_grid_to_rho(efit, R_grid, time)
        if rho_of_r is None:
            return None
        return _fold_profile_onto_rho_common(Zeff_prof, rho_of_r)
    except:
        return None



def _valid_row(r, zeff_min=1.0, zeff_max=10.0):
    """True if a fetch_shot() result has usable Te/ne/Zeff -- Zeff must also
    be finite and physically plausible, not just non-None (the raw ZEFF tag
    can return NaN or nonsense outliers like Zeff=4220 for some shots)."""
    Te_prof, ne_prof, zeff_val, time = r
    if Te_prof is None or ne_prof is None or zeff_val is None:
        return False
    return np.isfinite(zeff_val) and zeff_min <= zeff_val <= zeff_max

if __name__ == '__main__':

    if not os.path.exists('Te_profiles.npy') or not os.path.exists('ne_profiles.npy') or bypass:
        with ThreadPoolExecutor(max_workers= 8) as executor:
            results = list(tqdm(executor.map(fetch_shot, df['shot']), total = len(df['shot'])))

        # Filtered once, jointly, into a single (shot, result) list -- so
        # Te/ne/Zeff/shot_nums can't drift out of alignment with each other the
        # way independently-filtered arrays did before. fetch_shot now returns
        # a list of per-time-slice tuples per shot (0, 1, or many), so this
        # flattens one level: each valid slice becomes its own (shot, r) pair,
        # meaning a single shot can contribute multiple rows.
        kept = []
        for shot, shot_results in zip(df['shot'], results):
            for r in shot_results:
                if _valid_row(r, zeff_max=10.0):
                    kept.append((shot, r))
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
