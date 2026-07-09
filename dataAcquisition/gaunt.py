import os
import json
import numpy as np
import scipy.constants as const
from scipy.interpolate import RegularGridInterpolator

# Physical constants from scipy.constants / numpy
EULER_GAMMA = np.euler_gamma
RYDBERG_CONSTANT_EV = const.physical_constants["Rydberg constant times hc in eV"][0]
PH_TO_EV_FACTOR = const.h * const.c * 1e9 / const.e

# Global variables for caching the data and interpolator lazily
_gaunt_factor_interp = None
_u_min = None
_u_max = None
_gamma2_min = None
_gamma2_max = None


def LowZGauntFactor(z, temperature, wavelength):
    r"""
    Low-:math:`Z` visible-bremsstrahlung Gaunt-factor approximation.

    This is the model used by VB_d3d when the Zeff-dependent correction is
    disabled:

    .. math:: g_\mathrm{ff} = 1.35 T_e^{0.15},

    where ``temperature`` is in eV. ``z`` and ``wavelength`` are accepted so
    that this function is interchangeable with
    :func:`MaxwellianFreeFreeGauntFactor`.
    """
    del wavelength

    z, temperature = np.broadcast_arrays(
        np.asarray(z, dtype=np.float64),
        np.asarray(temperature, dtype=np.float64),
    )
    result = 1.35 * temperature**0.15
    result = np.maximum(0.9, result)
    return result.item() if result.ndim == 0 else result


def VanZeelandGauntFactor(z, temperature, wavelength):
    r"""
    Zeff-dependent visible-bremsstrahlung Gaunt-factor approximation.

    From M. A. Van Zeeland et al., Plasma Phys. Control. Fusion 52 (2010)
    045006:

    .. math::
        g_\mathrm{ff} = 5.542
        - [3.108 - \ln(T_e / 1000)]
          [0.6905 - 0.1323 / Z],

    where ``temperature`` is in eV. ``wavelength`` is accepted for interface
    compatibility but is not used by this approximation.
    """
    del wavelength

    z, temperature = np.broadcast_arrays(
        np.asarray(z, dtype=np.float64),
        np.asarray(temperature, dtype=np.float64),
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        result = 5.542 - (3.108 - np.log(temperature / 1e3)) * (
            0.6905 - 0.1323 / z
        )
    result = np.maximum(0.9, result)
    return result.item() if result.ndim == 0 else result

def MaxwellianFreeFreeGauntFactor(z, temperature, wavelength):
    r"""
    The Maxwellian-averaged free-free Gaunt factor interpolated over the data from Table A.1 in
    M.A. de Avillez and D. Breitschwerdt, "Temperature-averaged and total free-free Gaunt factors
    for Îº and Maxwellian distributions of electrons", 2015, Astron. & Astrophys. 580, A124.

    Accepts scalars or arrays (broadcast together) for z/temperature/wavelength.
    Array inputs are evaluated with a single batched call into the underlying
    interpolator, rather than one call per point -- calling this per-point via
    np.vectorize is ~3x slower for no accuracy benefit, since it re-pays
    interpolator call overhead for every point instead of once for the batch.
    """
    global _gaunt_factor_interp, _u_min, _u_max, _gamma2_min, _gamma2_max

    # Lazy initialization: Load JSON and build interpolator on first execution
    if _gaunt_factor_interp is None:
        json_path = os.path.join(
            os.path.dirname(__file__),
            "gaunt.json"#"maxwellian_free_free_gaunt_factor.json",
        )
        with open(json_path) as f:
            data = json.load(f)

        u = np.array(data["u"], dtype=np.float64)
        gamma2 = np.array(data["gamma2"], dtype=np.float64)
        gaunt_factor = np.array(data["gaunt_factor"], dtype=np.float64)

        _u_min = u.min()
        _u_max = u.max()
        _gamma2_min = gamma2.min()
        _gamma2_max = gamma2.max()

        # Build interpolator
        _gaunt_factor_interp = RegularGridInterpolator(
            (np.log10(u), np.log10(gamma2)),
            gaunt_factor,
            method="linear", #changed from cubic to linear for speed
            bounds_error=False,
            fill_value=None,
        )

    z, temperature, wavelength = np.broadcast_arrays(
        np.asarray(z, dtype=np.float64),
        np.asarray(temperature, dtype=np.float64),
        np.asarray(wavelength, dtype=np.float64),
    )
    scalar_input = z.ndim == 0
    z = np.atleast_1d(z)
    temperature = np.atleast_1d(temperature)
    wavelength = np.atleast_1d(wavelength)

    with np.errstate(divide="ignore", invalid="ignore"):
        gamma2 = z * z * RYDBERG_CONSTANT_EV / temperature
        u = PH_TO_EV_FACTOR / (temperature * wavelength)

    result = np.empty_like(u)

    zero_mask = z == 0
    classical_mask = ~zero_mask & ((u >= _u_max) | (gamma2 >= _gamma2_max))
    born_mask = ~zero_mask & ~classical_mask & ((u < _u_min) | (gamma2 < _gamma2_min))
    interp_mask = ~zero_mask & ~classical_mask & ~born_mask

    result[zero_mask] = 0.0
    result[classical_mask] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        result[born_mask] = np.sqrt(3) / np.pi * (np.log(4 / u[born_mask]) - EULER_GAMMA)
    if np.any(interp_mask):
        pts = np.column_stack([np.log10(u[interp_mask]), np.log10(gamma2[interp_mask])])
        result[interp_mask] = _gaunt_factor_interp(pts)

    return result.item() if scalar_input else result


if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    # Temperature range (eV)
    te_range = np.linspace(0.1, 1e3, 3000)
    # Fixed wavelength (nm)
    wavelength = 523.0
    # Zeff values
    zeffs = [1.0, 2.0, 3.0]

    fig, ax1 = plt.subplots(1, 1)

    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"][: len(zeffs)]
    for z, color in zip(zeffs, colors):
        maxwellian_vals = np.array(
            [MaxwellianFreeFreeGauntFactor(z, te, wavelength) for te in te_range]
        )
        van_zeeland_vals = VanZeelandGauntFactor(z, te_range, wavelength)

        ax1.plot(
            te_range,
            maxwellian_vals,
            color=color,
            linestyle="-",
        )
        ax1.plot(
            te_range,
            van_zeeland_vals,
            color=color,
            linestyle="--",

        )

    # The low-Z approximation has no Z dependence, so plot it only once.
    ax1.plot(
        te_range,
        LowZGauntFactor(1.0, te_range, wavelength),
        color="black",
        linestyle=":",
        linewidth=2,

    )
    ax1.set_xlabel("Electron Temperature $T_e$ [eV]", fontsize=12)
    ax1.set_ylabel("Free-Free Gaunt Factor $g_{ff}$", fontsize=12)
    ax1.set_title(
        rf"Free-Free Gaunt-Factor Models, $\lambda = {wavelength}$ nm",
        fontsize=12,
    )
    ax1.grid(True, which="both", ls="--", alpha=0.5)
    model_legend = ax1.legend(
        handles=[
            Line2D([0], [0], color="black", linestyle="-", label="Maxwellian"),
            Line2D([0], [0], color="black", linestyle="--", label="Van Zeeland"),
            Line2D([0], [0], color="black", linestyle=":", label="Low-Z approximation"),
        ],
        title="Model",
        loc="lower right",
        frameon=True,
    )
    ax1.add_artist(model_legend)
    ax1.legend(
        handles=[
            Line2D([0], [0], color=color, linewidth=2, label=f"Zeff = {int(z)}")
            for z, color in zip(zeffs, colors)
        ],
        title="Effective charge",
        loc="center right",
        frameon=True,
    )

    plt.show()