"""
ZeffBremsstrahlung
=========================================
Defines ZeffBremsstrahlung inline and tests it using a DIII-D GEQDSK
equilibrium with synthetic core profiles and a TrapezoidalFilter at 523 nm.

Run with:
    /path/to/mitsuba/bin/python zeff_bremsstrahlung_demo.py
"""

import numpy as np
import scipy.constants as const
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

# ── raysect / cherab imports ──────────────────────────────────────────────────
from raysect.core.math.function.float import Interpolator1DArray
from raysect.optical import World, Vector3D, Point3D, Ray
from raysect.optical.material.emitter.inhomogeneous import NumericalIntegrator

from cherab.core.atomic import AtomicData, MaxwellianFreeFreeGauntFactor, deuterium
from cherab.core.math.samplers import sample1d_points, sample2d
from cherab.core.model import Bremsstrahlung
from cherab.core.plasma import PlasmaModel
from cherab.generomak.plasma.plasma import (
    get_core_distributions,
    get_core_interpolators,
    get_plasma,
)
from cherab.tools.equilibrium import import_eqdsk
from cherab.tools.equilibrium.eqdsk import _eqdsk_file_numbers
from cherab.tools.observers import SpectroscopicSightLine
from cherab.tools.spectroscopy import TrapezoidalFilter, Polychromator


# ─────────────────────────────────────────────────────────────────────────────
# ZeffBremsstrahlung — definition
# ─────────────────────────────────────────────────────────────────────────────

# Physical constants matching bremsstrahlung.pyx exactly
_e    = const.e
_eps0 = const.epsilon_0
_me   = const.m_e
_c    = const.c
_h    = const.h
_pi   = np.pi

# W/m³/sr/nm (1e9 converts c→nm/s for the dν→dλ Jacobian)
_BREMS_CONST = (_e**2 / (4 * _pi * _eps0))**3
_BREMS_CONST *= 32 * _pi**2 / (3 * np.sqrt(3) * _me**2 * _c**3)
_BREMS_CONST *= np.sqrt(2 * _me / (_pi * _e))
_BREMS_CONST *= _c * 1e9 / (4 * _pi)

_EXP_FACTOR = _h * _c * 1e9 / _e    # hc in eV·nm (Te in eV)


class ZeffBremsstrahlung(PlasmaModel):
    """
    Bremsstrahlung model parametrised by Zeff instead of by plasma composition.

    Uses the approximation:
        Σ_i  nᵢ · gff(Zᵢ, Te, λ) · Zᵢ²  ≈  ne · Zeff · gff(Zeff, Te, λ)

    so the emissivity becomes:
        ε(λ) = C · ne² · Zeff · gff(Zeff, Te, λ) / (√Te · λ²) · exp(−hc / Te·λ)

    This is standard practice in tokamak Bremsstrahlung inversion codes; the
    Gaunt factor varies weakly with Z in the visible range at keV temperatures.

    The model does NOT require impurity species in the plasma composition and
    does NOT affect quasi-neutrality.

    Parameters
    ----------
    zeff : float or callable(x, y, z) -> float
        Effective plasma charge. Pass a plain float for a uniform value, or any
        callable (e.g. equilibrium.map3d(f1d_zeff)) for a spatially varying one.
    gaunt_factor : FreeFreeGauntFactor, optional
        Defaults to MaxwellianFreeFreeGauntFactor().
    include_gaunt_factor : bool, optional
        Enable the free-free Gaunt-factor correction. If False, use
        ``gff = 1``. Default is True.
    composition_weighted_gaunt : bool, optional
        If True, calculate the exact Z²-density-weighted Gaunt factor from the
        plasma composition. This reproduces the built-in Bremsstrahlung model
        when ``zeff`` is calculated from that same composition. If False
        (default), evaluate the Gaunt factor directly at ``zeff`` so the model
        remains independent of the ion composition.
    plasma, atomic_data
        As for other PlasmaModel subclasses (atomic_data is unused here).
    """

    def __init__(self, zeff, gaunt_factor=None, include_gaunt_factor=True,
                 composition_weighted_gaunt=False, plasma=None,
                 atomic_data=None):
        super().__init__(plasma, atomic_data)
        self.zeff = zeff
        self.gaunt_factor = gaunt_factor if gaunt_factor is not None \
            else MaxwellianFreeFreeGauntFactor()
        self.include_gaunt_factor = include_gaunt_factor
        self.composition_weighted_gaunt = composition_weighted_gaunt

    def _effective_gaunt_factor(self, point, te, wavelength):
        """
        Return the Z²-density-weighted Gaunt factor of the plasma composition.

        This is the effective factor that makes the Zeff formulation identical
        to the species-resolved formulation:

            g_eff = Σᵢ nᵢ Zᵢ² gff(Zᵢ) / Σᵢ nᵢ Zᵢ².
        """
        weighted_gaunt = 0.0
        weight = 0.0
        for species in self.plasma.composition:
            z = species.charge
            if z <= 0:
                continue
            ni = species.distribution.density(point.x, point.y, point.z)
            if ni <= 0:
                continue
            z2_density = ni * z * z
            weight += z2_density
            weighted_gaunt += z2_density * self.gaunt_factor(z, te, wavelength)

        return weighted_gaunt / weight if weight > 0 else 0.0

    def emission(self, point, direction, spectrum):
        e_dist = self.plasma.electron_distribution

        ne = e_dist.density(point.x, point.y, point.z)
        if ne <= 0:
            return spectrum
        te = e_dist.effective_temperature(point.x, point.y, point.z)
        if te <= 0:
            return spectrum

        zeff = self.zeff(point.x, point.y, point.z) if callable(self.zeff) \
            else float(self.zeff)
        if zeff <= 0:
            return spectrum

        prefactor = _BREMS_CONST * ne * ne * zeff / np.sqrt(te)

        lower_wvl = spectrum.min_wavelength
        for i in range(spectrum.bins):
            upper_wvl = spectrum.min_wavelength + spectrum.delta_wavelength * (i + 1)
            mid_wvl   = 0.5 * (lower_wvl + upper_wvl)
            if not self.include_gaunt_factor:
                gff = 1.0
            elif self.composition_weighted_gaunt:
                gff = self._effective_gaunt_factor(point, te, mid_wvl)
            else:
                gff = self.gaunt_factor(zeff, te, mid_wvl)
            spectrum.samples[i] += (prefactor * gff / (mid_wvl * mid_wvl)
                                    * np.exp(-_EXP_FACTOR / (te * mid_wvl)))
            lower_wvl = upper_wvl

        return spectrum

    def _change(self):
        pass


# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

WVL_MIN, WVL_MAX, BINS = 300.0, 800.0, 1000
STEP = 0.005   # ray integrator step, metres

world = World()
equilibrium_path = Path(__file__).with_name("diiid.geqdsk")


def load_diiid_equilibrium(path):
    """
    Load the DIII-D GEQDSK, tolerating its non-simple limiter polygon.

    CHERAB requires a simple limiter polygon for triangulation. If that polygon
    is invalid, reload the same equilibrium with only the limiter count set to
    zero. The flux grid, LCFS, magnetic axis and magnetic profiles are unchanged.
    """
    try:
        return import_eqdsk(str(path), drop_nan=True)
    except RuntimeError as error:
        if "Simple polygons" not in str(error):
            raise

        with path.open("r") as source:
            header = source.readline()
            values = [float(value) for value in _eqdsk_file_numbers(source)]

        fields = header.split()
        nx = int(fields[-2])
        ny = int(fields[-1])
        polygon_counts = 20 + 5 * nx + nx * ny
        limiter_points = int(values[polygon_counts + 1])
        values[polygon_counts + 1] = 0.0

        print(
            f"Warning: ignored invalid {limiter_points}-point limiter "
            f"polygon in {path.name}; LCFS and equilibrium data are retained."
        )
        with NamedTemporaryFile(
            mode="w", suffix=".geqdsk", delete=False
        ) as temporary:
            temporary.write(header)
            for index in range(0, len(values), 5):
                temporary.write(
                    "".join(
                        f"{int(value):16d}"
                        if offset in (polygon_counts, polygon_counts + 1)
                        else f"{value:16.9E}"
                        for offset, value in enumerate(
                            values[index:index + 5], start=index
                        )
                    )
                    + "\n"
                )
            temporary_path = Path(temporary.name)

        try:
            return import_eqdsk(str(temporary_path), drop_nan=True)
        finally:
            temporary_path.unlink(missing_ok=True)


equilibrium = load_diiid_equilibrium(equilibrium_path)
z_ax = equilibrium.magnetic_axis.y

# The GEQDSK supplies magnetic geometry but not kinetic plasma profiles.
# Retain the synthetic Generomak 1-D profiles and map them onto the DIII-D
# normalised-flux surfaces.
profiles = get_core_interpolators()
distributions = get_core_distributions(
    profiles=profiles,
    equilibrium=equilibrium,
)
plasma = get_plasma(
    equilibrium=equilibrium,
    distributions=distributions,
    atomic_data=AtomicData(),
    parent=world,
    name="DIII-D equilibrium with synthetic core profiles",
)
plasma.integrator = NumericalIntegrator(step=STEP)

gaunt = MaxwellianFreeFreeGauntFactor()


def trace(model):
    plasma.models = [model]
    r = Ray(origin=Point3D(-3.0, 0.0, z_ax), direction=Vector3D(1, 0, 0),
            min_wavelength=WVL_MIN, max_wavelength=WVL_MAX, bins=BINS)
    return r.trace(world)


# ─────────────────────────────────────────────────────────────────────────────
# Part 1 — Validation vs built-in Bremsstrahlung
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 60)
print("Part 1 – Validation")
print("=" * 60)

# Compute Zeff(ψ_n) from the plasma composition stored in the core profiles
psin_pts = np.linspace(0, 1, 200)
ne_1d   = np.array(sample1d_points(profiles["electron"]["f1d_density"], psin_pts))
zeff_1d = np.zeros_like(ne_1d)
for elem_data in profiles["composition"].values():
    for charge, state in elem_data.items():
        ni_1d   = np.array(sample1d_points(state["f1d_density"], psin_pts))
        zeff_1d += ni_1d * charge**2
zeff_1d /= ne_1d

print(f"  Implicit Zeff at ψ_n = 0.0:  {zeff_1d[0]:.3f}")
print(f"  Implicit Zeff at ψ_n = 0.5:  {zeff_1d[100]:.3f}")
print(f"  Implicit Zeff at ψ_n = 1.0:  {zeff_1d[-1]:.3f}")

# Map the 1-D Zeff profile onto 3-D via the equilibrium flux surfaces
f1d_zeff = Interpolator1DArray(psin_pts, zeff_1d, "cubic", "nearest", 0)
zeff_3d  = equilibrium.map3d(f1d_zeff)

spec_builtin = trace(Bremsstrahlung(gaunt_factor=gaunt))
spec_zeff_with_gaunt = trace(ZeffBremsstrahlung(
    zeff=zeff_3d, gaunt_factor=gaunt, composition_weighted_gaunt=True
))
spec_zeff_approx_gaunt = trace(ZeffBremsstrahlung(
    zeff=zeff_3d, gaunt_factor=gaunt, composition_weighted_gaunt=False
))

def basic_gaunt_factor(z, te, wvl):
    return np.maximum(0.9,1.35 * te**0.15)

def zeff_dependent_gaunt_factor(z, te, wvl):
    if z <= 0:
        return 1.0
    return np.maximum(1,5.542 - (3.108 - np.log(te / 1000.0)) * (0.6905 - 0.1323 / z))


# Compare the four Gaunt-factor treatments as functions of electron temperature.
# The composition-weighted curve uses the ion mixture at the magnetic axis
# (psi_N = 0); all curves are evaluated at the diagnostic wavelength.
GAUNT_PLOT_WAVELENGTH = 523.0
GAUNT_PLOT_PSIN = 0.0
te_gaunt = np.linspace(0.1, 1e3, 2000)
zeff_gaunt = float(zeff_1d[0])

axis_species = []
for elem_data in profiles["composition"].values():
    for charge, state in elem_data.items():
        if charge <= 0:
            continue
        ni_axis = float(state["f1d_density"](GAUNT_PLOT_PSIN))
        if ni_axis > 0:
            axis_species.append((charge, ni_axis))

composition_weight = sum(ni * charge**2
                         for charge, ni in axis_species)
gff_weighted = np.array([
    sum(ni * charge**2 * gaunt(charge, te, GAUNT_PLOT_WAVELENGTH)
        for charge, ni in axis_species) / composition_weight
    for te in te_gaunt
])
gff_at_zeff = np.array([
    gaunt(zeff_gaunt, te, GAUNT_PLOT_WAVELENGTH)
    for te in te_gaunt
])
gff_basic = np.array([
    basic_gaunt_factor(zeff_gaunt, te, GAUNT_PLOT_WAVELENGTH)
    for te in te_gaunt
])
gff_zeff_dependent = np.array([
    zeff_dependent_gaunt_factor(
        zeff_gaunt, te, GAUNT_PLOT_WAVELENGTH
    )
    for te in te_gaunt
])

fig, ax = plt.subplots(figsize=(8, 5))
ax.semilogx(te_gaunt, gff_weighted,
            label="Composition-weighted Maxwellian")
ax.semilogx(te_gaunt, gff_at_zeff, "--",
            label=r"Maxwellian at $Z_{\mathrm{eff}}$")
ax.semilogx(te_gaunt, gff_basic, "-.",
            label=r"Basic: $1.35T_e^{0.15}$")
ax.semilogx(te_gaunt, gff_zeff_dependent, ":",
            label=r"$Z_{\mathrm{eff}}$-dependent fit")
ax.set_xlabel(r"$T_e$ (eV)")
ax.set_ylabel(r"$g_{\mathrm{ff}}$")
ax.set_title(
    rf"Gaunt factors at {GAUNT_PLOT_WAVELENGTH:.0f} nm, "
    rf"$Z_{{\mathrm{{eff}}}}={zeff_gaunt:.2f}$"
)
ax.grid(which="both", alpha=0.3)
ax.legend()
plt.tight_layout()
plt.savefig("gaunt_factor_vs_te.png", dpi=150)
print("  → gaunt_factor_vs_te.png")


spec_zeff_basic = trace(ZeffBremsstrahlung(
    zeff=zeff_3d, gaunt_factor=basic_gaunt_factor, composition_weighted_gaunt=False
))
spec_zeff_dep = trace(ZeffBremsstrahlung(
    zeff=zeff_3d, gaunt_factor=zeff_dependent_gaunt_factor, composition_weighted_gaunt=False
))

diff_with_gaunt_pct = 100 * (
    spec_zeff_with_gaunt.samples - spec_builtin.samples
) / spec_builtin.samples
diff_approx_gaunt_pct = 100 * (
    spec_zeff_approx_gaunt.samples - spec_builtin.samples
) / spec_builtin.samples
diff_basic_pct = 100 * (
    spec_zeff_basic.samples - spec_builtin.samples
) / spec_builtin.samples
diff_dep_pct = 100 * (
    spec_zeff_dep.samples - spec_builtin.samples
) / spec_builtin.samples

print(f"\n  Max  |Δ| with Gaunt factor: "
      f"{np.max(np.abs(diff_with_gaunt_pct)):.2f} %")
print(f"  Mean |Δ| with Gaunt factor: "
      f"{np.mean(np.abs(diff_with_gaunt_pct)):.2f} %")
print(f"  Max  |Δ| with gff(Zeff): "
      f"{np.max(np.abs(diff_approx_gaunt_pct)):.2f} %")
print(f"  Mean |Δ| with gff(Zeff): "
      f"{np.mean(np.abs(diff_approx_gaunt_pct)):.2f} %")
print(f"  Max  |Δ| with Basic gff: "
      f"{np.max(np.abs(diff_basic_pct)):.2f} %")
print(f"  Mean |Δ| with Basic gff: "
      f"{np.mean(np.abs(diff_basic_pct)):.2f} %")
print(f"  Max  |Δ| with Zeff-dependent gff: "
      f"{np.max(np.abs(diff_dep_pct)):.2f} %")
print(f"  Mean |Δ| with Zeff-dependent gff: "
      f"{np.mean(np.abs(diff_dep_pct)):.2f} %")
print("  (composition-weighted Gaunt factor; residual is spectral-bin quadrature)")

fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(8, 8), sharex=True)
ax0.plot(spec_builtin.wavelengths, spec_builtin.samples, label="Bremsstrahlung (Σ nᵢZᵢ²)")
ax0.plot(spec_zeff_with_gaunt.wavelengths, spec_zeff_with_gaunt.samples, "--",
         label="ZeffBremsstrahlung (with weighted Gaunt factor)")
ax0.plot(spec_zeff_approx_gaunt.wavelengths,
         spec_zeff_approx_gaunt.samples, ":",
         label="ZeffBremsstrahlung ($g_{ff}(Z_{eff})$ approximation)")
ax0.plot(spec_zeff_basic.wavelengths, spec_zeff_basic.samples, "-.",
         label="ZeffBremsstrahlung (Basic $g_{ff}$)")
ax0.plot(spec_zeff_dep.wavelengths, spec_zeff_dep.samples, "-", alpha=0.5,
         label="ZeffBremsstrahlung (Zeff-dependent $g_{ff}$)")
ax0.set_ylabel("Radiance (W/m²/sr/nm)")
ax0.legend()
ax0.set_title("Built-in vs ZeffBremsstrahlung")

ax1.plot(spec_zeff_with_gaunt.wavelengths, diff_with_gaunt_pct,
         label="Composition-weighted Gaunt factor")
ax1.plot(spec_zeff_approx_gaunt.wavelengths, diff_approx_gaunt_pct,
         label="$g_{ff}(Z_{eff})$ approximation")
ax1.plot(spec_zeff_basic.wavelengths, diff_basic_pct,
         label="Basic $g_{ff}$ approximation")
ax1.plot(spec_zeff_dep.wavelengths, diff_dep_pct,
         label="Zeff-dependent $g_{ff}$ approximation")
ax1.axhline(0, color="k", lw=0.5)
ax1.set_xlabel("Wavelength (nm)")
ax1.set_ylabel("Relative diff (%)")
ax1.legend()
plt.tight_layout()
plt.savefig("validation.png", dpi=150)
print("  → validation.png")


# ─────────────────────────────────────────────────────────────────────────────
# Part 2 — Zeff scan: spectra around 523 nm
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Part 2 – Zeff scan")
print("=" * 60)

zeff_values = [1.0, 1.3, 2.0, 3.0, 4.0]
spectra = {}
for zv in zeff_values:
    sp = trace(ZeffBremsstrahlung(zeff=zv, gaunt_factor=gaunt))
    spectra[zv] = sp
    peak = sp.samples[BINS // 2]
    print(f"  Zeff={zv:.1f}  radiance at 525 nm ≈ {peak:.3e} W/m²/sr/nm")

fig, ax = plt.subplots(figsize=(8, 4))
for zv, sp in spectra.items():
    ax.plot(sp.wavelengths, sp.samples, label=f"Zeff = {zv}")
ax.axvline(523, color="gray", ls=":", lw=1, label="523 nm")
ax.set_xlabel("Wavelength (nm)"); ax.set_ylabel("Radiance (W/m²/sr/nm)")
ax.set_title("Bremsstrahlung continuum — DIII-D equilibrium, midplane ray")
ax.legend(); plt.tight_layout()
plt.savefig("zeff_scan_spectra.png", dpi=150)
print("  → zeff_scan_spectra.png")


# ─────────────────────────────────────────────────────────────────────────────
# Part 3 — TrapezoidalFilter at 523 nm, signal vs Zeff
#
# Apply the filter to the Ray spectrum directly:
#   signal = Σ_bins  spectrum[i] · filter(λ_i) · Δλ
# This is deterministic and avoids the FibreOptic pipeline accumulation issue.
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Part 3 – TrapezoidalFilter at 523 nm")
print("=" * 60)

brem_filter = TrapezoidalFilter(central_wavelength=523.0, window=10.0,
                                flat_top=6.0, name="Bremsstrahlung 523 nm")

# Trace over the filter's wavelength range with enough bins to resolve it
FILTER_BINS = 200
print(f"  Filter range: {brem_filter.min_wavelength:.1f} – {brem_filter.max_wavelength:.1f} nm "
      f"(flat-top {brem_filter.flat_top:.1f} nm, {FILTER_BINS} bins)")


def filter_signal(model):
    """Ray-trace then integrate spectrum × filter response."""
    plasma.models = [model]
    r = Ray(origin=Point3D(-3.0, 0.0, z_ax), direction=Vector3D(1, 0, 0),
            min_wavelength=brem_filter.min_wavelength,
            max_wavelength=brem_filter.max_wavelength,
            bins=FILTER_BINS)
    sp = r.trace(world)
    wvls = np.array(sp.wavelengths)
    response = np.array([brem_filter(w) for w in wvls])
    delta_wvl = (brem_filter.max_wavelength - brem_filter.min_wavelength) / FILTER_BINS
    return float(np.sum(np.array(sp.samples) * response * delta_wvl))


# Benchmark the direct calculation against Raysect's filtered pipeline. Both
# routes trace one identical sightline with the same wavelength range and bins.
BENCHMARK_RUNS = 3
benchmark_model = ZeffBremsstrahlung(zeff=1.3, gaunt_factor=gaunt)

benchmark_instrument = Polychromator(
    [brem_filter],
    min_bins_per_window=FILTER_BINS,
    name="523 nm benchmark",
)
benchmark_pipeline = benchmark_instrument.create_pipelines()[0]
benchmark_pipeline.accumulate = False
benchmark_sightline = SpectroscopicSightLine(
    origin=Point3D(-3.0, 0.0, z_ax),
    direction=Vector3D(1, 0, 0),
    pipelines=[benchmark_pipeline],
    parent=world,
    name="523 nm benchmark sightline",
)
benchmark_sightline.min_wavelength = benchmark_instrument.min_wavelength
benchmark_sightline.max_wavelength = benchmark_instrument.max_wavelength
benchmark_sightline.spectral_bins = benchmark_instrument.spectral_bins
benchmark_sightline.pixel_samples = 1
benchmark_sightline.spectral_rays = 1
benchmark_sightline.quiet = True

# Warm up caches before measuring.
direct_benchmark_signal = filter_signal(benchmark_model)
plasma.models = [benchmark_model]
benchmark_sightline.observe()
pipeline_benchmark_signal = benchmark_pipeline.value.mean

direct_times = []
pipeline_times = []
for _ in range(BENCHMARK_RUNS):
    start = perf_counter()
    direct_benchmark_signal = filter_signal(benchmark_model)
    direct_times.append(perf_counter() - start)

    plasma.models = [benchmark_model]
    start = perf_counter()
    benchmark_sightline.observe()
    pipeline_times.append(perf_counter() - start)
    pipeline_benchmark_signal = benchmark_pipeline.value.mean

direct_time = float(np.median(direct_times))
pipeline_time = float(np.median(pipeline_times))
benchmark_signal_diff = 100.0 * (
    pipeline_benchmark_signal - direct_benchmark_signal
) / direct_benchmark_signal

print("\n  Direct Ray + filter sum benchmark:")
print(f"    median of {BENCHMARK_RUNS}: {direct_time:.4f} s")
print("  SightLine + Polychromator pipeline benchmark:")
print(f"    median of {BENCHMARK_RUNS}: {pipeline_time:.4f} s")
print(f"  Pipeline/direct time ratio: {pipeline_time / direct_time:.3f}x")
print(f"  Pipeline/direct signal difference: {benchmark_signal_diff:.6f} %")


zeff_scan      = np.linspace(1.0, 5.0, 17)
filter_signals = []
for zv in zeff_scan:
    sig = filter_signal(ZeffBremsstrahlung(zeff=float(zv), gaunt_factor=gaunt))
    filter_signals.append(sig)
    print(f"  Zeff={zv:.2f}  →  {sig:.4e} W/m²/sr")

filter_signals = np.array(filter_signals)

fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(10, 4))
ax_l.plot(zeff_scan, filter_signals, "o-")
ax_l.set_xlabel("Zeff"); ax_l.set_ylabel("Filter signal (W/m²/sr)")
ax_l.set_title("523 nm TrapezoidalFilter signal vs Zeff")

ax_r.plot(zeff_scan, filter_signals / filter_signals[0], "o-", label="simulation")
ax_r.plot(zeff_scan, zeff_scan / zeff_scan[0], "--k", label="∝ Zeff (expected)")
ax_r.set_xlabel("Zeff"); ax_r.set_ylabel("Normalised signal")
ax_r.set_title("Signal ∝ Zeff (fixed ne, Te)")
ax_r.legend()
plt.tight_layout()
plt.savefig("filter_vs_zeff.png", dpi=150)
print("  → filter_vs_zeff.png")


# ─────────────────────────────────────────────────────────────────────────────
# Part 4 — Equilibrium and core profile summary
# ─────────────────────────────────────────────────────────────────────────────

print("\n" + "=" * 60)
print("Part 4 – Equilibrium and core profiles")
print("=" * 60)

# Sample the normalised poloidal flux on a regular R-Z grid.
r_min, r_max = equilibrium.r_range
z_min, z_max = equilibrium.z_range
r_grid, z_grid, psin_2d = sample2d(
    equilibrium.psi_normalised,
    (r_min, r_max, 250),
    (z_min, z_max, 250),
)

# Sample the electron profiles on the same psi grid used for Zeff.
te_1d = np.array(sample1d_points(
    profiles["electron"]["f1d_temperature"], psin_pts
))

fig, axes = plt.subplots(2, 2, figsize=(11, 8))
ax_eq, ax_te, ax_ne, ax_zeff = axes.flat

# Equilibrium geometry, including flux surfaces, LCFS, limiter and axis.
psin_max = min(1.2, float(np.nanmax(psin_2d)))
filled_levels = np.linspace(0.0, psin_max, 25)
image = ax_eq.contourf(
    r_grid, z_grid, psin_2d.T, levels=filled_levels, cmap="viridis"
)
ax_eq.contour(
    r_grid, z_grid, psin_2d.T,
    levels=np.linspace(0.1, 0.9, 9),
    colors="white", linewidths=0.5, alpha=0.8,
)
ax_eq.plot(equilibrium.lcfs_polygon[:, 0],
           equilibrium.lcfs_polygon[:, 1],
           color="tab:red", lw=1.8, label="LCFS")
if equilibrium.limiter_polygon is not None:
    ax_eq.plot(equilibrium.limiter_polygon[:, 0],
               equilibrium.limiter_polygon[:, 1],
               color="black", lw=1.2, label="Limiter")
ax_eq.plot(equilibrium.magnetic_axis.x, equilibrium.magnetic_axis.y,
           "x", color="red", ms=8, mew=2, label="Magnetic axis")
ax_eq.set_xlabel("R (m)")
ax_eq.set_ylabel("Z (m)")
ax_eq.set_title("DIII-D equilibrium")
ax_eq.set_aspect("equal")
ax_eq.legend(fontsize="small")
fig.colorbar(image, ax=ax_eq, label=r"$\psi_N$")

ax_te.plot(psin_pts, te_1d)
ax_te.set_xlabel(r"$\psi_N$")
ax_te.set_ylabel(r"$T_e$ (eV)")
ax_te.set_title("Electron temperature")

ax_ne.plot(psin_pts, ne_1d)
ax_ne.set_xlabel(r"$\psi_N$")
ax_ne.set_ylabel(r"$n_e$ (m$^{-3}$)")
ax_ne.set_title("Electron density")
ax_ne.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))

ax_zeff.plot(psin_pts, zeff_1d)
ax_zeff.set_xlabel(r"$\psi_N$")
ax_zeff.set_ylabel(r"$Z_{\mathrm{eff}}$")
ax_zeff.set_title("Effective charge")

for profile_ax in (ax_te, ax_ne, ax_zeff):
    profile_ax.set_xlim(0, 1)
    profile_ax.grid(alpha=0.3)

fig.suptitle("DIII-D equilibrium with synthetic core profiles")
plt.tight_layout()
plt.show()