"""Ready-made validation scenarios: each runs the solver and returns the measured
quantity next to its analytic reference.

They are shared by the test-suite, the experiment scripts and the Streamlit app,
so every number in the README comes from one implementation.

=====================  =====================================================
``layered_rt``         R, T of an interface / slab stack vs Fresnel / TMM
``phase_velocity``     1D phase velocity vs c and the Yee dispersion relation
``dispersion_2d``      2D phase-velocity anisotropy vs angle
``cavity``             PEC-cavity eigenfrequencies vs discrete & continuous theory
``boundary_reflection``  CPML / sponge reflection error vs a large reference run
``mie_cylinder``       TFSF plane wave on a dielectric cylinder vs the Mie series
``energy_conservation``  discrete energy invariant in a closed PEC box
=====================  =====================================================
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import optimize, signal, special

from . import analysis
from .constants import C0, ETA0
from .cpml import CPMLParams
from .geometry import cylinder, sponge
from .solver import Simulation
from .sources import GaussianPulse


def _pulse(wavelength0: float, rel_bw: float = 0.3) -> GaussianPulse:
    """Gaussian pulse at ``c / wavelength0``.  ``rel_bw = 0.3`` keeps the spectral
    content below the CPML's CFS-alpha corner (~0.05 f0) under 1e-4 of the peak;
    such near-DC waves are not absorbed by any CFS-CPML and would otherwise ring
    in a 1D domain for a long time."""
    f0 = C0 / wavelength0
    return GaussianPulse(f0, rel_bw * f0)


def run_until_decayed(
    sim: Simulation,
    tol: float = 1e-6,
    check_every: int = 50,
    min_steps: int = 0,
    max_steps: int = 200_000,
) -> Simulation:
    """Step until ``max|Ez| < tol * (running peak of max|Ez|)`` after ``min_steps``."""
    peak = 0.0
    t0 = time.perf_counter()
    while sim.n < max_steps:
        for _ in range(check_every):
            sim.step()
        m = float(np.abs(sim.Ez).max())
        peak = max(peak, m)
        if sim.n >= min_steps and peak > 0 and m < tol * peak:
            break
    sim.wall_time += time.perf_counter() - t0
    return sim


# ------------------------------------------------------------------ R and T
@dataclass
class RTResult:
    freqs: np.ndarray
    R: np.ndarray
    T: np.ndarray
    R_ref: np.ndarray
    T_ref: np.ndarray
    R_disc: np.ndarray  #: TMM with each layer's index replaced by the Yee numerical index
    dx: float
    steps: int
    wall_time: float
    meta: dict = field(default_factory=dict)

    @property
    def wavelengths(self) -> np.ndarray:
        return C0 / self.freqs

    @property
    def max_abs_err_R(self) -> float:
        return float(np.max(np.abs(self.R - self.R_ref)))

    @property
    def max_abs_err_T(self) -> float:
        return float(np.max(np.abs(self.T - self.T_ref)))

    @property
    def max_energy_err(self) -> float:
        return float(np.max(np.abs(self.R + self.T - 1)))


def layered_rt(
    layers: list[tuple[float, float]] | None = None,
    n_in: float = 1.0,
    n_out: float = 1.5,
    wavelength0: float = 1e-6,
    dx: float = 25e-9,
    ny: int = 1,
    courant: float = 0.9,
    rel_bw: float = 0.3,
    n_freqs: int = 41,
    gap_cells: int | None = None,
    nx: int | None = None,
    backend: str = "auto",
) -> RTResult:
    """Normal-incidence R and T of ``n_in | layers | n_out`` measured with flux monitors.

    ``layers`` is a list of ``(n, thickness_m)`` (empty: a single interface).
    A plane wave is launched by a line source on a y-periodic grid (``ny = 1``
    is the 1D limit).  Reflection uses the scattered field (total minus a
    reference run in a uniform ``n_in`` medium); transmission is normalised to
    the incident flux of the same reference run.  ``nx`` fixes the domain length
    (monitors and structure are then spread evenly over it).
    """
    layers = layers or []
    src = _pulse(wavelength0, rel_bw)
    fmin, fmax = src.band(0.1)
    freqs = np.linspace(max(fmin, 0.05 * src.f0), fmax, n_freqs)
    lam_min = C0 / fmax / max([n_in, n_out] + [n for n, _ in layers])
    L = 12
    cells = [max(1, int(round(d / dx))) for _, d in layers]
    gap = gap_cells or int(np.ceil(1.5 * lam_min / dx)) + 10
    if nx is not None:
        gap = (nx - 2 * (L + 10) - 1 - sum(cells)) // 3
        if gap < 10:
            raise ValueError("nx too small for this structure")
    i_src = L + 10
    i_R = i_src + gap
    i_s = i_R + gap  # first node of the structure / interface
    i_e = i_s + sum(cells)  # first node of the exit medium
    i_T = i_e + gap
    nx = nx or i_T + 10 + L + 1

    def build(eps_profile):
        sim = Simulation(
            nx,
            ny,
            dx,
            eps_r=np.repeat(eps_profile[:, None], ny, axis=1),
            boundary_x="cpml",
            boundary_y="periodic",
            courant=courant,
            cpml=CPMLParams(thickness=L),
            f_ref=src.f0,
            backend=backend,
        )
        sim.add_source(i_src, None, src)
        return sim

    eps_ref = np.full(nx, n_in**2)
    eps = eps_ref.copy()
    k = i_s
    for (n, _), c in zip(layers, cells, strict=True):
        eps[k : k + c] = n**2
        k += c
    eps[i_e:] = n_out**2
    # second-order interface treatment: average permittivity on interface nodes
    bounds = [i_s] + list(i_s + np.cumsum(cells))
    for b in bounds:
        eps[b] = 0.5 * (eps[b - 1] + eps[b + 1])

    t_wall = time.perf_counter()
    ref = build(eps_ref)
    fr_ref = ref.add_flux_x(i_R, freqs)
    ft_ref = ref.add_flux_x(i_T, freqs)
    run_until_decayed(ref, min_steps=int(3 * src.t0 / ref.dt))
    sim = build(eps)
    fr = sim.add_flux_x(i_R, freqs)
    ft = sim.add_flux_x(i_T, freqs)
    run_until_decayed(sim, tol=1e-7, min_steps=int(3 * src.t0 / sim.dt))
    wall = time.perf_counter() - t_wall

    inc_R = fr_ref.flux()
    R = -fr.flux(fr.E - fr_ref.E, fr.H - fr_ref.H) / inc_R
    # incident flux at the T plane (uniform n_in reference): equal to inc_R up to
    # round-off since the reference medium is lossless
    T = ft.flux() / ft_ref.flux()
    lam = C0 / freqs
    if layers:
        d_cells = [c * dx for c in cells]
        _, _, R_ref, T_ref = analysis.transfer_matrix(
            [n for n, _ in layers], d_cells, lam, n_in, n_out
        )
        # same stack, with the phase accumulated at the grid's numerical wavenumber
        n_num = [
            analysis.numerical_wavenumber_1d(freqs, dx, sim.dt, n) * C0 / (2 * np.pi * freqs)
            for n, _ in layers
        ]
        _, _, R_disc, _ = analysis.transfer_matrix(n_num, d_cells, lam, n_in, n_out)
    else:
        R_ref = np.full_like(freqs, analysis.fresnel_normal(n_in, n_out)[0])
        T_ref = 1 - R_ref
        R_disc = R_ref
    return RTResult(
        freqs,
        R,
        T,
        np.asarray(R_ref),
        np.asarray(T_ref),
        np.asarray(R_disc),
        dx,
        sim.n,
        wall,
        meta={
            "nx": nx,
            "ny": ny,
            "dt": sim.dt,
            "backend": sim.backend,
            "cells_per_wavelength": wavelength0 / dx,
            "courant": courant,
            "Ez_final_max": float(np.abs(sim.Ez).max()),
        },
    )


# --------------------------------------------------------------- dispersion
@dataclass
class SpeedResult:
    freqs: np.ndarray
    v_measured: np.ndarray
    v_discrete: np.ndarray
    dx: float
    dt: float

    @property
    def rel_err_vs_c(self) -> np.ndarray:
        return self.v_measured / C0 - 1

    @property
    def rel_err_vs_discrete(self) -> np.ndarray:
        return self.v_measured / self.v_discrete - 1


def phase_velocity(
    wavelength0: float = 1e-6,
    dx: float = 25e-9,
    courant: float = 0.9,
    separation: int = 200,
    n_freqs: int = 21,
    backend: str = "auto",
) -> SpeedResult:
    """1D vacuum phase velocity from the DFT phase difference between two probes."""
    src = _pulse(wavelength0)
    fmin, fmax = src.band(0.1)
    freqs = np.linspace(fmin, fmax, n_freqs)
    L = 12
    i1 = L + 40
    i2 = i1 + separation
    nx = i2 + 40 + L
    sim = Simulation(
        nx,
        1,
        dx,
        boundary_y="periodic",
        courant=courant,
        cpml=CPMLParams(thickness=L),
        f_ref=src.f0,
        backend=backend,
    )
    sim.add_source(L + 10, 0, src)
    d = sim.add_dft_region(freqs, slice(i1, i2 + 1, separation), slice(0, 1))
    run_until_decayed(sim, min_steps=int(3 * src.t0 / sim.dt))
    ph = np.unwrap(np.angle(d.Ez[:, 1, 0] / d.Ez[:, 0, 0]))
    # phase advance k * separation * dx; choose the 2 pi branch nearest the continuum value
    k0 = 2 * np.pi * freqs / C0
    ph = ph + 2 * np.pi * np.round((k0 * separation * dx - ph) / (2 * np.pi))
    k = ph / (separation * dx)
    v = 2 * np.pi * freqs / k
    v_th = analysis.numerical_phase_velocity_1d(freqs, dx, sim.dt)
    return SpeedResult(freqs, v, v_th, dx, sim.dt)


@dataclass
class Dispersion2DResult:
    angles: np.ndarray
    v_measured: np.ndarray
    v_discrete: np.ndarray
    freq: float
    dx: float
    dt: float


def dispersion_2d(
    cells_per_wavelength: float = 10.0,
    courant: float = 0.9,
    n_angles: int = 10,
    r1_wl: float = 3.0,
    r2_wl: float = 6.0,
    backend: str = "auto",
) -> Dispersion2DResult:
    """Phase velocity vs propagation angle in 2D from a point source.

    The DFT phase difference between two radii on a ray is matched to the exact
    2D Green function phase ``arg H0(k r2) - arg H0(k r1)`` to extract ``k``.
    A coarse grid (10 cells/wavelength by default) makes the anisotropy visible.
    """
    lam = 1e-6
    dx = lam / cells_per_wavelength
    f = C0 / lam
    src = GaussianPulse(f, 0.3 * f)
    r2 = int(np.ceil(r2_wl * cells_per_wavelength))
    L = 12
    half = r2 + 25
    n = 2 * half + 1 + 2 * L
    c = n // 2
    sim = Simulation(
        n, n, dx, courant=courant, cpml=CPMLParams(thickness=L), f_ref=f, backend=backend
    )
    sim.add_source(c, c, src)
    d = sim.add_dft_region([f], slice(c, n - L), slice(c, n - L))
    run_until_decayed(sim, tol=1e-5, min_steps=int(3 * src.t0 / sim.dt))
    angles = np.linspace(0, np.pi / 4, n_angles)
    r1 = r1_wl * lam
    r2m = r2_wl * lam
    from scipy.interpolate import RegularGridInterpolator

    # interpolate in cell units on a unit-normalised field (scipy's cubic spline
    # solver is not scale-invariant for ~1e-21 values on a ~1e-7 m grid)
    g = np.arange(d.Ez.shape[1], dtype=float)
    Z = d.Ez[0] / np.abs(d.Ez[0]).max()
    interp_re = RegularGridInterpolator((g, g), Z.real, method="cubic")
    interp_im = RegularGridInterpolator((g, g), Z.imag, method="cubic")

    def field(r, a):
        p = np.array([[r * np.cos(a), r * np.sin(a)]]) / dx
        return interp_re(p)[0] + 1j * interp_im(p)[0]

    v = []
    k0 = 2 * np.pi * f / C0
    for a in angles:
        dphi = np.angle(field(r2m, a) / field(r1, a))

        def mismatch(k, dphi=dphi):
            return np.angle(
                np.exp(
                    1j
                    * (
                        np.angle(special.hankel1(0, k * r2m))
                        - np.angle(special.hankel1(0, k * r1))
                        - dphi
                    )
                )
            )

        k = optimize.brentq(mismatch, 0.9 * k0, 1.1 * k0)
        v.append(2 * np.pi * f / k)
    v_th = analysis.numerical_phase_velocity_2d(f, angles, dx, dx, sim.dt)
    return Dispersion2DResult(angles, np.array(v), np.asarray(v_th), f, dx, sim.dt)


# -------------------------------------------------------------------- cavity
@dataclass
class CavityResult:
    modes: list[tuple[int, int]]
    f_measured: np.ndarray
    f_discrete: np.ndarray
    f_continuous: np.ndarray
    spectrum_f: np.ndarray
    spectrum: np.ndarray


def cavity(
    nx: int = 41,
    ny: int = 31,
    dx: float = 25e-9,
    courant: float = 0.9,
    steps: int = 20_000,
    n_modes: int = 4,
    backend: str = "auto",
) -> CavityResult:
    """Ring down a PEC box excited by a broadband pulse; refine the spectral peaks."""
    a, b = (nx - 1) * dx, (ny - 1) * dx
    sim = Simulation(
        nx, ny, dx, boundary_x="pec", boundary_y="pec", courant=courant, backend=backend
    )
    fd = analysis.cavity_modes_discrete(nx, ny, dx, dx, sim.dt, n_max=6)
    fc = analysis.cavity_modes(a, b, n_max=6)
    fmax = fd[n_modes][2]
    src = GaussianPulse(0.5 * fmax, 0.6 * fmax, delay=4)
    i, j = int(0.31 * nx), int(0.27 * ny)  # off-symmetry so every mode is excited
    sim.add_source(i, j, src)
    p = sim.add_probe(int(0.63 * nx), int(0.71 * ny))
    sim.run(steps)
    t, e = p.data
    keep = t > src.duration()
    t, e = t[keep], e[keep]
    w = signal.windows.blackmanharris(len(e))  # sidelobes < -92 dB
    nfft = 16 * len(e)
    spec = np.abs(np.fft.rfft(e * w, nfft))
    fr = np.fft.rfftfreq(nfft, sim.dt)

    def amp(f):
        return -abs(np.sum(e * w * np.exp(-2j * np.pi * f * t)))

    modes, fm, fdis, fcon = [], [], [], []
    for (m, n, f_th), (_, _, f_c) in zip(fd[:n_modes], fc[:n_modes], strict=True):
        k = np.argmin(np.abs(fr - f_th))
        win = slice(max(k - 64, 0), k + 64)
        k0 = win.start + int(np.argmax(spec[win]))
        df = fr[1] - fr[0]
        res = optimize.minimize_scalar(
            amp, bounds=(fr[k0] - df, fr[k0] + df), method="bounded", options={"xatol": 1e-9 * f_th}
        )
        modes.append((m, n))
        fm.append(res.x)
        fdis.append(f_th)
        fcon.append(f_c)
    return CavityResult(modes, np.array(fm), np.array(fdis), np.array(fcon), fr, spec)


# -------------------------------------------------- energy conservation
def energy_conservation(
    nx: int = 60, ny: int = 50, dx: float = 25e-9, steps: int = 3000, backend: str = "auto"
) -> np.ndarray:
    """Relative drift of the discrete energy invariant in a closed lossless PEC box."""
    sim = Simulation(
        nx,
        ny,
        dx,
        boundary_x="pec",
        boundary_y="pec",
        backend=backend,
        eps_r=cylinder(nx, ny, dx, 30 * dx, 25 * dx, 8 * dx, 1.0, 4.0),
    )
    X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
    sim.Ez[1:-1, 1:-1] = np.exp(-((X - 20) ** 2 + (Y - 18) ** 2) / 15.0)[1:-1, 1:-1]
    prev = sim.Ez.copy()
    sim.step()
    w = [sim.energy(prev)]
    for _ in range(steps):
        prev = sim.Ez.copy()
        sim.step()
        w.append(sim.energy(prev))
    w = np.asarray(w)
    return w / w[0] - 1


# ---------------------------------------------------- boundary reflection
@dataclass
class BoundaryResult:
    kind: str
    thickness: int
    angles_deg: np.ndarray
    rel_error_angle: np.ndarray  #: max_t |E - E_ref| / max_t |E_ref| per probe
    freqs: np.ndarray
    reflection_spectrum: np.ndarray  #: |DFT(E - E_ref)| / |DFT(E_ref)| at normal incidence
    error_vs_time: np.ndarray  #: max over probes of |E - E_ref| / global peak, per step
    steps: int
    wall_time: float


def boundary_reflection(
    kind: str = "cpml",
    thickness: int = 12,
    interior: int = 80,
    dx: float = 25e-9,
    steps: int = 700,
    cpml: CPMLParams | None = None,
    sponge_sigma: float | None = None,
    backend: str = "auto",
    wavelength0: float = 1e-6,
) -> BoundaryResult:
    """Reflection from the absorbing layer, measured against a reference run.

    A point source sits ``interior/2`` cells from the inner face of the x-high
    layer of a test domain that is three times taller than wide.  Probes on a
    line parallel to that face, two cells in front of it, see the wave reflected
    at incidence angles 0..~70 degrees (image-source geometry).  A reference run on a
    domain large enough that its own boundaries are causally invisible gives the
    reflection-free field.  Units: wavelength0 sets the pulse; dx sets the grid.
    """
    src = _pulse(wavelength0, 0.6)
    L = thickness
    nxt = interior + 2 * L  # test domain: the x-high face is the one under study,
    nyt = 3 * interior + 2 * L  # tall in y so the probe line reaches ~70 degrees
    cx, cy = nxt // 2, nyt // 2
    dt = Simulation(4, 4, dx, courant=0.9, backend="numpy").dt
    travel = int(np.ceil(steps * C0 * dt / dx)) + 5
    nxr, nyr = nxt + 2 * travel, nyt + 2 * travel  # reference: boundaries causally invisible

    d_face = nxt - L - 1 - cx  # cells from source to the inner face (x-high side)
    xs = nxt - L - 3  # probe column, two cells in front of the face
    max_off = min(cy - L - 4, int(np.tan(np.radians(72)) * (2 * d_face - (xs - cx))))
    ys = np.unique(np.linspace(cy, cy + max_off, 10).astype(int))
    angles = np.degrees(np.arctan2(ys - cy, 2 * d_face - (xs - cx)))  # image-source geometry
    freqs = np.linspace(*src.band(0.3), 25)  # where the pulse carries >= 30 % amplitude

    def make(nx, ny, kind_, shift):
        if kind_ == "sponge":
            sm = sponge_sigma if sponge_sigma is not None else 0.8 * 4 / (ETA0 * dx)
            sg, sgm = sponge(nx, ny, dx, L, sm)
            sim = Simulation(
                nx,
                ny,
                dx,
                sigma=sg,
                sigma_m=sgm,
                boundary_x="pec",
                boundary_y="pec",
                courant=0.9,
                backend=backend,
            )
        elif kind_ == "pec":
            sim = Simulation(
                nx, ny, dx, boundary_x="pec", boundary_y="pec", courant=0.9, backend=backend
            )
        else:
            sim = Simulation(
                nx,
                ny,
                dx,
                courant=0.9,
                cpml=cpml or CPMLParams(thickness=L),
                f_ref=src.f0,
                backend=backend,
            )
        sim.add_source(cx + shift, cy + shift, src)
        for y in ys:
            sim.add_probe(xs + shift, y + shift)
        return sim

    t0 = time.perf_counter()
    test = make(nxt, nyt, kind, 0).run(steps)
    ref = make(nxr, nyr, "pec", travel).run(steps)
    wall = time.perf_counter() - t0
    E = np.array([p.data[1] for p in test.probes])
    Er = np.array([p.data[1] for p in ref.probes])
    peak = np.abs(Er).max()
    rel = np.abs(E - Er).max(axis=1) / np.abs(Er).max(axis=1)
    t = test.probes[0].data[0]
    ph = np.exp(2j * np.pi * freqs[:, None] * t[None, :])
    spec = np.abs(ph @ (E[0] - Er[0])) / np.abs(ph @ Er[0])
    err_t = np.abs(E - Er).max(axis=0) / peak
    return BoundaryResult(kind, L, angles, rel, freqs, spec, err_t, steps, wall)


# ------------------------------------------------------------------- Mie
@dataclass
class MieResult:
    x: np.ndarray
    y: np.ndarray
    E_fdtd: np.ndarray  #: total-field phasor normalised to the incident field at the centre
    E_mie: np.ndarray
    mask: np.ndarray  #: nodes used for the error (total-field region, outside 1 cell of the rim)
    radius: float
    n_cyl: float
    wavelength: float
    dx: float
    rel_l2: float
    wall_time: float
    steps: int


def mie_cylinder(
    radius: float = 0.5e-6,
    n_cyl: float = 1.5,
    wavelength: float = 1e-6,
    dx: float = 25e-9,
    box_wl: float = 1.2,
    backend: str = "auto",
    supersample: int = 8,
) -> MieResult:
    """Plane wave (TFSF) on a dielectric cylinder; compare the field map with Mie theory."""
    f = C0 / wavelength
    src = GaussianPulse(f, 0.3 * f)
    L = 12
    pad = int(np.ceil(box_wl * wavelength / dx))
    r_cells = int(np.ceil(radius / dx))
    half = r_cells + pad
    gap = 8
    n = 2 * (half + gap) + 1 + 2 * L
    c = n // 2
    eps = cylinder(n, n, dx, c * dx, c * dx, radius, 1.0, n_cyl**2, supersample=supersample)
    sim = Simulation(
        n, n, dx, eps_r=eps, courant=0.9, cpml=CPMLParams(thickness=L), f_ref=f, backend=backend
    )
    i0, i1 = c - half, c + half
    sim.set_tfsf(i0, i1, i0, i1, src)
    d = sim.add_dft_region([f], slice(i0 + 1, i1), slice(i0 + 1, i1))
    inc = sim.tfsf.aux.add_dft_region(
        [f], slice(c + sim.tfsf.offset, c + sim.tfsf.offset + 1), slice(0, 1)
    )
    t0 = time.perf_counter()
    run_until_decayed(sim, tol=1e-6, min_steps=int(3 * src.t0 / sim.dt))
    wall = time.perf_counter() - t0
    E = d.Ez[0] / inc.Ez[0, 0, 0]
    g = (np.arange(i0 + 1, i1) - c) * dx
    X, Y = np.meshgrid(g, g, indexing="ij")
    Em = analysis.mie_field_tm(X, Y, n_cyl, 2 * np.pi / wavelength, radius)
    rho = np.hypot(X, Y)
    mask = np.abs(rho - radius) > 1.5 * dx
    rel = float(np.linalg.norm((E - Em)[mask]) / np.linalg.norm(Em[mask]))
    return MieResult(g, g, E, Em, mask, radius, n_cyl, wavelength, dx, rel, wall, sim.n)


# --------------------------------------------------------------- TFSF leakage
def tfsf_leakage(
    n: int = 160, margin: int = 30, steps: int = 1200, dx: float = 25e-9, backend: str = "auto"
) -> dict:
    """Peak |Ez| in the scattered-field region of an *empty* TFSF box, relative to
    the peak incident field (ideal: 0, limited by round-off)."""
    src = _pulse(1e-6, 0.5)
    sim = Simulation(
        n, n, dx, courant=0.9, cpml=CPMLParams(thickness=12), f_ref=src.f0, backend=backend
    )
    i0, i1 = margin, n - 1 - margin
    sim.set_tfsf(i0, i1, i0, i1, src)
    inside = (slice(i0 + 2, i1 - 1), slice(i0 + 2, i1 - 1))
    peak_in = peak_out = 0.0
    mask = np.ones((n, n), bool)
    mask[i0 - 1 : i1 + 2, i0 - 1 : i1 + 2] = False
    mask[:13, :] = mask[-13:, :] = mask[:, :13] = mask[:, -13:] = False
    for _ in range(steps):
        sim.step()
        peak_in = max(peak_in, float(np.abs(sim.Ez[inside]).max()))
        peak_out = max(peak_out, float(np.abs(sim.Ez[mask]).max()))
    return {
        "peak_total": peak_in,
        "peak_scattered": peak_out,
        "leakage": peak_out / peak_in,
        "steps": steps,
    }


# ------------------------------------------------------------ backend parity
def backend_parity(nx: int = 120, ny: int = 90, steps: int = 300) -> float:
    """Max relative difference between the NumPy and C++ back ends on a scene with
    CPML, TFSF, a lossy cylinder, magnetic loss and a point source."""
    from .solver import HAVE_CPP

    if not HAVE_CPP:
        return float("nan")
    dx = 25e-9
    src = _pulse(1e-6, 0.5)
    out = []
    for be in ("numpy", "cpp"):
        eps = cylinder(nx, ny, dx, 60 * dx, 45 * dx, 0.4e-6, 1.0, 2.25)
        sig = np.where(eps > 1.5, 1e4, 0.0)
        sgm = np.zeros((nx, ny))
        sgm[70:80, 20:30] = 50.0
        sim = Simulation(nx, ny, dx, eps_r=eps, sigma=sig, sigma_m=sgm, backend=be, f_ref=src.f0)
        sim.set_tfsf(20, nx - 21, 20, ny - 21, src)
        sim.add_source(30, 30, src)
        sim.run(steps)
        out.append(np.concatenate([sim.Ez.ravel(), sim.Hx.ravel() * 377, sim.Hy.ravel() * 377]))
    return float(np.abs(out[0] - out[1]).max() / np.abs(out[0]).max())
