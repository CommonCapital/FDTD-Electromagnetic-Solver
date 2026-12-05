"""2D TMz FDTD engine (Ez, Hx, Hy) on a Yee grid; 1D is ``ny = 1`` with periodic y.

Model: linear, isotropic, non-dispersive media with relative permittivity
``eps_r``, electric conductivity ``sigma`` [S/m] and (for sponge layers only)
magnetic conductivity ``sigma_m`` [ohm/m]; ``mu = mu0`` everywhere.

Boundaries per axis: ``"pec"`` (tangential E = 0), ``"cpml"`` (absorbing,
backed by PEC), ``"periodic"`` (y only).

Example
-------
>>> sim = Simulation(nx=400, ny=1, dx=25e-9, boundary_x="cpml", boundary_y="periodic")
>>> sim.add_source(60, 0, GaussianPulse(f0=3e14, fwidth=1.5e14))
>>> sim.run(2000)
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import kernels as pykernels
from .constants import C0, EPS0, MU0
from .cpml import AxisCoefficients, CPMLParams, axis_coefficients, none_coefficients
from .monitors import DFTRegion, FluxX, Probe

try:  # compiled backend (optional)
    from . import _core  # type: ignore[attr-defined]

    HAVE_CPP = True
except ImportError:  # pragma: no cover - exercised only without a compiler
    _core = None
    HAVE_CPP = False


def courant_dt(dx: float, dy: float | None, courant: float, v_max: float = C0) -> float:
    """``dt = S / (v_max sqrt(1/dx^2 + 1/dy^2))``; 1D (``dy=None``): ``S dx / v_max``."""
    if dy is None:
        return courant * dx / v_max
    return courant / (v_max * np.sqrt(1 / dx**2 + 1 / dy**2))


@dataclass
class _Source:
    i: int
    j: int | slice
    waveform: Callable[[float], float]


class Simulation:
    """A 2D TMz (or 1D) FDTD simulation.

    Parameters
    ----------
    nx, ny : int
        Number of Ez nodes along x and y (``ny = 1`` with periodic y gives 1D).
    dx, dy : float
        Cell sizes [m]; ``dy`` defaults to ``dx``.
    eps_r, sigma, sigma_m : float or array of shape ``(nx, ny)``
        Material at Ez nodes.  ``sigma_m`` is averaged onto H nodes.
    boundary_x, boundary_y : str
        ``"pec"``, ``"cpml"`` or (y only) ``"periodic"``.
    courant : float
        Courant number S (stability needs S <= 1 in this normalisation).
    cpml : CPMLParams
        CPML grading; ``f_ref`` sets the alpha scale (defaults to c / (20 dx)).
    backend : ``"auto"``, ``"numpy"`` or ``"cpp"``.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        dx: float,
        dy: float | None = None,
        eps_r: float | np.ndarray = 1.0,
        sigma: float | np.ndarray = 0.0,
        sigma_m: float | np.ndarray = 0.0,
        boundary_x: str = "cpml",
        boundary_y: str = "cpml",
        courant: float = 0.9,
        cpml: CPMLParams | None = None,
        f_ref: float | None = None,
        backend: str = "auto",
    ):
        if boundary_x not in ("pec", "cpml"):
            raise ValueError("boundary_x must be 'pec' or 'cpml'")
        if boundary_y not in ("pec", "cpml", "periodic"):
            raise ValueError("boundary_y must be 'pec', 'cpml' or 'periodic'")
        if ny == 1 and boundary_y != "periodic":
            raise ValueError("ny = 1 (1D) requires boundary_y='periodic'")
        if courant <= 0 or courant > 1:
            raise ValueError("courant must be in (0, 1]")
        self.nx, self.ny = int(nx), int(ny)
        self.dx = float(dx)
        self.dy = float(dx if dy is None else dy)
        self.periodic_y = boundary_y == "periodic"
        self.one_d = self.ny == 1
        self.courant = courant
        self.boundary_x, self.boundary_y = boundary_x, boundary_y

        self.eps_r = np.broadcast_to(np.asarray(eps_r, float), (nx, ny)).copy()
        self.sigma = np.broadcast_to(np.asarray(sigma, float), (nx, ny)).copy()
        self.sigma_m = np.broadcast_to(np.asarray(sigma_m, float), (nx, ny)).copy()
        if np.any(self.eps_r < 1):
            raise ValueError("eps_r must be >= 1 (dispersive or metallic media are not supported)")
        self.dt = courant_dt(self.dx, None if self.one_d else self.dy, courant)

        self.cpml = cpml or CPMLParams()
        self.f_ref = f_ref or C0 / (20 * self.dx)
        self._setup_coefficients()

        nyh = self.ny if self.periodic_y else self.ny - 1
        self.Ez = np.zeros((nx, ny))
        self.Hx = np.zeros((nx, nyh))
        self.Hy = np.zeros((nx - 1, ny))
        self.psi_hx_y = np.zeros_like(self.Hx)
        self.psi_hy_x = np.zeros_like(self.Hy)
        self.psi_ez_x = np.zeros_like(self.Ez)
        self.psi_ez_y = np.zeros_like(self.Ez)

        self.n = 0
        self.sources: list[_Source] = []
        self.probes: list[Probe] = []
        self.dft_regions: list[DFTRegion] = []
        self.fluxes: list[FluxX] = []
        self.tfsf = None
        self.set_backend(backend)
        self.wall_time = 0.0

    # ------------------------------------------------------------ setup
    def _setup_coefficients(self) -> None:
        dt = self.dt
        eps = EPS0 * self.eps_r
        loss = self.sigma * dt / (2 * eps)
        self.Ca = (1 - loss) / (1 + loss)
        self.Cb = (dt / eps) / (1 + loss)
        # magnetic loss averaged onto H nodes
        nyh = self.ny if self.periodic_y else self.ny - 1
        sm = self.sigma_m
        smx = (
            0.5 * (sm + np.roll(sm, -1, axis=1))[:, :nyh]
            if self.periodic_y
            else 0.5 * (sm[:, 1:] + sm[:, :-1])
        )
        smy = 0.5 * (sm[1:, :] + sm[:-1, :])
        lx, ly = smx * dt / (2 * MU0), smy * dt / (2 * MU0)
        self.Da_x, self.Db_x = (1 - lx) / (1 + lx), (dt / MU0) / (1 + lx)
        self.Da_y, self.Db_y = (1 - ly) / (1 + ly), (dt / MU0) / (1 + ly)

        p, fr = self.cpml, self.f_ref
        self.cx: AxisCoefficients = (
            axis_coefficients(self.nx, self.dx, dt, True, True, p, fr)
            if self.boundary_x == "cpml"
            else none_coefficients(self.nx, self.nx - 1)
        )
        if self.boundary_y == "cpml":
            self.cy = axis_coefficients(self.ny, self.dy, dt, True, True, p, fr)
        else:
            self.cy = none_coefficients(self.ny, self.ny if self.periodic_y else self.ny - 1)

    def set_backend(self, backend: str) -> None:
        """Select ``"numpy"`` or ``"cpp"`` (``"auto"`` prefers C++ when built)."""
        if backend == "auto":
            backend = "cpp" if HAVE_CPP else "numpy"
        if backend == "cpp" and not HAVE_CPP:
            raise RuntimeError("C++ backend not built; install with a C++17 compiler")
        if backend not in ("numpy", "cpp"):
            raise ValueError("backend must be 'auto', 'numpy' or 'cpp'")
        self.backend = backend
        k = _core if backend == "cpp" else pykernels
        self._update_h, self._update_e = k.update_h, k.update_e

    @property
    def interior(self) -> tuple[slice, slice]:
        """Node slices excluding CPML layers."""
        L = self.cpml.thickness
        sx = slice(L, self.nx - L) if self.boundary_x == "cpml" else slice(None)
        sy = slice(L, self.ny - L) if self.boundary_y == "cpml" else slice(None)
        return sx, sy

    @property
    def time(self) -> float:
        """Time of the current E field [s]."""
        return self.n * self.dt

    def x(self) -> np.ndarray:
        return np.arange(self.nx) * self.dx

    def y(self) -> np.ndarray:
        return np.arange(self.ny) * self.dy

    # ----------------------------------------------------------- objects
    def add_source(self, i: int, j: int | slice | None, waveform: Callable[[float], float]) -> None:
        """Soft current-density source ``Jz(t)`` [A/m^2] at Ez node ``(i, j)``.

        ``j=None`` drives the whole column ``x = i dx`` (a line source; with
        periodic y it launches a pair of plane waves travelling along +-x); a
        ``slice`` drives part of the column.
        """
        jj: int | slice = slice(None) if j is None else j if isinstance(j, slice) else int(j)
        self.sources.append(_Source(int(i), jj, waveform))

    def add_probe(self, i: int, j: int = 0, name: str = "probe") -> Probe:
        p = Probe(i, j, name)
        self.probes.append(p)
        return p

    def add_dft_region(
        self, freqs, i_slice=slice(None), j_slice=slice(None), name: str = "dft"
    ) -> DFTRegion:
        d = DFTRegion(freqs, i_slice, j_slice, name)
        self.dft_regions.append(d)
        return d

    def add_flux_x(self, i: int, freqs, j_slice=slice(None), name: str = "flux") -> FluxX:
        if not 1 <= i <= self.nx - 2:
            raise ValueError("flux plane must be an interior E node")
        f = FluxX(i, freqs, j_slice, name)
        self.fluxes.append(f)
        return f

    def set_tfsf(
        self, i0: int, i1: int, j0: int, j1: int, waveform, margin: int = 40, eps_bg: float = 1.0
    ) -> None:
        """Total-field/scattered-field box for a plane wave travelling along +x.

        The incident field (Ez, Hy) comes from an auxiliary 1D grid with the same
        dx and dt, so its numerical dispersion matches the main grid exactly.
        ``[i0, i1] x [j0, j1]`` (Ez node indices, inclusive) is the total-field
        region.  With periodic y use ``j0 = 0, j1 = ny - 1`` (no y faces).
        """
        from .tfsf import TFSF

        self.tfsf = TFSF(self, i0, i1, j0, j1, waveform, margin, eps_bg)

    # -------------------------------------------------------------- run
    def _advance_h(self) -> None:
        self._update_h(
            self.Ez,
            self.Hx,
            self.Hy,
            self.Da_x,
            self.Db_x,
            self.Da_y,
            self.Db_y,
            self.psi_hx_y,
            self.psi_hy_x,
            self.cy.b_h,
            self.cy.c_h,
            self.cy.kappa_h,
            self.cx.b_h,
            self.cx.c_h,
            self.cx.kappa_h,
            1.0 / self.dx,
            1.0 / self.dy,
            self.periodic_y,
        )

    def _advance_e(self) -> None:
        self._update_e(
            self.Ez,
            self.Hx,
            self.Hy,
            self.Ca,
            self.Cb,
            self.psi_ez_x,
            self.psi_ez_y,
            self.cx.b_e,
            self.cx.c_e,
            self.cx.kappa_e,
            self.cy.b_e,
            self.cy.c_e,
            self.cy.kappa_e,
            1.0 / self.dx,
            1.0 / self.dy,
            self.periodic_y,
        )
        # soft current source: dEz/dt = ... - Jz/eps, evaluated at t = (n + 1/2) dt
        t_h = (self.n + 0.5) * self.dt
        for s in self.sources:
            self.Ez[s.i, s.j] -= self.Cb[s.i, s.j] * s.waveform(t_h)

    def _finish_step(self) -> None:
        self.n += 1
        t_e = self.time
        for p in self.probes:
            p.record(self, t_e)
        for d in self.dft_regions:
            d.record_e(self, t_e)
        for f in self.fluxes:
            f.record_e(self, t_e)

    def step(self) -> None:
        """Advance the fields by one time step (H to n+1/2, then E to n+1)."""
        t_h = (self.n + 0.5) * self.dt
        self._advance_h()
        if self.tfsf is not None:
            self.tfsf.correct_h()
        for f in self.fluxes:
            f.record_h(self, t_h)
        self._advance_e()
        if self.tfsf is not None:
            self.tfsf.correct_e()
        self._finish_step()

    def run(
        self, steps: int, callback: Callable[[Simulation], None] | None = None, every: int = 1
    ) -> Simulation:
        """Run ``steps`` time steps; call ``callback(sim)`` every ``every`` steps."""
        t0 = time.perf_counter()
        for k in range(int(steps)):
            self.step()
            if callback is not None and (k + 1) % every == 0:
                callback(self)
        self.wall_time += time.perf_counter() - t0
        return self

    def run_until(self, t_end: float, **kw) -> Simulation:
        """Run until the E-field time reaches ``t_end`` [s]."""
        return self.run(max(0, int(np.ceil((t_end - self.time) / self.dt))), **kw)

    # ---------------------------------------------------------- diagnostics
    def energy(self, Ez_prev: np.ndarray | None = None) -> float:
        """Electromagnetic energy per unit length in z [J/m].

        With ``Ez_prev = E^{n-1}`` (the field before the last step) this is the
        discrete invariant ``1/2 sum eps E^{n-1} E^n + 1/2 sum mu |H^{n-1/2}|^2``
        that the leapfrog scheme conserves exactly in a closed lossless (PEC)
        domain.  Without it, the plain (non-conserved, O(dt^2)-oscillating)
        sum of squares is returned.
        """
        a = self.dx * self.dy
        e_old = self.Ez if Ez_prev is None else Ez_prev
        we = 0.5 * np.sum(EPS0 * self.eps_r * self.Ez * e_old) * a
        wh = 0.5 * MU0 * (np.sum(self.Hx**2) + np.sum(self.Hy**2)) * a
        return float(we + wh)

    def cell_updates_per_second(self) -> float:
        return self.nx * self.ny * self.n / self.wall_time if self.wall_time else float("nan")
