"""Total-field / scattered-field (TFSF) plane-wave injection along +x.

The incident wave (Ez, Hy) is computed on an auxiliary 1D FDTD grid that uses
the same ``dx`` and ``dt`` as the main grid; for propagation along x its
numerical dispersion is identical, so an empty TFSF box leaks (ideally) nothing.
Corrections follow Taflove & Hagness, ch. 5.  Main-grid index ``i`` maps to
auxiliary index ``i + offset``.

Order inside one main step (implemented by the caller ``Simulation.step``):
main H update -> :meth:`correct_h` (uses Ez_inc^n, then advances the auxiliary H)
-> main E update -> :meth:`correct_e` (uses Hy_inc^{n+1/2}, then advances the
auxiliary E).
"""

from __future__ import annotations

from .constants import C0
from .cpml import CPMLParams


class TFSF:
    def __init__(
        self,
        sim,
        i0: int,
        i1: int,
        j0: int,
        j1: int,
        waveform,
        margin: int = 40,
        eps_bg: float = 1.0,
    ):
        from .solver import Simulation

        if not (1 <= i0 < i1 <= sim.nx - 2):
            raise ValueError("TFSF x-range must be inside the grid")
        if not sim.periodic_y and not (1 <= j0 <= j1 <= sim.ny - 2):
            raise ValueError("TFSF y-range must be inside the grid")
        self.sim = sim
        self.i0, self.i1, self.j0, self.j1 = i0, i1, j0, j1
        self.y_faces = not (sim.periodic_y and j0 == 0 and j1 == sim.ny - 1)
        L = 12
        self.offset = L + margin
        n_aux = sim.nx + 2 * self.offset
        self.aux = Simulation(
            n_aux,
            1,
            sim.dx,
            eps_r=eps_bg,
            boundary_x="cpml",
            boundary_y="periodic",
            courant=min(1.0, sim.dt * C0 / sim.dx),
            cpml=CPMLParams(thickness=L),
            f_ref=sim.f_ref,
            backend="numpy",
        )
        self.aux.dt = sim.dt  # bit-identical time step
        self.aux._setup_coefficients()
        self.aux.add_source(L + margin // 2, 0, waveform)

    def incident_probe(self, i: int, name: str = "incident"):
        """Probe recording the incident Ez at main-grid index ``i``."""
        return self.aux.add_probe(i + self.offset, 0, name)

    def correct_h(self) -> None:
        s, a, o = self.sim, self.aux, self.offset
        i0, i1, j0, j1 = self.i0, self.i1, self.j0, self.j1
        js = slice(j0, j1 + 1)
        dbx = 1.0 / s.dx
        # x faces: Hy just outside the box uses one total and one scattered Ez
        s.Hy[i0 - 1, js] -= s.Db_y[i0 - 1, js] * a.Ez[i0 + o, 0] * dbx
        s.Hy[i1, js] += s.Db_y[i1, js] * a.Ez[i1 + o, 0] * dbx
        if self.y_faces:
            inc = a.Ez[i0 + o : i1 + o + 1, 0]
            dby = 1.0 / s.dy
            s.Hx[i0 : i1 + 1, j0 - 1] += s.Db_x[i0 : i1 + 1, j0 - 1] * inc * dby
            s.Hx[i0 : i1 + 1, j1] -= s.Db_x[i0 : i1 + 1, j1] * inc * dby
        a._advance_h()  # auxiliary H: n-1/2 -> n+1/2

    def correct_e(self) -> None:
        s, a, o = self.sim, self.aux, self.offset
        i0, i1 = self.i0, self.i1
        js = slice(self.j0, self.j1 + 1)
        s.Ez[i0, js] -= s.Cb[i0, js] * a.Hy[i0 - 1 + o, 0] / s.dx
        s.Ez[i1, js] += s.Cb[i1, js] * a.Hy[i1 + o, 0] / s.dx
        a._advance_e()  # auxiliary E: n -> n+1
        a._finish_step()
