"""Field monitors: time-series probes, running DFTs and Poynting flux.

Phasor convention: ``F(w) = sum_n F(t_n) exp(+i w t_n) dt``, consistent with a
time dependence ``exp(-i w t)``.  E is sampled at ``t = n dt`` and H at
``t = (n + 1/2) dt``; each DFT uses its own sample times, so the half-step
stagger is handled exactly.
"""

from __future__ import annotations

import numpy as np


class Probe:
    """Records Ez at node ``(i, j)`` after every E update."""

    def __init__(self, i: int, j: int = 0, name: str = "probe"):
        self.i, self.j, self.name = int(i), int(j), name
        self.t: list[float] = []
        self.values: list[float] = []

    def record(self, sim, t_e: float) -> None:
        self.t.append(t_e)
        self.values.append(float(sim.Ez[self.i, self.j]))

    @property
    def data(self) -> tuple[np.ndarray, np.ndarray]:
        return np.asarray(self.t), np.asarray(self.values)


class DFTRegion:
    """Running DFT of Ez over a rectangular node region at chosen frequencies."""

    def __init__(
        self, freqs, i_slice: slice = slice(None), j_slice: slice = slice(None), name: str = "dft"
    ):
        self.freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        self.i_slice, self.j_slice, self.name = i_slice, j_slice, name
        self.Ez: np.ndarray | None = None

    def record_e(self, sim, t_e: float) -> None:
        field = sim.Ez[self.i_slice, self.j_slice]
        ph = np.exp(1j * 2 * np.pi * self.freqs * t_e) * sim.dt
        if self.Ez is None:
            self.Ez = np.zeros((len(self.freqs),) + field.shape, dtype=complex)
        self.Ez += ph[:, None, None] * field[None, :, :]


class FluxX:
    """Poynting flux through the plane ``x = i dx`` (over a j-range).

    Ez is taken at E-node ``i``; Hy is the average of the H-nodes ``i - 1/2``
    and ``i + 1/2``.  The time-averaged x-flux per unit length in z is
    ``S_x(w) = sum_j 1/2 Re[-Ez(w) conj(Hy(w))] dy``.
    """

    def __init__(self, i: int, freqs, j_slice: slice = slice(None), name: str = "flux"):
        self.i = int(i)
        self.freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
        self.j_slice, self.name = j_slice, name
        self.E: np.ndarray | None = None
        self.H: np.ndarray | None = None
        self.dy = 1.0

    def record_e(self, sim, t_e: float) -> None:
        e = sim.Ez[self.i, self.j_slice]
        ph = np.exp(1j * 2 * np.pi * self.freqs * t_e) * sim.dt
        if self.E is None:
            self.E = np.zeros((len(self.freqs), e.size), dtype=complex)
            self.dy = sim.dy
        self.E += ph[:, None] * e[None, :]

    def record_h(self, sim, t_h: float) -> None:
        h = 0.5 * (sim.Hy[self.i - 1, self.j_slice] + sim.Hy[self.i, self.j_slice])
        ph = np.exp(1j * 2 * np.pi * self.freqs * t_h) * sim.dt
        if self.H is None:
            self.H = np.zeros((len(self.freqs), h.size), dtype=complex)
        self.H += ph[:, None] * h[None, :]

    def flux(self, E: np.ndarray | None = None, H: np.ndarray | None = None) -> np.ndarray:
        """Flux spectrum; pass ``E``, ``H`` to evaluate e.g. a difference field."""
        E = self.E if E is None else E
        H = self.H if H is None else H
        return np.sum(0.5 * np.real(-E * np.conj(H)), axis=1) * self.dy
