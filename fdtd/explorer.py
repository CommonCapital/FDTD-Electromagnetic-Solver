"""Back end of the interactive sandbox in the Streamlit app.

A *scene* is a flat parameter dictionary (see :data:`DEFAULTS`); :func:`simulate`
builds the grid, materials and sources, runs the solver, and returns snapshots,
a steady-state amplitude map (running DFT at the centre frequency) and a probe
trace.  Kept free of Streamlit so it can be unit-tested.
"""

from __future__ import annotations

import io
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .constants import C0, ETA0
from .cpml import CPMLParams
from .geometry import cylinder, sponge
from .solver import Simulation, courant_dt
from .sources import GaussianPulse

PRESETS: dict[str, dict] = {
    "Plane wave on a dielectric cylinder (TFSF)": {
        "scene": "cylinder",
        "radius_wl": 0.6,
        "n_obj": 1.5,
        "width_wl": 6.0,
        "height_wl": 6.0,
    },
    "Point source in free space": {
        "scene": "point",
        "width_wl": 6.0,
        "height_wl": 6.0,
    },
    "Double slit in a conducting screen": {
        "scene": "double_slit",
        "slit_width_wl": 0.6,
        "slit_sep_wl": 2.0,
        "width_wl": 8.0,
        "height_wl": 8.0,
    },
    "Dielectric slab waveguide": {
        "scene": "waveguide",
        "core_wl": 0.6,
        "n_obj": 2.0,
        "width_wl": 10.0,
        "height_wl": 4.0,
    },
    "Plane wave onto a glass interface": {
        "scene": "interface",
        "n_obj": 1.5,
        "width_wl": 8.0,
        "height_wl": 3.0,
    },
}

DEFAULTS: dict = {
    "scene": "cylinder",
    "wavelength_nm": 1000.0,
    "cells_per_wl": 20,
    "width_wl": 6.0,
    "height_wl": 6.0,
    "boundary": "cpml",
    "cpml_cells": 12,
    "courant": 0.9,
    "duration_periods": 30.0,
    "pulse": "cw",
    "n_obj": 1.5,
    "radius_wl": 0.6,
    "slit_width_wl": 0.6,
    "slit_sep_wl": 2.0,
    "core_wl": 0.6,
    "frames": 30,
    "backend": "auto",
}

MAX_CELLS = 400_000
MAX_STEPS = 20_000
SCENES = ("cylinder", "point", "double_slit", "waveguide", "interface")
BOUNDARIES = ("cpml", "sponge", "pec")


def preset_params(name: str) -> dict:
    p = dict(DEFAULTS)
    p.update(PRESETS[name])
    return p


def grid_size(p: dict) -> tuple[int, int, float]:
    """``(nx, ny, dx)`` including the absorbing layers."""
    dx = p["wavelength_nm"] * 1e-9 / p["cells_per_wl"]
    pad = 2 * p["cpml_cells"] if p["boundary"] != "pec" else 2
    nx = int(round(p["width_wl"] * p["cells_per_wl"])) + pad
    ny = int(round(p["height_wl"] * p["cells_per_wl"])) + pad
    return nx, ny, dx


def validate_params(p: dict) -> list[str]:
    """Human-readable problems with a parameter set (empty list = OK)."""
    errs = []
    if p["scene"] not in SCENES:
        errs.append(f"unknown scene {p['scene']!r}")
    if p["boundary"] not in BOUNDARIES:
        errs.append(f"unknown boundary {p['boundary']!r}")
    if not 8 <= p["cells_per_wl"] <= 80:
        errs.append("cells per wavelength must be between 8 and 80")
    if not 0.1 <= p["courant"] <= 1.0:
        errs.append("Courant number must be in [0.1, 1]")
    if p["n_obj"] < 1:
        errs.append("refractive index must be >= 1 (no metals / plasmas in this model)")
    nx, ny, _ = grid_size(p)
    if nx * ny > MAX_CELLS:
        errs.append(f"grid {nx} x {ny} exceeds the sandbox limit of {MAX_CELLS:,} cells")
    if min(nx, ny) < 2 * p["cpml_cells"] + 20:
        errs.append("domain too small for the absorbing layers")
    if steps_for(p) > MAX_STEPS:
        errs.append(f"run would need {steps_for(p):,} steps (limit {MAX_STEPS:,})")
    if p["scene"] == "cylinder" and p["radius_wl"] * 2 > min(p["width_wl"], p["height_wl"]) - 1.5:
        errs.append("cylinder does not fit inside the TFSF box")
    return errs


def steps_for(p: dict) -> int:
    _, _, dx = grid_size(p)
    dt = courant_dt(dx, dx, p["courant"])
    return int(np.ceil(p["duration_periods"] * p["wavelength_nm"] * 1e-9 / C0 / dt))


@dataclass
class SandboxResult:
    frames: np.ndarray  #: (n_frames, nx, ny) float32 snapshots of Ez
    times_fs: np.ndarray
    eps_r: np.ndarray
    sigma: np.ndarray
    amplitude: np.ndarray  #: |Ez(f0)| from a running DFT (steady-state pattern)
    probe_t_fs: np.ndarray
    probe_ez: np.ndarray
    dx: float
    nx: int
    ny: int
    steps: int
    wall_time: float
    mcups: float
    backend: str
    pml: int
    tfsf_box: tuple[int, int, int, int] | None = None  #: (i0, i1, j0, j1) total-field nodes

    @property
    def extent_um(self) -> list[float]:
        return [0, self.nx * self.dx * 1e6, 0, self.ny * self.dx * 1e6]


def _waveform(p: dict):
    f0 = C0 / (p["wavelength_nm"] * 1e-9)
    if p["pulse"] == "pulse":
        return GaussianPulse(f0, 0.3 * f0)
    # smoothly switched-on sinusoid (ramp = 3 periods)
    from .sources import ContinuousWave

    return ContinuousWave(f0, ramp_periods=3.0)


def build(p: dict) -> tuple[Simulation, tuple[int, int]]:
    """Construct the simulation for a scene; returns it and the probe position."""
    errs = validate_params(p)
    if errs:
        raise ValueError("; ".join(errs))
    nx, ny, dx = grid_size(p)
    cpw = p["cells_per_wl"]
    L = p["cpml_cells"] if p["boundary"] != "pec" else 0
    eps = np.ones((nx, ny))
    sigma = np.zeros((nx, ny))
    sigma_m = np.zeros((nx, ny))
    cx, cy = nx // 2, ny // 2
    n2 = p["n_obj"] ** 2
    scene = p["scene"]
    lam = p["wavelength_nm"] * 1e-9
    if scene == "cylinder":
        eps = cylinder(nx, ny, dx, cx * dx, cy * dx, p["radius_wl"] * lam, 1.0, n2)
    elif scene == "double_slit":
        xs = L + int(1.5 * cpw)
        wall = slice(xs, xs + max(2, cpw // 5))
        sigma[wall, :] = 1e8  # good conductor (Ca -> -1): a lossy metallic screen
        half_sep = int(round(p["slit_sep_wl"] * cpw / 2))
        hw = max(1, int(round(p["slit_width_wl"] * cpw / 2)))
        for c in (cy - half_sep, cy + half_sep):
            sigma[wall, c - hw : c + hw + 1] = 0.0
    elif scene == "waveguide":
        hw = max(1, int(round(p["core_wl"] * cpw / 2)))
        eps[:, cy - hw : cy + hw + 1] = n2
    elif scene == "interface":
        eps[cx:, :] = n2
        eps[cx, :] = 0.5 * (1 + n2)
    if p["boundary"] == "sponge":
        sg, sgm = sponge(
            nx, ny, dx, L, 0.8 * 4 / (ETA0 * dx), eps_r=eps, x_only=scene == "interface"
        )
        sigma, sigma_m = sigma + sg, sgm
    bnd = "cpml" if p["boundary"] == "cpml" else "pec"
    # the interface scene is a true plane-wave problem: periodic in y
    bnd_y = "periodic" if scene == "interface" else bnd
    f0 = C0 / lam
    sim = Simulation(
        nx,
        ny,
        dx,
        eps_r=eps,
        sigma=sigma,
        sigma_m=sigma_m,
        boundary_x=bnd,
        boundary_y=bnd_y,
        courant=p["courant"],
        cpml=CPMLParams(thickness=max(L, 1)),
        f_ref=f0,
        backend=p["backend"],
    )
    w = _waveform(p)
    m = max(L + 3, 4)
    if scene == "cylinder":
        sim.set_tfsf(m + 2, nx - m - 3, m + 2, ny - m - 3, w)
        probe = (min(nx - m - 4, cx + int((p["radius_wl"] + 0.5) * cpw)), cy)
    elif scene == "point":
        sim.add_source(cx, cy, w)
        probe = (min(nx - m - 1, cx + 2 * cpw), cy)
    elif scene == "double_slit":
        # line source across the interior (TFSF would need a homogeneous background
        # where its faces cross the screen)
        sim.add_source(m, slice(L, ny - L), w)
        probe = (min(nx - m - 4, nx - 3 * cpw), cy)
    elif scene == "waveguide":
        sim.add_source(m + cpw, cy, w)
        probe = (nx - m - cpw, cy)
    else:  # interface: y-periodic plane wave from a line source
        sim.add_source(m + 2, None, w)
        probe = (cx + cpw, cy)
    return sim, probe


def simulate(p: dict, progress: Callable[[float], None] | None = None) -> SandboxResult:
    """Run a scene and collect snapshots, the amplitude map and a probe trace."""
    sim, (pi, pj) = build(p)
    steps = steps_for(p)
    n_frames = int(np.clip(p["frames"], 2, 80))
    every = max(1, steps // n_frames)
    f0 = C0 / (p["wavelength_nm"] * 1e-9)
    # amplitude map: DFT over the last third of the run (steady state for CW)
    dft = None
    start_dft = int(steps * 2 / 3) if p["pulse"] == "cw" else 0
    probe = sim.add_probe(pi, pj, "probe")
    frames, times = [], []
    t0 = time.perf_counter()
    for k in range(steps):
        if k == start_dft:
            dft = sim.add_dft_region([f0], name="amp")
        sim.step()
        if (k + 1) % every == 0 and len(frames) < n_frames:
            frames.append(sim.Ez.astype(np.float32))
            times.append(sim.time * 1e15)
        if progress is not None and (k + 1) % max(1, steps // 50) == 0:
            progress((k + 1) / steps)
    wall = time.perf_counter() - t0
    amp = np.abs(dft.Ez[0]) if dft is not None else np.zeros_like(sim.Ez)
    if amp.max() > 0:
        amp = amp / amp.max()
    t, v = probe.data
    return SandboxResult(
        frames=np.array(frames),
        times_fs=np.array(times),
        eps_r=sim.eps_r,
        sigma=sim.sigma,
        amplitude=amp,
        probe_t_fs=t * 1e15,
        probe_ez=v,
        dx=sim.dx,
        nx=sim.nx,
        ny=sim.ny,
        steps=steps,
        wall_time=wall,
        mcups=sim.nx * sim.ny * steps / wall / 1e6,
        backend=sim.backend,
        pml=p["cpml_cells"] if p["boundary"] != "pec" else 0,
        tfsf_box=None if sim.tfsf is None else (sim.tfsf.i0, sim.tfsf.i1, sim.tfsf.j0, sim.tfsf.j1),
    )


def result_npz(res: SandboxResult) -> bytes:
    """Serialise a sandbox run (frames, amplitude, materials, probe) as ``.npz`` bytes."""
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        frames=res.frames,
        times_fs=res.times_fs,
        amplitude=res.amplitude,
        eps_r=res.eps_r,
        sigma=res.sigma,
        probe_t_fs=res.probe_t_fs,
        probe_ez=res.probe_ez,
        dx=res.dx,
    )
    return buf.getvalue()


def rt_csv(res) -> str:
    """CSV text of an :class:`fdtd.scenarios.RTResult`."""
    lines = ["wavelength_nm,R,T,R_ref,T_ref"]
    for f, R, T, Rr, Tr in zip(res.freqs, res.R, res.T, res.R_ref, res.T_ref, strict=True):
        lines.append(f"{C0 / f * 1e9:.4f},{R:.8f},{T:.8f},{Rr:.8f},{Tr:.8f}")
    return "\n".join(lines) + "\n"
