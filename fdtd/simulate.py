"""Run one YAML-configured scenario and write its results directory.

Config layout::

    name: benchmark_interface
    scenario: layered          # layered | boundary | mie | cavity | dispersion
    params: {...}              # keyword arguments of the scenario function

Output: ``metrics.json`` (with provenance), a CSV of the spectra or curves,
and PNG figures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import plotting
from . import scenarios as sc
from .constants import C0
from .io import run_metadata, save_csv, save_json


def _layered(p: dict, out: Path, plots: bool) -> dict:
    layers = [tuple(x) for x in p.pop("layers", [])]
    r = sc.layered_rt(layers=layers, **p)
    save_csv(
        out / "spectrum.csv",
        [
            {"wavelength_nm": C0 / f * 1e9, "R": R, "T": T, "R_ref": Rr, "T_ref": Tr}
            for f, R, T, Rr, Tr in zip(r.freqs, r.R, r.T, r.R_ref, r.T_ref, strict=True)
        ],
    )
    if plots:
        plotting.plot_rt(r).savefig(out / "rt.png", dpi=150)
    return {
        "max_abs_err_R": r.max_abs_err_R,
        "max_abs_err_T": r.max_abs_err_T,
        "max_abs_R_plus_T_minus_1": r.max_energy_err,
        "steps": r.steps,
        "wall_time_s": r.wall_time,
        **r.meta,
    }


def _boundary(p: dict, out: Path, plots: bool) -> dict:
    r = sc.boundary_reflection(**p)
    save_csv(
        out / "reflection_vs_angle.csv",
        [
            {"angle_deg": a, "reflection": v}
            for a, v in zip(r.angles_deg, r.rel_error_angle, strict=True)
        ],
    )
    if plots:
        plotting.plot_boundary([r]).savefig(out / "boundary.png", dpi=150)
    return {
        "kind": r.kind,
        "thickness": r.thickness,
        "max_reflection": float(r.rel_error_angle.max()),
        "max_reflection_dB": float(20 * np.log10(r.rel_error_angle.max())),
        "wall_time_s": r.wall_time,
    }


def _mie(p: dict, out: Path, plots: bool) -> dict:
    r = sc.mie_cylinder(**p)
    np.savez_compressed(out / "fields.npz", x=r.x, y=r.y, E_fdtd=r.E_fdtd, E_mie=r.E_mie)
    if plots:
        plotting.plot_mie(r).savefig(out / "mie.png", dpi=150)
    return {"rel_l2": r.rel_l2, "steps": r.steps, "wall_time_s": r.wall_time}


def _cavity(p: dict, out: Path, plots: bool) -> dict:
    r = sc.cavity(**p)
    rows = [
        {"mode": f"TM{m}{n}", "f_measured_Hz": a, "f_discrete_Hz": b, "f_continuous_Hz": c}
        for (m, n), a, b, c in zip(r.modes, r.f_measured, r.f_discrete, r.f_continuous, strict=True)
    ]
    save_csv(out / "modes.csv", rows)
    if plots:
        plotting.plot_cavity(r).savefig(out / "cavity.png", dpi=150)
    return {
        "max_rel_err_vs_discrete": float(np.abs(r.f_measured / r.f_discrete - 1).max()),
        "max_rel_err_vs_continuous": float(np.abs(r.f_measured / r.f_continuous - 1).max()),
    }


def _dispersion(p: dict, out: Path, plots: bool) -> dict:
    s = sc.phase_velocity(**p.get("1d", {}))
    d = sc.dispersion_2d(**p.get("2d", {}))
    if plots:
        plotting.plot_dispersion(s, d).savefig(out / "dispersion.png", dpi=150)
    return {
        "max_rel_err_vs_c_1d": float(np.abs(s.rel_err_vs_c).max()),
        "max_rel_err_vs_yee_1d": float(np.abs(s.rel_err_vs_discrete).max()),
        "max_rel_err_vs_yee_2d": float(np.abs(d.v_measured / d.v_discrete - 1).max()),
        "anisotropy_2d": float(np.ptp(d.v_measured) / C0),
    }


RUNNERS = {
    "layered": _layered,
    "boundary": _boundary,
    "mie": _mie,
    "cavity": _cavity,
    "dispersion": _dispersion,
}


def run(cfg: dict, out: str | Path, plots: bool = True) -> dict:
    """Run the scenario described by ``cfg``; write and return its metrics."""
    kind = cfg.get("scenario")
    if kind not in RUNNERS:
        raise ValueError(f"unknown scenario {kind!r}; choose from {sorted(RUNNERS)}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    metrics = RUNNERS[kind](dict(cfg.get("params") or {}), out, plots)
    save_json(out / "metrics.json", {"metrics": metrics, "metadata": run_metadata(cfg)})
    return metrics
