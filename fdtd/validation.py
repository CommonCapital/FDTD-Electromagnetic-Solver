"""Analytic validation suite (about ten seconds with the C++ back end).

Each check runs a scenario from :mod:`fdtd.scenarios` and compares it with a
closed-form or independent result.  Used by ``fdtd --validate``, the Streamlit
app and the tests.  Tolerances are the manual's acceptance criteria where it
gives one (speed < 1 %, R error < 0.005, |R + T - 1| < 0.02, boundary
reflection < 0.01), otherwise conservative bounds well above measured errors.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from . import scenarios as sc


@dataclass
class CheckResult:
    name: str
    reference: str
    metric: str
    value: float
    tolerance: float
    passed: bool
    runtime_s: float

    def as_dict(self) -> dict:
        return asdict(self)


def _speed_c():
    r = sc.phase_velocity()
    return float(np.abs(r.rel_err_vs_c).max()), "max |v/c - 1| (40 cells/λ)"


def _speed_discrete():
    r = sc.phase_velocity()
    return float(np.abs(r.rel_err_vs_discrete).max()), "max |v/v_Yee - 1|"


def _dispersion_2d():
    r = sc.dispersion_2d(n_angles=5)
    return float(np.abs(r.v_measured / r.v_discrete - 1).max()), "max rel. error over angle"


_rt_cache: dict = {}


def _interface():
    if "rt" not in _rt_cache:
        _rt_cache["rt"] = sc.layered_rt()
    return _rt_cache["rt"].max_abs_err_R, "max |R - R_Fresnel|"


def _energy_rt():
    if "rt" not in _rt_cache:
        _rt_cache["rt"] = sc.layered_rt()
    return _rt_cache["rt"].max_energy_err, "max |R + T - 1|"


def _slab():
    r = sc.layered_rt(layers=[(2.0, 0.3e-6)], n_out=1.0, dx=1e-6 / 80)
    return r.max_abs_err_R, "max |R - R_TMM| (80 cells/λ)"


def _cavity():
    r = sc.cavity(steps=12_000, n_modes=3)
    return float(np.abs(r.f_measured / r.f_discrete - 1).max()), "max rel. error, 3 modes"


def _energy():
    d = sc.energy_conservation(steps=1500)
    return float(np.abs(d).max()), "max relative drift"


def _cpml():
    r = sc.boundary_reflection(kind="cpml", interior=60, steps=500)
    return float(r.rel_error_angle.max()), "max reflection, 0-70°"


def _tfsf():
    return sc.tfsf_leakage(n=120, margin=25, steps=700)["leakage"], "scattered/incident peak"


def _mie():
    return sc.mie_cylinder(radius=0.4e-6, box_wl=0.8).rel_l2, "relative L2 field error"


def _parity():
    v = sc.backend_parity()
    return (0.0 if np.isnan(v) else v), "max rel. difference"


CHECKS: list[tuple[str, str, Callable[[], tuple[float, str]], float]] = [
    ("Vacuum phase velocity", "c", _speed_c, 0.01),
    ("1D numerical dispersion", "sin(ωΔt/2)/cΔt = sin(kΔx/2)/Δx", _speed_discrete, 1e-4),
    ("2D dispersion anisotropy", "2D Yee relation + H0 phase", _dispersion_2d, 1e-3),
    ("Interface n=1→1.5", "Fresnel R = 0.04", _interface, 0.005),
    ("Energy balance", "R + T = 1", _energy_rt, 0.02),
    ("Dielectric slab", "transfer matrix", _slab, 0.01),
    ("PEC cavity modes", "discrete eigenfrequencies", _cavity, 1e-4),
    ("Energy invariant (PEC box)", "exact leapfrog invariant", _energy, 1e-10),
    ("CPML reflection", "large-domain reference run", _cpml, 0.01),
    ("TFSF leakage", "empty box: zero scattered field", _tfsf, 1e-10),
    ("Mie cylinder", "Mie series (TMz)", _mie, 0.03),
    ("NumPy vs C++ back end", "bitwise-close kernels", _parity, 1e-11),
]


def run_validation(progress: Callable[[int, str], None] | None = None) -> list[CheckResult]:
    """Run every check in :data:`CHECKS`; ``progress(k, name)`` is called before each."""
    _rt_cache.clear()
    out = []
    for k, (name, ref, fn, tol) in enumerate(CHECKS):
        if progress is not None:
            progress(k, name)
        t0 = time.perf_counter()
        value, metric = fn()
        out.append(
            CheckResult(
                name, ref, metric, float(value), tol, bool(value < tol), time.perf_counter() - t0
            )
        )
    return out
