"""Physics tests: every number is compared with an analytic or exact-discrete reference.

Acceptance criteria from the project manual are marked [manual].
"""

import numpy as np
import pytest

from fdtd import C0, ETA0, HAVE_CPP, CPMLParams, GaussianPulse, Simulation
from fdtd import scenarios as sc

BACKENDS = ["numpy"] + (["cpp"] if HAVE_CPP else [])


# --------------------------------------------------------------- propagation
@pytest.mark.parametrize("backend", BACKENDS)
def test_vacuum_phase_speed_within_1_percent(backend):  # [manual] speed error < 1 %
    r = sc.phase_velocity(backend=backend)
    assert np.abs(r.rel_err_vs_c).max() < 0.01
    # ... and it is the Yee dispersion relation, to DFT precision
    assert np.abs(r.rel_err_vs_discrete).max() < 1e-5


def test_magic_time_step_is_dispersionless():
    """1D with S = 1: the leapfrog scheme shifts a pulse exactly one cell per step."""
    nx, dx = 400, 1e-8
    s = Simulation(nx, 1, dx, boundary_x="pec", boundary_y="periodic", courant=1.0, backend="numpy")
    x = np.arange(nx, dtype=float)
    f = lambda u: np.exp(-(((u - 100.0) / 8.0) ** 2))
    s.Ez[:, 0] = f(x)
    s.Hy[:, 0] = -f(x[:-1] + 1.0) / ETA0  # right-going wave at t = -dt/2
    s.Ez[0] = s.Ez[-1] = 0
    s.run(150)
    # exact up to round-off in (c dt / dx)^2 = 1
    assert np.abs(s.Ez[150:350, 0] - f(x[150:350] - 150)).max() < 1e-10


@pytest.mark.parametrize("theta_deg", [0, 45])
def test_2d_dispersion_matches_yee_relation(theta_deg):
    r = sc.dispersion_2d(cells_per_wavelength=10, n_angles=2)
    assert np.abs(r.v_measured / r.v_discrete - 1).max() < 1e-3
    # anisotropy is physical (numerical) and of the predicted size: ~0.9 % at 10 cells/lambda
    assert r.v_measured[-1] > r.v_measured[0]


def test_pec_reflects_with_sign_flip():
    """A pulse hitting a PEC wall returns with R = -1 (Ez node pinned to zero)."""
    src = GaussianPulse(C0 / 1e-6, 0.3 * C0 / 1e-6)
    s = Simulation(300, 1, 25e-9, boundary_x="pec", boundary_y="periodic", backend="numpy")
    s.add_source(150, 0, src)
    p = s.add_probe(100)
    s.run(int(2.2 * 150 / 0.9) + int(4 * src.t0 / s.dt))
    t, e = p.data
    # direct pulse (left-going) arrives first, the PEC echo (from x = 0) later
    split = np.argmin(np.abs(t - (src.t0 + (50 + 100) * 25e-9 / C0 * 0.5 + 100 * 25e-9 / C0)))
    direct, echo = e[:split], e[split:]
    assert np.isclose(np.abs(echo).max() / np.abs(direct).max(), 1.0, atol=0.02)
    assert np.sign(direct[np.argmax(np.abs(direct))]) == -np.sign(echo[np.argmax(np.abs(echo))])


# ------------------------------------------------------ interfaces and layers
@pytest.mark.parametrize("backend", BACKENDS)
def test_interface_fresnel_manual_benchmark(backend):
    """[manual] lambda0 = 1 um, n = 1 -> 1.5, dx = 25 nm, S = 0.9, 400 x 200 grid:
    |R - 0.04| < 0.005 and |R + T - 1| < 0.02."""
    r = sc.layered_rt(nx=400, ny=200 if backend == "cpp" else 8, backend=backend)
    assert r.meta["nx"] == 400
    assert r.max_abs_err_R < 0.005
    assert r.max_energy_err < 0.02
    lam = C0 / r.freqs
    i0 = np.argmin(np.abs(lam - 1e-6))
    assert abs(r.R[i0] - 0.04) < 0.002


def test_interface_second_order_convergence():  # [manual] 20 / 40 / 80 cells per wavelength
    errs = [sc.layered_rt(dx=1e-6 / n).max_abs_err_R for n in (20, 40, 80)]
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert np.all(errs[1:] < errs[:-1])
    assert np.all(orders > 1.8)


def test_slab_matches_transfer_matrix():
    r = sc.layered_rt(layers=[(2.0, 0.3e-6)], n_out=1.0, dx=1e-6 / 80)
    assert r.max_abs_err_R < 0.01
    assert r.max_energy_err < 1e-3
    # Fabry-Perot fringes resolved: R spans almost zero to its maximum
    assert r.R.min() < 0.01 < 0.3 < r.R.max()


def test_quarter_wave_antireflection():
    nc = np.sqrt(1.5)
    r = sc.layered_rt(layers=[(nc, 1e-6 / (4 * nc))], dx=12.5e-9)
    i0 = np.argmin(np.abs(C0 / r.freqs - 1e-6))
    assert r.R[i0] < 1e-3  # bare glass would give 0.04
    assert r.max_abs_err_R < 1e-3


# --------------------------------------------------------- closed systems
def test_cavity_eigenfrequencies():
    r = sc.cavity(steps=15_000, n_modes=3)
    assert np.abs(r.f_measured / r.f_discrete - 1).max() < 1e-5
    assert np.abs(r.f_measured / r.f_continuous - 1).max() < 2e-3


@pytest.mark.parametrize("backend", BACKENDS)
def test_discrete_energy_is_conserved(backend):
    drift = sc.energy_conservation(steps=1500, backend=backend)
    assert np.abs(drift).max() < 1e-11


def test_conductor_dissipates_energy():
    s = Simulation(60, 50, 25e-9, sigma=2e5, boundary_x="pec", boundary_y="pec", backend="numpy")
    s.Ez[20:40, 20:30] = 1.0
    w = []
    for _ in range(300):
        prev = s.Ez.copy()
        s.step()
        w.append(s.energy(prev))
    assert w[-1] < 0.5 * w[0]
    assert np.all(np.diff(w) <= 1e-12 * w[0])


# ------------------------------------------------------- absorbing boundaries
def test_cpml_reflection_below_manual_limit():  # [manual] boundary reflection < 0.01
    r = sc.boundary_reflection(kind="cpml", interior=60, steps=500)
    assert r.rel_error_angle.max() < 0.01
    assert r.rel_error_angle.max() < 1e-3  # actually ~ -90 dB
    assert r.angles_deg.max() > 65
    assert np.all(r.reflection_spectrum < 1e-3)


def test_cpml_beats_sponge_and_pec():
    kw = {"interior": 60, "steps": 500}
    cp = sc.boundary_reflection(kind="cpml", **kw).rel_error_angle
    sp = sc.boundary_reflection(kind="sponge", **kw).rel_error_angle
    pe = sc.boundary_reflection(kind="pec", **kw).rel_error_angle
    assert cp.max() < sp.max() < pe.max()
    assert pe.min() > 0.5  # a PEC wall reflects everything
    # a sponge degrades at grazing incidence, the PML does not
    assert sp[-1] > 3 * sp[0]


def test_thicker_cpml_reflects_less():
    thin = sc.boundary_reflection(kind="cpml", thickness=6, interior=60, steps=500)
    thick = sc.boundary_reflection(kind="cpml", thickness=16, interior=60, steps=500)
    assert thick.rel_error_angle.max() < thin.rel_error_angle.max()


def test_cpml_1d_absorbs_pulse():
    src = GaussianPulse(C0 / 1e-6, 0.3 * C0 / 1e-6)
    s = Simulation(200, 1, 25e-9, boundary_y="periodic", cpml=CPMLParams(12), f_ref=src.f0)
    s.add_source(100, 0, src)
    peak = 0.0
    for _ in range(30):
        s.run(100)
        peak = max(peak, np.abs(s.Ez).max())
    assert np.abs(s.Ez).max() < 1e-4 * peak


# ----------------------------------------------------------------- TFSF, Mie
@pytest.mark.parametrize("backend", BACKENDS)
def test_tfsf_empty_box_does_not_leak(backend):
    r = sc.tfsf_leakage(n=110, margin=22, steps=600, backend=backend)
    assert r["peak_total"] > 0
    assert r["leakage"] < 1e-12


def test_tfsf_periodic_plane_wave():
    src = GaussianPulse(C0 / 1e-6, 0.3 * C0 / 1e-6)
    s = Simulation(300, 4, 25e-9, boundary_y="periodic")
    s.set_tfsf(50, 250, 0, 3, src)
    s.run(900)
    assert np.abs(s.Ez[13:49]).max() < 1e-12 * np.abs(s.Ez).max() + 1e-30
    assert np.allclose(s.Ez, s.Ez[:, :1])


def test_mie_cylinder_field_map():
    r = sc.mie_cylinder(radius=0.4e-6, box_wl=0.8)
    assert r.rel_l2 < 0.03
    # forward focusing (photonic nanojet) peak behind the cylinder reproduced
    j = len(r.y) // 2
    k_f, k_m = np.argmax(np.abs(r.E_fdtd[:, j])), np.argmax(np.abs(r.E_mie[:, j]))
    assert abs(k_f - k_m) <= 1


def test_mie_converges_with_resolution():
    coarse = sc.mie_cylinder(radius=0.4e-6, box_wl=0.6, dx=50e-9).rel_l2
    fine = sc.mie_cylinder(radius=0.4e-6, box_wl=0.6, dx=25e-9).rel_l2
    assert fine < 0.5 * coarse
