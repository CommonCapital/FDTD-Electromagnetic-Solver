"""Unit tests: sources, CPML profiles, geometry, analytic references, solver set-up, I/O."""

import numpy as np
import pytest

from fdtd import (
    C0,
    EPS0,
    ETA0,
    MU0,
    CPMLParams,
    GaussianPulse,
    Simulation,
    analysis,
    courant_dt,
    geometry,
)
from fdtd.cpml import axis_coefficients, none_coefficients
from fdtd.io import _coerce_numbers, load_config
from fdtd.sources import ContinuousWave


# ------------------------------------------------------------------ constants
def test_constants_consistent():
    assert np.isclose(1 / np.sqrt(MU0 * EPS0), C0, rtol=1e-12)
    assert np.isclose(ETA0, 376.730313, rtol=1e-8)


# -------------------------------------------------------------------- sources
def test_gaussian_pulse_shape_and_band():
    p = GaussianPulse(f0=3e14, fwidth=1e14)
    assert np.isclose(p.tau, 1 / (np.pi * 1e14))
    assert np.isclose(p.t0, 5 * p.tau)
    assert abs(p(0.0)) < 1e-10  # turn-on transient exp(-25)
    t = np.linspace(0, 2 * p.t0, 20001)
    assert np.abs(p(t)).max() <= 1.0
    lo, hi = p.band(np.exp(-1))
    assert np.isclose(hi - p.f0, p.fwidth) and np.isclose(p.f0 - lo, p.fwidth)
    # numerical spectrum peak sits at f0
    dt = t[1] - t[0]
    f = np.fft.rfftfreq(len(t) * 4, dt)
    S = np.abs(np.fft.rfft(p(t), len(t) * 4))
    assert abs(f[np.argmax(S)] / p.f0 - 1) < 0.01


def test_gaussian_pulse_has_no_dc():
    p = GaussianPulse(f0=3e14, fwidth=1e14)
    t = np.linspace(0, 2 * p.t0, 40001)
    assert abs(np.trapezoid(p(t), t)) < 1e-12 * p.tau


def test_continuous_wave_ramp():
    cw = ContinuousWave(f0=1e14, ramp_periods=3)
    assert cw(0.0) == 0.0
    t = np.linspace(5e-14, 1e-13, 1000)
    assert np.allclose(cw(t), np.sin(2 * np.pi * 1e14 * t))


# ----------------------------------------------------------------------- CPML
def test_cpml_profiles():
    dx, dt = 25e-9, 5e-17
    p = CPMLParams(thickness=10)
    c = axis_coefficients(100, dx, dt, True, True, p, 3e14)
    assert c.b_e.shape == (100,) and c.b_h.shape == (99,)
    # identity coefficients in the interior
    assert np.all(c.b_e[11:89] == 1) and np.all(c.c_e[11:89] == 0) and np.all(c.kappa_e[11:89] == 1)
    # graded: kappa grows to kappa_max at the outer edge, b in (0, 1]
    assert np.isclose(c.kappa_e[0], p.kappa_max) and np.isclose(c.kappa_e[-1], p.kappa_max)
    assert np.all((c.b_e > 0) & (c.b_e <= 1)) and np.all(c.c_e <= 0)
    assert np.all(np.diff(c.kappa_e[:11]) < 0)
    # symmetric layer
    assert np.allclose(c.b_e, c.b_e[::-1]) and np.allclose(c.b_h, c.b_h[::-1])


def test_cpml_one_sided_and_identity():
    c = axis_coefficients(50, 1e-8, 1e-17, True, False, CPMLParams(thickness=8), 1e14)
    assert c.kappa_e[0] > 1 and c.kappa_e[-1] == 1
    n = none_coefficients(5, 4)
    assert np.all(n.b_e == 1) and np.all(n.c_h == 0) and np.all(n.kappa_h == 1)


# ------------------------------------------------------------------ geometry
def test_half_space_and_slab():
    e = geometry.half_space(10, 2, 5, 1.0, 4.0)
    assert e[4, 0] == 1 and e[5, 0] == 2.5 and e[6, 0] == 4
    s = geometry.slab(20, 1, 5, 9, 1.0, 4.0)
    assert s[5, 0] == s[9, 0] == 2.5 and np.all(s[6:9, 0] == 4) and s[10, 0] == 1


def test_cylinder_area_is_exact_on_average():
    dx = 1.0
    eps = geometry.cylinder(101, 101, dx, 50.3, 49.7, 20.0, 1.0, 2.0, supersample=8)
    area = (eps - 1).sum() * dx * dx
    assert abs(area / (np.pi * 20**2) - 1) < 1e-3
    assert eps.min() == 1.0 and eps.max() == 2.0


def test_sponge_matched():
    sg, sm = geometry.sponge(40, 30, 1e-8, 8, 1e5)
    assert np.allclose(sm, sg * MU0 / EPS0)
    assert sg[20, 15] == 0 and sg[0, 15] == 1e5 and sg[20, 0] == 1e5


# ------------------------------------------------------------------ analysis
def test_fresnel():
    R, T = analysis.fresnel_normal(1.0, 1.5)
    assert np.isclose(R, 0.04) and np.isclose(T, 0.96)


def test_transfer_matrix_limits():
    lam = np.linspace(0.6e-6, 1.6e-6, 7)
    # zero-thickness layer = bare interface
    _, _, R, T = analysis.transfer_matrix([2.0], [0.0], lam, 1.0, 1.5)
    assert np.allclose(R, 0.04) and np.allclose(R + T, 1)
    # half-wave layer is absentee at its design wavelength
    _, _, R, _ = analysis.transfer_matrix([2.0], [1e-6 / 4], 1e-6, 1.0, 1.0)
    assert R[0] < 1e-25
    # quarter-wave AR coating
    nc = np.sqrt(1.5)
    _, _, R, T = analysis.transfer_matrix([nc], [1e-6 / (4 * nc)], 1e-6, 1.0, 1.5)
    assert R[0] < 1e-25 and np.isclose(T[0], 1)
    # lossless energy balance for a stack
    _, _, R, T = analysis.transfer_matrix([2.0, 1.3, 2.4], [1e-7, 2e-7, 0.7e-7], lam, 1.0, 1.5)
    assert np.allclose(R + T, 1)


def test_dispersion_relations():
    dx = 25e-9
    dt = 0.9 * dx / C0
    f = np.array([1e13, 3e14])
    v = analysis.numerical_phase_velocity_1d(f, dx, dt)
    assert np.all(v < C0) and abs(v[0] / C0 - 1) < 1e-6
    # magic time step: no dispersion
    assert np.allclose(analysis.numerical_phase_velocity_1d(f, dx, dx / C0), C0, rtol=1e-12)
    # 2D: diagonal is fastest, axis slowest, both below c
    dt2 = courant_dt(dx, dx, 0.9)
    v2 = analysis.numerical_phase_velocity_2d(3e14, np.array([0.0, np.pi / 4]), dx, dx, dt2)
    assert v2[0] < v2[1] < C0
    # 2D along the axis equals the 1D relation with the same dt
    assert np.isclose(v2[0], analysis.numerical_phase_velocity_1d(3e14, dx, dt2), rtol=1e-12)


def test_cavity_modes():
    m = analysis.cavity_modes(1e-6, 0.5e-6, n_max=2)
    assert m[0][:2] == (1, 1) and np.isclose(m[0][2], C0 / 2 * np.hypot(1e6, 2e6))
    dx = 1e-8
    md = analysis.cavity_modes_discrete(101, 51, dx, dx, courant_dt(dx, dx, 0.5), n_max=2)
    assert md[0][2] < m[0][2] and abs(md[0][2] / m[0][2] - 1) < 1e-3


def test_mie_limits():
    k0 = 2 * np.pi / 1e-6
    nn, a, _ = analysis.mie_coefficients_tm(1.0, k0, 0.3e-6)
    assert np.allclose(a, 0)  # no contrast, no scattering
    nn, a, _ = analysis.mie_coefficients_tm(1.5, k0, 0.3e-6)
    assert np.allclose(a, a[::-1])  # a_{-n} = a_n
    # passive scatterer: |a_n + 1/2| = 1/2 (unitarity of the S-matrix, lossless)
    assert np.allclose(np.abs(a + 0.5), 0.5)
    # field continuous across the surface
    r = 0.3e-6
    inside = analysis.mie_field_tm(r * (1 - 1e-9), 0.0, 1.5, k0, r)
    outside = analysis.mie_field_tm(r * (1 + 1e-9), 0.0, 1.5, k0, r)
    assert abs(inside - outside) < 1e-6
    # far from a vanishing cylinder: plane wave
    e = analysis.mie_field_tm(2e-6, 0.5e-6, 1.5, k0, 1e-9)
    assert abs(e - np.exp(1j * k0 * 2e-6)) < 1e-4  # residual = true a_0 ~ x^2 scattering
    assert analysis.mie_scattering_width_tm(1.5, k0, r) > 0


# --------------------------------------------------------------------- solver
def test_courant_dt():
    assert np.isclose(courant_dt(1e-8, None, 1.0), 1e-8 / C0)
    assert np.isclose(courant_dt(1e-8, 1e-8, 1.0), 1e-8 / (C0 * np.sqrt(2)))


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"boundary_x": "periodic"}, "boundary_x"),
        ({"boundary_y": "abc"}, "boundary_y"),
        ({"ny": 1, "boundary_y": "cpml"}, "1D"),
        ({"courant": 1.2}, "courant"),
        ({"eps_r": 0.5}, "eps_r"),
    ],
)
def test_simulation_rejects_bad_input(kw, msg):
    args = {"nx": 40, "ny": 30, "dx": 1e-8}
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        Simulation(**args)


def test_simulation_shapes_and_backend_switch():
    s = Simulation(40, 30, 1e-8, backend="numpy")
    assert s.Ez.shape == (40, 30) and s.Hx.shape == (40, 29) and s.Hy.shape == (39, 30)
    p = Simulation(40, 30, 1e-8, boundary_y="periodic", backend="numpy")
    assert p.Hx.shape == (40, 30)
    with pytest.raises(ValueError):
        s.set_backend("fortran")
    assert s.interior == (slice(12, 28), slice(12, 18))


def test_line_source_is_y_uniform():
    s = Simulation(80, 6, 25e-9, boundary_y="periodic", backend="numpy")
    s.add_source(30, None, GaussianPulse(3e14, 1e14))
    s.run(150)
    assert np.abs(s.Ez).max() > 0
    assert np.allclose(s.Ez, s.Ez[:, :1])


def test_flux_plane_must_be_interior():
    s = Simulation(40, 1, 1e-8, boundary_y="periodic")
    with pytest.raises(ValueError):
        s.add_flux_x(0, [1e14])


def test_tfsf_bounds_checked():
    s = Simulation(40, 30, 1e-8)
    with pytest.raises(ValueError):
        s.set_tfsf(0, 20, 5, 20, GaussianPulse(3e14, 1e14))


def test_run_until():
    s = Simulation(50, 1, 1e-8, boundary_y="periodic", backend="numpy")
    s.run_until(100 * s.dt)
    assert s.n == 100 and s.wall_time > 0 and s.cell_updates_per_second() > 0


# ------------------------------------------------------------------------- io
def test_config_number_coercion(tmp_path):
    assert _coerce_numbers({"a": "25e-9", "b": ["1e3", "x"], "c": "name"}) == {
        "a": 25e-9,
        "b": [1e3, "x"],
        "c": "name",
    }
    p = tmp_path / "c.yaml"
    p.write_text("dx: 25e-9\nname: t\n")
    assert load_config(p) == {"dx": 25e-9, "name": "t"}
