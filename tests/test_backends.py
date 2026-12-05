"""NumPy reference kernels vs the compiled C++/pybind11 kernels."""

import numpy as np
import pytest

from fdtd import HAVE_CPP, GaussianPulse, Simulation
from fdtd import kernels as pyk
from fdtd import scenarios as sc
from fdtd.geometry import cylinder, sponge

pytestmark = pytest.mark.skipif(not HAVE_CPP, reason="C++ back end not built")


def _scene(backend, periodic, boundary):
    nx, ny, dx = 90, 60, 25e-9
    src = GaussianPulse(3e14, 1.5e14)
    eps = cylinder(nx, ny, dx, 45 * dx, 30 * dx, 0.3e-6, 1.0, 3.0)
    sg, sgm = sponge(nx, ny, dx, 8, 3e4)
    s = Simulation(
        nx,
        ny,
        dx,
        eps_r=eps,
        sigma=sg + np.where(eps > 2, 5e3, 0),
        sigma_m=sgm,
        boundary_x=boundary,
        boundary_y="periodic" if periodic else boundary,
        backend=backend,
        f_ref=3e14,
    )
    s.add_source(20, 17, src)
    s.add_source(70, None, src)
    return s


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("boundary", ["cpml", "pec"])
def test_parity(periodic, boundary):
    a = _scene("numpy", periodic, boundary).run(250)
    b = _scene("cpp", periodic, boundary).run(250)
    scale = np.abs(a.Ez).max()
    assert scale > 0
    for f in ("Ez", "Hx", "Hy", "psi_ez_x", "psi_ez_y", "psi_hx_y", "psi_hy_x"):
        x, y = getattr(a, f), getattr(b, f)
        ref = np.abs(x).max() or 1.0
        assert np.abs(x - y).max() <= 1e-12 * ref, f


def test_parity_full_scene():
    assert sc.backend_parity() < 1e-12


def test_parity_1d():
    for be in ("numpy", "cpp"):
        s = Simulation(300, 1, 25e-9, boundary_y="periodic", backend=be)
        s.add_source(100, 0, GaussianPulse(3e14, 1e14))
        s.run(400)
        if be == "numpy":
            ref = s.Ez.copy()
    assert np.allclose(s.Ez, ref, rtol=0, atol=1e-13 * np.abs(ref).max())


def test_cpp_rejects_bad_arrays():
    from fdtd import _core

    s = Simulation(20, 10, 1e-8, backend="cpp")
    args = [
        s.Ez,
        s.Hx,
        s.Hy,
        s.Ca,
        s.Cb,
        s.psi_ez_x,
        s.psi_ez_y,
        s.cx.b_e,
        s.cx.c_e,
        s.cx.kappa_e,
        s.cy.b_e,
        s.cy.c_e,
        s.cy.kappa_e,
        1e8,
        1e8,
        False,
    ]
    _core.update_e(*args)  # sanity: valid call
    bad = list(args)
    bad[0] = np.asfortranarray(s.Ez)
    with pytest.raises(ValueError, match="contiguous"):
        _core.update_e(*bad)
    bad = list(args)
    bad[1] = np.zeros((20, 3))
    with pytest.raises(ValueError, match="Hx"):
        _core.update_e(*bad)
    bad = list(args)
    bad[0] = s.Ez.astype(np.float32)
    with pytest.raises(ValueError, match="float64"):
        _core.update_e(*bad)
    ro = s.Ez.copy()
    ro.flags.writeable = False
    bad = list(args)
    bad[0] = ro
    with pytest.raises(ValueError, match="read-only"):
        _core.update_e(*bad)


def test_cpp_is_faster_than_numpy():
    t = {}
    for be in ("numpy", "cpp"):
        s = Simulation(400, 400, 25e-9, backend=be)
        s.add_source(200, 200, GaussianPulse(3e14, 1e14))
        s.run(5)  # warm-up
        s.wall_time = 0.0
        n0 = s.n
        s.run(40)
        t[be] = s.wall_time / (s.n - n0)
    assert t["cpp"] < t["numpy"]


def test_python_kernels_signature_matches_cpp():
    import inspect

    from fdtd import _core

    for name in ("update_h", "update_e"):
        py_params = list(inspect.signature(getattr(pyk, name)).parameters)
        doc = getattr(_core, name).__doc__
        for p in py_params:
            assert p in doc, (name, p)
