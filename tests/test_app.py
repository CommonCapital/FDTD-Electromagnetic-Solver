"""Front-end tests: drive the Streamlit app headlessly through its widgets.

Streamlit's AppTest runs the real script and lets the test set widgets, click
buttons and read what the user would see (metrics, errors, tables, images).
"""

from pathlib import Path

import numpy as np
import pytest

from fdtd.explorer import (
    DEFAULTS,
    PRESETS,
    build,
    grid_size,
    preset_params,
    result_npz,
    simulate,
    steps_for,
    validate_params,
)

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def _app():
    return AppTest.from_file(APP, default_timeout=240).run()


def _metric(at, label):
    for m in at.metric:
        if m.label == label:
            return m
    raise AssertionError(f"metric {label!r} not shown; have {[m.label for m in at.metric]}")


def _button(at, key):
    return next(b for b in at.button if b.key == key)


def _small(at):
    """Shrink the scene so app tests stay fast."""
    at.slider(key="cells_per_wl").set_value(12)
    at.slider(key="duration_periods").set_value(12.0)
    at.slider(key="width_wl").set_value(4.0)
    at.slider(key="height_wl").set_value(4.0)
    return at.run()


# --------------------------------------------------------------- explorer
@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_valid_and_build(name):
    p = preset_params(name)
    assert validate_params(p) == []
    sim, (i, j) = build(p)
    assert 0 < i < sim.nx and 0 < j < sim.ny


def test_validate_params_messages():
    p = dict(DEFAULTS)
    p.update(cells_per_wl=200, n_obj=0.5, scene="nope", courant=1.5)
    errs = " ".join(validate_params(p))
    for s in ("cells per wavelength", "refractive index", "unknown scene", "Courant"):
        assert s in errs
    big = dict(DEFAULTS, width_wl=16, height_wl=16, cells_per_wl=60)
    assert any("exceeds" in e for e in validate_params(big))
    with pytest.raises(ValueError):
        build(big)


def test_simulate_cylinder_scene():
    p = dict(DEFAULTS, cells_per_wl=12, duration_periods=15, width_wl=4, height_wl=4, frames=6)
    r = simulate(p)
    nx, ny, _ = grid_size(p)
    assert r.frames.shape == (6, nx, ny) and r.frames.dtype == np.float32
    assert r.steps == steps_for(p) and len(r.probe_ez) == r.steps
    assert np.isclose(r.amplitude.max(), 1.0)
    assert np.all(np.diff(r.times_fs) > 0)
    data = np.load(__import__("io").BytesIO(result_npz(r)))
    assert data["frames"].shape == r.frames.shape


def test_double_slit_screen_blocks_field():
    p = preset_params("Double slit in a conducting screen")
    p.update(cells_per_wl=12, duration_periods=14, frames=4)
    r = simulate(p)
    wall = r.sigma > 1e6
    assert wall.any()
    assert np.abs(r.frames[-1][wall]).max() < 1e-3 * np.abs(r.frames[-1]).max()


def test_waveguide_guides_light():
    p = preset_params("Dielectric slab waveguide")
    p.update(cells_per_wl=12, duration_periods=25, frames=4)
    r = simulate(p)
    cy = r.ny // 2
    far = int(0.8 * r.nx)
    core = r.amplitude[far, cy - 2 : cy + 3].mean()
    clad = r.amplitude[far, cy + 12 :].mean()
    assert core > 3 * clad


# ------------------------------------------------------------------ app UI
def test_app_loads():
    at = _app()
    assert not at.exception
    assert "FDTD" in at.title[0].value
    assert _metric(at, "Grid (incl. layers)").value
    assert not at.error
    assert len(at.tabs) == 5


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_selects(name):
    at = _app()
    at.selectbox(key="preset").select(name).run()
    assert not at.exception, at.exception
    assert at.session_state["scene"] == PRESETS[name]["scene"]
    assert not at.error


def test_run_sandbox_shows_results():
    at = _small(_app())
    _button(at, "run_sandbox").click().run()
    assert not at.exception, at.exception
    assert "Mcell/s" in _metric(at, "Throughput").value
    assert at.slider(key="frame_idx").value == at.slider(key="frame_idx").max
    at.toggle(key="show_gif").set_value(True).run()
    assert not at.exception
    assert len(at.get("image")) >= 1  # the animation
    # changing a parameter flags the stored result as stale
    at.slider(key="wavelength_nm").set_value(800).run()
    assert any("Parameters changed" in i.value for i in at.info)


def test_bad_input_disables_run():
    at = _app()
    at.slider(key="cells_per_wl").set_value(60)
    at.slider(key="width_wl").set_value(16.0)
    at.slider(key="height_wl").set_value(16.0).run()
    assert any("exceeds" in e.value for e in at.error)
    assert _button(at, "run_sandbox").disabled


def test_boundary_and_backend_switch():
    at = _small(_app())
    at.selectbox(key="boundary").select("pec").run()
    assert not at.exception
    assert "cpml_cells" not in [s.key for s in at.slider]
    at.selectbox(key="backend").select("numpy").run()
    _button(at, "run_sandbox").click().run()
    assert _metric(at, "Back end").value == "numpy"


def test_rt_tab_matches_fresnel():
    at = _app()
    at.select_slider(key="rt_cpw").set_value(20)
    _button(at, "run_rt").click().run()
    assert not at.exception
    err = float(_metric(at, "max |R − R_ref|").value)
    assert err < 0.01
    assert float(_metric(at, "max |R + T − 1|").value) < 0.02


def test_rt_tab_antireflection_layer():
    at = _app()
    at.number_input(key="rt_n_out").set_value(1.5)
    at.radio(key="rt_nlayers").set_value(1).run()
    at.number_input(key="rt_n0").set_value(1.22).run()
    _button(at, "run_rt").click().run()
    assert not at.exception
    assert float(_metric(at, "max |R − R_ref|").value) < 0.01


def test_validation_tab_all_checks_pass():
    at = _app()
    _button(at, "run_validation").click().run()
    assert not at.exception
    n, total = _metric(at, "Checks passed").value.split(" / ")
    assert n == total


def test_theory_tab_renders_equations():
    at = _app()
    assert len(at.latex) == 5  # Maxwell, Yee, Courant + dispersion, CPML, Fresnel + Mie
    assert not at.exception
