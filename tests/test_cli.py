"""Validation suite, config runner and command-line interface."""

import json

import pytest

from fdtd.cli import main
from fdtd.simulate import RUNNERS, run
from fdtd.validation import CHECKS, run_validation


def test_validation_suite_passes():
    seen = []
    res = run_validation(progress=lambda k, name: seen.append(name))
    assert len(res) == len(CHECKS) == len(seen)
    failed = [(r.name, r.value, r.tolerance) for r in res if not r.passed]
    assert not failed


def test_cli_validate(capsys):
    assert main(["--validate"]) == 0
    assert f"{len(CHECKS)}/{len(CHECKS)} checks passed" in capsys.readouterr().out


def test_cli_info(capsys):
    assert main(["--info"]) == 0
    assert "C++ back end" in capsys.readouterr().out


def test_cli_config(tmp_path, capsys):
    cfg = tmp_path / "c.yaml"
    cfg.write_text("name: t\nscenario: layered\nparams: {dx: 50e-9, n_out: 2.0}\n")
    assert main(["--config", str(cfg), "--out", str(tmp_path / "o")]) == 0
    m = json.loads((tmp_path / "o" / "metrics.json").read_text())
    assert m["metrics"]["max_abs_err_R"] < 0.05  # n = 2 at only 10 cells per wavelength
    assert m["metadata"]["config"]["params"]["dx"] == 50e-9
    assert (tmp_path / "o" / "rt.png").stat().st_size > 10_000
    assert (tmp_path / "o" / "spectrum.csv").exists()


@pytest.mark.parametrize(
    "kind, params",
    [
        ("boundary", {"interior": 40, "steps": 300}),
        ("mie", {"radius": 0.3e-6, "box_wl": 0.5, "dx": 40e-9}),
        ("cavity", {"steps": 4000, "n_modes": 2}),
        ("dispersion", {"2d": {"n_angles": 3}}),
    ],
)
def test_every_scenario_runs(tmp_path, kind, params):
    m = run({"scenario": kind, "params": params}, tmp_path, plots=True)
    assert m and any(p.suffix == ".png" for p in tmp_path.iterdir())


def test_unknown_scenario(tmp_path):
    with pytest.raises(ValueError, match="unknown scenario"):
        run({"scenario": "nope"}, tmp_path)
    assert set(RUNNERS) == {"layered", "boundary", "mie", "cavity", "dispersion"}


def test_cli_requires_a_mode():
    with pytest.raises(SystemExit):
        main([])
