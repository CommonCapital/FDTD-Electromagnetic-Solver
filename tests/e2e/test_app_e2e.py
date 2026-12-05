"""Browser end-to-end tests of the Streamlit front end (Playwright).

These start the real app server, open it in a browser and use it the way a person
would: read the page, pick a preset, press buttons, switch tabs.

Run:  pytest -m e2e                            (Chromium from `playwright install`)
      pytest -m e2e --browser-channel chrome   (a local Google Chrome)
Set SAVE_SCREENSHOTS=docs/images to refresh the README screenshots.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

pytest.importorskip("playwright")
from playwright.sync_api import Page, expect  # noqa: E402

pytestmark = pytest.mark.e2e
ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = Path(__file__).parent / "artifacts"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def app_url():
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.port",
            str(port),
            "--server.address",
            "127.0.0.1",
            "--browser.gatherUsageStats",
            "false",
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    url = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            urllib.request.urlopen(url + "/_stcore/health", timeout=1)
            break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        raise RuntimeError("Streamlit server did not start")
    yield url
    proc.terminate()
    proc.wait(timeout=10)


def _shot(page: Page, name: str) -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    page.screenshot(path=str(ARTIFACTS / f"{name}.png"), full_page=True)
    target = os.environ.get("SAVE_SCREENSHOTS")
    if target:
        (ROOT / target).mkdir(parents=True, exist_ok=True)
        page.screenshot(path=str(ROOT / target / f"app_{name}.png"), full_page=False)


def _wait_idle(page: Page) -> None:
    """Wait until Streamlit has finished rerunning the script."""
    page.wait_for_timeout(300)
    expect(page.get_by_test_id("stStatusWidget")).to_have_count(0, timeout=120_000)


def _select(page: Page, label: str, option: str) -> None:
    page.get_by_role("combobox", name=label).click()
    page.get_by_role("option", name=option, exact=True).click()
    _wait_idle(page)


@pytest.fixture
def app(page: Page, app_url: str) -> Page:
    page.set_viewport_size({"width": 1500, "height": 950})
    page.goto(app_url)
    expect(page.get_by_role("heading", name="2D TMz FDTD electromagnetic solver")).to_be_visible(
        timeout=60_000
    )
    _wait_idle(page)
    return page


def test_run_cylinder_scene(app: Page):
    expect(app.get_by_text("Grid (incl. layers)")).to_be_visible()
    app.get_by_role("button", name="Run simulation").click()
    _wait_idle(app)
    expect(app.get_by_text("Throughput", exact=True)).to_be_visible(timeout=120_000)
    expect(app.get_by_text("Mcell/s").first).to_be_visible()
    expect(app.locator("[data-testid='stImage'], img").first).to_be_visible()
    _shot(app, "sandbox")


def test_double_slit_preset_and_animation(app: Page):
    _select(app, "Preset", "Double slit in a conducting screen")
    app.get_by_role("button", name="Run simulation").click()
    _wait_idle(app)
    expect(app.get_by_text("Throughput", exact=True)).to_be_visible(timeout=120_000)
    app.get_by_text("Show animation (GIF)").click()
    _wait_idle(app)
    expect(app.get_by_text("Ez(t), all snapshots")).to_be_visible(timeout=60_000)
    _shot(app, "double_slit")


def test_rt_tab(app: Page):
    app.get_by_role("tab", name="R / T spectra").click()
    app.get_by_role("button", name="Compute R and T").click()
    _wait_idle(app)
    expect(app.get_by_text("Steps / runtime", exact=True)).to_be_visible(timeout=120_000)
    _shot(app, "rt")


def test_validation_tab_all_checks_pass(app: Page):
    app.get_by_role("tab", name="Validation").click()
    app.get_by_role("button", name="Run validation suite").click()
    _wait_idle(app)
    expect(app.get_by_text("12 / 12")).to_be_visible(timeout=120_000)
    _shot(app, "validation")


def test_results_and_theory_tabs(app: Page):
    app.get_by_role("tab", name="Benchmark results").click()
    expect(app.get_by_text("Manual benchmark grid")).to_be_visible()
    _shot(app, "results")
    app.get_by_role("tab", name="Theory").click()
    expect(app.locator(".katex").first).to_be_visible()
    _shot(app, "theory")


def test_bad_input_shows_error(app: Page):
    slider = app.get_by_role("slider", name="Cells per wavelength")
    slider.focus()
    for _ in range(45):
        slider.press("ArrowRight")
    _wait_idle(app)
    for name, presses in (("Domain width [λ]", 25), ("Domain height [λ]", 10)):
        w = app.get_by_role("slider", name=name)
        w.focus()
        for _ in range(presses):
            w.press("ArrowRight")
        _wait_idle(app)
    expect(app.get_by_text("exceeds the sandbox limit", exact=False)).to_be_visible(timeout=60_000)
