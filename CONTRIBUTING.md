# Contributing

Thanks for your interest. Bug reports, physics corrections, new validation cases,
performance work on the C++ kernels and documentation fixes are all welcome.

## Development setup

You need Python ≥ 3.11, CMake ≥ 3.18 and a C++17 compiler (Xcode command-line tools,
GCC or MSVC). OpenMP is optional (`brew install libomp` on macOS).

```bash
git clone https://github.com/CommonCapital/FDTD-Electromagnetic-Solver.git
cd FDTD-Electromagnetic-Solver
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install scikit-build-core pybind11
pip install --no-build-isolation -e ".[dev]"   # compiles fdtd._core
```

Without a compiler the package still works on the NumPy back end
(`Simulation(..., backend="numpy")`); the C++ tests are then skipped.

## Before you open a pull request

```bash
ruff check . && ruff format --check .        # lint and formatting
pytest                                        # physics, back-end parity, UI tests
make cpp-test                                 # GoogleTest suite for the C++ kernels
playwright install chromium && pytest -m e2e  # browser end-to-end tests
```

## Ground rules

- **Physics first.** Every new feature needs a test against an analytic result, an
  exact discrete identity or an independent method, not only a regression snapshot.
- **One arithmetic, two back ends.** `fdtd/kernels.py` is the reference; the C++
  kernels must reproduce it to round-off (`tests/test_backends.py`).
- **Units and indexing.** SI units; arrays indexed `[i, j] = (x, y)`; document field
  positions on the Yee cell in docstrings.
- **Honest numbers.** Report measured errors and runtimes on stated hardware. Don't
  claim speed-ups without identical results on identical workloads.
- **Reproducibility.** Experiments write their configuration, versions and back end
  (see `fdtd.io.run_metadata`).
- Keep pull requests focused, and add a line to `CHANGELOG.md` under "Unreleased".

## Reporting bugs

[Open an issue](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver/issues/new/choose) with the config or code that reproduces the
problem, what you expected (ideally with a formula or reference), and what you got.

By contributing you agree that your contributions are licensed under the MIT License
and that you will follow the [Code of Conduct](CODE_OF_CONDUCT.md).
