PY ?= python

.PHONY: install build test cpp-test e2e lint format validate demo app results figures

install:      ## editable install with dev tools (compiles the C++ extension)
	$(PY) -m pip install scikit-build-core pybind11
	$(PY) -m pip install --no-build-isolation -e ".[dev]"

build:        ## wheel + sdist into dist/
	$(PY) -m pip wheel --no-build-isolation --no-deps -w dist .

lint:         ## ruff lint + format check
	ruff check . && ruff format --check .

format:
	ruff format . && ruff check . --fix

test:         ## physics, back-end parity and Streamlit front-end tests
	$(PY) -m pytest -q

cpp-test:     ## GoogleTest suite for the C++ kernels
	cmake -S . -B build/cpptests -DFDTD_BUILD_TESTS=ON -DFDTD_PYTHON=OFF
	cmake --build build/cpptests -j 8
	ctest --test-dir build/cpptests --output-on-failure

e2e:          ## browser end-to-end tests (needs: playwright install chromium)
	$(PY) -m pytest -m e2e -q

validate:     ## 12-check analytic validation suite
	$(PY) -m fdtd --validate

demo:         ## the manual benchmark -> results/benchmark/
	$(PY) -m fdtd --config configs/benchmark.yaml

app:          ## interactive front end
	streamlit run app/streamlit_app.py

results:      ## every config + refinement, boundary and performance experiments (~10 min)
	for c in configs/*.yaml; do $(PY) -m fdtd --config $$c || exit 1; done
	cd experiments && $(PY) refinement.py && $(PY) boundaries.py && $(PY) performance.py

figures:      ## README figures and animation -> docs/images/
	$(PY) docs/make_figures.py
