<div align="center">

# 📡 FDTD Electromagnetic Solver

**A validated 2D TMz finite-difference time-domain solver for Maxwell's equations:
Yee scheme · convolutional PML · total-field/scattered-field plane waves ·
C++17/pybind11/OpenMP core · interactive Streamlit front end**

[![CI](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver/actions/workflows/ci.yml/badge.svg)](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![C++](https://img.shields.io/badge/C%2B%2B-17-00599C)
![Tests](https://img.shields.io/badge/tests-97%20%2B%205%20C%2B%2B-brightgreen)
![Validation](https://img.shields.io/badge/validation-12%2F12-brightgreen)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

<img src="docs/images/hero.png" alt="Ez snapshots: photonic nanojet behind a dielectric cylinder, double-slit interference, slab waveguide" width="100%">

<img src="docs/images/scattering.gif" alt="Animation: plane wave scattering from a dielectric cylinder" width="38%">
&nbsp;
<img src="docs/images/double_slit.gif" alt="Animation: double slit" width="38%">

</div>

---

## Contents

1. [What it is](#what-it-is)
2. [Results at a glance](#results-at-a-glance)
3. [Quick start](#quick-start)
4. [The front end](#the-front-end)
5. [Physics and mathematics](#physics-and-mathematics)
6. [Validation](#validation)
7. [Results](#results)
8. [Architecture](#architecture)
9. [Testing](#testing)
10. [Reproducing everything](#reproducing-everything)
11. [Limitations and roadmap](#limitations-and-roadmap)
12. [Citing, contributing, license](#citing-contributing-license)

---

## What it is

This is a time-domain electromagnetic simulator. You give it a 2D map of materials
(refractive index, conductivity) and a source; it marches Maxwell's equations forward
in time on a staggered Yee grid and records fields, spectra and power flow. It is the
same method used in commercial photonics and lithography tools (Lumerical FDTD, Meep),
written from scratch, kept small, and **validated against analytic physics at every
step**.

| | |
|---|---|
| **Solves** | TMz Maxwell equations (Ez, Hx, Hy) in 2D, and 1D as a special case |
| **Materials** | any ε_r(x, y) ≥ 1, electric conductivity σ(x, y) (lossy dielectrics, good conductors) |
| **Boundaries** | convolutional PML (−94 dB), graded sponge, PEC, periodic |
| **Sources** | point and line current sources; TFSF plane waves; Gaussian pulse or ramped CW |
| **Measures** | probes, running DFT field maps, Poynting flux → reflectance/transmittance spectra |
| **Speed** | C++17 kernels via pybind11, optional OpenMP, 6–10× the NumPy reference |
| **Front end** | Streamlit app: field sandbox with animation, R/T spectra, validation, theory |
| **Validated against** | Fresnel, transfer matrix, exact Yee dispersion, cavity eigenmodes, energy invariant, Mie series |

It is part of a semiconductor-engineering portfolio together with the
[Optical Diffraction Simulator](https://github.com/CommonCapital/Optical-Diffraction-Simulator) and the [Computational Lithography Simulator](https://github.com/CommonCapital/Computational-Lithography-Simulator).
The lithography simulator uses a thin-mask approximation; a rigorous field solver like this one
is the tool for checking where that approximation breaks down.

## Results at a glance

The manual's acceptance benchmark: a plane wave crosses an n = 1 → 1.5 interface,
with λ₀ = 1 µm, Δx = 25 nm (40 cells/λ), S = 0.9 and a 400 × 200 grid.

| criterion | target | measured |
|---|---|---|
| vacuum wave-speed error | < 1 % | **0.042 %** |
| reflectance vs Fresnel (R = 0.04) | error < 0.005 | **0.0016** worst over 0.69–1.84 µm (R(1 µm) = 0.03926) |
| energy balance \|R + T − 1\| | < 0.02 | **1.1 × 10⁻⁵** |
| absorbing-boundary reflection | < 0.01 | **2.0 × 10⁻⁵** (−94 dB) over 0–70° |
| grid refinement 20 / 40 / 80 / 160 cells/λ | converges | **second order** (p = 1.8–2.07) |
| NumPy vs C++ back ends | identical | **1.0 × 10⁻¹⁵** max relative difference |
| validation suite | | **12 / 12 checks pass** |

<p align="center"><img src="docs/images/benchmark_rt.png" width="92%" alt="Benchmark R and T vs wavelength"></p>

## Quick start

Requirements: Python ≥ 3.11, CMake ≥ 3.18 and a C++17 compiler. OpenMP is optional
(`brew install libomp` on macOS).

```bash
git clone https://github.com/CommonCapital/FDTD-Electromagnetic-Solver.git
cd FDTD-Electromagnetic-Solver
python -m venv .venv && source .venv/bin/activate
make install                 # pip install scikit-build-core pybind11 && pip install -e ".[dev]"
python -m fdtd --info        # shows whether the C++/OpenMP back end was built
python -m fdtd --validate    # 12 analytic checks, ~3 s
make app                     # opens the front end at http://localhost:8501
```

Without a compiler, everything still runs on the NumPy back end.

**As a library:**

```python
import numpy as np
from fdtd import C0, GaussianPulse, Simulation
from fdtd.geometry import cylinder

dx, lam = 25e-9, 1e-6
eps = cylinder(240, 240, dx, 120 * dx, 120 * dx, 0.5e-6, 1.0, 1.5**2)  # n = 1.5 rod
sim = Simulation(240, 240, dx, eps_r=eps)  # CPML on all sides
src = GaussianPulse(C0 / lam, 0.3 * C0 / lam)
sim.set_tfsf(30, 209, 30, 209, src)  # plane wave along +x
amp = sim.add_dft_region([C0 / lam])  # |Ez(ω)| map
sim.run(1500)
print(sim.backend, f"{sim.cell_updates_per_second() / 1e6:.0f} Mcell/s")
```

**From a config file:**

```bash
python -m fdtd --config configs/benchmark.yaml     # -> results/benchmark/{metrics.json, spectrum.csv, rt.png}
```

| config | scenario |
|---|---|
| `benchmark.yaml` | the manual's benchmark (n = 1 → 1.5, 400 × 200) |
| `slab.yaml` | Fabry–Pérot slab, n = 2, 300 nm, vs the transfer matrix |
| `antireflection.yaml` | quarter-wave AR coating on glass |
| `cpml.yaml` | CPML reflection vs angle and wavelength |
| `mie.yaml` | TFSF plane wave on a cylinder vs the Mie series |
| `cavity.yaml` | PEC cavity eigenfrequencies |
| `dispersion.yaml` | 1D phase velocity and 2D anisotropy |

## The front end

`streamlit run app/streamlit_app.py` opens a five-tab app.

| tab | what you can do |
|---|---|
| **Field sandbox** | Five scenes: dielectric cylinder (TFSF), point source, double slit, slab waveguide, glass interface. You can change index, size, wavelength, resolution, Courant number, boundary type and back end. Press *Run* to get Ez snapshots with a time slider, the steady-state \|Ez(f₀)\| map, a probe trace, a GIF animation and an NPZ download. |
| **R / T spectra** | A stack of 0–3 layers on a substrate. FDTD R(λ) and T(λ) are plotted against Fresnel or the transfer matrix, with a CSV download. |
| **Validation** | Runs the 12-check suite live and shows a pass/fail table. |
| **Benchmark results** | Every stored result figure. |
| **Theory** | The governing equations (KaTeX). |

<p align="center">
<img src="docs/images/app_sandbox.png" width="49%" alt="Sandbox tab: cylinder scattering">
<img src="docs/images/app_double_slit.png" width="49%" alt="Sandbox tab: double slit with animation">
</p>
<p align="center">
<img src="docs/images/app_rt.png" width="49%" alt="R/T tab">
<img src="docs/images/app_validation.png" width="49%" alt="Validation tab: 12/12">
</p>

The UI is tested in two ways:

- **22 headless AppTest tests**: every preset, the run and stale-result logic,
  bad-input errors, back-end switching, the R/T and validation tabs.
- **6 Playwright tests** in a real browser, which also produce the screenshots above.

Bad input disables *Run* and shows an error. For example, a grid over 400 000 cells, a
refractive index below 1, or a cylinder that does not fit inside the TFSF box.

<p align="center"><img src="docs/images/gallery.png" width="100%" alt="Gallery of all five sandbox scenes: snapshots and steady-state amplitude"></p>

## Physics and mathematics

### Maxwell's equations in TMz form

With ∂/∂z = 0 and E = Ez ẑ, the curl equations decouple into three scalar equations.
σ* is a magnetic conductivity, used only inside sponge layers.

```math
\mu_0\frac{\partial H_x}{\partial t} + \sigma^{*}H_x = -\frac{\partial E_z}{\partial y},\qquad
\mu_0\frac{\partial H_y}{\partial t} + \sigma^{*}H_y = \frac{\partial E_z}{\partial x},
```

```math
\varepsilon\frac{\partial E_z}{\partial t} + \sigma E_z = \frac{\partial H_y}{\partial x} - \frac{\partial H_x}{\partial y} - J_z .
```

### The Yee scheme

<img align="right" src="docs/images/yee_cell.png" width="36%" alt="Yee cell">

Ez lives on grid nodes at integer time steps. Hx and Hy live half a cell away and
half a step later. Every derivative is then a centred difference, which makes the
scheme **second-order accurate in space and time** and keeps the discrete fields
divergence-free:

```math
H_x\big|_{i,j+\frac12}^{n+\frac12} = D_a H_x\big|_{i,j+\frac12}^{n-\frac12} - D_b\,\frac{E_z|_{i,j+1}^{n}-E_z|_{i,j}^{n}}{\Delta y}
```

```math
H_y\big|_{i+\frac12,j}^{n+\frac12} = D_a H_y\big|_{i+\frac12,j}^{n-\frac12} + D_b\,\frac{E_z|_{i+1,j}^{n}-E_z|_{i,j}^{n}}{\Delta x}
```

```math
E_z\big|_{i,j}^{n+1} = C_a E_z\big|_{i,j}^{n} + C_b\left(\frac{H_y|_{i+\frac12,j}^{n+\frac12}-H_y|_{i-\frac12,j}^{n+\frac12}}{\Delta x} - \frac{H_x|_{i,j+\frac12}^{n+\frac12}-H_x|_{i,j-\frac12}^{n+\frac12}}{\Delta y}\right)
```

Losses are treated semi-implicitly (time-averaged), which is unconditionally stable
for any σ:

```math
C_a=\frac{1-\frac{\sigma\Delta t}{2\varepsilon}}{1+\frac{\sigma\Delta t}{2\varepsilon}},\quad
C_b=\frac{\Delta t/\varepsilon}{1+\frac{\sigma\Delta t}{2\varepsilon}},\quad
D_a=\frac{1-\frac{\sigma^{*}\Delta t}{2\mu_0}}{1+\frac{\sigma^{*}\Delta t}{2\mu_0}},\quad
D_b=\frac{\Delta t/\mu_0}{1+\frac{\sigma^{*}\Delta t}{2\mu_0}}
```

### Stability (Courant–Friedrichs–Lewy)

```math
\Delta t = \frac{S}{c\sqrt{\Delta x^{-2}+\Delta y^{-2}}},\qquad 0<S\le 1 \quad(\text{here } S = 0.9)
```

In 1D, S = cΔt/Δx = 1 is the "magic time step": the scheme becomes exact and a pulse
shifts by precisely one cell per step. This is a GoogleTest and a pytest test.

### Numerical dispersion

A discrete plane wave e^{i(k·r − ωt)} satisfies the update equations only if

```math
\left[\frac{\sin(\omega\Delta t/2)}{c\,\Delta t}\right]^2=\left[\frac{\sin(k_x\Delta x/2)}{\Delta x}\right]^2+\left[\frac{\sin(k_y\Delta y/2)}{\Delta y}\right]^2 .
```

So waves on the grid travel slightly slower than c, and in 2D the speed depends on the
direction (anisotropy). The relative phase-velocity error is ≈ (kΔx)²/24 · (1 − S²) in
1D, i.e. **second order**. The solver reproduces this relation to 10⁻⁶ (1D) and
1.6 × 10⁻⁴ (2D, every angle), which proves the stencil is implemented exactly.

<p align="center"><img src="docs/images/dispersion.png" width="85%" alt="Numerical dispersion: 1D and 2D anisotropy"></p>

### Discrete energy conservation

In a closed, lossless PEC box the leapfrog scheme conserves the quantity

```math
W^{n} = \tfrac12\sum \varepsilon\,E_z^{n}E_z^{n+1}\,\Delta x\Delta y + \tfrac12\sum\mu_0\,\lvert H^{n+\frac12}\rvert^2\,\Delta x\Delta y
```

**exactly** (not just to O(Δt²)): measured drift over 1500 steps is 4.4 × 10⁻¹⁶. The
naive sum of squares ½εE² + ½μH² oscillates at O(Δt²) and is not conserved.

### Convolutional perfectly matched layer (CPML)

A PML stretches the coordinate perpendicular to the boundary into the complex plane,
so outgoing waves decay without reflecting, at any angle and frequency in the
continuum. The complex-frequency-shifted (CFS) stretching factor is

```math
s_u(\omega)=\kappa_u+\frac{\sigma_u}{\alpha_u+i\omega\varepsilon_0},\qquad \partial_u \;\to\; \frac{1}{s_u}\,\partial_u .
```

In the time domain, 1/s_u becomes a convolution, evaluated recursively with one
auxiliary field ψ per derivative (Roden & Gedney, 2000):

```math
\psi^{n+1}=b\,\psi^{n}+c\,\frac{\partial F}{\partial u},\qquad
b=e^{-\left(\frac{\sigma}{\kappa}+\alpha\right)\frac{\Delta t}{\varepsilon_0}},\qquad
c=\frac{\sigma\,(b-1)}{\sigma\kappa+\kappa^2\alpha},
```

and the update uses (∂F/∂u)/κ + ψ in place of ∂F/∂u. The profiles are graded
polynomially over the layer depth d ∈ [0, L]:

```math
\sigma(d)=\sigma_{\max}\left(\tfrac{d}{L}\right)^{m},\quad
\kappa(d)=1+(\kappa_{\max}-1)\left(\tfrac{d}{L}\right)^{m},\quad
\alpha(d)=\alpha_{\max}\left(1-\tfrac{d}{L}\right),\quad
\sigma_{\max}=\frac{0.8\,(m+1)}{\eta_0\,\Delta u}
```

with m = 3, κ_max = 5, α_max = 0.05·2πf₀ε₀ and L = 12 cells.

### Total-field / scattered-field (TFSF) plane waves

Inside a box, the grid holds the **total** field; outside it holds only the
**scattered** field. On the box faces, the update stencils straddle the two regions
and are corrected with the known incident field. For example, on the left face
x = i₀Δx:

```math
H_y\big|_{i_0-\frac12}^{n+\frac12} \mathrel{-}= \frac{\Delta t}{\mu_0\Delta x}E_z^{\rm inc}\big|_{i_0}^{n},\qquad
E_z\big|_{i_0}^{n+1} \mathrel{-}= \frac{C_b}{\Delta x}H_y^{\rm inc}\big|_{i_0-\frac12}^{n+\frac12}
```

The y faces get the analogous Hx corrections. The incident field comes from an
**auxiliary 1D FDTD grid with the same Δx and Δt**, so its numerical dispersion
matches the main grid exactly. An empty box therefore leaks **1.3 × 10⁻¹⁵** of the
incident field, which is round-off.

### Sources and spectra

The Gaussian-modulated sine below has no DC component, so it leaves no static charge
behind:

```math
J_z(t)=\sin\!\big(2\pi f_0 (t-t_0)\big)\,e^{-\left((t-t_0)/\tau\right)^2},\qquad \tau=\frac{1}{\pi\,\Delta f},\quad t_0=5\tau
```

Spectra come from running DFTs accumulated during the run. E is sampled at nΔt and H
at (n+½)Δt:

```math
\tilde F(\omega)=\sum_n F(t_n)\,e^{i\omega t_n}\,\Delta t ,\qquad
S_x(\omega)=\tfrac12\,\mathrm{Re}\!\left[-\tilde E_z\,\tilde H_y^{*}\right]
```

R and T are ratios of flux through planes. The reflected field is isolated by
subtracting a reference run in the incident medium:

```math
R(\omega)=\frac{-\,S_x[\tilde E-\tilde E_{\rm ref},\,\tilde H-\tilde H_{\rm ref}](x_R)}{S_x[\tilde E_{\rm ref},\tilde H_{\rm ref}](x_R)},\qquad
T(\omega)=\frac{S_x[\tilde E,\tilde H](x_T)}{S_x[\tilde E_{\rm ref},\tilde H_{\rm ref}](x_T)}
```

### Analytic references

**Fresnel** (normal incidence):

```math
R=\left(\frac{n_1-n_2}{n_1+n_2}\right)^2,\qquad T=1-R \qquad (n = 1\to 1.5:\; R = 0.04)
```

**Transfer matrix** for a stack of layers (index n_j, thickness d_j, phase δ_j = k₀n_jd_j):

```math
M=\prod_j\begin{pmatrix}\cos\delta_j & -\tfrac{i}{n_j}\sin\delta_j\\ -i n_j\sin\delta_j & \cos\delta_j\end{pmatrix},\qquad
r=\frac{n_0M_{11}+n_0n_sM_{12}-M_{21}-n_sM_{22}}{n_0M_{11}+n_0n_sM_{12}+M_{21}+n_sM_{22}}
```

**PEC cavity** (a × b), in the continuum and on the Yee grid:

```math
f_{mn}=\frac{c}{2}\sqrt{\left(\tfrac{m}{a}\right)^2+\left(\tfrac{n}{b}\right)^2},\qquad
\sin\!\left(\pi f_{mn}^{\rm Yee}\Delta t\right)=c\Delta t\sqrt{\frac{\sin^2(\tfrac{m\pi\Delta x}{2a})}{\Delta x^2}+\frac{\sin^2(\tfrac{n\pi\Delta y}{2b})}{\Delta y^2}}
```

**Mie series** for a dielectric cylinder (radius a, relative index m, size x = ka)
under a TMz plane wave e^{ikx}:

```math
E_z=\begin{cases}\displaystyle\sum_n i^n c_n J_n(mk\rho)\,e^{in\phi}, & \rho<a\\[2mm]
\displaystyle e^{ikx}+\sum_n i^n a_n H^{(1)}_n(k\rho)\,e^{in\phi}, & \rho>a\end{cases}
\qquad
a_n=\frac{m\,J_n(x)J_n'(mx)-J_n'(x)J_n(mx)}{H_n^{(1)\prime}(x)J_n(mx)-m\,H^{(1)}_n(x)J_n'(mx)}
```

## Validation

`python -m fdtd --validate` (and the app's Validation tab) runs these checks in about
3 s:

| # | check | reference | measured | tolerance |
|---|---|---|---|---|
| 1 | vacuum phase velocity | c | 4.2 × 10⁻⁴ | 10⁻² (manual) |
| 2 | 1D numerical dispersion | exact Yee relation | 9.9 × 10⁻⁷ | 10⁻⁴ |
| 3 | 2D dispersion anisotropy | 2D Yee relation + H₀ phase | 1.5 × 10⁻⁴ | 10⁻³ |
| 4 | interface n = 1 → 1.5 | Fresnel R = 0.04 | 1.6 × 10⁻³ | 5 × 10⁻³ (manual) |
| 5 | energy balance | R + T = 1 | 1.2 × 10⁻⁵ | 2 × 10⁻² (manual) |
| 6 | dielectric slab (80 cells/λ) | transfer matrix | 6.1 × 10⁻³ | 10⁻² |
| 7 | PEC cavity modes | exact discrete eigenfrequencies | 9.1 × 10⁻⁹ | 10⁻⁴ |
| 8 | energy invariant (closed box) | exact leapfrog invariant | 4.4 × 10⁻¹⁶ | 10⁻¹⁰ |
| 9 | CPML reflection, 0–70° | large-domain reference run | 1.9 × 10⁻⁵ | 10⁻² (manual) |
| 10 | TFSF leakage | empty box → zero scattered field | 1.3 × 10⁻¹⁵ | 10⁻¹⁰ |
| 11 | Mie cylinder | Mie series | 0.53 % | 3 % |
| 12 | NumPy vs C++ | identical arithmetic | 1.0 × 10⁻¹⁵ | 10⁻¹¹ |

Checks 2, 7, 8, 10 and 12 compare against **exact identities of the discrete
scheme**, so they test the implementation with no discretisation error mixed in.
Checks 1, 4, 6, 9 and 11 compare against continuum physics and therefore measure the
method's accuracy.

<p align="center"><img src="docs/images/mie.png" width="100%" alt="FDTD vs Mie series for a dielectric cylinder"></p>

## Results

### Grid refinement: second-order convergence

The manual asks for 20 / 40 / 80 cells per wavelength; 160 is added here. Every error
falls by 4× when Δx halves:

| cells/λ | interface \|R − R_F\| | slab \|R − R_TMM\| | phase-velocity error | Mie field L2 |
|---|---|---|---|---|
| 20 | 6.4 × 10⁻³ | 9.9 × 10⁻² | 1.7 × 10⁻³ | 2.2 % |
| 40 | 1.6 × 10⁻³ | 2.5 × 10⁻² | 4.2 × 10⁻⁴ | 0.53 % |
| 80 | 3.8 × 10⁻⁴ | 6.1 × 10⁻³ | 1.0 × 10⁻⁴ | 0.14 % |
| 160 | 1.0 × 10⁻⁴ | 1.5 × 10⁻³ | 2.6 × 10⁻⁵ | 0.039 % |
| **observed order** | 2.03 · 2.04 · 1.89 | 2.01 · 2.01 · 2.00 | 2.02 · 2.01 · 1.96 | 2.07 · 1.93 · 1.82 |

<p align="center"><img src="docs/images/refinement.png" width="62%" alt="Refinement study"></p>

The slab converges at exactly second order but has the largest error. The wave makes
several passes through n = 2, where there are only half as many cells per wavelength,
and the error is a phase error that accumulates.

<p align="center">
<img src="docs/images/slab_rt.png" width="49%" alt="Slab vs transfer matrix">
<img src="docs/images/antireflection_rt.png" width="49%" alt="Quarter-wave anti-reflection coating">
</p>

The quarter-wave anti-reflection coating (n_c = √1.5) brings R at 1 µm from 4 % down
to 4.1 × 10⁻⁵. This matches the transfer matrix (4.2 × 10⁻⁵) for the coating as
gridded: 16 cells, i.e. 200 nm instead of 204 nm.

### Absorbing boundaries: CPML vs sponge vs PEC

A point source sits 40 cells from the layer. Ten probes, 2 cells in front of the
layer, see reflections at incidence angles of 0–70°. The error is measured against a
reference run on a domain so large that its walls are causally invisible.

| 12-cell layer | normal incidence | worst over 0–70° |
|---|---|---|
| **CPML** (κ = 5, α > 0, m = 3) | **−96.5 dB** | **−94.2 dB** |
| CPML without κ stretching | −96.9 dB | −85.6 dB |
| plain PML (κ = 1, α = 0) | −97.0 dB | −81.5 dB |
| CPML with linear grading (m = 1) | −40.6 dB | −38.1 dB |
| graded sponge, σ optimised | −31.9 dB | −7.0 dB |

<p align="center"><img src="docs/images/boundaries_angle_wavelength.png" width="100%" alt="Reflection vs angle, wavelength and time"></p>

<p align="center">
<img src="docs/images/boundaries_thickness.png" width="46%" alt="Reflection vs thickness">
<img src="docs/images/cpml_vs_pec.png" width="52%" alt="CPML vs sponge vs PEC snapshots">
</p>

A matched sponge (σ*/μ₀ = σ/ε) is reflectionless only at normal incidence. At 70° it
reflects about 45 % at any thickness, which is the reason the PML was invented. The κ
stretching matters at grazing incidence (+9 dB over a plain PML). The CFS α makes no
difference for these propagating waves; it is there for evanescent and low-frequency
fields.

### PEC cavity eigenmodes

A 1.0 × 0.75 µm PEC box rings down after a broadband pulse. The spectral peaks are
refined by maximising the DFT amplitude under a Blackman–Harris window.

| mode | measured [THz] | discrete Yee [THz] | continuum [THz] | error vs Yee |
|---|---|---|---|---|
| TM₁₁ | 249.8031 | 249.8031 | 249.8270 | < 10⁻⁸ |
| TM₂₁ | 360.2152 | 360.2152 | 360.3057 | < 10⁻⁸ |
| TM₁₂ | 426.5670 | 426.5670 | 426.9046 | < 10⁻⁸ |
| TM₃₁ | 491.6654 | 491.6658 | 492.1022 | 7 × 10⁻⁷ |

<p align="center"><img src="docs/images/cavity.png" width="80%" alt="Cavity spectrum"></p>

The measured frequencies sit on the **discrete** eigenfrequencies; the gap to the
continuum values (≤ 0.09 %) is pure numerical dispersion. TM₃₁ is slightly perturbed
by the nearby TM₂₂ peak (499 THz).

### Performance: NumPy vs C++ / OpenMP

Million cell updates per second on an Apple M1 (4P + 4E cores, 8 GB), N × N grid with
CPML on all sides. Each figure is the median of three fresh processes.

| grid | NumPy | C++ 1 thread (before ψ-skip) | **C++ 1 thread** | C++ best (threads) | speed-up 1 thread / best |
|---|---|---|---|---|---|
| 100² | 55 | 262 | **327** | 328 (2) | 5.9× / 5.9× |
| 200² | 64 | 291 | **411** | 431 (4) | 6.4× / 6.8× |
| 400² | 54 | 279 | **411** | **663** (4) | 7.6× / **12.3×** |
| 800² | 44 | 234 | **347** | 383 (2) | 7.9× / 8.7× |
| 1600² | 31 | 227 | **335** | 353 (8) | 10.7× / 11.3× |

The "before ψ-skip" column is a single run of the earlier kernel.

<p align="center"><img src="docs/images/throughput.png" width="62%" alt="Throughput"></p>

The C++ kernels perform the same arithmetic as the NumPy reference (relative
difference 10⁻¹⁵) but fuse each update into a single pass over memory. Outside the
CPML layers they also skip the auxiliary ψ fields, which are exactly zero there. That
removes 4 of about 15 arrays from the memory traffic and is bit-for-bit identical
(dotted line: before this optimisation).

The update moves about 150 bytes per cell, so large grids are **memory-bandwidth
bound**. Extra OpenMP threads help most for mid-size grids that fit in cache, and
little at 1600². These are honest laptop numbers, the median of three runs each.

## Architecture

```mermaid
flowchart LR
    subgraph UI[Front end]
      A[Streamlit app<br/>app/streamlit_app.py]
    end
    subgraph PY[Python package fdtd]
      E[explorer.py<br/>scenes, limits] --> S
      SC[scenarios.py<br/>validation scenarios] --> S
      V[validation.py<br/>12 checks] --> SC
      CLI[cli.py / simulate.py<br/>YAML configs] --> SC
      S[solver.py<br/>Simulation] --> K{back end}
      S --> M[monitors.py<br/>probes, DFT, flux]
      S --> T[tfsf.py<br/>aux 1D grid]
      S --> P[cpml.py<br/>profiles]
      AN[analysis.py<br/>Fresnel, TMM, Mie,<br/>dispersion, cavity] -.reference.-> SC
    end
    subgraph CPP[C++17]
      K -->|numpy| KP[kernels.py<br/>reference]
      K -->|cpp| B[bindings.cpp<br/>pybind11] --> KC[kernels.cpp<br/>OpenMP]
      G[GoogleTest] --> KC
    end
    A --> E & SC & V
```

```
02_fdtd_solver/
├── fdtd/                 Python package
│   ├── solver.py         Simulation: grid, materials, coefficients, run loop
│   ├── kernels.py        NumPy reference update (the specification)
│   ├── cpml.py           CPML grading and coefficients
│   ├── tfsf.py           total-field/scattered-field plane waves
│   ├── monitors.py       probes, running DFTs, Poynting flux
│   ├── sources.py        Gaussian pulse, ramped CW
│   ├── geometry.py       interfaces, slabs, sub-sampled cylinders, sponge layers
│   ├── analysis.py       Fresnel, transfer matrix, dispersion, cavity modes, Mie series
│   ├── scenarios.py      validation scenarios (measured + reference)
│   ├── validation.py     the 12-check suite
│   ├── explorer.py       sandbox back end for the app
│   ├── plotting.py, io.py, simulate.py, cli.py
├── cpp/
│   ├── include/fdtd/kernels.hpp, src/kernels.cpp   C++17 kernels (+ OpenMP)
│   ├── src/bindings.cpp                           pybind11 module fdtd._core
│   └── tests/test_kernels.cpp                     GoogleTest
├── app/streamlit_app.py  front end
├── configs/              YAML scenarios
├── experiments/          refinement, boundaries, performance
├── tests/                pytest (physics, parity, CLI, AppTest) + e2e/ (Playwright)
├── notebooks/            fdtd_walkthrough.ipynb
├── docs/                 report.md, decision_log.md, make_figures.py, images/
├── results/              measured outputs (CSV / JSON / PNG)
└── CMakeLists.txt, pyproject.toml (scikit-build-core), Makefile
```

**Design notes.** Full reasoning is in [docs/decision_log.md](docs/decision_log.md).

- The NumPy kernels are the specification; the C++ kernels must reproduce them to
  round-off.
- The incident field for TFSF is computed on a matched 1D grid rather than
  analytically.
- R and T use a reference run rather than field separation.
- Meep is not used as a cross-check. Exact discrete identities plus closed-form physics
  are stronger tests.

## Testing

| suite | count | what it covers |
|---|---|---|
| `tests/test_core.py` | 26 | sources, CPML profiles, geometry, analytic references, input validation, I/O |
| `tests/test_physics.py` | 24 | every physics claim above, on both back ends where relevant |
| `tests/test_backends.py` | 9 | NumPy ↔ C++ parity (CPML / PEC / periodic / lossy), argument validation, speed |
| `tests/test_cli.py` | 10 | validation suite, every scenario runner, CLI modes |
| `tests/test_app.py` | 22 | Streamlit AppTest: presets, runs, errors, tabs |
| `tests/e2e/` | 6 | Playwright: the real app in a browser |
| `cpp/tests/` (GoogleTest) | 5 | magic time step, energy invariant, PEC edges, periodic symmetry, threads |

```bash
make lint          # ruff check + format
make test          # 91 tests, ~30 s
make cpp-test      # GoogleTest via CMake/CTest
make e2e           # Playwright (playwright install chromium; or --browser-channel chrome)
```

CI (GitHub Actions) runs lint and the test suite on Ubuntu and macOS with Python 3.11
and 3.12, plus the GoogleTest suite and the browser tests.

## Reproducing everything

```bash
make results     # every config + refinement, boundary study, performance (~10 min)
make figures     # regenerates docs/images (hero, gallery, GIFs, copies of result plots)
SAVE_SCREENSHOTS=docs/images pytest -m e2e --browser-channel chrome   # app screenshots
jupyter nbconvert --to notebook --execute --inplace notebooks/fdtd_walkthrough.ipynb
```

Every result directory has a `metrics.json` with full provenance: config, git commit,
library versions, C++/OpenMP back end and hardware.

## Limitations and roadmap

- **Materials.** Non-dispersive media only (ε_r ≥ 1). Metals are modelled as a large σ,
  which is fine for an opaque screen but not for plasmonics. *Next:* Drude/Lorentz
  auxiliary differential equations.
- **Polarisation.** TMz only. TEz is the dual (swap ε ↔ μ), and full 3D is a larger
  step.
- **TFSF.** Normal incidence along +x only; oblique incidence needs an
  interpolated incident grid.
- **Geometry.** Uniform grid; curved surfaces use ε-averaging (second order for
  dielectrics), not conformal PEC.
- **Performance.** Memory-bound on the M1. Further gains would come from temporal
  blocking or float32 storage, both at an accuracy or complexity cost.

## Citing, contributing, license

- **Cite:** see [CITATION.cff](CITATION.cff).
- **Contribute:** see [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) and [SECURITY.md](SECURITY.md).
- **Changes:** [CHANGELOG.md](CHANGELOG.md).
- **Technical report:** [docs/report.md](docs/report.md).
- **License:** [MIT](LICENSE) © 2026 CommonCapital.

References: K. S. Yee, *IEEE Trans. Antennas Propag.* 14, 302 (1966) ·
J. A. Roden & S. D. Gedney, *Microw. Opt. Technol. Lett.* 27, 334 (2000) ·
A. Taflove & S. C. Hagness, *Computational Electrodynamics*, 3rd ed. (Artech House, 2005) ·
C. F. Bohren & D. R. Huffman, *Absorption and Scattering of Light by Small Particles* (Wiley, 1983).
# FDTD-Electromagnetic-Solver
