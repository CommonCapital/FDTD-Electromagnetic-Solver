# Technical report: a validated 2D TMz FDTD solver

*Part of a semiconductor-engineering portfolio ([FDTD Electromagnetic Solver](https://github.com/CommonCapital/FDTD-Electromagnetic-Solver)). Every number below was measured
with the code in this repository on an Apple M1 (8 GB, 4 performance + 4 efficiency
cores), Python 3.12, NumPy 2.5, Apple clang 21 with OpenMP. The raw data are in
`results/`.*

## 1. Goal and acceptance criteria

The manual asks for a 2D electromagnetic FDTD solver with a perfectly matched layer and
a C++ port, validated on a plane wave crossing an n = 1 → 1.5 interface:
λ₀ = 1 µm, Δx = 25 nm (40 cells per wavelength), Courant number S = 0.9, 400 × 200 grid.

| criterion (manual) | limit | measured | |
|---|---|---|---|
| vacuum speed error | < 1 % | 4.2 × 10⁻⁴ (1D, 40 cells/λ) | ✅ |
| reflectance error vs Fresnel | < 0.005 | 1.57 × 10⁻³ (worst, 0.69–1.84 µm) | ✅ |
| energy balance \|R + T − 1\| | < 0.02 | 1.1 × 10⁻⁵ | ✅ |
| boundary reflection | < 0.01 (−40 dB) | 2.0 × 10⁻⁵ (−94 dB, 0–70°) | ✅ |
| grid refinement 20/40/80 cells/λ | convergent | second order (p = 1.8–2.07) | ✅ |

## 2. Model

**Equations.** For TMz fields (Ez, Hx, Hy) in a linear, isotropic, non-dispersive
medium with conductivity σ and, in sponge layers only, magnetic conductivity σ*:

```
μ₀ ∂Hx/∂t + σ* Hx = −∂Ez/∂y
μ₀ ∂Hy/∂t + σ* Hy =  ∂Ez/∂x
ε  ∂Ez/∂t + σ  Ez =  ∂Hy/∂x − ∂Hx/∂y − Jz
```

**Discretisation.** Yee staggering: Ez sits at nodes (iΔx, jΔy) at times nΔt; Hx at
(i, j+½) and Hy at (i+½, j) at times (n+½)Δt. Central differences in space and time
make the leapfrog scheme second order in both. The loss term uses the semi-implicit
average (Eⁿ⁺¹ + Eⁿ)/2, which gives the coefficients

```
Ca = (1 − σΔt/2ε)/(1 + σΔt/2ε),    Cb = (Δt/ε)/(1 + σΔt/2ε).
```

**Stability and dispersion.** The time step is Δt = S / (c √(Δx⁻² + Δy⁻²)) with
S = 0.9 (S ≤ 1 is stable). Plane waves obey the discrete dispersion relation

```
[sin(ωΔt/2)/(cΔt)]² = [sin(kₓΔx/2)/Δx]² + [sin(k_yΔy/2)/Δy]²,
```

which is used as an *exact* reference for the implementation (§4).

**Boundaries.** The options are PEC (edge Ez never updated), periodic in y, or the
Roden–Gedney CPML. The CPML uses the stretched coordinate s = κ + σ/(α + iωε₀),
implemented by recursive convolution with auxiliary ψ fields:

```
ψⁿ⁺¹ = b ψⁿ + c ∂F,   b = exp(−(σ/κ + α)Δt/ε₀),   c = σ(b − 1)/(σκ + κ²α),
```

The grading is polynomial (m = 3) with σ_max = 0.8(m+1)/(η₀Δx), κ_max = 5 and
α_max = 0.05·2πf₀ε₀; the default thickness is 12 cells.

**Sources.**
- Soft current sources, Ez −= Cb·Jz(t_{n+½}), at a point or along a line.
- Total-field/scattered-field plane waves, with the incident field taken from an
  auxiliary 1D grid that has the same Δx and Δt.
- Waveforms: a Gaussian-modulated sine with τ = 1/(πΔf) and t₀ = 5τ (no DC
  component), or a ramped CW.

**Monitors.**
- Probes record a single node every step.
- Running DFTs accumulate F(ω) = Σ F(tₙ) e^{iωtₙ} Δt, with E sampled at nΔt and H at
  (n+½)Δt.
- Flux planes give S_x(ω) = ½ Re(−Ez Hy*) summed over the plane.

## 3. Implementation

| layer | content |
|---|---|
| `fdtd/kernels.py` | NumPy reference update (specification) |
| `cpp/src/kernels.cpp` | C++17 kernels, identical arithmetic, OpenMP, ψ skipped outside CPML |
| `cpp/src/bindings.cpp` | pybind11, in-place on NumPy arrays, validates dtype/shape/contiguity, releases the GIL |
| `fdtd/solver.py` | `Simulation`: materials, coefficients, sources, monitors, TFSF, run loop |
| `fdtd/scenarios.py` | the validation scenarios, each returning measured and reference values |
| `fdtd/validation.py` | 12 checks with tolerances, used by CLI, app and tests |
| `app/streamlit_app.py` | front end (sandbox, R/T, validation, results, theory) |

## 4. Validation

Each check compares against a closed-form solution or an exact identity of the
discrete scheme. Exact discrete identities matter here: they test the *code* without
mixing in discretisation error.

| check | reference | measured | tolerance |
|---|---|---|---|
| vacuum phase velocity | c | 4.2 × 10⁻⁴ | 10⁻² |
| 1D numerical dispersion | discrete relation | 9.9 × 10⁻⁷ | 10⁻⁴ |
| 2D dispersion vs angle | discrete relation + H₀ phase | 1.6 × 10⁻⁴ | 10⁻³ |
| interface n = 1 → 1.5 | Fresnel R = 0.04 | 1.6 × 10⁻³ | 5 × 10⁻³ |
| energy balance | R + T = 1 | 1.2 × 10⁻⁵ | 2 × 10⁻² |
| dielectric slab (80 cells/λ) | transfer matrix | 6.1 × 10⁻³ | 10⁻² |
| PEC cavity modes | discrete eigenfrequencies | ≤ 7 × 10⁻⁷ | 10⁻⁴ |
| energy invariant (closed box) | ½εEⁿEⁿ⁺¹ + ½μ\|Hⁿ⁺½\|² | 4.4 × 10⁻¹⁶ | 10⁻¹⁰ |
| CPML reflection | large-domain reference run | 1.9 × 10⁻⁵ | 10⁻² |
| TFSF leakage | empty box | 1.3 × 10⁻¹⁵ | 10⁻¹⁰ |
| Mie cylinder (r = 0.4 µm, n = 1.5) | Mie series | 0.53 % L2 | 3 % |
| NumPy vs C++ | identical arithmetic | 1.0 × 10⁻¹⁵ | 10⁻¹¹ |

There are 97 automated tests in all:

- 26 unit tests
- 24 physics tests
- 9 back-end tests
- 10 CLI/validation tests
- 22 Streamlit AppTest tests
- 6 Playwright browser tests

plus 5 GoogleTest tests on the C++ kernels:

- magic time step: exact shift
- discrete energy invariant
- PEC edges
- periodic uniformity
- thread count

## 5. Results

### 5.1 The manual benchmark
At λ = 1 µm the measured reflectance is R = 0.03926 and T = 0.96075, against 0.04 and
0.96 from Fresnel. Over 0.69–1.84 µm the worst errors are 1.57 × 10⁻³ (R) and
1.58 × 10⁻³ (T), while |R + T − 1| ≤ 1.1 × 10⁻⁵. The run (400 × 200 cells,
2 × 2300 steps) takes 1.4 s with the C++ back end. The R error falls with wavelength
as (Δx/λ)², which is the interface discretisation, not a boundary artefact.

### 5.2 Grid refinement (20 / 40 / 80 / 160 cells per wavelength)

| cells/λ | interface R err | slab R err | speed err | Mie L2 |
|---|---|---|---|---|
| 20 | 6.4 × 10⁻³ | 9.9 × 10⁻² | 1.7 × 10⁻³ | 2.2 × 10⁻² |
| 40 | 1.6 × 10⁻³ | 2.5 × 10⁻² | 4.2 × 10⁻⁴ | 5.3 × 10⁻³ |
| 80 | 3.8 × 10⁻⁴ | 6.1 × 10⁻³ | 1.0 × 10⁻⁴ | 1.4 × 10⁻³ |
| 160 | 1.0 × 10⁻⁴ | 1.5 × 10⁻³ | 2.6 × 10⁻⁵ | 3.9 × 10⁻⁴ |
| observed order | 2.03, 2.04, 1.89 | 2.01, 2.01, 2.00 | 2.02, 2.01, 1.96 | 2.07, 1.93, 1.82 |

All four quantities converge at the scheme's formal second order. The slab error is the
largest because it accumulates phase over several passes inside n = 2, where there are
only half as many cells per wavelength.

### 5.3 Absorbing boundaries

| layer (12 cells) | normal incidence | worst over 0–70° |
|---|---|---|
| CPML (κ = 5, α > 0, m = 3) | −96.5 dB | −94.2 dB |
| CPML without κ | −96.9 dB | −85.6 dB |
| plain PML (κ = 1, α = 0) | −97.0 dB | −81.5 dB |
| CPML, linear grading | −40.6 dB | −38.1 dB |
| graded sponge, σ optimised | −31.9 dB | −7.0 dB |
| PEC wall | (total reflection) | |

CPML reflection drops from 2.8 × 10⁻² at 4 cells to 4.3 × 10⁻⁶ at 20 cells. Even at
20 cells the sponge stays above 1.8 × 10⁻² at normal incidence and 0.35 at grazing
incidence.

### 5.4 Cavity, dispersion, Mie
- **Cavity.** In a 1.0 × 0.75 µm PEC box, the first four modes match the discrete
  eigenfrequencies to ≤ 7 × 10⁻⁷ and the continuum values to ≤ 9 × 10⁻⁴. The
  difference between the two is the grid's numerical dispersion.
- **2D anisotropy.** At 10 cells/λ the phase velocity is 1.0 % below c along the axes
  and 0.16 % below at 45°. The measurement tracks the discrete relation to 1.6 × 10⁻⁴.
- **Mie.** For r = 500 nm and n = 1.5 at λ = 1 µm, the total-field map agrees with the
  Mie series to 0.72 % (relative L2), including the forward focus ("photonic nanojet").

### 5.5 Performance
Million cell updates per second, median of three runs (`results/performance/`):

| grid | NumPy | C++ 1 thread, before ψ-skip | C++ 1 thread | C++ best (threads) |
|---|---|---|---|---|
| 100² | 55 | 262 | 327 | 328 (2) |
| 200² | 64 | 291 | 411 | 431 (4) |
| 400² | 54 | 279 | 411 | 663 (4) |
| 800² | 44 | 234 | 347 | 383 (2) |
| 1600² | 31 | 227 | 335 | 353 (8) |

- **C++ vs NumPy:** the C++ kernels are 5.9–10.7× faster on one thread and up to 12.3×
  faster with OpenMP.
- **Skipping ψ outside the CPML:** this adds 1.25–1.5× on one thread, with
  bit-identical results.
- **Thread scaling** is limited because the update is memory-bound. At ≈ 150 B per cell
  update, 350 Mcell/s is ≈ 50 GB/s, close to the M1's bandwidth. Threads help most at
  400², where the working set (≈ 20 MB) is cache-friendly.

## 6. Limitations
- Non-dispersive media only (ε_r ≥ 1). Metals are approximated by a large σ, which is
  fine for a screen but not for plasmonics; Drude/Lorentz ADE is future work.
- TMz only, uniform grid, no subcell PEC conformal treatment (cylinder cells use
  ε-averaging).
- TFSF injects at normal incidence along +x only.
- Throughput is measured on one laptop; numbers vary by about ±30 % between runs, and
  medians are reported.
