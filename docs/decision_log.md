# Decision log

Design decisions, with the alternatives considered and the evidence behind each.

### D1. 2D TMz only (Ez, Hx, Hy)
The manual asks for a 2D solver. TMz keeps every interface condition scalar (Ez is
tangential to every boundary in the plane), so the Fresnel, transfer-matrix and Mie
references are exact for it. TEz would be the same code with ε ↔ μ swapped and is left
as future work. 1D is the special case `ny = 1` with periodic y, so one engine (and one
set of kernels) serves both.

### D2. Array layout `[i, j] = (x, y)`, C order, staggered shapes
`Ez (nx, ny)`, `Hx (nx, ny−1)`, `Hy (nx−1, ny)`. Each field stores only the nodes it
actually has, so there are no ghost values to keep consistent and PEC is simply "never
update the edge Ez nodes". Periodic y gives `Hx` an extra column instead of ghost
cells. The inner loop runs over `j` (contiguous), which is what the C++ kernels
vectorise.

### D3. NumPy reference kernels + C++ kernels with identical arithmetic
`fdtd/kernels.py` is the readable specification; `cpp/src/kernels.cpp` performs the same
operations in the same order. Parity is tested on scenes with CPML, TFSF, electric and
magnetic loss, periodic and PEC boundaries: the largest relative difference is
**1.0 × 10⁻¹⁵** (FMA contraction only). Every physics test runs on the C++ back end, and
the key ones on both.

### D4. pybind11 + scikit-build-core, no Eigen, no FFTW
The kernels are stencil loops over contiguous arrays: Eigen would add a dependency and
an extra copy layer for no gain, and FDTD needs no FFT (spectra come from running DFTs
on the fly, see D9). The binding takes NumPy arrays **in place** and validates dtype,
contiguity, size and writability before touching memory, then releases the GIL.

### D5. Roden–Gedney CPML (CFS stretching, recursive convolution)
Polynomial grading `m = 3`, `σ_max = 0.8(m+1)/(η₀Δu)`, `κ_max = 5`, `α_max = 0.05·2πf₀ε₀`,
12 cells. Measured worst-case reflection over 0–70° is **−94 dB** (manual limit: −40 dB).
Ablations (results/boundaries/cpml_ablation.csv) show:

- Removing κ costs about 9 dB at grazing incidence.
- Linear grading costs about 56 dB.
- α makes no difference for propagating waves, as expected: it targets evanescent and
  near-DC fields.

### D6. The graded sponge as the baseline absorber
A matched lossy layer (σ_m/μ₀ = σ/ε) is the classical alternative. Its σ was optimised
at normal incidence, its design target (×0.25 of the PML optimum, −32 dB). It is still
1000× worse than the CPML at normal incidence and degrades to about −7 dB at 70°,
because matching holds only for normal incidence. This motivates the PML.

### D7. Pulse bandwidth 30 % by default
With a 50 % bandwidth, 1.5 % of the pulse amplitude lies below the CFS corner frequency
(≈ 0.05 f₀). No CFS-CPML absorbs there, so in 1D that energy rings between the walls
for 60 000 steps. At 30 % the content there is < 10⁻⁴ and runs end after about 1 400
steps. The measurement band is still 0.55–1.45 f₀.

### D8. TFSF from an auxiliary 1D grid with the same Δx and Δt
The incident (Ez, Hy) comes from a 1D FDTD run, not from an analytic expression. For
propagation along x its numerical dispersion is identical to the main grid's, so the
TFSF identity holds to round-off. Measured leakage from an empty box is
**1.3 × 10⁻¹⁵** of the incident peak; an analytic incident field would leak at the
level of the dispersion error.

### D9. Running DFTs and flux planes instead of stored time series
Phasors are accumulated as `Σ F(tₙ) e^{iωtₙ} Δt`, with E at `nΔt` and H at
`(n+½)Δt`, so the half-step stagger is exact. Hy at the flux plane is the average of the
two neighbouring H nodes. Memory is O(n_freq × plane size), independent of run length.

### D10. Reflection from a reference run, not from field separation
R uses the scattered field (total minus a reference run in the incident medium) at a
plane between the source and the structure, and T is normalised by the same reference
run. The energy balance is then a real check: **|R + T − 1| ≤ 3 × 10⁻⁵** everywhere,
limited by DFT truncation and CPML reflection.

### D11. Averaged permittivity on interface nodes
An Ez node on an interface gets `(ε₁+ε₂)/2`, and cylinder cells get the area-weighted
mean from 8×8 sub-sampling. Without this, a staircased interface converges only to
first order. With it, every refinement quantity converges at **second order**
(observed orders 1.8–2.07, results/refinement).

### D12. Meep is not used; independent references are
Meep (the usual cross-check) needs conda, which is not available here, and comparing two
FDTD codes would not separate shared discretisation error from physics anyway. The
checks used instead:

- Closed-form references: Fresnel, transfer matrix, the Mie series, continuum cavity
  modes.
- Exact discrete identities that test the *implementation* rather than the
  approximation: the Yee dispersion relation (10⁻⁶), discrete cavity eigenfrequencies
  (7 × 10⁻⁷), the leapfrog energy invariant (4 × 10⁻¹⁶) and the magic time step
  (exact shift).

### D13. Skipping CPML auxiliary fields outside the layers (C++ only)
Outside a layer `b = 1, c = 0, κ = 1`, so ψ stays exactly zero and the stretched update
is plain Yee. Skipping ψ there is bit-for-bit identical and removes four of about
fifteen arrays from the memory traffic. Measured single-thread gains are in
results/performance (dotted curve vs solid). The NumPy reference keeps the uniform
update, deliberately.

### D14. OpenMP is optional, and the scaling is reported as measured
The loops are memory-bound: about 150 B of traffic per cell update at ~350 Mcell/s is
about 50 GB/s, close to the Apple M1's bandwidth. Extra threads therefore help most
for mid-size grids that fit in cache, and little for 1600². Threads start only above
32 768 cells.

### D15. Front end: Streamlit with explicit "Run" buttons
FDTD runs take 0.1–5 s, so unlike the optics app the sandbox does not re-run on every
widget change. A stale result is flagged when parameters change. Limits (400 k cells,
20 k steps) keep the sandbox interactive. The TFSF boundary is drawn and explained,
because the jump from total to scattered field across it looks like an artefact to
first-time users.
