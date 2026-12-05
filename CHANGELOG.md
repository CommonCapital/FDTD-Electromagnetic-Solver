# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.0.0] - 2026-12-05

### Added
- 2D TMz Yee solver (`fdtd.Simulation`) with conductive and magnetic loss, 1D limit
  (`ny = 1`, periodic y), PEC / CPML / periodic boundaries.
- Roden–Gedney CPML (polynomial grading, κ stretching, CFS α) and a matched graded
  sponge for comparison.
- Total-field/scattered-field plane-wave injection driven by an auxiliary 1D grid.
- Soft point and line current sources (Gaussian pulse, ramped CW); probes, running
  DFT regions and Poynting-flux planes.
- C++17 kernels with pybind11 bindings and optional OpenMP (`fdtd._core`), skipping
  the CPML auxiliary fields outside the layers; GoogleTest unit tests.
- Analytic references: Fresnel, transfer matrix, Yee dispersion relation (1D/2D),
  PEC-cavity modes (continuous and discrete), TMz Mie series.
- Validation suite (12 checks), YAML-driven CLI (`fdtd --config`, `--validate`,
  `--info`), experiment scripts (refinement, absorbing boundaries, performance).
- Streamlit front end: field sandbox with five scenes and GIF animation, R/T spectra,
  validation, stored results and theory; AppTest and Playwright tests.
