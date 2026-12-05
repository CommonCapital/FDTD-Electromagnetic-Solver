"""Convolutional perfectly matched layer (CPML) coefficient profiles.

Implements the recursive-convolution CPML of Roden & Gedney (2000), as in
Taflove & Hagness, *Computational Electrodynamics*, 3rd ed., section 7.9.
For one axis, a node at depth ``d`` inside a layer of thickness ``L`` has

    sigma(d) = sigma_max (d/L)^m,
    kappa(d) = 1 + (kappa_max - 1) (d/L)^m,
    alpha(d) = alpha_max (1 - d/L)^m_a,

and the auxiliary variable ``psi`` obeys

    psi^{n+1} = b psi^n + c (dF/du),
    b = exp(-(sigma/kappa + alpha) dt / eps0),
    c = sigma / (sigma kappa + kappa^2 alpha) (b - 1).

The field update uses ``(dF/du) / kappa + psi``.  Outside the layer
``sigma = alpha = 0``, ``kappa = 1``, so ``b = 1``, ``c = 0`` and the update is
the ordinary Yee update.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .constants import EPS0, ETA0


@dataclass(frozen=True)
class CPMLParams:
    """CPML grading parameters.

    ``sigma_max`` defaults to the optimum ``0.8 (m + 1) / (eta0 du)``
    (Taflove & Hagness eq. 7.67) when left as ``None``.
    """

    thickness: int = 12  #: number of cells
    m: float = 3.0  #: polynomial grading order of sigma and kappa
    kappa_max: float = 5.0
    alpha_max: float = 0.05  #: in units of 2 pi f eps0 at 1 GHz-ish scale; see alpha()
    m_alpha: float = 1.0
    sigma_factor: float = 1.0  #: multiplies the optimal sigma_max


@dataclass
class AxisCoefficients:
    """CPML coefficients for the E-node and H-node positions of one axis."""

    b_e: np.ndarray
    c_e: np.ndarray
    kappa_e: np.ndarray
    b_h: np.ndarray
    c_h: np.ndarray
    kappa_h: np.ndarray


def _profile(depth: np.ndarray, du: float, dt: float, p: CPMLParams, f_ref: float):
    """b, c, kappa for normalised depth ``depth`` in [0, 1] (0 = outside the layer)."""
    sigma_max = p.sigma_factor * 0.8 * (p.m + 1) / (ETA0 * du)
    sigma = sigma_max * depth**p.m
    kappa = 1.0 + (p.kappa_max - 1.0) * depth**p.m
    # alpha shifts the pole away from DC (improves absorption of evanescent and
    # low-frequency waves).  Expressed relative to 2 pi f_ref eps0.
    alpha = p.alpha_max * 2 * np.pi * f_ref * EPS0 * (1 - depth) ** p.m_alpha
    alpha = np.where(depth > 0, alpha, 0.0)
    b = np.exp(-(sigma / kappa + alpha) * dt / EPS0)
    den = sigma * kappa + kappa**2 * alpha
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.where(den > 0, sigma / den * (b - 1.0), 0.0)
    return b, c, kappa


def axis_coefficients(
    n: int,
    du: float,
    dt: float,
    low: bool,
    high: bool,
    params: CPMLParams,
    f_ref: float,
) -> AxisCoefficients:
    """Coefficients for ``n`` E-nodes (at ``u = i du``) and ``n - 1`` H-nodes.

    ``low`` / ``high`` select a CPML at the start / end of the axis.  E-node
    ``i`` and H-node ``i + 1/2`` get depths measured from the inner face of the
    layer, normalised by the layer thickness.
    """
    L = params.thickness
    ue = np.arange(n, dtype=float)
    uh = np.arange(n - 1, dtype=float) + 0.5
    de = np.zeros(n)
    dh = np.zeros(n - 1)
    if low:
        de = np.maximum(de, (L - ue) / L)
        dh = np.maximum(dh, (L - uh) / L)
    if high:
        de = np.maximum(de, (ue - (n - 1 - L)) / L)
        dh = np.maximum(dh, (uh - (n - 1 - L)) / L)
    de = np.clip(de, 0.0, 1.0)
    dh = np.clip(dh, 0.0, 1.0)
    be, ce, ke = _profile(de, du, dt, params, f_ref)
    bh, ch, kh = _profile(dh, du, dt, params, f_ref)
    return AxisCoefficients(be, ce, ke, bh, ch, kh)


def none_coefficients(n_e: int, n_h: int) -> AxisCoefficients:
    """Identity coefficients (no CPML) for ``n_e`` E-nodes and ``n_h`` H-nodes."""
    return AxisCoefficients(
        np.ones(n_e), np.zeros(n_e), np.ones(n_e), np.ones(n_h), np.zeros(n_h), np.ones(n_h)
    )
