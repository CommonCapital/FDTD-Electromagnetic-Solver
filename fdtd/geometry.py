"""Helpers that build material maps (``eps_r``, ``sigma``, ``sigma_m``) on the Ez grid."""

from __future__ import annotations

import numpy as np

from .constants import EPS0, MU0


def half_space(
    nx: int, ny: int, i_interface: int, eps1: float, eps2: float, average: bool = True
) -> np.ndarray:
    """``eps1`` for ``i < i_interface``, ``eps2`` beyond; the node on the interface
    gets the arithmetic mean when ``average`` (second-order interface treatment)."""
    eps = np.full((nx, ny), float(eps1))
    eps[i_interface:, :] = eps2
    if average:
        eps[i_interface, :] = 0.5 * (eps1 + eps2)
    return eps


def slab(
    nx: int, ny: int, i0: int, i1: int, eps_bg: float, eps_slab: float, average: bool = True
) -> np.ndarray:
    """Slab occupying ``x in [i0, i1] dx`` (thickness ``(i1 - i0) dx``) with averaged faces."""
    eps = np.full((nx, ny), float(eps_bg))
    eps[i0 : i1 + 1, :] = eps_slab
    if average:
        eps[i0, :] = eps[i1, :] = 0.5 * (eps_bg + eps_slab)
    return eps


def cylinder(
    nx: int,
    ny: int,
    dx: float,
    xc: float,
    yc: float,
    radius: float,
    eps_bg: float,
    eps_cyl: float,
    supersample: int = 8,
    dy: float | None = None,
) -> np.ndarray:
    """Circular cylinder, filling fraction per cell by ``supersample^2`` sub-sampling.

    Cells are centred on Ez nodes; boundary cells get the volume-weighted mean
    permittivity, which removes most of the staircasing error.
    """
    dy = dx if dy is None else dy
    s = supersample
    off = (np.arange(s) + 0.5) / s - 0.5
    X = np.arange(nx)[:, None] * dx - xc
    Y = np.arange(ny)[None, :] * dy - yc
    frac = np.zeros((nx, ny))
    for ox in off:
        for oy in off:
            frac += (X + ox * dx) ** 2 + (Y + oy * dy) ** 2 < radius**2
    frac /= s * s
    return eps_bg + frac * (eps_cyl - eps_bg)


def sponge(
    nx: int,
    ny: int,
    dx: float,
    thickness: int,
    sigma_max: float,
    order: float = 3.0,
    eps_r: np.ndarray | float = 1.0,
    x_only: bool = False,
):
    """Graded matched absorbing layer (``sigma_m / mu0 = sigma / eps``) on the outer frame.

    Returns ``(sigma, sigma_m)``.  Matching makes the layer reflectionless at
    normal incidence in the continuum, but unlike a PML it is *not* matched at
    oblique incidence; it is used here as the baseline the CPML is compared with.
    """
    L = thickness
    i = np.arange(nx)
    j = np.arange(ny)
    dxp = np.clip(np.maximum(L - i, i - (nx - 1 - L)) / L, 0, 1)
    if x_only or ny == 1:
        dyp = np.zeros(ny)
    else:
        dyp = np.clip(np.maximum(L - j, j - (ny - 1 - L)) / L, 0, 1)
    depth = np.maximum(dxp[:, None], dyp[None, :])
    eps = np.broadcast_to(np.asarray(eps_r, float), (nx, ny))
    sigma = sigma_max * depth**order
    sigma_m = sigma * MU0 / (EPS0 * eps)
    return sigma, sigma_m
