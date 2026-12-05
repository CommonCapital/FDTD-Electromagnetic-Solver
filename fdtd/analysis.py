"""Analytic and semi-analytic references used to validate the solver.

* Fresnel coefficients and a normal-incidence transfer matrix for layered media.
* Continuous and *discrete* (Yee) dispersion relations.
* Eigenfrequencies of a PEC rectangular cavity, continuous and discrete.
* Mie series for a dielectric cylinder under TMz (Ez-polarised) plane-wave
  illumination.

Time convention ``exp(-i w t)``; a plane wave along +x is ``exp(+i k x)``.
"""

from __future__ import annotations

import numpy as np
from scipy import special

from .constants import C0


# ----------------------------------------------------------------- interfaces
def fresnel_normal(n1: float, n2: float) -> tuple[float, float]:
    """Power reflectance and transmittance at normal incidence."""
    r = (n1 - n2) / (n1 + n2)
    R = r**2
    return R, 1.0 - R


def transfer_matrix(n_layers, d_layers, wavelength, n_in: float = 1.0, n_out: float = 1.0):
    """Normal-incidence transfer-matrix method (characteristic matrices).

    Parameters
    ----------
    n_layers, d_layers : sequences of refractive index (may be complex) and thickness [m].
    wavelength : float or array (vacuum wavelength) [m].

    Returns
    -------
    r, t, R, T : amplitude coefficients and power reflectance/transmittance.
    """
    lam = np.atleast_1d(np.asarray(wavelength, float))
    k0 = 2 * np.pi / lam
    M11 = np.ones_like(lam, dtype=complex)
    M12 = np.zeros_like(M11)
    M21 = np.zeros_like(M11)
    M22 = np.ones_like(M11)
    for n, d in zip(n_layers, d_layers, strict=True):
        delta = k0 * n * d
        c, s = np.cos(delta), np.sin(delta)
        a11, a12, a21, a22 = c, -1j * s / n, -1j * n * s, c
        M11, M12, M21, M22 = (
            M11 * a11 + M12 * a21,
            M11 * a12 + M12 * a22,
            M21 * a11 + M22 * a21,
            M21 * a12 + M22 * a22,
        )
    den = n_in * M11 + n_in * n_out * M12 + M21 + n_out * M22
    r = (n_in * M11 + n_in * n_out * M12 - M21 - n_out * M22) / den
    t = 2 * n_in / den
    R = np.abs(r) ** 2
    T = np.real(n_out) / np.real(n_in) * np.abs(t) ** 2
    return r, t, R, T


# ------------------------------------------------------------------ dispersion
def numerical_wavenumber_1d(freq, dx: float, dt: float, n: float = 1.0):
    """Yee 1D wavenumber ``k`` solving ``sin(w dt/2)/(v dt) = sin(k dx/2)/dx``."""
    w = 2 * np.pi * np.asarray(freq, float)
    v = C0 / n
    arg = dx / (v * dt) * np.sin(w * dt / 2)
    return 2 / dx * np.arcsin(np.clip(arg, -1, 1))


def numerical_phase_velocity_1d(freq, dx: float, dt: float, n: float = 1.0):
    """Phase velocity ``w / k_num`` of the 1D Yee scheme."""
    w = 2 * np.pi * np.asarray(freq, float)
    return w / numerical_wavenumber_1d(freq, dx, dt, n)


def numerical_phase_velocity_2d(
    freq, theta, dx: float, dy: float, dt: float, n: float = 1.0, iters: int = 60
):
    """Phase velocity of the 2D Yee scheme for propagation angle ``theta`` (Newton solve).

    Solves ``(sin(w dt/2)/(v dt))^2 = (sin(kx dx/2)/dx)^2 + (sin(ky dy/2)/dy)^2``
    with ``kx = k cos(theta)``, ``ky = k sin(theta)``.
    """
    w = 2 * np.pi * float(freq)
    v = C0 / n
    lhs = (np.sin(w * dt / 2) / (v * dt)) ** 2
    cx, sy = np.cos(theta), np.sin(theta)
    k = np.full(np.shape(theta), w / v, dtype=float)
    for _ in range(iters):
        fx, fy = np.sin(k * cx * dx / 2) / dx, np.sin(k * sy * dy / 2) / dy
        g = fx**2 + fy**2 - lhs
        dg = 2 * fx * np.cos(k * cx * dx / 2) * cx / 2 + 2 * fy * np.cos(k * sy * dy / 2) * sy / 2
        k = k - g / dg
    return w / k


# ---------------------------------------------------------------------- cavity
def cavity_modes(a: float, b: float, n_max: int = 4):
    """Continuous TMz eigenfrequencies of an ``a x b`` PEC box: ``(m, n, f)`` sorted."""
    out = [
        (m, k, C0 / 2 * np.hypot(m / a, k / b))
        for m in range(1, n_max + 1)
        for k in range(1, n_max + 1)
    ]
    return sorted(out, key=lambda t: t[2])


def cavity_modes_discrete(nx: int, ny: int, dx: float, dy: float, dt: float, n_max: int = 4):
    """Exact Yee eigenfrequencies of the same cavity (Ez nodes ``0..nx-1`` PEC at the ends).

    ``sin(w dt/2) = c dt sqrt((sin(kx dx/2)/dx)^2 + (sin(ky dy/2)/dy)^2)`` with
    ``kx = m pi / ((nx-1) dx)``, ``ky = n pi / ((ny-1) dy)``.
    """
    a, b = (nx - 1) * dx, (ny - 1) * dy
    out = []
    for m in range(1, n_max + 1):
        for k in range(1, n_max + 1):
            kx, ky = m * np.pi / a, k * np.pi / b
            s = C0 * dt * np.hypot(np.sin(kx * dx / 2) / dx, np.sin(ky * dy / 2) / dy)
            out.append((m, k, 2 * np.arcsin(s) / dt / (2 * np.pi)))
    return sorted(out, key=lambda t: t[2])


# ------------------------------------------------------------------------- Mie
def mie_coefficients_tm(
    n_cyl: float, k0: float, radius: float, n_bg: float = 1.0, n_terms: int | None = None
):
    """Scattering coefficients ``a_n`` (``n = -N..N``) for a TMz-illuminated cylinder.

    Outside: ``Ez = sum_n i^n [J_n(k rho) + a_n H^(1)_n(k rho)] e^{i n phi}``.
    """
    k = k0 * n_bg
    m = n_cyl / n_bg
    x = k * radius
    xm = max(x, abs(m) * x)
    # Wiscombe's criterion (on the larger of the outer/inner size parameter);
    # more terms only add round-off since J_n(mx) underflows for n >> mx
    N = n_terms or int(np.ceil(xm + 4 * xm ** (1 / 3) + 2))
    nn = np.arange(-N, N + 1)
    J, Jp = special.jv(nn, x), special.jvp(nn, x)
    H, Hp = special.hankel1(nn, x), special.h1vp(nn, x)
    Jm, Jmp = special.jv(nn, m * x), special.jvp(nn, m * x)
    a = (m * J * Jmp - Jp * Jm) / (Hp * Jm - m * H * Jmp)
    c = (J + a * H) / Jm
    return nn, a, c


def mie_field_tm(
    x,
    y,
    n_cyl: float,
    k0: float,
    radius: float,
    n_bg: float = 1.0,
    n_terms: int | None = None,
    scattered_only: bool = False,
):
    """Total (or scattered) Ez phasor for a unit plane wave ``exp(i k x)`` on a cylinder at 0."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    nn, a, c = mie_coefficients_tm(n_cyl, k0, radius, n_bg, n_terms)
    k = k0 * n_bg
    rho = np.hypot(x, y)
    phi = np.arctan2(y, x)
    shape = np.broadcast(x, y).shape
    inside = rho < radius
    scat = np.zeros(shape, dtype=complex)
    intr = np.zeros(shape, dtype=complex)
    for n, an, cn in zip(nn, a, c, strict=True):
        e = (1j**n) * np.exp(1j * n * phi)
        scat += e * an * special.hankel1(n, k * np.where(inside, radius, rho))
        intr += e * cn * special.jv(n, k0 * n_cyl * np.where(inside, rho, 0.0))
    # the incident plane wave is evaluated exactly (its Bessel expansion would
    # need more than k * rho terms far from the cylinder)
    inc = np.exp(1j * k * x)
    total = np.where(inside, intr, inc + scat)
    return total - inc if scattered_only else total


def mie_scattering_width_tm(n_cyl: float, k0: float, radius: float, n_bg: float = 1.0) -> float:
    """Total scattering width (2D cross-section) [m]: ``(4/k) sum_n |a_n|^2``."""
    _, a, _ = mie_coefficients_tm(n_cyl, k0, radius, n_bg)
    return float(4 / (k0 * n_bg) * np.sum(np.abs(a) ** 2))
