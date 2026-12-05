"""Matplotlib figures for scenario results (all functions return a Figure)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .constants import C0  # noqa: E402

ACCENT = "#1f6feb"
REF = "#d1242f"
GREY = "#57606a"


def _style(ax):
    ax.grid(alpha=0.3, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_rt(res, title: str = "Reflection and transmission"):
    """R, T vs wavelength (FDTD markers, analytic lines) plus the error panel."""
    lam = C0 / res.freqs * 1e9
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    a1.plot(lam, res.R_ref, color=REF, lw=1.5, label="R analytic")
    a1.plot(lam, res.T_ref, color=REF, lw=1.5, ls="--", label="T analytic")
    a1.plot(lam, res.R, "o", ms=4, color=ACCENT, label="R FDTD")
    a1.plot(lam, res.T, "s", ms=4, color=ACCENT, mfc="none", label="T FDTD")
    a1.set_xlabel("vacuum wavelength [nm]")
    a1.set_ylabel("power fraction")
    a1.set_title(title)
    a1.legend(fontsize=8, ncol=2)
    _style(a1)
    a2.semilogy(lam, np.abs(res.R - res.R_ref), "o-", ms=3, color=ACCENT, label="|R − R_ref|")
    a2.semilogy(
        lam, np.abs(res.T - res.T_ref), "s-", ms=3, color=GREY, mfc="none", label="|T − T_ref|"
    )
    a2.semilogy(
        lam, np.abs(res.R + res.T - 1) + 1e-16, "^-", ms=3, color="#8250df", label="|R + T − 1|"
    )
    a2.axhline(0.005, color=REF, lw=1, ls=":", label="R tolerance 0.005")
    a2.set_xlabel("vacuum wavelength [nm]")
    a2.set_ylabel("absolute error")
    a2.set_title(f"errors  ({res.meta.get('cells_per_wavelength', 0):.0f} cells/λ₀)")
    a2.legend(fontsize=8)
    _style(a2)
    return fig


def plot_field(
    Ez,
    dx,
    eps_r=None,
    title: str = "Ez",
    ax=None,
    cmap: str = "RdBu_r",
    clip: float | None = None,
    cpml: int = 0,
):
    """Snapshot of a real field on the grid with permittivity contours."""
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(6, 5), constrained_layout=True)
    else:
        fig = ax.figure
    nx, ny = Ez.shape
    ext = [0, nx * dx * 1e6, 0, ny * dx * 1e6]
    v = clip if clip is not None else (np.abs(Ez).max() or 1.0)
    im = ax.imshow(
        Ez.T, origin="lower", extent=ext, cmap=cmap, vmin=-v, vmax=v, interpolation="bilinear"
    )
    if eps_r is not None and np.ptp(eps_r) > 0:
        x = (np.arange(nx) + 0.5) * dx * 1e6
        y = (np.arange(ny) + 0.5) * dx * 1e6
        ax.contour(
            x, y, eps_r.T, levels=[0.5 * (eps_r.min() + eps_r.max())], colors="k", linewidths=1
        )
    if cpml:
        w, h = (nx - 2 * cpml) * dx * 1e6, (ny - 2 * cpml) * dx * 1e6
        ax.add_patch(
            plt.Rectangle(
                (cpml * dx * 1e6, cpml * dx * 1e6), w, h, fill=False, ls="--", lw=0.8, ec=GREY
            )
        )
    ax.set_xlabel("x [µm]")
    ax.set_ylabel("y [µm]")
    ax.set_title(title)
    if own:
        fig.colorbar(im, ax=ax, shrink=0.85, label="Ez [arb.]")
    return fig


def plot_mie(res):
    """|Ez| from FDTD and the Mie series, their difference, and a cut along y = 0."""
    fig, ax = plt.subplots(
        1, 4, figsize=(16, 4), constrained_layout=True, gridspec_kw={"width_ratios": [1, 1, 1, 1.2]}
    )
    ext = [res.x[0] * 1e6, res.x[-1] * 1e6, res.y[0] * 1e6, res.y[-1] * 1e6]
    vmax = np.abs(res.E_mie).max()
    for a, F, t in ((ax[0], res.E_fdtd, "|Ez| FDTD"), (ax[1], res.E_mie, "|Ez| Mie series")):
        im = a.imshow(np.abs(F).T, origin="lower", extent=ext, cmap="magma", vmin=0, vmax=vmax)
        a.add_patch(plt.Circle((0, 0), res.radius * 1e6, fill=False, ec="w", lw=1, ls="--"))
        a.set_title(t)
        a.set_xlabel("x [µm]")
        a.set_ylabel("y [µm]")
    fig.colorbar(im, ax=ax[:2], shrink=0.8)
    err = np.abs(res.E_fdtd - res.E_mie) / vmax
    im = ax[2].imshow(err.T, origin="lower", extent=ext, cmap="viridis")
    ax[2].add_patch(plt.Circle((0, 0), res.radius * 1e6, fill=False, ec="w", lw=1, ls="--"))
    ax[2].set_title(f"|ΔEz| / max  (rel. L2 = {res.rel_l2:.2%})")
    ax[2].set_xlabel("x [µm]")
    fig.colorbar(im, ax=ax[2], shrink=0.8)
    j = len(res.y) // 2
    a = ax[3]
    a.plot(res.x * 1e6, np.abs(res.E_mie[:, j]), color=REF, lw=1.6, label="Mie")
    a.plot(res.x * 1e6, np.abs(res.E_fdtd[:, j]), "o", ms=3, color=ACCENT, label="FDTD")
    a.axvspan(-res.radius * 1e6, res.radius * 1e6, color=GREY, alpha=0.12, label="cylinder")
    a.set_xlabel("x [µm]  (y = 0)")
    a.set_ylabel("|Ez| / |E_inc|")
    a.set_title(
        f"n = {res.n_cyl}, r = {res.radius * 1e9:.0f} nm, λ = {res.wavelength * 1e9:.0f} nm"
    )
    a.legend(fontsize=8)
    _style(a)
    return fig


def plot_boundary(results, labels=None):
    """Reflection vs incidence angle and vs frequency for several absorbing layers."""
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    labels = labels or [f"{r.kind} {r.thickness}" for r in results]
    for r, lab in zip(results, labels, strict=True):
        a1.plot(r.angles_deg, 20 * np.log10(r.rel_error_angle), "o-", ms=4, label=lab)
        a2.plot(C0 / r.freqs * 1e9, 20 * np.log10(r.reflection_spectrum), "-", label=lab)
        t = np.arange(1, len(r.error_vs_time) + 1)
        a3.semilogy(t, r.error_vs_time + 1e-20, lw=1, label=lab)
    a1.axhline(-40, color=REF, ls=":", lw=1, label="manual limit (0.01)")
    a1.set_xlabel("incidence angle [deg]")
    a1.set_ylabel("max |E − E_ref| / max |E_ref|  [dB]")
    a1.set_title("reflection vs angle")
    a2.axhline(-40, color=REF, ls=":", lw=1)
    a2.set_xlabel("vacuum wavelength [nm]")
    a2.set_ylabel("|R(ω)|  [dB]")
    a2.set_title("reflection vs wavelength (normal incidence)")
    a3.set_xlabel("time step")
    a3.set_ylabel("max_probes |E − E_ref| / peak")
    a3.set_title("reflection error vs time")
    for a in (a1, a2, a3):
        _style(a)
    a1.legend(fontsize=8)
    return fig


def plot_cavity(res):
    """Ring-down spectrum with discrete and continuous eigenfrequencies."""
    fig, ax = plt.subplots(figsize=(9, 4), constrained_layout=True)
    f = res.spectrum_f
    sel = f < 1.3 * res.f_discrete.max()
    ax.semilogy(f[sel] / 1e12, res.spectrum[sel] / res.spectrum[sel].max(), color=ACCENT, lw=1)
    for (m, n), fd, fc in zip(res.modes, res.f_discrete, res.f_continuous, strict=True):
        ax.axvline(fd / 1e12, color=REF, lw=1, ls="--")
        ax.axvline(fc / 1e12, color=GREY, lw=1, ls=":")
        ax.text(fd / 1e12, 1.5, f"TM{m}{n}", rotation=90, ha="right", va="bottom", fontsize=8)
    ax.set_ylim(1e-4, 10)
    ax.set_xlabel("frequency [THz]")
    ax.set_ylabel("|Ez(f)| (normalised)")
    ax.set_title("PEC cavity ring-down: red dashed = discrete Yee modes, grey dotted = continuum")
    _style(ax)
    return fig


def plot_dispersion(speed=None, disp2d=None):
    """1D phase-velocity error vs wavelength and 2D anisotropy vs angle."""
    n = int(speed is not None) + int(disp2d is not None)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4), constrained_layout=True, squeeze=False)
    k = 0
    if speed is not None:
        a = axes[0, k]
        lam = C0 / speed.freqs * 1e9
        a.plot(lam, speed.v_measured / C0 - 1, "o", ms=4, color=ACCENT, label="FDTD (DFT phase)")
        a.plot(lam, speed.v_discrete / C0 - 1, color=REF, lw=1.5, label="Yee dispersion relation")
        a.set_xlabel("vacuum wavelength [nm]")
        a.set_ylabel("v_phase / c − 1")
        a.set_title(f"1D vacuum, Δx = {speed.dx * 1e9:.1f} nm")
        a.legend(fontsize=8)
        _style(a)
        k += 1
    if disp2d is not None:
        a = axes[0, k]
        deg = np.degrees(disp2d.angles)
        a.plot(deg, disp2d.v_measured / C0 - 1, "o", ms=5, color=ACCENT, label="FDTD")
        a.plot(deg, disp2d.v_discrete / C0 - 1, color=REF, lw=1.5, label="2D Yee relation")
        a.set_xlabel("propagation angle [deg]")
        a.set_ylabel("v_phase / c − 1")
        a.set_title(f"2D anisotropy at {C0 / disp2d.freq / disp2d.dx:.0f} cells/λ")
        a.legend(fontsize=8)
        _style(a)
    return fig
