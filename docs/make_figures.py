"""Build the README figures in docs/images/ from fresh simulations and stored results.

    python docs/make_figures.py

Produces: hero.png, gallery.png, scattering.gif, yee_cell.png, cpml_vs_pec.png, and
copies of the result figures (benchmark, refinement, boundaries, Mie, cavity,
dispersion, performance) so the README only links inside docs/.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import colormaps  # noqa: E402
from PIL import Image  # noqa: E402

from fdtd.explorer import preset_params, simulate  # noqa: E402

IMG = ROOT / "docs" / "images"
RES = ROOT / "results"


def _clip(frames, q=99.5):
    return float(np.percentile(np.abs(frames[-max(1, len(frames) // 3) :]), q)) or 1.0


def _outline(ax, res, color="k"):
    xg = (np.arange(res.nx) + 0.5) * res.dx * 1e6
    yg = (np.arange(res.ny) + 0.5) * res.dx * 1e6
    if np.ptp(res.eps_r) > 0:
        lv = 0.5 * (res.eps_r.min() + res.eps_r.max())
        ax.contour(xg, yg, res.eps_r.T, levels=[lv], colors=color, linewidths=0.9)
    if res.sigma.max() > 1e6:
        ax.contourf(
            xg, yg, (res.sigma > 1e6).T.astype(float), levels=[0.5, 1.5], colors=["#2b2b2b"]
        )


def _crop(res):
    """Extent without the absorbing layers (or the total-field box of a TFSF scene)."""
    if res.tfsf_box is not None:
        i0, i1, j0, j1 = (v * res.dx * 1e6 for v in res.tfsf_box)
        return [i0, i1, j0, j1]
    L = res.pml * res.dx * 1e6
    e = res.extent_um
    return [e[0] + L, e[1] - L, e[2] + L, e[3] - L]


def _frame(res):
    """Last snapshot for CW scenes; for a pulse, the snapshot with most field on the right."""
    if res.amplitude is None or res.frames.shape[0] < 3:
        return res.frames[-1]
    right = np.abs(res.frames[:, int(0.7 * res.nx), :]).max(axis=1)
    if right[-1] < 0.2 * right.max():  # pulse has left: pick its passage
        return res.frames[int(np.argmax(right))]
    return res.frames[-1]


def run_scene(name, **over):
    p = preset_params(name)
    p.update(over)
    print(f"  {name} ...", flush=True)
    return simulate(p)


def hero_and_gallery():
    scenes = [
        (
            "Plane wave on a dielectric cylinder (TFSF)",
            dict(
                cells_per_wl=30,
                radius_wl=0.8,
                n_obj=1.6,
                width_wl=7,
                height_wl=6,
                duration_periods=30,
                frames=40,
            ),
            "Photonic nanojet: TFSF plane wave on n = 1.6",
        ),
        (
            "Double slit in a conducting screen",
            dict(cells_per_wl=24, width_wl=10, height_wl=9, duration_periods=30, frames=40),
            "Double slit: Young's fringes in the time domain",
        ),
        (
            "Dielectric slab waveguide",
            dict(cells_per_wl=24, width_wl=12, height_wl=5, duration_periods=40, frames=40),
            "Slab waveguide (n = 2): guided and radiated light",
        ),
        (
            "Point source in free space",
            dict(cells_per_wl=24, width_wl=7, height_wl=7, duration_periods=20, frames=40),
            "Point source with CPML: no reflections",
        ),
        (
            "Plane wave onto a glass interface",
            dict(
                cells_per_wl=24,
                width_wl=8,
                height_wl=3,
                duration_periods=25,
                pulse="pulse",
                frames=40,
            ),
            "Gaussian pulse at n = 1 → 1.5: R = 4 %",
        ),
    ]
    results = [(run_scene(n, **o), t) for n, o, t in scenes]

    # hero: three panels, snapshot of Ez on a dark background
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), facecolor="#0d1117")
    for ax, (res, title) in zip(axs, results[:3], strict=True):
        c = _clip(res.frames)
        ax.imshow(
            _frame(res).T,
            origin="lower",
            extent=res.extent_um,
            cmap="RdBu_r",
            vmin=-c,
            vmax=c,
            interpolation="bilinear",
        )
        _outline(ax, res, "w")
        cr = _crop(res)
        ax.set_xlim(cr[0], cr[1])
        ax.set_ylim(cr[2], cr[3])
        ax.set_title(title, color="w", fontsize=11)
        ax.axis("off")
    fig.suptitle(
        "2D TMz FDTD electromagnetic solver: Yee · CPML · TFSF · C++/OpenMP",
        color="w",
        fontsize=15,
        y=0.99,
    )
    fig.tight_layout()
    fig.savefig(IMG / "hero.png", dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)

    # gallery: snapshot + steady-state amplitude for every scene
    fig, axs = plt.subplots(2, 5, figsize=(22, 8.2), constrained_layout=True)
    for k, (res, title) in enumerate(results):
        f = _frame(res)
        c = float(np.percentile(np.abs(f), 99.5)) or _clip(res.frames)
        cr = _crop(res)
        a = axs[0, k]
        a.imshow(
            f.T,
            origin="lower",
            extent=res.extent_um,
            cmap="RdBu_r",
            vmin=-c,
            vmax=c,
            interpolation="bilinear",
        )
        _outline(a, res)
        a.set_title(title, fontsize=9)
        b = axs[1, k]
        b.imshow(
            res.amplitude.T,
            origin="lower",
            extent=res.extent_um,
            cmap="magma",
            vmin=0,
            vmax=float(np.percentile(res.amplitude, 99.0)) or 1.0,
            interpolation="bilinear",
        )
        _outline(b, res, "w")
        b.set_title("|Ez(f₀)|  (running DFT)", fontsize=9)
        for x in (a, b):
            x.set_xlim(cr[0], cr[1])
            x.set_ylim(cr[2], cr[3])
            x.set_xlabel("x [µm]", fontsize=8)
            x.tick_params(labelsize=7)
    fig.savefig(IMG / "gallery.png", dpi=110)
    plt.close(fig)
    return results


def gif(res, path, scale=3):
    cmap = colormaps["RdBu_r"]
    c = _clip(res.frames)
    inside = res.eps_r > 0.5 * (res.eps_r.min() + res.eps_r.max())
    edge = np.zeros_like(inside)
    edge[1:, :] |= inside[1:, :] != inside[:-1, :]
    edge[:, 1:] |= inside[:, 1:] != inside[:, :-1]
    if res.tfsf_box is not None:
        i0, i1, j0, j1 = res.tfsf_box
        sx, sy = slice(i0, i1 + 1), slice(j0, j1 + 1)
    else:
        sx, sy = slice(res.pml, res.nx - res.pml), slice(res.pml, res.ny - res.pml)
    frames = []
    for f in res.frames:
        rgb = (cmap(np.clip(0.5 + 0.5 * f / c, 0, 1))[..., :3] * 255).astype(np.uint8)
        rgb[edge] = (25, 25, 25)
        rgb = rgb[sx, sy]
        im = Image.fromarray(np.flipud(np.transpose(rgb, (1, 0, 2))))
        frames.append(im.resize((im.width * scale, im.height * scale), Image.BICUBIC))
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=70, loop=0, optimize=True
    )


def cpml_vs_pec():
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    over = dict(
        cells_per_wl=20, width_wl=6, height_wl=6, duration_periods=14, pulse="pulse", frames=20
    )
    for ax, (bnd, title) in zip(
        axs,
        [
            ("cpml", "CPML (12 cells)"),
            ("sponge", "graded sponge (12 cells)"),
            ("pec", "PEC walls (no absorber)"),
        ],
        strict=True,
    ):
        res = run_scene("Point source in free space", boundary=bnd, **over)
        f = res.frames[-1]
        c = np.abs(res.frames).max() * 0.02
        ax.imshow(
            f.T,
            origin="lower",
            extent=res.extent_um,
            cmap="RdBu_r",
            vmin=-c,
            vmax=c,
            interpolation="bilinear",
        )
        if res.pml:
            L = res.pml * res.dx * 1e6
            e = res.extent_um
            ax.add_patch(
                plt.Rectangle((L, L), e[1] - 2 * L, e[3] - 2 * L, fill=False, ls="--", lw=1, ec="k")
            )
        ax.set_title(f"{title}: t = {res.times_fs[-1]:.0f} fs", fontsize=11)
        ax.set_xlabel("x [µm]")
    axs[0].set_ylabel("y [µm]")
    fig.suptitle(
        "Gaussian pulse after it has left the domain (colour scale ±2 % of peak)", fontsize=12
    )
    fig.savefig(IMG / "cpml_vs_pec.png", dpi=130)
    plt.close(fig)


def yee_cell():
    fig, ax = plt.subplots(figsize=(6, 5.4), constrained_layout=True)
    for i in range(3):
        ax.plot([i, i], [-0.3, 2.3], color="#d0d7de", lw=1)
        ax.plot([-0.3, 2.3], [i, i], color="#d0d7de", lw=1)
    for i in range(3):
        for j in range(3):
            ax.plot(i, j, "o", ms=11, color="#d1242f", zorder=3)
    # Hx at (i, j + 1/2) points along x; Hy at (i + 1/2, j) points along y
    for i in range(3):
        for j in range(2):
            ax.annotate(
                "",
                (i + 0.2, j + 0.5),
                (i - 0.2, j + 0.5),
                arrowprops=dict(arrowstyle="-|>", color="#1f6feb", lw=2),
            )
    for i in range(2):
        for j in range(3):
            ax.annotate(
                "",
                (i + 0.5, j + 0.2),
                (i + 0.5, j - 0.2),
                arrowprops=dict(arrowstyle="-|>", color="#1a7f37", lw=2),
            )
    ax.text(1.05, 0.88, r"$E_z^{\,n}(i,j)$", color="#d1242f", fontsize=13)
    ax.text(1.05, 1.58, r"$H_x^{\,n+\frac{1}{2}}(i,j+\frac{1}{2})$", color="#1f6feb", fontsize=12)
    ax.text(1.58, 1.18, r"$H_y^{\,n+\frac{1}{2}}(i+\frac{1}{2},j)$", color="#1a7f37", fontsize=12)
    ax.set_xticks([0, 1, 2], ["i−1", "i", "i+1"])
    ax.set_yticks([0, 1, 2], ["j−1", "j", "j+1"])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(-0.4, 2.4)
    ax.set_aspect("equal")
    ax.set_title(
        "2D TMz Yee grid: Ez at nodes (integer steps),\nHx, Hy at edge midpoints (half steps)"
    )
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.savefig(IMG / "yee_cell.png", dpi=140)
    plt.close(fig)


COPIES = {
    "benchmark/rt.png": "benchmark_rt.png",
    "slab/rt.png": "slab_rt.png",
    "antireflection/rt.png": "antireflection_rt.png",
    "refinement/refinement.png": "refinement.png",
    "boundaries/angle_wavelength.png": "boundaries_angle_wavelength.png",
    "boundaries/thickness.png": "boundaries_thickness.png",
    "mie/mie.png": "mie.png",
    "cavity/cavity.png": "cavity.png",
    "dispersion/dispersion.png": "dispersion.png",
    "performance/throughput.png": "throughput.png",
}


def main():
    IMG.mkdir(parents=True, exist_ok=True)
    print("Yee cell diagram")
    yee_cell()
    print("hero + gallery")
    results = hero_and_gallery()
    print("animation")
    gif(results[0][0], IMG / "scattering.gif")
    gif(results[1][0], IMG / "double_slit.gif")
    print("CPML vs sponge vs PEC")
    cpml_vs_pec()
    for src, dst in COPIES.items():
        p = RES / src
        if p.exists():
            shutil.copy(p, IMG / dst)
        else:
            print(f"  missing {p} (run `make results` first)")
    print("done")


if __name__ == "__main__":
    main()
