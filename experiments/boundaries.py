"""Absorbing-boundary study: CPML vs a matched graded sponge vs PEC.

* reflection vs angle and wavelength for each layer (12 cells)
* worst-case reflection vs layer thickness (CPML and an optimised sponge)
* CPML ablations: no kappa stretching, no CFS alpha

    python experiments/boundaries.py [--quick]
"""

from __future__ import annotations

import argparse
import dataclasses

import matplotlib
from _common import outdir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdtd import ETA0, CPMLParams
from fdtd import scenarios as sc
from fdtd.io import run_metadata, save_csv, save_json
from fdtd.plotting import _style, plot_boundary

DX = 25e-9


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    out = outdir("boundaries")
    steps = 500 if args.quick else 700
    interior = 60 if args.quick else 80
    kw = {"interior": interior, "steps": steps}

    # 1) optimise the sponge's sigma_max at 12 cells on *normal* incidence (the classical
    #    design target; the worst case is always grazing incidence and is ~ -6 dB for any sigma)
    sig_opt = 0.8 * 4 / (ETA0 * DX)
    scales = [0.25, 0.5, 1, 2, 4] if args.quick else [0.125, 0.25, 0.5, 1, 2, 4, 8]
    sweep = []
    for s in scales:
        r = sc.boundary_reflection(kind="sponge", sponge_sigma=s * sig_opt, **kw)
        sweep.append(
            {
                "sigma_scale": s,
                "normal_reflection": float(r.rel_error_angle[0]),
                "max_reflection": float(r.rel_error_angle.max()),
            }
        )
        print("sponge sigma x", s, sweep[-1], flush=True)
    best = min(sweep, key=lambda d: d["normal_reflection"])["sigma_scale"]
    save_csv(out / "sponge_sigma_sweep.csv", sweep)

    # 2) angle / wavelength curves at 12 cells
    res = [
        sc.boundary_reflection(kind="cpml", **kw),
        sc.boundary_reflection(kind="sponge", sponge_sigma=best * sig_opt, **kw),
        sc.boundary_reflection(kind="pec", **kw),
    ]
    labels = ["CPML 12 cells", f"sponge 12 cells (σ×{best:g}, optimised)", "PEC wall"]
    plot_boundary(res, labels).savefig(out / "angle_wavelength.png", dpi=150)
    rows = []
    for r, lab in zip(res, labels, strict=True):
        for a, v in zip(r.angles_deg, r.rel_error_angle, strict=True):
            rows.append({"layer": lab, "angle_deg": a, "reflection": v, "dB": 20 * np.log10(v)})
    save_csv(out / "reflection_vs_angle.csv", rows)

    # 3) thickness sweep
    th = [4, 8, 12, 16] if args.quick else [4, 6, 8, 10, 12, 16, 20]
    rows = []
    for L in th:
        cp = sc.boundary_reflection(kind="cpml", thickness=L, **kw).rel_error_angle
        sp = sc.boundary_reflection(
            kind="sponge", thickness=L, sponge_sigma=best * sig_opt * 12 / L, **kw
        ).rel_error_angle
        rows.append(
            {
                "thickness": L,
                "cpml_normal": float(cp[0]),
                "cpml_worst": float(cp.max()),
                "sponge_normal": float(sp[0]),
                "sponge_worst": float(sp.max()),
            }
        )
        print(rows[-1], flush=True)
    save_csv(out / "thickness_sweep.csv", rows)

    # 4) CPML ablations at 12 cells
    base = CPMLParams(thickness=12)
    variants = {
        "full CPML (κmax=5, α>0)": base,
        "no κ stretching (κmax=1)": dataclasses.replace(base, kappa_max=1.0),
        "no CFS α (α=0)": dataclasses.replace(base, alpha_max=0.0),
        "plain PML (κ=1, α=0)": dataclasses.replace(base, kappa_max=1.0, alpha_max=0.0),
        "linear grading (m=1)": dataclasses.replace(base, m=1.0),
    }
    abl = []
    for name, p in variants.items():
        r = sc.boundary_reflection(kind="cpml", cpml=p, **kw)
        abl.append(
            {
                "variant": name,
                "max_reflection": float(r.rel_error_angle.max()),
                "max_dB": float(20 * np.log10(r.rel_error_angle.max())),
                "normal_dB": float(20 * np.log10(r.rel_error_angle[0])),
                "grazing_dB": float(20 * np.log10(r.rel_error_angle[-1])),
                "late_time_error": float(r.error_vs_time[-50:].max()),
            }
        )
        print(abl[-1], flush=True)
    save_csv(out / "cpml_ablation.csv", abl)

    fig, ax = plt.subplots(figsize=(6.5, 4.5), constrained_layout=True)
    t = [r["thickness"] for r in rows]
    ax.semilogy(t, [r["cpml_worst"] for r in rows], "o-", color="C0", label="CPML, worst 0–70°")
    ax.semilogy(
        t,
        [r["cpml_normal"] for r in rows],
        "o--",
        color="C0",
        mfc="none",
        label="CPML, normal incidence",
    )
    ax.semilogy(t, [r["sponge_worst"] for r in rows], "s-", color="C1", label="sponge, worst 0–70°")
    ax.semilogy(
        t,
        [r["sponge_normal"] for r in rows],
        "s--",
        color="C1",
        mfc="none",
        label="sponge, normal incidence",
    )
    ax.axhline(0.01, color="#d1242f", ls=":", lw=1, label="manual limit 0.01")
    ax.set_xlabel("layer thickness [cells]")
    ax.set_ylabel("reflection  max|E − E_ref| / max|E_ref|")
    ax.set_title("Absorbing layer thickness")
    ax.legend(fontsize=8)
    _style(ax)
    fig.savefig(out / "thickness.png", dpi=150)
    save_json(out / "summary.json", {"best_sponge_sigma_scale": best, "metadata": run_metadata()})


if __name__ == "__main__":
    main()
