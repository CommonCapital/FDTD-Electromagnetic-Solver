"""Grid-refinement study at 20 / 40 / 80 / 160 cells per wavelength.

Quantities: interface R error (Fresnel), slab R error (transfer matrix),
vacuum phase-velocity error (vs c) and the Mie-cylinder field error.  The
observed order p = log2(e_h / e_{h/2}) is reported for each pair.

    python experiments/refinement.py [--quick]
"""

from __future__ import annotations

import argparse

import matplotlib
from _common import outdir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fdtd import scenarios as sc
from fdtd.io import run_metadata, save_csv, save_json
from fdtd.plotting import _style


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="20/40/80 only, skip Mie at 160")
    args = ap.parse_args()
    out = outdir("refinement")
    cpws = [20, 40, 80] if args.quick else [20, 40, 80, 160]
    rows = []
    for n in cpws:
        dx = 1e-6 / n
        it = sc.layered_rt(dx=dx)
        sl = sc.layered_rt(layers=[(2.0, 0.3e-6)], n_out=1.0, dx=dx)
        sp = sc.phase_velocity(dx=dx, separation=int(5 * n))
        mie = (
            sc.mie_cylinder(radius=0.4e-6, box_wl=0.8, dx=dx) if n <= 80 or not args.quick else None
        )
        row = {
            "cells_per_wavelength": n,
            "dx_nm": dx * 1e9,
            "interface_R_err": it.max_abs_err_R,
            "interface_RT_balance": it.max_energy_err,
            "slab_R_err": sl.max_abs_err_R,
            "speed_err_vs_c": float(np.abs(sp.rel_err_vs_c).max()),
            "mie_rel_l2": mie.rel_l2 if mie else float("nan"),
            "interface_time_s": it.wall_time,
            "mie_time_s": mie.wall_time if mie else float("nan"),
        }
        rows.append(row)
        print({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    keys = ["interface_R_err", "slab_R_err", "speed_err_vs_c", "mie_rel_l2"]
    orders = {
        k: [float(np.log2(a[k] / b[k])) for a, b in zip(rows[:-1], rows[1:], strict=True)]
        for k in keys
    }
    save_csv(out / "refinement.csv", rows)
    save_json(out / "orders.json", {"orders": orders, "metadata": run_metadata()})
    print("observed orders:", {k: np.round(v, 2).tolist() for k, v in orders.items()})

    fig, ax = plt.subplots(figsize=(7, 4.8), constrained_layout=True)
    n = np.array(cpws, float)
    labels = {
        "interface_R_err": "interface |R − R_Fresnel|",
        "slab_R_err": "slab |R − R_TMM|",
        "speed_err_vs_c": "phase velocity |v/c − 1|",
        "mie_rel_l2": "Mie cylinder rel. L2",
    }
    for k, m in zip(keys, "osD^", strict=True):
        y = np.array([r[k] for r in rows])
        ax.loglog(n, y, m + "-", label=labels[k])
    ref = rows[0]["slab_R_err"] * (n / n[0]) ** -2
    ax.loglog(n, ref, "k--", lw=1, label="second order (∝ Δx²)")
    ax.axhline(0.005, color="#d1242f", ls=":", lw=1, label="manual R tolerance")
    ax.set_xlabel("cells per vacuum wavelength")
    ax.set_ylabel("error")
    ax.set_title("Grid refinement")
    ax.set_xticks(n, [str(int(v)) for v in n])
    ax.legend(fontsize=8)
    _style(ax)
    fig.savefig(out / "refinement.png", dpi=150)


if __name__ == "__main__":
    main()
