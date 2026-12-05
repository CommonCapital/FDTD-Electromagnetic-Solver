"""Throughput of the NumPy and C++ back ends (cell updates per second).

Each measurement runs in a fresh subprocess so ``OMP_NUM_THREADS`` takes effect;
the reported value is the median of three runs.

    python experiments/performance.py [--quick]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import matplotlib
from _common import ROOT, outdir

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fdtd.io import run_metadata, save_csv, save_json
from fdtd.plotting import _style

SNIPPET = """
import json, sys, time
sys.path.insert(0, {root!r})
from fdtd import Simulation, GaussianPulse
n, be = {n}, {be!r}
s = Simulation(n, n, 25e-9, backend=be)
s.add_source(n // 2, n // 2, GaussianPulse(3e14, 1e14))
s.run(3)
budget, steps, t0 = 1.5, 0, time.perf_counter()
while time.perf_counter() - t0 < budget or steps < 5:
    s.run(5); steps += 5
dt = time.perf_counter() - t0
print(json.dumps({{"mcups": n * n * steps / dt / 1e6}}))
"""


def measure(n: int, backend: str, threads: int, repeat: int = 3) -> float:
    """Median over ``repeat`` fresh processes (laptop timings vary by +-30 %)."""
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    code = SNIPPET.format(root=str(ROOT), n=n, be=backend)
    vals = []
    for _ in range(repeat):
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        if out.returncode:
            raise RuntimeError(out.stderr)
        vals.append(json.loads(out.stdout.strip().splitlines()[-1])["mcups"])
    return float(np.median(vals))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true", help="redraw from throughput.csv")
    args = ap.parse_args()
    out = outdir("performance")
    if args.plot_only:
        plot(pd.read_csv(out / "throughput.csv").to_dict("records"), out)
        return
    sizes = [100, 400, 1000] if args.quick else [100, 200, 400, 800, 1600]
    configs = [("numpy", 1), ("cpp", 1), ("cpp", 2), ("cpp", 4), ("cpp", os.cpu_count() or 8)]
    rows = []
    for n in sizes:
        row = {"n": n, "cells": n * n}
        for be, th in configs:
            key = "numpy" if be == "numpy" else f"cpp_{th}t"
            row[key] = measure(n, be, th)
        row["speedup_cpp_1t"] = row["cpp_1t"] / row["numpy"]
        row["speedup_cpp_best"] = (
            max(v for k, v in row.items() if k.startswith("cpp_")) / row["numpy"]
        )
        rows.append(row)
        print({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
    save_csv(out / "throughput.csv", rows)
    save_json(out / "metadata.json", run_metadata())
    plot(rows, out)


def _cpu_name() -> str:
    try:
        return subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return run_metadata()["hardware"]["machine"]


def plot(rows: list[dict], out) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    cells = [r["cells"] for r in rows]
    for key in [k for k in rows[0] if k == "numpy" or k.startswith("cpp_")]:
        ax.loglog(cells, [r[key] for r in rows], "o-", label=key.replace("_", " "))
    base = out / "throughput_baseline.csv"
    if base.exists():  # before skipping psi outside the CPML (see docs/decision_log.md)
        b = pd.read_csv(base)
        ax.loglog(b["cells"], b["cpp_1t"], "k:", lw=1, label="cpp 1t, before ψ-skip")
    ax.set_xlabel("grid cells (N × N)")
    ax.set_ylabel("million cell updates / s")
    ax.set_title(f"Throughput on {_cpu_name()} (median of 3 runs)")
    ax.legend(fontsize=8)
    _style(ax)
    fig.savefig(out / "throughput.png", dpi=150)


if __name__ == "__main__":
    main()
