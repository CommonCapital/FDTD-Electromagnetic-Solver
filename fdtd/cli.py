"""Command-line interface.

``fdtd --config configs/benchmark.yaml``   run one configured scenario
``fdtd --validate``                        run the analytic validation suite
``fdtd --info``                            show the compiled back end
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .io import load_config


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="fdtd", description="2D TMz FDTD solver")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", help="YAML configuration file")
    mode.add_argument(
        "--validate",
        action="store_true",
        help="run the analytic validation suite (non-zero exit on failure)",
    )
    mode.add_argument("--info", action="store_true", help="print back-end information")
    ap.add_argument("--out", help="output directory (default: results/<config name>)")
    ap.add_argument("--no-plots", action="store_true", help="skip figures")
    args = ap.parse_args(argv)

    if args.info:
        from .io import run_metadata

        md = run_metadata()
        print(f"C++ back end: {md['cpp_backend']}")
        print(f"versions:     {md['versions']}")
        return 0

    if args.validate:
        from .validation import run_validation

        results = run_validation()
        for r in results:
            mark = "PASS" if r.passed else "FAIL"
            print(f"{mark}  {r.name:28s} {r.metric:32s} {r.value:.2e} (tol {r.tolerance:.0e})")
        n = sum(r.passed for r in results)
        print(f"{n}/{len(results)} checks passed")
        return 0 if n == len(results) else 1

    from .simulate import run

    cfg = load_config(args.config)
    out = Path(args.out) if args.out else Path("results") / cfg.get("name", Path(args.config).stem)
    metrics = run(cfg, out, plots=not args.no_plots)
    print(f"wrote {out}/")
    for k, v in metrics.items():
        print(f"  {k:30s} {v:.6g}" if isinstance(v, float) else f"  {k:30s} {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
