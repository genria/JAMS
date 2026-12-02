# Copyright (c) 2026 JAMS Authors.
"""CLI wrapper to regenerate matplotlib figures and ``report.md`` from Exp 4/5 outputs."""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from pathlib import Path

from jams.figures import generate_figures_and_report


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate JAMS summary figures and report.")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=Path("results/summary"),
        help="Directory containing Exp 4 summary CSV files.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results"),
        help="Root raw results directory for dynamic run counts.",
    )
    parser.add_argument(
        "--assets-report",
        type=Path,
        default=Path("artifacts/assets_report.json"),
        help="Path to Exp 0 assets_report.json.",
    )
    return parser.parse_args()


def _count_raw_runs(results_dir: Path) -> dict[str, int]:
    """Count raw run directories per experiment under ``results_dir``."""
    counts: Counter[str] = Counter()
    for metrics_path in sorted(results_dir.glob("*/*/*/*/seed_*/metrics.json")):
        run_dir = metrics_path.parent
        if not (run_dir / "tests.csv").exists():
            continue
        experiment = run_dir.parent.parent.parent.parent.name
        if experiment not in {"summary", "human_validation"}:
            counts[experiment] += 1
    return dict(counts)


def main() -> int:
    """Generate all optional matplotlib figures and enriched summary report."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    run_counts = _count_raw_runs(args.results_dir) if args.results_dir.exists() else None
    generate_figures_and_report(args.summary_dir, args.assets_report, run_counts=run_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
