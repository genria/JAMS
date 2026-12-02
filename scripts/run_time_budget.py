# Copyright (c) 2026 JAMS Authors.
"""Exp 3: Wall-clock time-budgeted comparison across selectors."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from jams.features import load_pool_features
from jams.runner import (
    ResourceLoadContext,
    RunBudget,
    init_experiment_runtime,
    load_mut_resources,
    load_pools_from_config,
    run_selector_seed_grid,
)
from jams.transforms import load_severity_caps
from jams.validity import load_validity_proxy

LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run wall-clock time-budgeted JAMS experiments.")
    parser.add_argument("--config", type=Path, required=True, help="Path to exp3_time_budget.yaml.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list.")
    parser.add_argument("--muts", type=str, nargs="+", default=None, help="Override MUT list.")
    parser.add_argument(
        "--selectors", type=str, nargs="+", default=None, help="Override selector list."
    )
    return parser.parse_args()


def _resolve_time_budget(cfg: dict[str, Any], mut_name: str) -> float:
    """Resolve ``T_wall`` for ``mut_name`` from config override or Exp 1 M8 B=1000 mean."""
    overrides: dict[str, float] = cfg.get("time_budgets_s", {})
    if mut_name in overrides:
        return float(overrides[mut_name])

    ref_dir = (
        Path(cfg["reference_exp1_dir"])
        / mut_name
        / f"B{int(cfg['reference_budget'])}"
        / str(cfg["reference_selector"])
    )
    metric_files = sorted(ref_dir.glob("seed_*/metrics.json"))
    if not metric_files:
        msg = f"No Exp 1 reference metrics found under {ref_dir} to derive T_wall."
        raise FileNotFoundError(msg)
    totals = [
        float(json.loads(path.read_text(encoding="utf-8"))["T_total_s"]) for path in metric_files
    ]
    return float(np.mean(totals))


def main() -> int:
    """Execute Exp 3 fixed wall-clock runs."""
    args = _parse_args()
    cfg, device = init_experiment_runtime(args.config)
    artifacts_dir = Path(cfg["artifacts_dir"])
    _, eval_pool = load_pools_from_config(cfg)
    load_ctx = ResourceLoadContext(
        pool=eval_pool,
        features=load_pool_features(artifacts_dir / "features", str(cfg.get("pool", "eval_pool"))),
        validity_proxy=load_validity_proxy(
            device=device, checkpoints_dir=artifacts_dir / "checkpoints"
        ),
        artifacts_dir=artifacts_dir,
        device=device,
    )
    severity_caps = load_severity_caps(artifacts_dir / "calibration" / "severity_caps.json")
    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["default_seeds"]]
    selectors = args.selectors if args.selectors is not None else list(cfg["selectors"])
    mut_names = args.muts if args.muts is not None else list(cfg["muts"])

    for mut_name in mut_names:
        t_wall = _resolve_time_budget(cfg, mut_name)
        LOGGER.info("Resolved T_wall for %s: %.3fs", mut_name, t_wall)
        resources = load_mut_resources(mut_name, load_ctx)
        budget = RunBudget(time_budget_s=t_wall, max_queries=int(cfg.get("max_queries", 20_000)))
        run_selector_seed_grid(
            cfg, (mut_name, "T_matched", selectors, seeds), budget, resources, severity_caps
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
