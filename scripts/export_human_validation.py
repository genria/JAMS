# Copyright (c) 2026 JAMS Authors.
"""Exp 5a: Export blinded side-by-side human validation images and multi-annotator sheets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
import yaml

from jams.human_validation import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    ExportConfig,
    export_validation_bundle,
    make_side_by_side,
    parse_sentinel_specs,
)
from jams.runner import load_pools_from_config
from jams.seeding import seed_everything
from jams.transforms import DEFAULT_INITIAL_CAPS, load_severity_caps
from jams.validity import load_validity_proxy

LOGGER = logging.getLogger(__name__)
_make_side_by_side = make_side_by_side


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Export blinded human validation samples.")
    parser.add_argument("--config", type=Path, required=True, help="Path to human_val.yaml.")
    parser.add_argument("--n-samples", type=int, default=None, help="Override main sample count.")
    parser.add_argument("--n-annotators", type=int, default=None, help="Override annotator count.")
    parser.add_argument(
        "--sentinel-count", type=int, default=None, help="Override sentinel sample count."
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None, help="Override output directory path."
    )
    parser.add_argument("--smoke-mode", action="store_true", help="Use smoke validity proxy/caps.")
    return parser.parse_args()


def _resolve_export_options(
    cfg: dict[str, Any],
    args: argparse.Namespace,
) -> tuple[ExportConfig, Path, bool]:
    """Merge YAML configuration with CLI overrides."""
    sentinel_count = int(
        args.sentinel_count if args.sentinel_count is not None else cfg.get("sentinel_count", 20)
    )
    export_cfg = ExportConfig(
        n_samples=int(args.n_samples if args.n_samples is not None else cfg.get("n_samples", 200)),
        n_annotators=int(
            args.n_annotators if args.n_annotators is not None else cfg.get("n_annotators", 3)
        ),
        batch_size=int(cfg.get("batch_size", DEFAULT_BATCH_SIZE)),
        sentinel_count=sentinel_count,
        sentinel_specs=parse_sentinel_specs(cfg.get("sentinel_specs"))
        if sentinel_count > 0
        else {},
        seed=int(cfg.get("seed", DEFAULT_SEED)),
    )
    output_dir = Path(args.output_dir) if args.output_dir is not None else Path(cfg["output_dir"])
    smoke_mode = bool(args.smoke_mode or cfg.get("smoke_mode", False))
    return export_cfg, output_dir, smoke_mode


def main() -> int:
    """Generate balanced main + sentinel samples, blinded sheets, key, and instructions."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    export_cfg, output_dir, smoke_mode = _resolve_export_options(cfg, args)
    seed_everything(export_cfg.seed)

    artifacts_dir = Path(cfg["artifacts_dir"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    _, eval_pool = load_pools_from_config(cfg)
    cal_path = (
        artifacts_dir / "smoke" / "severity_caps.json"
        if smoke_mode
        else artifacts_dir / "calibration" / "severity_caps.json"
    )
    severity_caps = load_severity_caps(cal_path) if cal_path.exists() else DEFAULT_INITIAL_CAPS
    validity_proxy = load_validity_proxy(
        device=device, checkpoints_dir=artifacts_dir / "checkpoints", smoke_mode=smoke_mode
    )
    export_validation_bundle(eval_pool, severity_caps, validity_proxy, export_cfg, output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
