# Copyright (c) 2026 JAMS Authors.
"""Exp 5b: Score completed human validation annotations against the 3-model validity proxy."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from jams.human_validation import (
    DEFAULT_BOOTSTRAP_N,
    DEFAULT_SEED,
    ScoringConfig,
    score_human_validation,
)

LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Score human validation agreement.")
    parser.add_argument(
        "--annotated",
        nargs="+",
        type=Path,
        required=True,
        help="One or more completed human_eval_sheet CSV files.",
    )
    parser.add_argument("--key", type=Path, required=True, help="Proxy ground-truth proxy_key.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Output agreement JSON path.")
    parser.add_argument(
        "--population-valid-rate",
        type=float,
        default=None,
        help="Optional population proxy-valid prevalence pi_1 in (0, 1) for Bayes reweighting.",
    )
    parser.add_argument(
        "--bootstrap-n",
        type=int,
        default=DEFAULT_BOOTSTRAP_N,
        help="Number of bootstrap replicates for percentile 95%% CIs (default: 2000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="Deterministic seed for bootstrap resampling (default: 42).",
    )
    return parser.parse_args()


def main() -> int:
    """Read annotated sheets and proxy key, then write multi-annotator agreement JSON."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    annotator_dfs = {
        f"annotator_{idx}": pd.read_csv(path) for idx, path in enumerate(args.annotated, start=1)
    }
    key_df = pd.read_csv(args.key)
    cfg = ScoringConfig(
        population_valid_rate=args.population_valid_rate,
        bootstrap_n=args.bootstrap_n,
        seed=args.seed,
    )
    result = score_human_validation(annotator_dfs, key_df, config=cfg)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOGGER.info("Wrote human validation agreement to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
