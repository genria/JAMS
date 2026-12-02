# Copyright (c) 2026 JAMS Authors.
"""Exp 5b: Score completed human validation annotations against the 3-model validity proxy."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

LOGGER = logging.getLogger(__name__)


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Score human validation agreement.")
    parser.add_argument(
        "--annotated", type=Path, required=True, help="Filled human_eval_sheet.csv."
    )
    parser.add_argument("--key", type=Path, required=True, help="Proxy ground-truth proxy_key.csv.")
    parser.add_argument("--output", type=Path, required=True, help="Output agreement JSON path.")
    return parser.parse_args()


def _compute_agreement_stats(y_human: np.ndarray, y_proxy: np.ndarray) -> dict[str, Any]:
    """Compute agreement, precision, recall, confusion matrix, and Cohen's kappa."""
    tp = int(np.sum((y_proxy == 1) & (y_human == 1)))
    tn = int(np.sum((y_proxy == 0) & (y_human == 0)))
    fp = int(np.sum((y_proxy == 1) & (y_human == 0)))
    fn = int(np.sum((y_proxy == 0) & (y_human == 1)))

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    kappa = 1.0 if np.array_equal(y_human, y_proxy) else float(cohen_kappa_score(y_human, y_proxy))
    return {
        "n_annotated": len(y_human),
        "agreement": round(float(np.mean(y_proxy == y_human)), 6),
        "precision": round(precision, 6),
        "recall": round(recall, 6),
        "cohen_kappa": round(kappa, 6),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
    }


def main() -> int:
    """Read annotated sheet and proxy key, then write agreement JSON."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()

    human_df = pd.read_csv(args.annotated)
    key_df = pd.read_csv(args.key)
    merged = key_df.merge(
        human_df[["sample_id", "human_valid"]], on="sample_id", how="inner"
    ).dropna(subset=["human_valid"])
    if merged.empty:
        msg = "No annotated rows found in human_eval_sheet.csv."
        raise ValueError(msg)

    result = _compute_agreement_stats(
        merged["human_valid"].astype(int).to_numpy(),
        merged["proxy_valid"].astype(int).to_numpy(),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    LOGGER.info("Wrote human validation agreement to %s", args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
