# Copyright (c) 2026 JAMS Authors.
"""Unit tests verifying zero leakage between val_pool and eval_pool."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from torch import nn

from jams.data import NUM_CLASSES, build_pool, create_stratified_split
from jams.features import (
    PoolFeatures,
    compute_knn_indices,
    fit_pca_and_median_distance,
    project_with_pca,
)
from jams.models import ClassifierWrapper, PreprocessSpec, compute_source_cache
from jams.runner import RunBudget, RunResources, RunSpec, RunTarget, execute_run
from jams.seeding import make_rng
from jams.selectors import SelectorContext, SelectorHyperparams
from jams.transforms import DEFAULT_INITIAL_CAPS, CalibrationConfig, calibrate_severity_caps
from jams.validity import ValidityProxy

if TYPE_CHECKING:
    from pathlib import Path

TOTAL_TEST_IMAGES = 10_000


def test_zero_overlap_between_val_and_eval_pools() -> None:
    """Verify val_pool and eval_pool indices are strictly disjoint and cover all 10,000 items."""
    labels = np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), 1000)
    split = create_stratified_split(labels, split_seed=42, eval_fraction=0.80)

    val_set = set(split["val_indices"])
    eval_set = set(split["eval_indices"])
    assert val_set.isdisjoint(eval_set)
    assert len(val_set | eval_set) == TOTAL_TEST_IMAGES


def test_pca_and_median_dist_ignore_eval_pool() -> None:
    """Verify PCA parameters and m_x depend solely on val_pool embeddings."""
    rng = make_rng(7)
    val_raw = rng.normal(size=(100, 64)).astype(np.float32)
    eval_raw_a = rng.normal(size=(200, 64)).astype(np.float32)
    eval_raw_b = eval_raw_a * 100.0 + 50.0

    _, comp_a, mean_a, mx_a = fit_pca_and_median_distance(val_raw, n_components=16, random_state=42)
    _ = project_with_pca(eval_raw_a, comp_a, mean_a)

    _, comp_b, mean_b, mx_b = fit_pca_and_median_distance(val_raw, n_components=16, random_state=42)
    _ = project_with_pca(eval_raw_b, comp_b, mean_b)

    assert np.array_equal(comp_a, comp_b)
    assert np.array_equal(mean_a, mean_b)
    assert mx_a == mx_b


def test_calibration_uses_only_val_pool_and_only_shrinks() -> None:
    """Verify severity calibration touches only val_pool and never increases initial caps."""
    all_images = torch.zeros((40, 3, 32, 32), dtype=torch.float32)
    all_labels = np.arange(40, dtype=np.int64) % NUM_CLASSES
    val_indices = list(range(10))
    eval_indices = list(range(10, 40))

    val_pool = build_pool(all_images, all_labels, val_indices, name="val_pool")
    eval_pool = build_pool(all_images, all_labels, eval_indices, name="eval_pool")
    assert set(val_pool.indices.tolist()).isdisjoint(set(eval_pool.indices.tolist()))

    seen_batch_sizes: list[int] = []

    def _validity_fn(images: torch.Tensor, labels: np.ndarray) -> np.ndarray:
        seen_batch_sizes.append(int(images.shape[0]))
        return np.ones(len(labels), dtype=bool)

    cal_cfg = CalibrationConfig(initial_caps=DEFAULT_INITIAL_CAPS, calibration_seed=42)
    result = calibrate_severity_caps(val_pool, _validity_fn, cal_cfg)

    assert all(size == len(val_pool) for size in seen_batch_sizes)
    assert result["pool_name"] == "val_pool"
    for tau, init_cap in DEFAULT_INITIAL_CAPS.items():
        assert result["calibrated_caps"][tau] <= init_cap


def test_selector_context_exposes_no_ground_truth_labels() -> None:
    """Verify SelectorContext has no true_labels field."""
    assert not hasattr(SelectorContext, "true_labels")
    assert not hasattr(SelectorContext, "labels")


class _DevTinyClassifier(nn.Module):
    """Minimal linear classifier for verifying dev-run val_pool isolation."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3 * 32 * 32, NUM_CLASSES)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten 32x32 RGB batch and emit logits."""
        return self.proj(x.reshape(x.shape[0], -1))


def _build_val_dev_resources() -> tuple[RunResources, set[int], set[int]]:
    """Build synthetic val_pool/eval_pool and RunResources wired strictly to val_pool."""
    rng = make_rng(99)
    all_images = torch.from_numpy(rng.uniform(0.0, 1.0, size=(50, 3, 32, 32)).astype(np.float32))
    all_labels = np.arange(50, dtype=np.int64) % NUM_CLASSES
    val_pool = build_pool(all_images, all_labels, list(range(15)), name="val_pool")
    eval_pool = build_pool(all_images, all_labels, list(range(15, 50)), name="eval_pool")

    val_h, comp, mean, mx = fit_pca_and_median_distance(
        rng.normal(size=(len(val_pool), 32)).astype(np.float32), n_components=16, random_state=42
    )
    device = torch.device("cpu")
    spec = PreprocessSpec(input_size=32, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    mut = ClassifierWrapper("resnet20", _DevTinyClassifier(), device, spec)
    resources = RunResources(
        pool=val_pool,
        features=PoolFeatures(val_h, mx, compute_knn_indices(val_h, k_nn=5), comp, mean),
        source_cache=compute_source_cache(mut, val_pool, batch_size=15),
        mut=mut,
        validity_proxy=ValidityProxy(
            [ClassifierWrapper(f"v{i}", _DevTinyClassifier(), device, spec) for i in range(3)]
        ),
    )
    return resources, set(val_pool.indices.tolist()), set(eval_pool.indices.tolist())


def test_dev_run_on_val_pool_never_touches_eval_pool(tmp_path: Path) -> None:
    """Verify a resnet20 dev run on val_pool logs only val_pool indices and zero eval_pool ones."""
    resources, val_set, eval_set = _build_val_dev_resources()
    out_dir = tmp_path / "dev_run"
    execute_run(
        RunSpec(
            target=RunTarget("dev_tuning", "resnet20", "M3", 0, out_dir),
            run_budget=RunBudget(budget=20),
            severity_caps=DEFAULT_INITIAL_CAPS,
            selector_params=SelectorHyperparams(batch_size=10),
            resolved_config={"pool": "val_pool", "mut": "resnet20"},
        ),
        resources,
    )
    logged_indices = set(pd.read_csv(out_dir / "tests.csv")["source_idx"].astype(int).tolist())
    assert logged_indices.issubset(val_set)
    assert logged_indices.isdisjoint(eval_set)
