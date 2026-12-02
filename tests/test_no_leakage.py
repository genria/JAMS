# Copyright (c) 2026 JAMS Authors.
"""Unit tests verifying zero leakage between val_pool and eval_pool."""

from __future__ import annotations

import numpy as np
import torch

from jams.data import NUM_CLASSES, build_pool, create_stratified_split
from jams.features import fit_pca_and_median_distance, project_with_pca
from jams.seeding import make_rng
from jams.selectors import SelectorContext
from jams.transforms import DEFAULT_INITIAL_CAPS, CalibrationConfig, calibrate_severity_caps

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
