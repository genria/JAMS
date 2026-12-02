# Copyright (c) 2026 JAMS Authors.
"""Unit tests for deterministic stratified validation/evaluation splits."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from jams.data import NUM_CLASSES, create_stratified_split, get_or_create_split, load_split

if TYPE_CHECKING:
    from pathlib import Path

EXPECTED_VAL_SIZE = 2000
EXPECTED_EVAL_SIZE = 8000
EXPECTED_VAL_PER_CLASS = 200
EXPECTED_EVAL_PER_CLASS = 800
SPLIT_SEED = 42


def _balanced_cifar10_labels() -> np.ndarray:
    """Create a 10,000-element balanced 10-class label array (1,000 per class)."""
    return np.repeat(np.arange(NUM_CLASSES, dtype=np.int64), 1000)


def test_stratified_split_exact_counts() -> None:
    """Verify exact 2,000 val / 8,000 eval counts and 200 / 800 per-class stratification."""
    labels = _balanced_cifar10_labels()
    split = create_stratified_split(labels, split_seed=SPLIT_SEED, eval_fraction=0.80)

    assert len(split["val_indices"]) == EXPECTED_VAL_SIZE
    assert len(split["eval_indices"]) == EXPECTED_EVAL_SIZE
    assert split["split_seed"] == SPLIT_SEED

    for cls_id in range(NUM_CLASSES):
        assert split["val_class_counts"][str(cls_id)] == EXPECTED_VAL_PER_CLASS
        assert split["eval_class_counts"][str(cls_id)] == EXPECTED_EVAL_PER_CLASS


def test_stratified_split_deterministic_across_calls() -> None:
    """Verify repeated calls with the same seed produce identical splits."""
    labels = _balanced_cifar10_labels()
    split_a = create_stratified_split(labels, split_seed=SPLIT_SEED, eval_fraction=0.80)
    split_b = create_stratified_split(labels, split_seed=SPLIT_SEED, eval_fraction=0.80)

    assert split_a == split_b


def test_persisted_split_shared_identically(tmp_path: Path) -> None:
    """Verify persisted split JSON loads identically across repeated calls."""
    labels = _balanced_cifar10_labels()
    split_path = tmp_path / "cifar10_split.json"

    created = get_or_create_split(labels, split_path, split_seed=SPLIT_SEED, eval_fraction=0.80)
    reloaded_first = load_split(split_path)
    reloaded_second = get_or_create_split(labels, split_path, split_seed=999, eval_fraction=0.50)

    assert created == reloaded_first
    assert created == reloaded_second
