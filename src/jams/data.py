# Copyright (c) 2026 JAMS Authors.
"""CIFAR-10 loading and leakage-free stratified validation/evaluation splits."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torchvision import datasets

if TYPE_CHECKING:
    from pathlib import Path

CIFAR10_CLASSES: tuple[str, ...] = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
NUM_CLASSES = 10


@dataclass(frozen=True)
class ImagePool:
    """In-memory pool of canonical ``[0, 1]`` float32 CIFAR-10 images.

    Attributes:
        name: Pool name (e.g., ``'val_pool'`` or ``'eval_pool'``).
        indices: Original indices into the 10,000-image CIFAR-10 test set.
        images: Float32 tensor of shape ``(N, 3, 32, 32)`` in ``[0.0, 1.0]``.
        labels: Int64 array of ground-truth class labels of shape ``(N,)``.

    """

    name: str
    indices: np.ndarray
    images: torch.Tensor
    labels: np.ndarray

    def __len__(self) -> int:
        """Return the number of images in the pool."""
        return int(self.images.shape[0])


def load_cifar10_train_dataset(data_dir: Path) -> datasets.CIFAR10:
    """Load the 50,000-image CIFAR-10 training dataset.

    Args:
        data_dir: Directory where CIFAR-10 is stored or downloaded.

    Returns:
        ``torchvision.datasets.CIFAR10`` training split.

    """
    data_dir.mkdir(parents=True, exist_ok=True)
    return datasets.CIFAR10(root=str(data_dir), train=True, download=True)


def load_cifar10_test_tensors(data_dir: Path) -> tuple[torch.Tensor, np.ndarray]:
    """Load the 10,000-image CIFAR-10 test split as canonical tensors.

    Args:
        data_dir: Directory where CIFAR-10 is stored or downloaded.

    Returns:
        Tuple of ``(images, labels)`` where ``images`` has shape
        ``(10000, 3, 32, 32)`` in ``float32`` ``[0.0, 1.0]`` and ``labels``
        has shape ``(10000,)`` in ``int64``.

    """
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset = datasets.CIFAR10(root=str(data_dir), train=False, download=True)
    raw_images = np.asarray(dataset.data, dtype=np.float32) / 255.0
    images = torch.from_numpy(np.transpose(raw_images, (0, 3, 1, 2))).contiguous()
    labels = np.asarray(dataset.targets, dtype=np.int64)
    return images, labels


def _class_counts(labels: np.ndarray, indices: np.ndarray) -> dict[str, int]:
    """Count occurrences of each class within the selected indices."""
    subset_labels = labels[indices]
    return {str(c): int(np.sum(subset_labels == c)) for c in range(NUM_CLASSES)}


def create_stratified_split(
    labels: np.ndarray,
    split_seed: int = 42,
    eval_fraction: float = 0.80,
) -> dict[str, Any]:
    """Create a deterministic stratified split into ``val_pool`` and ``eval_pool``.

    Args:
        labels: 1D array of integer class labels.
        split_seed: Random seed for ``StratifiedShuffleSplit``.
        eval_fraction: Fraction of images assigned to ``eval_pool``.

    Returns:
        Dictionary containing ``split_seed``, ``val_indices``, ``eval_indices``,
        ``val_class_counts``, and ``eval_class_counts``.

    """
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        test_size=eval_fraction,
        random_state=split_seed,
    )
    dummy_x = np.zeros(len(labels), dtype=np.int8)
    val_idx, eval_idx = next(splitter.split(dummy_x, labels))
    val_sorted = np.sort(val_idx.astype(np.int64))
    eval_sorted = np.sort(eval_idx.astype(np.int64))

    return {
        "split_seed": int(split_seed),
        "val_indices": [int(i) for i in val_sorted],
        "eval_indices": [int(i) for i in eval_sorted],
        "val_class_counts": _class_counts(labels, val_sorted),
        "eval_class_counts": _class_counts(labels, eval_sorted),
    }


def save_split(split_data: dict[str, Any], path: Path) -> None:
    """Persist a split dictionary to JSON.

    Args:
        split_data: Split metadata dictionary.
        path: Output JSON file path.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split_data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_split(path: Path) -> dict[str, Any]:
    """Load a persisted split dictionary from JSON.

    Args:
        path: Path to ``cifar10_split.json``.

    Returns:
        Loaded split dictionary.

    """
    return json.loads(path.read_text(encoding="utf-8"))


def get_or_create_split(
    labels: np.ndarray,
    path: Path,
    split_seed: int = 42,
    eval_fraction: float = 0.80,
) -> dict[str, Any]:
    """Load an existing split file or create and save it if absent.

    Args:
        labels: Full test-set label array.
        path: Path to ``cifar10_split.json``.
        split_seed: Seed used if creating the split.
        eval_fraction: Fraction assigned to ``eval_pool``.

    Returns:
        Split dictionary.

    """
    if path.exists():
        return load_split(path)
    split_data = create_stratified_split(
        labels=labels,
        split_seed=split_seed,
        eval_fraction=eval_fraction,
    )
    save_split(split_data, path)
    return split_data


def build_pool(
    all_images: torch.Tensor,
    all_labels: np.ndarray,
    indices: list[int] | np.ndarray,
    name: str,
) -> ImagePool:
    """Slice canonical images and labels into an ``ImagePool``.

    Args:
        all_images: Tensor of shape ``(N_total, 3, 32, 32)``.
        all_labels: Array of shape ``(N_total,)``.
        indices: Pool indices into ``all_images`` and ``all_labels``.
        name: Logical pool name.

    Returns:
        Constructed ``ImagePool``.

    """
    idx_array = np.asarray(indices, dtype=np.int64)
    idx_tensor = torch.from_numpy(idx_array)
    return ImagePool(
        name=name,
        indices=idx_array,
        images=all_images.index_select(0, idx_tensor).contiguous(),
        labels=all_labels[idx_array].copy(),
    )


def select_stratified_subset(
    pool: ImagePool,
    n_samples: int,
    seed: int = 42,
) -> ImagePool:
    """Return a deterministic stratified subset of an ``ImagePool``.

    Args:
        pool: Source ``ImagePool``.
        n_samples: Desired number of images (must not exceed ``len(pool)``).
        seed: Random seed for ``StratifiedShuffleSplit``.

    Returns:
        Subset ``ImagePool`` preserving original CIFAR-10 test indices.

    """
    if n_samples >= len(pool):
        return pool
    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=n_samples,
        random_state=seed,
    )
    dummy_x = np.zeros(len(pool), dtype=np.int8)
    sub_pos, _ = next(splitter.split(dummy_x, pool.labels))
    sub_pos_sorted = np.sort(sub_pos.astype(np.int64))
    pos_tensor = torch.from_numpy(sub_pos_sorted)
    return ImagePool(
        name=f"{pool.name}_sub{n_samples}",
        indices=pool.indices[sub_pos_sorted].copy(),
        images=pool.images.index_select(0, pos_tensor).contiguous(),
        labels=pool.labels[sub_pos_sorted].copy(),
    )
