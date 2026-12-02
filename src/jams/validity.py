# Copyright (c) 2026 JAMS Authors.
"""Three-model >=2/3 ground-truth semantic validity proxy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from jams.models import VALIDITY_MODEL_NAMES, ClassifierWrapper, load_mut
from jams.transforms import TRANSFORM_NAMES, apply_transform

if TYPE_CHECKING:
    from pathlib import Path

    from jams.data import ImagePool

SMOKE_VALIDITY_MODELS: tuple[str, ...] = ("resnet56", "vgg16_bn", "mobilenetv2")
REQUIRED_MODEL_COUNT = 3
MAJORITY_THRESHOLD = 2


class ValidityProxy:
    """Semantic validity proxy requiring >= 2 of 3 models to predict true label ``y``."""

    def __init__(self, models: list[ClassifierWrapper]) -> None:
        """Initialize with exactly 3 independent classifier wrappers.

        Args:
            models: List of 3 ``ClassifierWrapper`` instances.

        Raises:
            ValueError: If fewer or more than 3 models are provided.

        """
        if len(models) != REQUIRED_MODEL_COUNT:
            msg = (
                f"ValidityProxy requires exactly {REQUIRED_MODEL_COUNT} models, got {len(models)}."
            )
            raise ValueError(msg)
        self.models = models

    @property
    def model_names(self) -> tuple[str, ...]:
        """Return names of the three validity proxy models."""
        return tuple(wrapper.name for wrapper in self.models)

    def evaluate(
        self,
        images: torch.Tensor,
        true_labels: np.ndarray,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-image validity mask and ground-truth vote counts.

        Args:
            images: Canonical float32 tensor of shape ``(N, 3, 32, 32)`` in ``[0, 1]``.
            true_labels: Int64 array of ground-truth class labels of shape ``(N,)``.
            batch_size: Inference batch size.

        Returns:
            Tuple of ``(valid_mask, valid_votes)`` where ``valid_mask`` is a bool
            array of shape ``(N,)`` and ``valid_votes`` is an int64 array in ``{0,1,2,3}``.

        """
        votes = np.zeros(len(true_labels), dtype=np.int64)
        for wrapper in self.models:
            probs = wrapper.predict_probs(images, batch_size=batch_size)
            preds = np.argmax(probs, axis=1)
            votes += (preds == true_labels).astype(np.int64)
        valid_mask = votes >= MAJORITY_THRESHOLD
        return valid_mask, votes


def load_validity_proxy(
    device: torch.device,
    checkpoints_dir: Path | None = None,
    *,
    smoke_mode: bool = False,
) -> ValidityProxy:
    """Load the 3-model validity proxy ensemble.

    Args:
        device: Torch device.
        checkpoints_dir: Directory containing fine-tuned validity model checkpoints.
        smoke_mode: If True and fine-tuned checkpoints are absent, load 3 pretrained
            CIFAR-10 CNNs (all disjoint from ``resnet20``) for fast smoke testing.

    Returns:
        Initialized ``ValidityProxy``.

    """
    if smoke_mode and (
        checkpoints_dir is None
        or not all((checkpoints_dir / f"{name}.pt").exists() for name in VALIDITY_MODEL_NAMES)
    ):
        models = [load_mut(name, device=device) for name in SMOKE_VALIDITY_MODELS]
        return ValidityProxy(models)

    models = [
        load_mut(name, device=device, checkpoints_dir=checkpoints_dir)
        for name in VALIDITY_MODEL_NAMES
    ]
    return ValidityProxy(models)


def evaluate_corrupted_accuracy(
    wrapper: ClassifierWrapper,
    val_pool: ImagePool,
    initial_caps: dict[str, float],
    seed: int = 42,
    s_bar: float = 0.5,
) -> dict[str, float]:
    """Evaluate a validity model's corrupted accuracy across all 5 transforms at ``s_bar``.

    Args:
        wrapper: Classifier wrapper under check.
        val_pool: Validation pool (2,000 images).
        initial_caps: Initial physical severity caps per transformation.
        seed: Fixed seed for deterministic validation corruptions.
        s_bar: Normalized severity (default 0.5).

    Returns:
        Dictionary containing per-transform accuracies and ``mean_corrupted_acc``.

    """
    per_tau: dict[str, float] = {}
    for tau_idx, tau in enumerate(TRANSFORM_NAMES):
        transformed = [
            apply_transform(
                image=val_pool.images[i],
                tau=tau,
                s_bar=s_bar,
                s_max=initial_caps[tau],
                transform_seed=seed * 100_000 + tau_idx * 10_000 + i,
            )[0]
            for i in range(len(val_pool))
        ]
        batch = torch.stack(transformed, dim=0)
        probs = wrapper.predict_probs(batch, batch_size=64)
        preds = np.argmax(probs, axis=1)
        per_tau[tau] = round(float(np.mean(preds == val_pool.labels)), 6)
    per_tau["mean_corrupted_acc"] = round(float(np.mean(list(per_tau.values()))), 6)
    return per_tau
