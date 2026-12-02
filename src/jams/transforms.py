# Copyright (c) 2026 JAMS Authors.
"""Semantics-preserving image transformations and validation-pool severity calibration."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as nn_func
from torchvision.transforms import functional as tv_func

from jams.seeding import make_rng

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from jams.data import ImagePool

TRANSFORM_NAMES: tuple[str, ...] = (
    "rotation",
    "translation",
    "brightness",
    "gaussian_noise",
    "blur",
)
TRANSFORM_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(TRANSFORM_NAMES)}
NUM_TRANSFORMS = len(TRANSFORM_NAMES)

DEFAULT_INITIAL_CAPS: dict[str, float] = {
    "rotation": 30.0,
    "translation": 4.0,
    "brightness": 0.4,
    "gaussian_noise": 0.15,
    "blur": 2.0,
}

MIN_BLUR_SIGMA = 1e-3
BLUR_KERNEL_SIZE = 5


@dataclass(frozen=True)
class CalibrationConfig:
    """Configuration for validation-pool severity cap calibration."""

    initial_caps: dict[str, float]
    validity_threshold: float = 0.85
    shrink_factor: float = 0.9
    max_steps: int = 10
    calibration_seed: int = 42


@dataclass(frozen=True)
class TransformItem:
    """Single item specification for batched transformation."""

    source_pos: int
    tau: str
    s_bar: float
    transform_seed: int


def _affine_grid_sample(image: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Apply a 2x3 affine transformation with bilinear interpolation and border padding."""
    batched = image.unsqueeze(0)
    grid = nn_func.affine_grid(theta.unsqueeze(0), list(batched.size()), align_corners=False)
    warped = nn_func.grid_sample(
        batched,
        grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=False,
    )
    return warped.squeeze(0).clamp(0.0, 1.0)


def _apply_rotation(image: torch.Tensor, s_phys: float, rng: np.random.Generator) -> torch.Tensor:
    """Rotate image by +/- s_phys degrees with bilinear interpolation and border padding."""
    sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
    angle_rad = math.radians(sign * s_phys)
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    theta = torch.tensor(
        [[cos_a, sin_a, 0.0], [-sin_a, cos_a, 0.0]],
        dtype=image.dtype,
        device=image.device,
    )
    return _affine_grid_sample(image, theta)


def _apply_translation(
    image: torch.Tensor, s_phys: float, rng: np.random.Generator
) -> torch.Tensor:
    """Translate image by s_phys pixels in a random direction with border padding."""
    phi = float(rng.uniform(0.0, 2.0 * math.pi))
    dx = s_phys * math.cos(phi)
    dy = s_phys * math.sin(phi)
    height = float(image.shape[1])
    width = float(image.shape[2])
    tx = -2.0 * dx / width
    ty = -2.0 * dy / height
    theta = torch.tensor(
        [[1.0, 0.0, tx], [0.0, 1.0, ty]],
        dtype=image.dtype,
        device=image.device,
    )
    return _affine_grid_sample(image, theta)


def _apply_brightness(image: torch.Tensor, s_phys: float, rng: np.random.Generator) -> torch.Tensor:
    """Scale image brightness by (1 +/- s_phys) and clip to [0, 1]."""
    sign = -1.0 if int(rng.integers(0, 2)) == 0 else 1.0
    factor = 1.0 + sign * s_phys
    return torch.clamp(image * factor, 0.0, 1.0)


def _apply_gaussian_noise(
    image: torch.Tensor, s_phys: float, rng: np.random.Generator
) -> torch.Tensor:
    """Add zero-mean Gaussian noise with std s_phys and clip to [0, 1]."""
    if s_phys <= 0.0:
        return image.clone()
    noise = rng.normal(0.0, s_phys, size=tuple(image.shape)).astype(np.float32)
    noise_tensor = torch.from_numpy(noise).to(device=image.device, dtype=image.dtype)
    return torch.clamp(image + noise_tensor, 0.0, 1.0)


def _apply_blur(image: torch.Tensor, s_phys: float) -> torch.Tensor:
    """Apply 5x5 Gaussian blur with sigma = max(s_phys, 1e-3)."""
    if s_phys <= 0.0:
        return image.clone()
    sigma = max(s_phys, MIN_BLUR_SIGMA)
    blurred = tv_func.gaussian_blur(
        image,
        kernel_size=[BLUR_KERNEL_SIZE, BLUR_KERNEL_SIZE],
        sigma=[sigma, sigma],
    )
    return torch.clamp(blurred, 0.0, 1.0)


def apply_transform(
    image: torch.Tensor,
    tau: str,
    s_bar: float,
    s_max: float,
    transform_seed: int,
) -> tuple[torch.Tensor, float]:
    """Apply a single deterministic image transformation.

    Args:
        image: Canonical float32 tensor of shape ``(3, 32, 32)`` in ``[0, 1]``.
        tau: Transformation name from ``TRANSFORM_NAMES``.
        s_bar: Normalized severity in ``[0, 1]``.
        s_max: Maximum physical severity for ``tau``.
        transform_seed: Dedicated per-test integer seed for stochastic sub-parameters.

    Returns:
        Tuple of ``(transformed_image, s_physical)``.

    Raises:
        ValueError: If ``tau`` is not recognized.

    """
    s_phys = float(s_bar) * float(s_max)
    if s_bar <= 0.0:
        return image.clone(), 0.0

    rng = make_rng(transform_seed)
    if tau == "rotation":
        return _apply_rotation(image, s_phys, rng), s_phys
    if tau == "translation":
        return _apply_translation(image, s_phys, rng), s_phys
    if tau == "brightness":
        return _apply_brightness(image, s_phys, rng), s_phys
    if tau == "gaussian_noise":
        return _apply_gaussian_noise(image, s_phys, rng), s_phys
    if tau == "blur":
        return _apply_blur(image, s_phys), s_phys

    msg = f"Unknown transformation type: {tau!r}"
    raise ValueError(msg)


def transform_batch(
    images: torch.Tensor,
    items: list[TransformItem],
    severity_caps: dict[str, float],
) -> tuple[torch.Tensor, list[float]]:
    """Transform a batch of source images given per-item specifications.

    Args:
        images: Pool image tensor of shape ``(N, 3, 32, 32)``.
        items: Per-test ``TransformItem`` specifications.
        severity_caps: Mapping from transformation name to calibrated ``s_max``.

    Returns:
        Tuple of ``(transformed_batch, s_physical_list)``.

    """
    transformed_list: list[torch.Tensor] = []
    physical_list: list[float] = []
    for item in items:
        img_out, s_phys = apply_transform(
            image=images[item.source_pos],
            tau=item.tau,
            s_bar=item.s_bar,
            s_max=severity_caps[item.tau],
            transform_seed=item.transform_seed,
        )
        transformed_list.append(img_out)
        physical_list.append(s_phys)
    return torch.stack(transformed_list, dim=0), physical_list


def calibrate_severity_caps(
    val_pool: ImagePool,
    validity_fn: Callable[[torch.Tensor, np.ndarray], np.ndarray],
    config: CalibrationConfig,
) -> dict[str, Any]:
    """Calibrate per-transformation severity caps strictly on ``val_pool``.

    Calibration only shrinks initial caps (never increases them) until the
    validation validity rate at ``s_bar = 1.0`` reaches ``validity_threshold``
    or ``max_steps`` shrink steps are exhausted.

    Args:
        val_pool: Validation image pool (must never be ``eval_pool``).
        validity_fn: Callable mapping ``(transformed_images, labels)`` to a boolean
            array of shape ``(len(val_pool),)``.
        config: Calibration hyperparameters and initial caps.

    Returns:
        Dictionary containing calibrated caps, initial caps, validity rates,
        and shrink step counts per transformation.

    """
    calibrated_caps: dict[str, float] = {}
    validity_rates: dict[str, float] = {}
    shrink_steps: dict[str, int] = {}

    for tau_idx, tau in enumerate(TRANSFORM_NAMES):
        s_max = float(config.initial_caps[tau])
        rate = 0.0
        steps_used = 0
        for step in range(config.max_steps + 1):
            transformed = [
                apply_transform(
                    image=val_pool.images[i],
                    tau=tau,
                    s_bar=1.0,
                    s_max=s_max,
                    transform_seed=config.calibration_seed * 100_000 + tau_idx * 10_000 + i,
                )[0]
                for i in range(len(val_pool))
            ]
            batch_tensor = torch.stack(transformed, dim=0)
            valid_mask = validity_fn(batch_tensor, val_pool.labels)
            rate = float(np.mean(valid_mask))
            steps_used = step
            if rate >= config.validity_threshold or step == config.max_steps:
                break
            s_max *= config.shrink_factor

        calibrated_caps[tau] = round(s_max, 6)
        validity_rates[tau] = round(rate, 6)
        shrink_steps[tau] = steps_used

    return {
        "pool_name": val_pool.name,
        "pool_size": len(val_pool),
        "calibration_seed": config.calibration_seed,
        "validity_threshold": config.validity_threshold,
        "shrink_factor": config.shrink_factor,
        "initial_caps": {tau: float(config.initial_caps[tau]) for tau in TRANSFORM_NAMES},
        "calibrated_caps": calibrated_caps,
        "val_validity_rates": validity_rates,
        "shrink_steps": shrink_steps,
    }


def save_severity_caps(calibration_result: dict[str, Any], path: Path) -> None:
    """Save calibrated severity caps JSON to disk.

    Args:
        calibration_result: Output dictionary from ``calibrate_severity_caps``.
        path: Output JSON path.

    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(calibration_result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def load_severity_caps(path: Path) -> dict[str, float]:
    """Load calibrated ``s_max`` mapping from JSON.

    Args:
        path: Path to ``severity_caps.json``.

    Returns:
        Dictionary mapping transformation name to calibrated ``s_max``.

    """
    data = json.loads(path.read_text(encoding="utf-8"))
    return {tau: float(data["calibrated_caps"][tau]) for tau in TRANSFORM_NAMES}
