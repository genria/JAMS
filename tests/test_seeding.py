# Copyright (c) 2026 JAMS Authors.
"""Unit tests verifying bit-for-bit determinism for identical seeds across selectors."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
from torch import nn

from jams.data import NUM_CLASSES, ImagePool
from jams.features import PoolFeatures, compute_knn_indices, fit_pca_and_median_distance
from jams.models import ClassifierWrapper, PreprocessSpec, compute_source_cache
from jams.runner import RunBudget, RunResources, RunSpec, RunTarget, execute_run
from jams.seeding import make_rng
from jams.selectors import BanditParams, JamsParams, SelectorHyperparams
from jams.transforms import DEFAULT_INITIAL_CAPS
from jams.validity import ValidityProxy

if TYPE_CHECKING:
    from pathlib import Path


class _TinyDeterministicNet(nn.Module):
    """Minimal deterministic linear classifier on flattened 32x32 RGB images."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.proj = nn.Linear(3 * 32 * 32, NUM_CLASSES)
        with torch.no_grad():
            self.proj.weight.normal_(0.0, 0.05, generator=gen)
            self.proj.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Flatten image batch and return 10-class logits."""
        return self.proj(x.reshape(x.shape[0], -1))


def _build_synthetic_resources() -> RunResources:
    """Construct a fast, self-contained synthetic pool, MUT, features, and validity proxy."""
    rng = make_rng(123)
    num_images = 60
    images = torch.from_numpy(
        rng.uniform(0.0, 1.0, size=(num_images, 3, 32, 32)).astype(np.float32)
    )
    pool = ImagePool(
        name="synthetic_pool",
        indices=np.arange(num_images, dtype=np.int64),
        images=images,
        labels=np.arange(num_images, dtype=np.int64) % NUM_CLASSES,
    )

    raw_emb = rng.normal(size=(num_images, 48)).astype(np.float32)
    proj, comp, mean, mx = fit_pca_and_median_distance(raw_emb, n_components=32, random_state=42)
    features = PoolFeatures(proj, mx, compute_knn_indices(proj, k_nn=5), comp, mean)

    device = torch.device("cpu")
    spec = PreprocessSpec(input_size=32, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
    mut = ClassifierWrapper("tiny_mut", _TinyDeterministicNet(seed=10), device, spec)
    val_models = [
        ClassifierWrapper(f"tiny_val_{i}", _TinyDeterministicNet(seed=20 + i), device, spec)
        for i in range(3)
    ]
    return RunResources(
        pool=pool,
        features=features,
        source_cache=compute_source_cache(mut, pool, batch_size=20),
        mut=mut,
        validity_proxy=ValidityProxy(val_models),
    )


@pytest.mark.parametrize("selector_name", ["M1", "M6", "M8"])
def test_selector_determinism_and_seed_sensitivity(selector_name: str, tmp_path: Path) -> None:
    """Verify same seed yields identical tests.csv/metrics, while different seeds diverge."""
    resources = _build_synthetic_resources()
    params = SelectorHyperparams(
        batch_size=15,
        bandit=BanditParams(epochs=3),
        jams=JamsParams(b0=15, m_candidates=64, v_min=2),
    )

    def _run_once(seed: int, tag: str) -> tuple[str, dict[str, object]]:
        out_dir = tmp_path / f"{selector_name}_{tag}"
        spec = RunSpec(
            target=RunTarget("unit_test", "tiny_mut", selector_name, seed, out_dir),
            run_budget=RunBudget(budget=30),
            severity_caps=DEFAULT_INITIAL_CAPS,
            selector_params=params,
            resolved_config={"selector": selector_name, "seed": seed},
        )
        metrics = execute_run(spec, resources)
        return (out_dir / "tests.csv").read_text(encoding="utf-8"), metrics

    csv_a, metrics_a = _run_once(seed=0, tag="run_a")
    csv_b, metrics_b = _run_once(seed=0, tag="run_b")
    csv_diff, _ = _run_once(seed=1, tag="run_diff")

    assert csv_a == csv_b
    for key in ("B_actual", "V", "E", "E_valid", "S", "S_valid", "Valid", "severity_bands"):
        assert metrics_a[key] == metrics_b[key]
    assert csv_a != csv_diff
