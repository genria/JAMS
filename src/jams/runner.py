# Copyright (c) 2026 JAMS Authors.
"""Query-budgeted and wall-clock time-budgeted experiment runners with CUDA-synced timing."""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import torch
import yaml

from jams.data import ImagePool, build_pool, get_or_create_split, load_cifar10_test_tensors
from jams.metrics import RunTimingStats, compute_run_metrics
from jams.models import (
    ClassifierWrapper,
    SourceCache,
    compute_source_cache,
    load_mut,
    load_source_cache,
)
from jams.seeding import capture_environment, make_rng, seed_everything
from jams.selectors import BaseSelector, SelectorContext, SelectorHyperparams, build_selector
from jams.transforms import TransformItem, transform_batch

if TYPE_CHECKING:
    from jams.features import PoolFeatures
    from jams.validity import ValidityProxy

LOGGER = logging.getLogger(__name__)

TESTS_CSV_COLUMNS: tuple[str, ...] = (
    "step",
    "source_idx",
    "true_label",
    "source_pred",
    "source_ugini",
    "tau",
    "s_bar",
    "s_physical",
    "transform_seed",
    "followup_pred",
    "violation",
    "error_revealing",
    "valid",
    "valid_votes",
    "error_revealing_valid",
)


@dataclass(frozen=True)
class RunTarget:
    """Identity and output directory for a single experiment run."""

    experiment: str
    mut_name: str
    selector_name: str
    seed: int
    output_dir: Path


@dataclass(frozen=True)
class RunBudget:
    """Stopping criterion for either query-budgeted or wall-clock runs."""

    budget: int | None = None
    time_budget_s: float | None = None
    max_queries: int = 20_000


@dataclass(frozen=True)
class RunSpec:
    """Resolved specification for a single ``(experiment, mut, selector, seed)`` run."""

    target: RunTarget
    run_budget: RunBudget
    severity_caps: dict[str, float]
    selector_params: SelectorHyperparams
    resolved_config: dict[str, Any]


@dataclass(frozen=True)
class RunResources:
    """Shared read-only data, features, source cache, MUT, and validity proxy."""

    pool: ImagePool
    features: PoolFeatures
    source_cache: SourceCache
    mut: ClassifierWrapper
    validity_proxy: ValidityProxy


@dataclass(frozen=True)
class ResourceLoadContext:
    """Shared paths and runtime objects for loading a MUT's ``RunResources``."""

    pool: ImagePool
    features: PoolFeatures
    validity_proxy: ValidityProxy
    artifacts_dir: Path
    device: torch.device
    smoke_mode: bool = False


def _sync_cuda(device: torch.device) -> None:
    """Synchronize CUDA stream when running on GPU."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def init_experiment_runtime(config_path: Path) -> tuple[dict[str, Any], torch.device]:
    """Configure logging, load YAML config, seed RNGs, and select device."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    seed_everything(int(cfg.get("split_seed", 42)))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return cfg, device


def build_selector_context(resources: RunResources) -> SelectorContext:
    """Construct a black-box ``SelectorContext`` containing zero ground-truth labels."""
    return SelectorContext(
        embeddings=resources.features.embeddings,
        median_dist=resources.features.median_dist,
        knn_indices=resources.features.knn_indices,
        source_preds=resources.source_cache.preds,
        source_ugini=resources.source_cache.u_gini,
        source_umargin=resources.source_cache.u_margin,
        source_indices=resources.pool.indices,
    )


def load_pools_from_config(cfg: dict[str, Any]) -> tuple[ImagePool, ImagePool]:
    """Load CIFAR-10 test tensors and build ``(val_pool, eval_pool)`` from config."""
    all_images, all_labels = load_cifar10_test_tensors(Path(cfg["data_dir"]))
    split = get_or_create_split(
        labels=all_labels,
        path=Path(cfg["split_path"]),
        split_seed=int(cfg.get("split_seed", 42)),
        eval_fraction=float(cfg.get("eval_fraction", 0.80)),
    )
    val_pool = build_pool(all_images, all_labels, split["val_indices"], name="val_pool")
    eval_pool = build_pool(all_images, all_labels, split["eval_indices"], name="eval_pool")
    return val_pool, eval_pool


def load_mut_resources(mut_name: str, load_ctx: ResourceLoadContext) -> RunResources:
    """Load MUT wrapper and precomputed (or on-the-fly) source cache into ``RunResources``."""
    mut = load_mut(
        mut_name,
        device=load_ctx.device,
        checkpoints_dir=load_ctx.artifacts_dir / "checkpoints",
    )
    cache_path = load_ctx.artifacts_dir / "source_cache" / f"{mut_name}_{load_ctx.pool.name}.npz"
    source_cache = (
        load_source_cache(cache_path)
        if (not load_ctx.smoke_mode and cache_path.exists())
        else compute_source_cache(mut, load_ctx.pool, batch_size=50)
    )
    return RunResources(
        pool=load_ctx.pool,
        features=load_ctx.features,
        source_cache=source_cache,
        mut=mut,
        validity_proxy=load_ctx.validity_proxy,
    )


def _next_step_size(
    run_budget: RunBudget,
    executed_count: int,
    elapsed_s: float,
    batch_size: int,
) -> tuple[int, bool]:
    """Determine next batch size and whether the query safety cap was hit."""
    if run_budget.budget is not None:
        if executed_count >= run_budget.budget:
            return 0, False
        return min(batch_size, run_budget.budget - executed_count), False
    if elapsed_s >= float(run_budget.time_budget_s):
        return 0, False
    if executed_count >= run_budget.max_queries:
        return 0, True
    return min(batch_size, run_budget.max_queries - executed_count), False


def _build_batch_rows(
    resources: RunResources,
    items: list[TransformItem],
    s_physicals: list[float],
    outcomes: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    start_step: int,
) -> list[dict[str, Any]]:
    """Build per-test ``tests.csv`` row dicts for a completed batch."""
    batch_rows: list[dict[str, Any]] = []
    for i, item in enumerate(items):
        true_y = int(resources.pool.labels[item.source_pos])
        src_pred = int(resources.source_cache.preds[item.source_pos])
        err_rev = int(src_pred == true_y and int(outcomes[1][i]) == 1)
        is_valid = int(bool(outcomes[2][i]))
        batch_rows.append(
            {
                "step": start_step + i,
                "source_idx": int(resources.pool.indices[item.source_pos]),
                "true_label": true_y,
                "source_pred": src_pred,
                "source_ugini": round(float(resources.source_cache.u_gini[item.source_pos]), 6),
                "tau": item.tau,
                "s_bar": round(float(item.s_bar), 6),
                "s_physical": round(float(s_physicals[i]), 6),
                "transform_seed": item.transform_seed,
                "followup_pred": int(outcomes[0][i]),
                "violation": int(outcomes[1][i]),
                "error_revealing": err_rev,
                "valid": is_valid,
                "valid_votes": int(outcomes[3][i]),
                "error_revealing_valid": int(err_rev == 1 and is_valid == 1),
            }
        )
    return batch_rows


def _query_mut_timed(
    mut: ClassifierWrapper, transformed_batch: torch.Tensor
) -> tuple[np.ndarray, float]:
    """Run GPU-synchronized MUT forward pass and return ``(preds, elapsed_s)``."""
    _sync_cuda(mut.device)
    tq0 = time.perf_counter()
    probs = mut.predict_probs_batch(transformed_batch)
    _sync_cuda(mut.device)
    return np.argmax(probs, axis=1).astype(np.int64), time.perf_counter() - tq0


def _execute_batch(
    selector: BaseSelector,
    resources: RunResources,
    spec: RunSpec,
    transform_rng: np.random.Generator,
    step_info: tuple[int, int],
) -> tuple[list[dict[str, Any]], float, float]:
    """Execute one batch of follow-up tests and return ``(rows, dt_sel, dt_query)``."""
    t0 = time.perf_counter()
    triples = selector.select_batch(step_info[1])
    dt_sel = time.perf_counter() - t0
    if not triples:
        return [], dt_sel, 0.0

    items = [
        TransformItem(t.source_pos, t.tau, t.s_bar, int(transform_rng.integers(0, 2**31 - 1)))
        for t in triples
    ]
    trans_out = transform_batch(resources.pool.images, items, spec.severity_caps)
    followup_preds, dt_query = _query_mut_timed(resources.mut, trans_out[0])

    src_pos = [t.source_pos for t in triples]
    violations = (followup_preds != resources.source_cache.preds[src_pos]).astype(np.int64)
    t0 = time.perf_counter()
    selector.observe(triples, violations)
    dt_sel += time.perf_counter() - t0

    val_out = resources.validity_proxy.evaluate(
        trans_out[0],
        resources.pool.labels[src_pos],
        batch_size=max(spec.selector_params.batch_size, 64),
    )
    return (
        _build_batch_rows(
            resources,
            items,
            trans_out[1],
            (followup_preds, violations, val_out[0], val_out[1]),
            step_info[0],
        ),
        dt_sel,
        dt_query,
    )


def execute_run(
    spec: RunSpec, resources: RunResources, repo_root: Path | None = None
) -> dict[str, Any]:
    """Execute one query-budgeted or wall-clock-budgeted run and write raw outputs.

    Args:
        spec: Resolved ``RunSpec`` (must set either ``budget`` or ``time_budget_s``).
        resources: Loaded ``RunResources``.
        repo_root: Optional repository root for git commit capture.

    Returns:
        Computed scalar metrics dictionary (also written to ``metrics.json``).

    Raises:
        ValueError: If neither ``budget`` nor ``time_budget_s`` is provided.

    """
    if spec.run_budget.budget is None and spec.run_budget.time_budget_s is None:
        msg = "RunBudget must specify either budget or time_budget_s."
        raise ValueError(msg)

    seed_everything(spec.target.seed)
    selector = build_selector(
        spec.target.selector_name,
        build_selector_context(resources),
        spec.selector_params,
        spec.target.seed,
        spec.run_budget.budget,
    )
    transform_rng = make_rng(spec.target.seed * 1_000_003 + 7)
    rows: list[dict[str, Any]] = []
    totals = [0.0, 0.0]
    hit_query_cap = False

    while True:
        n_step, capped = _next_step_size(
            spec.run_budget, len(rows), totals[0] + totals[1], spec.selector_params.batch_size
        )
        hit_query_cap = hit_query_cap or capped
        if n_step == 0:
            break
        batch_out = _execute_batch(selector, resources, spec, transform_rng, (len(rows), n_step))
        totals[0] += batch_out[1]
        totals[1] += batch_out[2]
        if not batch_out[0]:
            break
        rows.extend(batch_out[0])

    tests_df = pd.DataFrame(rows, columns=list(TESTS_CSV_COLUMNS))
    metrics = compute_run_metrics(
        tests_df,
        RunTimingStats(
            totals[0], totals[1], selector.cap_relax_count, selector.fallback_count, hit_query_cap
        ),
    )
    _write_run_outputs(spec, tests_df, metrics, repo_root)
    return metrics


def _build_resolved_config(
    cfg: dict[str, Any],
    target: RunTarget,
    budget_tag: str,
    run_budget: RunBudget,
    extra: tuple[RunResources, dict[str, float]],
) -> dict[str, Any]:
    """Assemble resolved per-run YAML config metadata."""
    resources, severity_caps = extra
    return {
        "experiment": target.experiment,
        "mut": target.mut_name,
        "budget_tag": budget_tag,
        "budget": run_budget.budget,
        "time_budget_s": run_budget.time_budget_s,
        "max_queries": run_budget.max_queries,
        "selector": target.selector_name,
        "seed": target.seed,
        "pool": resources.pool.name,
        "pool_size": len(resources.pool),
        "severity_caps": severity_caps,
        "selector_params": cfg.get("selector_params", {}),
        "smoke_mode": bool(cfg.get("smoke_mode", False)),
    }


def run_selector_seed_grid(
    cfg: dict[str, Any],
    grid_info: tuple[str, str, list[str], list[int]],
    run_budget: RunBudget,
    resources: RunResources,
    severity_caps: dict[str, float],
) -> None:
    """Execute all ``(selector, seed)`` combinations for a ``(mut, budget_tag)`` slice."""
    experiment = str(cfg["experiment"])
    params = SelectorHyperparams.from_dict(cfg.get("selector_params", {}))

    for selector_name in grid_info[2]:
        for seed in grid_info[3]:
            out_dir = (
                Path(cfg["results_dir"])
                / experiment
                / grid_info[0]
                / grid_info[1]
                / selector_name
                / f"seed_{seed}"
            )
            target = RunTarget(experiment, grid_info[0], selector_name, seed, out_dir)
            resolved = _build_resolved_config(
                cfg, target, grid_info[1], run_budget, (resources, severity_caps)
            )
            metrics = execute_run(
                RunSpec(target, run_budget, severity_caps, params, resolved),
                resources,
                repo_root=Path.cwd(),
            )
            LOGGER.info(
                "[%s] %s %s %s seed=%d -> B=%d V=%d E=%d E_valid=%d S_valid=%d T=%.2fs",
                experiment,
                grid_info[0],
                grid_info[1],
                selector_name,
                seed,
                metrics["B_actual"],
                metrics["V"],
                metrics["E"],
                metrics["E_valid"],
                metrics["S_valid"],
                metrics["T_total_s"],
            )


def _write_run_outputs(
    spec: RunSpec,
    tests_df: pd.DataFrame,
    metrics: dict[str, Any],
    repo_root: Path | None,
) -> None:
    """Write ``config.yaml``, ``env.json``, ``tests.csv``, and ``metrics.json``."""
    out_dir = spec.target.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.yaml").write_text(
        yaml.safe_dump(spec.resolved_config, sort_keys=True),
        encoding="utf-8",
    )
    (out_dir / "env.json").write_text(
        json.dumps(capture_environment(spec.target.seed, repo_root), indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    tests_df.to_csv(out_dir / "tests.csv", index=False)
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
