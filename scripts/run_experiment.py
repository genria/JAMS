# Copyright (c) 2026 JAMS Authors.
"""Run query-budgeted metamorphic testing experiments (smoke, Exp 1, Exp 2)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING, Any

from jams.data import select_stratified_subset
from jams.features import (
    PoolFeatures,
    compute_knn_indices,
    extract_resnet18_embeddings,
    fit_pca_and_median_distance,
    load_pool_features,
    project_with_pca,
    save_feature_bundle,
)
from jams.runner import (
    ResourceLoadContext,
    RunBudget,
    init_experiment_runtime,
    load_mut_resources,
    load_pools_from_config,
    run_selector_seed_grid,
)
from jams.transforms import (
    DEFAULT_INITIAL_CAPS,
    CalibrationConfig,
    calibrate_severity_caps,
    load_severity_caps,
    save_severity_caps,
)
from jams.validity import ValidityProxy, load_validity_proxy

if TYPE_CHECKING:
    import torch

    from jams.data import ImagePool


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run query-budgeted JAMS experiments.")
    parser.add_argument("--config", type=Path, required=True, help="Path to experiment YAML.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list.")
    parser.add_argument(
        "--selectors", type=str, nargs="+", default=None, help="Override selector list."
    )
    parser.add_argument("--muts", type=str, nargs="+", default=None, help="Override MUT list.")
    parser.add_argument(
        "--budgets", type=int, nargs="+", default=None, help="Override budget list."
    )
    return parser.parse_args()


def _build_smoke_features(
    val_pool: ImagePool,
    eval_pool: ImagePool,
    feat_dir: Path,
    split_seed: int,
    device: torch.device,
) -> PoolFeatures:
    """Extract or load lightweight smoke-test features strictly fit on smoke ``val_pool``."""
    if (feat_dir / "features_meta.json").exists():
        return load_pool_features(feat_dir, "eval_pool")
    val_raw = extract_resnet18_embeddings(val_pool.images, device=device, batch_size=128)
    eval_raw = extract_resnet18_embeddings(eval_pool.images, device=device, batch_size=128)
    val_h, pca_comp, pca_mean, median_dist = fit_pca_and_median_distance(
        val_raw, n_components=32, random_state=split_seed
    )
    eval_h = project_with_pca(eval_raw, pca_comp, pca_mean)
    val_feats = PoolFeatures(val_h, median_dist, compute_knn_indices(val_h, 10), pca_comp, pca_mean)
    eval_feats = PoolFeatures(
        eval_h, median_dist, compute_knn_indices(eval_h, 10), pca_comp, pca_mean
    )
    save_feature_bundle(feat_dir, val_feats, eval_feats)
    return eval_feats


def _prepare_smoke_assets(
    cfg: dict[str, Any],
    pools: tuple[ImagePool, ImagePool],
    validity_proxy: ValidityProxy,
    device: torch.device,
) -> tuple[PoolFeatures, dict[str, float]]:
    """Compute or load lightweight features and calibrated caps for smoke mode."""
    val_pool, eval_pool = pools
    smoke_dir = Path(cfg["artifacts_dir"]) / "smoke"
    eval_features = _build_smoke_features(
        val_pool, eval_pool, smoke_dir / "features", int(cfg["split_seed"]), device
    )
    cal_path = smoke_dir / "severity_caps.json"
    if cal_path.exists():
        return eval_features, load_severity_caps(cal_path)

    cal_cfg = CalibrationConfig(initial_caps=DEFAULT_INITIAL_CAPS, calibration_seed=42)
    cal_result = calibrate_severity_caps(
        val_pool=val_pool,
        validity_fn=lambda imgs, lbls: validity_proxy.evaluate(imgs, lbls)[0],
        config=cal_cfg,
    )
    save_severity_caps(cal_result, cal_path)
    return eval_features, {k: float(v) for k, v in cal_result["calibrated_caps"].items()}


def _load_active_context(
    cfg: dict[str, Any], device: torch.device
) -> tuple[ResourceLoadContext, dict[str, float]]:
    """Load pools, validity proxy, features, and calibrated caps for normal or smoke mode."""
    smoke_mode = bool(cfg.get("smoke_mode", False))
    artifacts_dir = Path(cfg["artifacts_dir"])
    pool_key = str(cfg.get("pool", "eval_pool"))
    val_pool, eval_pool = load_pools_from_config(cfg)
    validity_proxy = load_validity_proxy(
        device=device, checkpoints_dir=artifacts_dir / "checkpoints", smoke_mode=smoke_mode
    )
    if smoke_mode:
        val_pool = select_stratified_subset(val_pool, int(cfg.get("smoke_val_size", 200)), seed=42)
        eval_pool = select_stratified_subset(
            eval_pool, int(cfg.get("smoke_eval_size", 400)), seed=42
        )
        features, severity_caps = _prepare_smoke_assets(
            cfg, (val_pool, eval_pool), validity_proxy, device
        )
    else:
        features = load_pool_features(artifacts_dir / "features", pool_key)
        severity_caps = load_severity_caps(artifacts_dir / "calibration" / "severity_caps.json")

    active_pool = eval_pool if pool_key == "eval_pool" else val_pool
    load_ctx = ResourceLoadContext(
        active_pool, features, validity_proxy, artifacts_dir, device, smoke_mode
    )
    return load_ctx, severity_caps


def main() -> int:
    """Execute all configured ``(MUT, budget, selector, seed)`` runs."""
    args = _parse_args()
    cfg, device = init_experiment_runtime(args.config)
    load_ctx, severity_caps = _load_active_context(cfg, device)

    seeds = args.seeds if args.seeds is not None else [int(s) for s in cfg["default_seeds"]]
    selectors = args.selectors if args.selectors is not None else list(cfg["selectors"])
    matrix: dict[str, list[int]] = cfg["matrix"]
    mut_names = args.muts if args.muts is not None else list(matrix.keys())

    for mut_name in mut_names:
        budgets = args.budgets if args.budgets is not None else [int(b) for b in matrix[mut_name]]
        resources = load_mut_resources(mut_name, load_ctx)
        for budget in budgets:
            run_selector_seed_grid(
                cfg,
                (mut_name, f"B{budget}", selectors, seeds),
                RunBudget(budget=budget),
                resources,
                severity_caps,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
