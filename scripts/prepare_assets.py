# Copyright (c) 2026 JAMS Authors.
"""Exp 0: One-time asset preparation, fine-tuning, feature extraction, and calibration."""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
import yaml

from jams.features import (
    PoolFeatures,
    compute_knn_indices,
    extract_resnet18_embeddings,
    fit_pca_and_median_distance,
    project_with_pca,
    save_feature_bundle,
)
from jams.models import (
    ALL_MUT_NAMES,
    FinetuneConfig,
    OptimSpec,
    compute_source_cache,
    evaluate_clean_accuracy,
    finetune_timm_classifier,
    load_mut,
    save_source_cache,
)
from jams.runner import load_pools_from_config
from jams.seeding import seed_everything
from jams.transforms import CalibrationConfig, calibrate_severity_caps, save_severity_caps
from jams.validity import evaluate_corrupted_accuracy, load_validity_proxy

if TYPE_CHECKING:
    from jams.data import ImagePool

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AssetPaths:
    """Resolved directories for Exp 0 asset generation."""

    data_dir: Path
    artifacts_dir: Path
    checkpoints_dir: Path
    features_dir: Path
    source_cache_dir: Path
    calibration_path: Path


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Prepare JAMS models, features, and calibration.")
    parser.add_argument("--config", type=Path, required=True, help="Path to assets.yaml.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-train fine-tuned checkpoints even if they already exist.",
    )
    return parser.parse_args()


def _prepare_finetuned_models(
    cfg: dict[str, Any],
    paths: _AssetPaths,
    val_pool: ImagePool,
    device: torch.device,
    *,
    force: bool,
) -> dict[str, Any]:
    """Fine-tune ViT MUTs and corruption-robust validity models if checkpoints are absent."""
    report: dict[str, Any] = {}
    for model_name, ft_raw in cfg["vit_finetune"].items():
        ckpt_path = paths.checkpoints_dir / f"{model_name}.pt"
        if ckpt_path.exists() and not force:
            report[model_name] = {"checkpoint": str(ckpt_path), "reused": True}
            continue
        optim = OptimSpec(
            epochs=int(ft_raw["epochs"]),
            batch_size=int(ft_raw["batch_size"]),
            lr=float(ft_raw["lr"]),
            weight_decay=float(ft_raw["weight_decay"]),
            grad_accum_steps=int(ft_raw.get("grad_accum_steps", 1)),
            num_workers=int(ft_raw.get("num_workers", 2)),
        )
        ft_cfg = FinetuneConfig(model_name=model_name, optim=optim, seed=int(ft_raw["seed"]))
        LOGGER.info("Fine-tuning ViT MUT: %s", model_name)
        report[model_name] = finetune_timm_classifier(
            ft_cfg, paths.data_dir, val_pool, ckpt_path, device
        )

    val_cfg = cfg["validity_finetune"]
    val_optim = OptimSpec(
        epochs=int(val_cfg["epochs"]),
        batch_size=int(val_cfg["batch_size"]),
        lr=float(val_cfg["lr"]),
        weight_decay=float(val_cfg["weight_decay"]),
        grad_accum_steps=int(val_cfg.get("grad_accum_steps", 1)),
        num_workers=int(val_cfg.get("num_workers", 2)),
    )
    for idx, model_name in enumerate(val_cfg["models"], start=1):
        ckpt_path = paths.checkpoints_dir / f"{model_name}.pt"
        if ckpt_path.exists() and not force:
            report[model_name] = {"checkpoint": str(ckpt_path), "reused": True}
            continue
        ft_cfg = FinetuneConfig(
            model_name=model_name,
            optim=val_optim,
            seed=int(val_cfg["base_seed"]) + idx,
            corruption_robust=True,
        )
        LOGGER.info("Fine-tuning corruption-robust validity model: %s", model_name)
        report[model_name] = finetune_timm_classifier(
            ft_cfg, paths.data_dir, val_pool, ckpt_path, device
        )
    return report


def _verify_and_cache_muts(
    cfg: dict[str, Any],
    paths: _AssetPaths,
    pools: tuple[ImagePool, ImagePool],
    device: torch.device,
) -> dict[str, Any]:
    """Verify clean accuracy of all 6 MUTs on ``val_pool`` and precompute source caches."""
    val_pool, eval_pool = pools
    thresholds: dict[str, float] = cfg["mut_accuracy_thresholds"]
    mut_report: dict[str, Any] = {}
    for mut_name in ALL_MUT_NAMES:
        wrapper = load_mut(mut_name, device=device, checkpoints_dir=paths.checkpoints_dir)
        val_acc = evaluate_clean_accuracy(wrapper, val_pool, batch_size=64)
        threshold = float(thresholds[mut_name])
        mut_report[mut_name] = {
            "val_clean_acc": round(val_acc, 6),
            "threshold": threshold,
            "passed": val_acc >= threshold,
        }
        LOGGER.info("MUT %s val_pool clean acc=%.4f (target >= %.2f)", mut_name, val_acc, threshold)
        save_source_cache(
            compute_source_cache(wrapper, val_pool, batch_size=50),
            paths.source_cache_dir / f"{mut_name}_val_pool.npz",
        )
        save_source_cache(
            compute_source_cache(wrapper, eval_pool, batch_size=50),
            paths.source_cache_dir / f"{mut_name}_eval_pool.npz",
        )
    return mut_report


def _verify_validity_models(
    cfg: dict[str, Any],
    paths: _AssetPaths,
    val_pool: ImagePool,
    device: torch.device,
) -> dict[str, Any]:
    """Verify clean and corrupted accuracy of the 3 validity models on ``val_pool``."""
    val_cfg = cfg["validity_finetune"]
    initial_caps = {k: float(v) for k, v in cfg["calibration"]["initial_caps"].items()}
    clean_thr = float(val_cfg["clean_acc_threshold"])
    corr_thr = float(val_cfg["corrupted_acc_threshold"])

    report: dict[str, Any] = {}
    for model_name in val_cfg["models"]:
        wrapper = load_mut(model_name, device=device, checkpoints_dir=paths.checkpoints_dir)
        clean_acc = evaluate_clean_accuracy(wrapper, val_pool, batch_size=64)
        corr_metrics = evaluate_corrupted_accuracy(wrapper, val_pool, initial_caps, seed=42)
        mean_corr = corr_metrics["mean_corrupted_acc"]
        report[model_name] = {
            "val_clean_acc": round(clean_acc, 6),
            "val_corrupted_acc": corr_metrics,
            "clean_passed": clean_acc >= clean_thr,
            "corrupted_passed": mean_corr >= corr_thr,
        }
    return report


def _extract_and_save_features(
    cfg: dict[str, Any],
    features_dir: Path,
    pools: tuple[ImagePool, ImagePool],
    device: torch.device,
) -> dict[str, Any]:
    """Extract ResNet-18 embeddings, fit PCA on ``val_pool`` only, and compute ``m_x`` / k-NN."""
    feat_cfg = cfg["features"]
    k_nn = int(feat_cfg["k_nn"])
    val_raw = extract_resnet18_embeddings(
        pools[0].images, device=device, batch_size=int(feat_cfg["batch_size"])
    )
    eval_raw = extract_resnet18_embeddings(
        pools[1].images, device=device, batch_size=int(feat_cfg["batch_size"])
    )
    val_h, pca_comp, pca_mean, median_dist = fit_pca_and_median_distance(
        val_raw, n_components=int(feat_cfg["pca_dim"]), random_state=int(cfg["seed"])
    )
    eval_h = project_with_pca(eval_raw, pca_comp, pca_mean)
    save_feature_bundle(
        features_dir,
        PoolFeatures(val_h, median_dist, compute_knn_indices(val_h, k_nn=k_nn), pca_comp, pca_mean),
        PoolFeatures(
            eval_h, median_dist, compute_knn_indices(eval_h, k_nn=k_nn), pca_comp, pca_mean
        ),
    )
    return {"median_dist": round(median_dist, 6), "pca_dim": int(feat_cfg["pca_dim"]), "k_nn": k_nn}


def _run_calibration(
    cfg: dict[str, Any], paths: _AssetPaths, val_pool: ImagePool, device: torch.device
) -> dict[str, Any]:
    """Calibrate per-transformation severity caps on ``val_pool`` and save JSON."""
    validity_proxy = load_validity_proxy(device=device, checkpoints_dir=paths.checkpoints_dir)
    cal_raw = cfg["calibration"]
    cal_cfg = CalibrationConfig(
        initial_caps={k: float(v) for k, v in cal_raw["initial_caps"].items()},
        validity_threshold=float(cal_raw["validity_threshold"]),
        shrink_factor=float(cal_raw["shrink_factor"]),
        max_steps=int(cal_raw["max_steps"]),
        calibration_seed=int(cal_raw["calibration_seed"]),
    )
    calibration_result = calibrate_severity_caps(
        val_pool=val_pool,
        validity_fn=lambda imgs, lbls: validity_proxy.evaluate(imgs, lbls)[0],
        config=cal_cfg,
    )
    save_severity_caps(calibration_result, paths.calibration_path)
    return calibration_result


def main() -> int:
    """Execute Exp 0 asset preparation end-to-end."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed_everything(int(cfg["seed"]))

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    artifacts_dir = Path(cfg["artifacts_dir"])
    paths = _AssetPaths(
        data_dir=Path(cfg["data_dir"]),
        artifacts_dir=artifacts_dir,
        checkpoints_dir=artifacts_dir / "checkpoints",
        features_dir=artifacts_dir / "features",
        source_cache_dir=artifacts_dir / "source_cache",
        calibration_path=artifacts_dir / "calibration" / "severity_caps.json",
    )
    val_pool, eval_pool = load_pools_from_config(cfg)
    full_report = {
        "finetune": _prepare_finetuned_models(cfg, paths, val_pool, device, force=args.force),
        "muts": _verify_and_cache_muts(cfg, paths, (val_pool, eval_pool), device),
        "validity_models": _verify_validity_models(cfg, paths, val_pool, device),
        "features": _extract_and_save_features(
            cfg, paths.features_dir, (val_pool, eval_pool), device
        ),
        "calibration": _run_calibration(cfg, paths, val_pool, device),
    }
    report_path = paths.artifacts_dir / "assets_report.json"
    report_path.write_text(
        json.dumps(full_report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    LOGGER.info("Saved asset report to %s", report_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
