# Copyright (c) 2026 JAMS Authors.
"""Exp 5a: Export blinded side-by-side human validation images and annotation sheets."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw

from jams.data import CIFAR10_CLASSES, ImagePool
from jams.runner import load_pools_from_config
from jams.seeding import make_rng, seed_everything
from jams.transforms import (
    DEFAULT_INITIAL_CAPS,
    TRANSFORM_NAMES,
    apply_transform,
    load_severity_caps,
)
from jams.validity import ValidityProxy, load_validity_proxy

LOGGER = logging.getLogger(__name__)

BAND_RANGES: tuple[tuple[str, float, float], ...] = (
    ("low", 0.05, 0.32),
    ("medium", 0.34, 0.66),
    ("high", 0.68, 1.0),
)
DISPLAY_SIZE = 128
BANNER_HEIGHT = 24


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Export blinded human validation samples.")
    parser.add_argument("--config", type=Path, required=True, help="Path to human_val.yaml.")
    parser.add_argument("--n-samples", type=int, default=None, help="Override total samples.")
    parser.add_argument("--smoke-mode", action="store_true", help="Use smoke validity proxy/caps.")
    return parser.parse_args()


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert canonical ``(3, 32, 32)`` float32 tensor in ``[0, 1]`` to PIL RGB image."""
    arr = np.clip(tensor.detach().cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    hwc = np.transpose(arr, (1, 2, 0))
    return Image.fromarray(hwc, mode="RGB").resize(
        (DISPLAY_SIZE, DISPLAY_SIZE), resample=Image.Resampling.NEAREST
    )


def _make_side_by_side(
    orig: torch.Tensor,
    transformed: torch.Tensor,
    sample_id: str,
    class_name: str,
) -> Image.Image:
    """Create a blinded side-by-side ``(original | transformed)`` PNG with class label text."""
    left = _tensor_to_pil(orig)
    right = _tensor_to_pil(transformed)
    canvas = Image.new("RGB", (DISPLAY_SIZE * 2 + 8, DISPLAY_SIZE + BANNER_HEIGHT), (255, 255, 255))
    canvas.paste(left, (0, BANNER_HEIGHT))
    canvas.paste(right, (DISPLAY_SIZE + 8, BANNER_HEIGHT))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), f"{sample_id} | class: {class_name} | Orig vs Trans", fill=(0, 0, 0))
    return canvas


def _build_transform_candidates(
    eval_pool: ImagePool,
    tau: str,
    s_max: float,
    per_tau: int,
    rng: np.random.Generator,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Generate stratified candidate transformations for one ``tau``."""
    trans_list: list[torch.Tensor] = []
    meta_list: list[dict[str, Any]] = []
    for idx_i, pos in enumerate(rng.choice(len(eval_pool), size=per_tau * 4, replace=False)):
        band = BAND_RANGES[idx_i % len(BAND_RANGES)]
        s_bar = float(rng.uniform(band[1], band[2]))
        t_seed = int(rng.integers(0, 2**31 - 1))
        t_img, s_phys = apply_transform(eval_pool.images[int(pos)], tau, s_bar, s_max, t_seed)
        trans_list.append(t_img)
        meta_list.append(
            {
                "pos": int(pos),
                "source_idx": int(eval_pool.indices[int(pos)]),
                "true_label": int(eval_pool.labels[int(pos)]),
                "tau": tau,
                "s_bar": round(s_bar, 6),
                "s_physical": round(s_phys, 6),
                "severity_band": band[0],
                "transform_seed": t_seed,
                "transformed": t_img,
            }
        )
    return trans_list, meta_list


def _stratify_valid_invalid(meta_list: list[dict[str, Any]], per_tau: int) -> list[dict[str, Any]]:
    """Select up to ``per_tau`` samples balanced across proxy Valid and Invalid decisions."""
    valid_items = [m for m in meta_list if m["proxy_valid"] == 1]
    invalid_items = [m for m in meta_list if m["proxy_valid"] == 0]
    n_inv = min(len(invalid_items), per_tau // 2)
    n_val = min(len(valid_items), per_tau - n_inv)
    chosen = invalid_items[:n_inv] + valid_items[:n_val]
    if len(chosen) < per_tau:
        chosen.extend((invalid_items[n_inv:] + valid_items[n_val:])[: per_tau - len(chosen)])
    return chosen[:per_tau]


def _sample_for_transform(
    eval_pool: ImagePool,
    tau: str,
    s_max: float,
    validity_proxy: ValidityProxy,
    sample_opts: tuple[int, np.random.Generator],
) -> list[dict[str, Any]]:
    """Sample ``per_tau`` stratified valid/invalid transformed images for one ``tau``."""
    per_tau, rng = sample_opts
    trans_list, meta_list = _build_transform_candidates(eval_pool, tau, s_max, per_tau, rng)
    labels_arr = np.asarray([m["true_label"] for m in meta_list], dtype=np.int64)
    valid_mask, valid_votes = validity_proxy.evaluate(
        torch.stack(trans_list, dim=0), labels_arr, batch_size=64
    )
    for item, v_flag, votes in zip(meta_list, valid_mask, valid_votes, strict=True):
        item["proxy_valid"] = int(bool(v_flag))
        item["valid_votes"] = int(votes)
    return _stratify_valid_invalid(meta_list, per_tau)


def _write_validation_bundle(
    records: list[dict[str, Any]],
    eval_pool: ImagePool,
    output_dir: Path,
    rng: np.random.Generator,
) -> None:
    """Save shuffled blinded PNG panels, ``human_eval_sheet.csv``, and ``proxy_key.csv``."""
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    sheet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []

    for sample_num, rec_idx in enumerate(rng.permutation(len(records)), start=1):
        rec = records[int(rec_idx)]
        sample_id = f"sample_{sample_num:03d}"
        class_name = CIFAR10_CLASSES[int(rec["true_label"])]
        panel = _make_side_by_side(
            eval_pool.images[int(rec["pos"])], rec["transformed"], sample_id, class_name
        )
        panel.save(images_dir / f"{sample_id}.png")
        sheet_rows.append({"sample_id": sample_id, "true_class": class_name, "human_valid": ""})
        key_rows.append(
            {
                "sample_id": sample_id,
                "source_idx": rec["source_idx"],
                "true_class": class_name,
                "tau": rec["tau"],
                "s_bar": rec["s_bar"],
                "severity_band": rec["severity_band"],
                "proxy_valid": rec["proxy_valid"],
                "valid_votes": rec["valid_votes"],
            }
        )

    pd.DataFrame(sheet_rows).to_csv(output_dir / "human_eval_sheet.csv", index=False)
    pd.DataFrame(key_rows).to_csv(output_dir / "proxy_key.csv", index=False)
    LOGGER.info("Exported %d blinded validation samples to %s", len(sheet_rows), output_dir)


def main() -> int:
    """Generate stratified blinded samples, ``human_eval_sheet.csv``, and ``proxy_key.csv``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    cfg: dict[str, Any] = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    rng = make_rng(seed)

    smoke_mode = bool(args.smoke_mode or cfg.get("smoke_mode", False))
    n_samples = int(args.n_samples if args.n_samples is not None else cfg.get("n_samples", 100))
    artifacts_dir = Path(cfg["artifacts_dir"])
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    _, eval_pool = load_pools_from_config(cfg)
    cal_path = (
        artifacts_dir / "smoke" / "severity_caps.json"
        if smoke_mode
        else artifacts_dir / "calibration" / "severity_caps.json"
    )
    severity_caps = load_severity_caps(cal_path) if cal_path.exists() else DEFAULT_INITIAL_CAPS
    validity_proxy = load_validity_proxy(
        device=device, checkpoints_dir=artifacts_dir / "checkpoints", smoke_mode=smoke_mode
    )

    per_tau = max(1, n_samples // len(TRANSFORM_NAMES))
    records: list[dict[str, Any]] = []
    for tau in TRANSFORM_NAMES:
        records.extend(
            _sample_for_transform(
                eval_pool, tau, severity_caps[tau], validity_proxy, (per_tau, rng)
            )
        )
    _write_validation_bundle(records, eval_pool, Path(cfg["output_dir"]), rng)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
