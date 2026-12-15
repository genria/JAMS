# Copyright (c) 2026 JAMS Authors.
"""Exp 5 human validation sampling, sentinel controls, IAA, and multi-annotator scoring."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from jams.data import CIFAR10_CLASSES
from jams.seeding import make_rng
from jams.transforms import TRANSFORM_NAMES, apply_transform

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from jams.data import ImagePool

LOGGER = logging.getLogger(__name__)
BAND_RANGES: tuple[tuple[str, float, float], ...] = (
    ("low", 0.05, 0.32),
    ("medium", 0.34, 0.66),
    ("high", 0.68, 1.0),
)
SENTINEL_BAND_NAME = "sentinel_beyond_cap"
DISPLAY_SIZE = 128
BANNER_HEIGHT = 24
PANEL_GAP = 8
WILSON_Z_95 = 1.959964
DEFAULT_BATCH_SIZE = 256
INFERENCE_BATCH_SIZE = 64
DEFAULT_BOOTSTRAP_N = 2000
DEFAULT_SEED = 42
MIN_IAA_ANNOTATORS = 2
MIN_MAJORITY_ANNOTATORS = 3
SENTINEL_BOUNDS_LEN = 2
MIN_SAMPLE_ID_DIGITS = 3
MAX_TRANSFORM_SEED = 2**31 - 1
ROUND_DIGITS = 6
CLOSE_TOL = 1e-12
CI_PERCENTILES = (2.5, 97.5)
KEY_EXPORT_FIELDS: tuple[str, ...] = (
    "source_idx",
    "tau",
    "s_bar",
    "s_physical",
    "severity_band",
    "transform_seed",
    "proxy_valid",
    "valid_votes",
    "is_sentinel",
)
BOOTSTRAP_METRICS: tuple[str, ...] = (
    "agreement",
    "precision",
    "recall",
    "specificity",
    "false_positive_rate",
    "cohen_kappa",
    "pabak",
)


class ValidityEvaluator(Protocol):
    """Protocol matching ``ValidityProxy`` for proxy evaluation and deterministic test stubs."""

    @property
    def model_names(self) -> tuple[str, ...]:
        """Return names of the underlying validity models."""

    def evaluate(
        self, images: torch.Tensor, true_labels: np.ndarray, batch_size: int = 64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(valid_mask, valid_votes)`` for a batch of transformed images."""


@dataclass(frozen=True)
class ExportConfig:
    """Configuration for Exp 5a human validation sampling and bundle export."""

    n_samples: int = 200
    n_annotators: int = 3
    batch_size: int = DEFAULT_BATCH_SIZE
    sentinel_count: int = 20
    sentinel_specs: dict[str, tuple[float, float]] = field(default_factory=dict)
    seed: int = DEFAULT_SEED


@dataclass(frozen=True)
class SentinelRequest:
    """Parameters for drawing beyond-cap sentinel controls."""

    count: int
    specs: Mapping[str, Sequence[float]]
    batch_size: int = DEFAULT_BATCH_SIZE
    used_positions: frozenset[int] = frozenset()


@dataclass(frozen=True)
class ScoringConfig:
    """Options controlling multi-annotator scoring, CIs, and prevalence reweighting."""

    population_valid_rate: float | None = None
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N
    seed: int = DEFAULT_SEED


def _round_opt(value: float | None) -> float | None:
    """Round an optional float to ``ROUND_DIGITS`` decimals."""
    return None if value is None else round(float(value), ROUND_DIGITS)


def _safe_div(num: float, denom: float) -> float | None:
    """Divide ``num`` by ``denom``, returning ``None`` when ``denom == 0``."""
    return None if denom == 0.0 else float(num / denom)


def _safe_ratio_arr(num: np.ndarray, denom: np.ndarray) -> np.ndarray:
    """Elementwise division yielding ``NaN`` wherever ``denom <= 0``."""
    return np.where(denom > 0.0, num / np.where(denom > 0.0, denom, 1.0), np.nan)


def _tensor_to_pil(tensor: torch.Tensor) -> Image.Image:
    """Convert canonical ``(3, 32, 32)`` float32 tensor in ``[0, 1]`` to PIL RGB image."""
    arr = np.clip(tensor.detach().cpu().numpy() * 255.0, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(np.transpose(arr, (1, 2, 0)), mode="RGB").resize(
        (DISPLAY_SIZE, DISPLAY_SIZE), resample=Image.Resampling.NEAREST
    )


def make_side_by_side(
    orig: torch.Tensor, transformed: torch.Tensor, sample_id: str, class_name: str
) -> Image.Image:
    """Create a blinded side-by-side ``(Original | Transformed)`` PNG with class label banner."""
    canvas = Image.new(
        "RGB", (DISPLAY_SIZE * 2 + PANEL_GAP, DISPLAY_SIZE + BANNER_HEIGHT), (255, 255, 255)
    )
    canvas.paste(_tensor_to_pil(orig), (0, BANNER_HEIGHT))
    canvas.paste(_tensor_to_pil(transformed), (DISPLAY_SIZE + PANEL_GAP, BANNER_HEIGHT))
    ImageDraw.Draw(canvas).text(
        (4, 4), f"{sample_id} | class: {class_name} | Orig vs Trans", fill=(0, 0, 0)
    )
    return canvas


def parse_sentinel_specs(
    raw_specs: Mapping[str, Sequence[float]] | None,
) -> dict[str, tuple[float, float]]:
    """Validate and normalize sentinel transform specs (``1.0 < s_min <= s_max``)."""
    if not raw_specs:
        return {}
    parsed: dict[str, tuple[float, float]] = {}
    for tau, bounds in raw_specs.items():
        if tau not in TRANSFORM_NAMES:
            msg = f"Unknown sentinel transform {tau!r}; expected one of {TRANSFORM_NAMES}."
            raise ValueError(msg)
        if len(bounds) != SENTINEL_BOUNDS_LEN:
            msg = f"Sentinel bounds for {tau!r} must contain exactly 2 numbers, got {bounds!r}."
            raise ValueError(msg)
        s_min, s_max = float(bounds[0]), float(bounds[1])
        if not (math.isfinite(s_min) and math.isfinite(s_max)) or not 1.0 < s_min <= s_max:
            msg = f"Sentinel bounds for {tau!r} must satisfy 1.0 < s_min <= s_max."
            raise ValueError(msg)
        parsed[tau] = (s_min, s_max)
    return parsed


def _make_candidate(
    eval_pool: ImagePool,
    pos: int,
    transform_spec: tuple[str, float, float, str],
    rng: np.random.Generator,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply one deterministic transformation and build candidate metadata."""
    tau, s_bar, cap, band_name = transform_spec
    t_seed = int(rng.integers(0, MAX_TRANSFORM_SEED))
    t_img, s_phys = apply_transform(eval_pool.images[pos], tau, s_bar, cap, t_seed)
    return t_img, {
        "pos": pos,
        "source_idx": int(eval_pool.indices[pos]),
        "true_label": int(eval_pool.labels[pos]),
        "tau": tau,
        "s_bar": round(s_bar, ROUND_DIGITS),
        "s_physical": round(s_phys, ROUND_DIGITS),
        "severity_band": band_name,
        "transform_seed": t_seed,
        "transformed": t_img,
    }


def _build_main_chunk(
    eval_pool: ImagePool,
    tau_cap: tuple[str, float],
    chunk_positions: np.ndarray,
    start_idx: int,
    rng: np.random.Generator,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Generate transformed candidates for one chunk of ``eval_pool`` positions."""
    tau, s_max = tau_cap
    trans_list: list[torch.Tensor] = []
    meta_list: list[dict[str, Any]] = []
    for offset, pos_raw in enumerate(chunk_positions):
        band = BAND_RANGES[(start_idx + offset) % len(BAND_RANGES)]
        s_bar = float(rng.uniform(band[1], band[2]))
        t_img, meta = _make_candidate(eval_pool, int(pos_raw), (tau, s_bar, s_max, band[0]), rng)
        trans_list.append(t_img)
        meta_list.append(meta)
    return trans_list, meta_list


def _append_balanced_chunk(
    meta_list: list[dict[str, Any]],
    eval_out: tuple[np.ndarray, np.ndarray],
    buckets: tuple[list[dict[str, Any]], list[dict[str, Any]]],
    target_per_class: int,
) -> None:
    """Append proxy-valid and proxy-invalid items to buckets up to ``target_per_class``."""
    valid_bucket, invalid_bucket = buckets
    for item, v_flag, votes in zip(meta_list, eval_out[0], eval_out[1], strict=True):
        proxy_valid = int(bool(v_flag))
        bucket = valid_bucket if proxy_valid == 1 else invalid_bucket
        if len(bucket) < target_per_class:
            item.update({"proxy_valid": proxy_valid, "valid_votes": int(votes), "is_sentinel": 0})
            bucket.append(item)


def _sample_single_transform_balanced(
    eval_pool: ImagePool,
    tau_cap: tuple[str, float],
    validity_proxy: ValidityEvaluator,
    sampling_params: tuple[int, int, np.random.Generator],
) -> list[dict[str, Any]]:
    """Collect exact ``target_per_class`` valid and invalid samples for one transform."""
    target_per_class, batch_size, rng = sampling_params
    perm = rng.permutation(len(eval_pool))
    valid_bucket: list[dict[str, Any]] = []
    invalid_bucket: list[dict[str, Any]] = []

    for start in range(0, len(perm), batch_size):
        trans_list, meta_list = _build_main_chunk(
            eval_pool, tau_cap, perm[start : start + batch_size], start, rng
        )
        eval_out = validity_proxy.evaluate(
            torch.stack(trans_list, dim=0),
            np.asarray([m["true_label"] for m in meta_list], dtype=np.int64),
            batch_size=min(batch_size, INFERENCE_BATCH_SIZE),
        )
        _append_balanced_chunk(
            meta_list, eval_out, (valid_bucket, invalid_bucket), target_per_class
        )
        if len(valid_bucket) == target_per_class and len(invalid_bucket) == target_per_class:
            break

    if len(valid_bucket) < target_per_class or len(invalid_bucket) < target_per_class:
        msg = (
            f"Exhausted eval_pool for transform '{tau_cap[0]}': required {target_per_class} "
            f"valid/invalid, found {len(valid_bucket)} valid and {len(invalid_bucket)} invalid."
        )
        raise RuntimeError(msg)
    return invalid_bucket + valid_bucket


def sample_balanced_main_audit(
    eval_pool: ImagePool,
    severity_caps: Mapping[str, float],
    validity_proxy: ValidityEvaluator,
    config: ExportConfig,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Sample a strictly 50/50 proxy-valid/invalid balanced main audit from ``eval_pool``."""
    divisor = 2 * len(TRANSFORM_NAMES)
    if config.n_samples < divisor or config.n_samples % divisor != 0:
        msg = f"n_samples must be >= {divisor} and divisible by {divisor}, got {config.n_samples}."
        raise ValueError(msg)
    if config.batch_size < 1:
        msg = f"batch_size must be >= 1, got {config.batch_size}."
        raise ValueError(msg)

    target_per_class = (config.n_samples // len(TRANSFORM_NAMES)) // 2
    records: list[dict[str, Any]] = []
    for tau in TRANSFORM_NAMES:
        records.extend(
            _sample_single_transform_balanced(
                eval_pool,
                (tau, float(severity_caps[tau])),
                validity_proxy,
                (target_per_class, config.batch_size, rng),
            )
        )
    return records


def _allocate_sentinel_slices(
    chosen_positions: np.ndarray,
    sentinel_specs: dict[str, tuple[float, float]],
) -> list[tuple[str, tuple[float, float], np.ndarray]]:
    """Partition chosen sentinel positions deterministically across ``sentinel_specs`` order."""
    base, rem = divmod(len(chosen_positions), len(sentinel_specs))
    slices: list[tuple[str, tuple[float, float], np.ndarray]] = []
    cursor = 0
    for idx_t, (tau, bounds) in enumerate(sentinel_specs.items()):
        alloc = base + (1 if idx_t < rem else 0)
        slices.append((tau, bounds, chosen_positions[cursor : cursor + alloc]))
        cursor += alloc
    return slices


def _generate_sentinel_candidates(
    eval_pool: ImagePool,
    severity_caps: Mapping[str, float],
    sentinel_specs: dict[str, tuple[float, float]],
    chosen_positions: np.ndarray,
    rng: np.random.Generator,
) -> tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Generate beyond-cap transformed candidates across ``sentinel_specs`` in config order."""
    trans_list: list[torch.Tensor] = []
    meta_list: list[dict[str, Any]] = []
    for tau, bounds, positions in _allocate_sentinel_slices(chosen_positions, sentinel_specs):
        for pos_raw in positions:
            spec = (
                tau,
                float(rng.uniform(bounds[0], bounds[1])),
                float(severity_caps[tau]),
                SENTINEL_BAND_NAME,
            )
            t_img, meta = _make_candidate(eval_pool, int(pos_raw), spec, rng)
            trans_list.append(t_img)
            meta_list.append(meta)
    return trans_list, meta_list


def sample_sentinel_controls(
    eval_pool: ImagePool,
    severity_caps: Mapping[str, float],
    validity_proxy: ValidityEvaluator,
    request: SentinelRequest,
    rng: np.random.Generator,
) -> list[dict[str, Any]]:
    """Sample extreme beyond-cap sentinel controls without filtering by ``proxy_valid``."""
    if request.count < 0:
        msg = f"sentinel_count must be >= 0, got {request.count}."
        raise ValueError(msg)
    if request.count == 0:
        return []
    sentinel_specs = parse_sentinel_specs(request.specs)
    if not sentinel_specs:
        msg = "sentinel_specs must be non-empty when sentinel_count > 0."
        raise ValueError(msg)
    if request.count > len(eval_pool):
        msg = f"sentinel_count ({request.count}) exceeds eval_pool size ({len(eval_pool)})."
        raise ValueError(msg)

    unused = [i for i in range(len(eval_pool)) if i not in request.used_positions]
    chosen = rng.choice(
        unused if len(unused) >= request.count else len(eval_pool),
        size=request.count,
        replace=False,
    )
    trans_list, meta_list = _generate_sentinel_candidates(
        eval_pool, severity_caps, sentinel_specs, chosen, rng
    )
    eval_out = validity_proxy.evaluate(
        torch.stack(trans_list, dim=0),
        np.asarray([m["true_label"] for m in meta_list], dtype=np.int64),
        batch_size=min(request.batch_size, INFERENCE_BATCH_SIZE),
    )
    for item, v_flag, votes in zip(meta_list, eval_out[0], eval_out[1], strict=True):
        item.update({"proxy_valid": int(bool(v_flag)), "valid_votes": int(votes), "is_sentinel": 1})
    return meta_list


def build_instructions_markdown(
    output_dir: Path, n_main: int, n_sentinels: int, n_annotators: int
) -> str:
    """Build programmatic ``INSTRUCTIONS.md`` content matching exported counts and sheets."""
    total = n_main + n_sentinels
    width = max(MIN_SAMPLE_ID_DIGITS, len(str(total)))
    first_id, last_id = f"sample_{1:0{width}d}", f"sample_{total:0{width}d}"
    sheet_names = [f"human_eval_sheet_annotator_{idx}.csv" for idx in range(1, n_annotators + 1)]
    annotated_args = " \\\n    ".join(f"{output_dir.as_posix()}/{name}" for name in sheet_names)
    sentinel_note = (
        f" ({n_main} balanced main-audit + {n_sentinels} blinded beyond-cap sentinels, shuffled)"
        if n_sentinels > 0
        else f" ({n_main} balanced main-audit samples)"
    )
    sheet_bullets = "\n".join(
        f"- `{name}` — Blank sheet for Annotator {idx} (`sample_id,true_class,human_valid`)."
        for idx, name in enumerate(sheet_names, start=1)
    )
    return (
        "# Experiment 5: Human Validation Instructions\n\n"
        f"This directory contains **{total} blinded validation samples**{sentinel_note} "
        f"for **{n_annotators} independent annotator(s)**.\n\n"
        "## Files in This Directory\n\n"
        f"- `images/{first_id}.png` ... `images/{last_id}.png` — {total} blinded `(Original | "
        "Transformed)` panels with sample ID and `true_class` in the top banner.\n"
        f"{sheet_bullets}\n"
        "- `proxy_key.csv` — **Do not open until all annotators finish** so ratings remain "
        "blinded to proxy decisions, transforms, severity bands, and sentinel flags.\n\n"
        "## Step 1: Independent Semantic-Preservation Annotation\n\n"
        f"Each annotator independently fills `{first_id}`..`{last_id}` in their CSV:\n"
        "1. Open `images/<sample_id>.png` (left: clean original; right: transformed).\n"
        "2. Judge whether the transformed right image still preserves `true_class` relative to "
        "the clean original left image (`1` = Valid, `0` = Invalid).\n"
        "3. Save integer `0`/`1` labels only, with no blank rows or modified row ordering.\n\n"
        "## Step 2: Run Exp 5b (Single-Pass Multi-Annotator Scoring)\n\n"
        "```bash\n"
        "podman exec jams uv run python scripts/score_human_validation.py \\\n"
        f"  --annotated \\\n    {annotated_args} \\\n"
        f"  --key {output_dir.as_posix()}/proxy_key.csv \\\n"
        "  --output results/summary/human_validation_agreement.json\n"
        "```\n"
    )


def _render_shuffled_bundle(
    all_records: list[dict[str, Any]],
    eval_pool: ImagePool,
    images_dir: Path,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Render shuffled side-by-side PNG panels and return ``(key_df, sheet_df)``."""
    images_dir.mkdir(parents=True, exist_ok=True)
    id_width = max(MIN_SAMPLE_ID_DIGITS, len(str(len(all_records))))
    sheet_rows: list[dict[str, Any]] = []
    key_rows: list[dict[str, Any]] = []
    for sample_num, rec_idx in enumerate(rng.permutation(len(all_records)), start=1):
        rec = all_records[int(rec_idx)]
        sample_id = f"sample_{sample_num:0{id_width}d}"
        class_name = CIFAR10_CLASSES[int(rec["true_label"])]
        panel = make_side_by_side(
            eval_pool.images[int(rec["pos"])], rec["transformed"], sample_id, class_name
        )
        panel.save(images_dir / f"{sample_id}.png")
        sheet_rows.append({"sample_id": sample_id, "true_class": class_name, "human_valid": ""})
        row = {"sample_id": sample_id, "source_idx": rec["source_idx"], "true_class": class_name}
        row.update({field: rec[field] for field in KEY_EXPORT_FIELDS[1:]})
        key_rows.append(row)
    return pd.DataFrame(key_rows), pd.DataFrame(sheet_rows)


def export_validation_bundle(
    eval_pool: ImagePool,
    severity_caps: Mapping[str, float],
    validity_proxy: ValidityEvaluator,
    config: ExportConfig,
    output_dir: Path,
) -> tuple[pd.DataFrame, list[Path]]:
    """Sample main + sentinel items, render side-by-side PNGs, and write blinded CSVs and guide."""
    if config.n_annotators < 1:
        msg = f"n_annotators must be >= 1, got {config.n_annotators}."
        raise ValueError(msg)

    rng = make_rng(config.seed)
    main_records = sample_balanced_main_audit(eval_pool, severity_caps, validity_proxy, config, rng)
    sentinel_records = sample_sentinel_controls(
        eval_pool,
        severity_caps,
        validity_proxy,
        SentinelRequest(
            count=config.sentinel_count,
            specs=config.sentinel_specs,
            batch_size=config.batch_size,
            used_positions=frozenset(int(rec["pos"]) for rec in main_records),
        ),
        rng,
    )
    key_df, sheet_df = _render_shuffled_bundle(
        main_records + sentinel_records, eval_pool, output_dir / "images", rng
    )
    key_df.to_csv(output_dir / "proxy_key.csv", index=False)

    sheet_paths = [
        output_dir / f"human_eval_sheet_annotator_{idx}.csv"
        for idx in range(1, config.n_annotators + 1)
    ]
    for sheet_path in sheet_paths:
        sheet_df.to_csv(sheet_path, index=False)

    guide = build_instructions_markdown(
        output_dir, len(main_records), len(sentinel_records), config.n_annotators
    )
    (output_dir / "INSTRUCTIONS.md").write_text(guide, encoding="utf-8")
    LOGGER.info(
        "Exported %d main + %d sentinel samples and %d annotator sheets to %s",
        len(main_records),
        len(sentinel_records),
        config.n_annotators,
        output_dir,
    )
    return key_df, sheet_paths


def _parse_single_binary(raw: object, label: str) -> int:
    """Parse a single scalar strictly as binary ``0`` or ``1``."""
    text = str(raw).strip()
    if not text:
        msg = f"{label} contains blank values."
        raise ValueError(msg)
    if text in {"0", "0.0"}:
        return 0
    if text in {"1", "1.0"}:
        return 1
    msg = f"{label} contains non-binary value {raw!r}; expected 0 or 1."
    raise ValueError(msg)


def _parse_binary_column(series: pd.Series, label: str) -> np.ndarray:
    """Parse a Series strictly into binary int64 labels in ``{0, 1}``."""
    if series.isna().any():
        msg = f"{label} contains missing values."
        raise ValueError(msg)
    return np.asarray([_parse_single_binary(raw, label) for raw in series.tolist()], dtype=np.int64)


def _require_columns(df: pd.DataFrame, cols: tuple[str, ...], source: str) -> None:
    """Raise ``ValueError`` if any required columns are absent from ``df``."""
    missing = [col for col in cols if col not in df.columns]
    if missing:
        msg = f"{source} is missing required columns: {missing}."
        raise ValueError(msg)


def _validate_key_df(key_df: pd.DataFrame) -> pd.DataFrame:
    """Validate ``proxy_key.csv`` schema and normalize binary columns."""
    _require_columns(key_df, ("sample_id", "proxy_valid"), "proxy_key.csv")
    if key_df.empty:
        msg = "proxy_key.csv contains no rows."
        raise ValueError(msg)
    if key_df["sample_id"].isna().any() or key_df["sample_id"].astype(str).duplicated().any():
        msg = "proxy_key.csv contains missing or duplicate sample_id values."
        raise ValueError(msg)

    norm_key = key_df.copy().reset_index(drop=True)
    norm_key["sample_id"] = norm_key["sample_id"].astype(str)
    norm_key["proxy_valid"] = _parse_binary_column(norm_key["proxy_valid"], "proxy_key.proxy_valid")
    norm_key["is_sentinel"] = (
        _parse_binary_column(norm_key["is_sentinel"], "proxy_key.is_sentinel")
        if "is_sentinel" in norm_key.columns
        else np.zeros(len(norm_key), dtype=np.int64)
    )
    return norm_key


def _validate_single_annotator(
    ann_name: str, ann_df: pd.DataFrame, key_ids: list[str], key_id_set: set[str]
) -> np.ndarray:
    """Validate one annotator sheet and return labels aligned to ``key_ids``."""
    _require_columns(ann_df, ("sample_id", "human_valid"), f"Annotator '{ann_name}' sheet")
    if ann_df["sample_id"].isna().any():
        msg = f"Annotator '{ann_name}' contains missing sample_id values."
        raise ValueError(msg)
    ann_ids = ann_df["sample_id"].astype(str)
    if ann_ids.duplicated().any():
        msg = f"Annotator '{ann_name}' contains duplicate sample_id values."
        raise ValueError(msg)
    parsed = _parse_binary_column(ann_df["human_valid"], f"Annotator '{ann_name}'")
    ann_id_set = set(ann_ids.tolist())
    if ann_id_set != key_id_set:
        msg = (
            f"Annotator '{ann_name}' sample_id set does not match proxy_key.csv "
            f"(missing={sorted(key_id_set - ann_id_set)[:5]}, "
            f"extra={sorted(ann_id_set - key_id_set)[:5]})."
        )
        raise ValueError(msg)
    lookup = dict(zip(ann_ids.tolist(), parsed.tolist(), strict=True))
    return np.asarray([lookup[sid] for sid in key_ids], dtype=np.int64)


def validate_and_align_annotations(
    annotator_dfs: Sequence[pd.DataFrame] | Mapping[str, pd.DataFrame],
    key_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Validate ``key_df`` and annotator DataFrames, aligning all labels to ``key_df`` order."""
    named_dfs = (
        dict(annotator_dfs.items())
        if hasattr(annotator_dfs, "items")
        else {f"annotator_{idx}": df for idx, df in enumerate(annotator_dfs, start=1)}
    )
    if not named_dfs:
        msg = "At least one annotator sheet is required."
        raise ValueError(msg)
    if len(named_dfs) < MIN_IAA_ANNOTATORS:
        LOGGER.warning("Only %d annotator provided; IAA requires >= 2.", len(named_dfs))
    norm_key = _validate_key_df(key_df)
    key_ids = norm_key["sample_id"].tolist()
    key_id_set = set(key_ids)
    aligned = {
        name: _validate_single_annotator(name, df, key_ids, key_id_set)
        for name, df in named_dfs.items()
    }
    return norm_key, aligned


def wilson_ci_95(successes: int, total: int) -> list[float] | None:
    """Compute the exact 95% Wilson score confidence interval for ``successes / total``."""
    if total <= 0:
        return None
    p_hat = successes / total
    z_sq = WILSON_Z_95 * WILSON_Z_95
    denom = 1.0 + z_sq / total
    center = (p_hat + z_sq / (2.0 * total)) / denom
    half = (WILSON_Z_95 / denom) * math.sqrt(
        (p_hat * (1.0 - p_hat)) / total + z_sq / (4.0 * total * total)
    )
    return [
        round(max(0.0, center - half), ROUND_DIGITS),
        round(min(1.0, center + half), ROUND_DIGITS),
    ]


def _confusion_counts(y_human: np.ndarray, y_proxy: np.ndarray) -> tuple[int, int, int, int]:
    """Return ``(tp, tn, fp, fn)`` with positive class ``1`` and negative class ``0``."""
    return (
        int(np.sum((y_proxy == 1) & (y_human == 1))),
        int(np.sum((y_proxy == 0) & (y_human == 0))),
        int(np.sum((y_proxy == 1) & (y_human == 0))),
        int(np.sum((y_proxy == 0) & (y_human == 1))),
    )


def _cohen_kappa_from_counts(tp: int, tn: int, fp: int, fn: int) -> float | None:
    """Compute binary Cohen's kappa directly from confusion-matrix counts."""
    total = tp + tn + fp + fn
    if total == 0:
        return None
    if fp == 0 and fn == 0:
        return 1.0
    p_o = (tp + tn) / total
    p_e = ((tp + fn) * (tp + fp) + (tn + fp) * (tn + fn)) / (total * total)
    denom = 1.0 - p_e
    return 0.0 if math.isclose(denom, 0.0, abs_tol=CLOSE_TOL) else float((p_o - p_e) / denom)


def compute_fleiss_kappa(ratings_matrix: np.ndarray) -> float | None:
    """Compute binary multi-rater Fleiss' kappa directly in NumPy."""
    n_items, n_raters = ratings_matrix.shape
    if n_items == 0 or n_raters < MIN_IAA_ANNOTATORS:
        return None
    n_pos = np.sum(ratings_matrix == 1, axis=1).astype(np.float64)
    n_neg = float(n_raters) - n_pos
    p_pos = float(np.sum(n_pos) / (n_items * n_raters))
    p_bar = float(
        np.mean((n_pos * (n_pos - 1.0) + n_neg * (n_neg - 1.0)) / float(n_raters * (n_raters - 1)))
    )
    p_e = p_pos * p_pos + (1.0 - p_pos) * (1.0 - p_pos)
    denom = 1.0 - p_e
    if math.isclose(denom, 0.0, abs_tol=CLOSE_TOL):
        return 1.0 if math.isclose(p_bar, 1.0, abs_tol=CLOSE_TOL) else 0.0
    return float((p_bar - p_e) / denom)


def _pairwise_cohen_kappas(
    ratings_by_annotator: Mapping[str, np.ndarray], names: list[str]
) -> tuple[dict[str, float | None], float | None]:
    """Compute all pairwise Cohen's kappas and their mean."""
    pairwise: dict[str, float | None] = {}
    values: list[float] = []
    for i, name_a in enumerate(names):
        for name_b in names[i + 1 :]:
            kappa = _cohen_kappa_from_counts(
                *_confusion_counts(ratings_by_annotator[name_a], ratings_by_annotator[name_b])
            )
            pairwise[f"{name_a}_vs_{name_b}"] = _round_opt(kappa)
            if kappa is not None:
                values.append(kappa)
    return pairwise, (float(np.mean(values)) if values else None)


def compute_iaa(ratings_by_annotator: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Compute inter-annotator agreement (Fleiss' kappa, pairwise Cohen's kappa, raw agreement)."""
    names = list(ratings_by_annotator.keys())
    if len(names) < MIN_IAA_ANNOTATORS:
        msg = f"IAA requires at least {MIN_IAA_ANNOTATORS} annotators, got {len(names)}."
        raise ValueError(msg)
    matrix = np.column_stack([ratings_by_annotator[name] for name in names])
    n_items, n_annotators = matrix.shape
    item_sums = np.sum(matrix, axis=1)
    n_disagreements = int(np.sum((item_sums > 0) & (item_sums < n_annotators)))
    pairwise, mean_pairwise = _pairwise_cohen_kappas(ratings_by_annotator, names)
    return {
        "n_annotators": n_annotators,
        "n_items": n_items,
        "n_disagreements": n_disagreements,
        "raw_agreement": _round_opt(_safe_div(n_items - n_disagreements, n_items)),
        "pairwise_cohen_kappa": pairwise,
        "mean_pairwise_cohen_kappa": _round_opt(mean_pairwise),
        "fleiss_kappa": _round_opt(compute_fleiss_kappa(matrix)),
    }


def _percentile_ci(values: np.ndarray) -> list[float] | None:
    """Compute percentile 95% CI ignoring NaNs; return ``None`` if all values are NaN."""
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    low, high = np.percentile(finite, CI_PERCENTILES)
    return [round(float(low), ROUND_DIGITS), round(float(high), ROUND_DIGITS)]


def _vectorized_kappa(draws: np.ndarray, agreement: np.ndarray, total: float) -> np.ndarray:
    """Compute vectorized binary Cohen's kappa across multinomial bootstrap draws."""
    tp_b, tn_b, fp_b, fn_b = draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3]
    p_e = ((tp_b + fn_b) * (tp_b + fp_b) + (tn_b + fp_b) * (tn_b + fn_b)) / (total * total)
    denom = 1.0 - p_e
    zero_denom = np.isclose(denom, 0.0, atol=CLOSE_TOL)
    identical = (fp_b == 0.0) & (fn_b == 0.0)
    return np.where(
        identical,
        1.0,
        np.where(zero_denom, 0.0, (agreement - p_e) / np.where(zero_denom, 1.0, denom)),
    )


def _bootstrap_agreement_ci(
    counts: tuple[int, int, int, int], bootstrap_n: int, seed: int
) -> dict[str, list[float] | None]:
    """Compute vectorized deterministic percentile 95% bootstrap CIs from ``(tp, tn, fp, fn)``."""
    total = sum(counts)
    if total == 0:
        return dict.fromkeys(BOOTSTRAP_METRICS)
    rng = make_rng(seed)
    draws = rng.multinomial(
        total, np.asarray(counts, dtype=np.float64) / float(total), size=bootstrap_n
    ).astype(np.float64)
    tp_b, tn_b, fp_b, fn_b = draws[:, 0], draws[:, 1], draws[:, 2], draws[:, 3]
    agreement_b = (tp_b + tn_b) / float(total)
    samples = {
        "agreement": agreement_b,
        "precision": _safe_ratio_arr(tp_b, tp_b + fp_b),
        "recall": _safe_ratio_arr(tp_b, tp_b + fn_b),
        "specificity": _safe_ratio_arr(tn_b, tn_b + fp_b),
        "false_positive_rate": _safe_ratio_arr(fp_b, fp_b + tn_b),
        "cohen_kappa": _vectorized_kappa(draws, agreement_b, float(total)),
        "pabak": 2.0 * agreement_b - 1.0,
    }
    return {name: _percentile_ci(arr) for name, arr in samples.items()}


def compute_agreement_stats(
    y_human: np.ndarray,
    y_proxy: np.ndarray,
    *,
    bootstrap_n: int = DEFAULT_BOOTSTRAP_N,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Compute full agreement, diagnostic rates, Wilson 95% CIs, and bootstrap 95% CIs."""
    tp, tn, fp, fn = _confusion_counts(y_human, y_proxy)
    total = tp + tn + fp + fn
    agreement = _safe_div(tp + tn, total)
    recall = _safe_div(tp, tp + fn)
    specificity = _safe_div(tn, tn + fp)
    mcc_denom = math.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    mcc = (
        None if total == 0 else (0.0 if mcc_denom == 0.0 else float(tp * tn - fp * fn) / mcc_denom)
    )
    result: dict[str, Any] = {
        "n_annotated": total,
        "n_proxy_valid": tp + fp,
        "n_proxy_invalid": tn + fn,
        "n_human_valid": tp + fn,
        "n_human_invalid": tn + fp,
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "agreement": _round_opt(agreement),
        "precision": _round_opt(_safe_div(tp, tp + fp)),
        "recall": _round_opt(recall),
        "specificity": _round_opt(specificity),
        "false_positive_rate": _round_opt(_safe_div(fp, fp + tn)),
        "npv": _round_opt(_safe_div(tn, tn + fn)),
        "balanced_accuracy": _round_opt(
            0.5 * (recall + specificity)
            if (recall is not None and specificity is not None)
            else None
        ),
        "cohen_kappa": _round_opt(_cohen_kappa_from_counts(tp, tn, fp, fn)),
        "pabak": _round_opt(None if agreement is None else 2.0 * agreement - 1.0),
        "mcc": _round_opt(mcc),
        "wilson_ci_95": {
            "false_positive_rate": wilson_ci_95(fp, fp + tn),
            "specificity": wilson_ci_95(tn, tn + fp),
        },
    }
    if bootstrap_n > 0:
        result["bootstrap_ci_95"] = _bootstrap_agreement_ci((tp, tn, fp, fn), bootstrap_n, seed)
    return result


def compute_population_adjusted_stats(
    confusion_matrix: Mapping[str, int], population_valid_rate: float
) -> dict[str, float | None]:
    """Compute exact Bayes post-stratified metrics for population proxy-valid rate ``pi_1``."""
    pi_1 = float(population_valid_rate)
    if not math.isfinite(pi_1) or not 0.0 < pi_1 < 1.0:
        msg = f"population_valid_rate must be strictly in (0, 1), got {population_valid_rate}."
        raise ValueError(msg)
    pi_0 = 1.0 - pi_1
    tp, tn = int(confusion_matrix["tp"]), int(confusion_matrix["tn"])
    fp, fn = int(confusion_matrix["fp"]), int(confusion_matrix["fn"])
    p_1_given_1 = _safe_div(tp, tp + fp)
    p_0_given_0 = _safe_div(tn, tn + fn)
    if p_1_given_1 is None or p_0_given_0 is None:
        return {
            "population_proxy_valid_rate": _round_opt(pi_1),
            "agreement": None,
            "precision": _round_opt(p_1_given_1),
            "npv": _round_opt(p_0_given_0),
            "recall": None,
            "specificity": None,
            "false_positive_rate": None,
        }
    p_0_given_1, p_1_given_0 = 1.0 - p_1_given_1, 1.0 - p_0_given_0
    inv_denom = pi_1 * p_0_given_1 + pi_0 * p_0_given_0
    return {
        "population_proxy_valid_rate": _round_opt(pi_1),
        "agreement": _round_opt(pi_1 * p_1_given_1 + pi_0 * p_0_given_0),
        "precision": _round_opt(p_1_given_1),
        "npv": _round_opt(p_0_given_0),
        "recall": _round_opt(
            _safe_div(pi_1 * p_1_given_1, pi_1 * p_1_given_1 + pi_0 * p_1_given_0)
        ),
        "specificity": _round_opt(_safe_div(pi_0 * p_0_given_0, inv_denom)),
        "false_positive_rate": _round_opt(_safe_div(pi_1 * p_0_given_1, inv_denom)),
    }


def _resolve_primary_ground_truth(
    ratings_matrix: np.ndarray, annotator_names: list[str]
) -> tuple[str, np.ndarray, np.ndarray]:
    """Return ``(primary_name, evaluated_mask, y_human_primary)`` for a subset of items."""
    n_ann = len(annotator_names)
    sums = np.sum(ratings_matrix, axis=1)
    all_mask = np.ones(len(sums), dtype=bool)
    if n_ann >= MIN_MAJORITY_ANNOTATORS and n_ann % 2 == 1:
        return "majority_vote", all_mask, (sums >= math.ceil(n_ann / 2)).astype(np.int64)
    if n_ann >= MIN_IAA_ANNOTATORS:
        unanimous = (sums == 0) | (sums == n_ann)
        return "consensus_subset", unanimous, (sums[unanimous] == n_ann).astype(np.int64)
    return annotator_names[0], all_mask, ratings_matrix[:, 0].astype(np.int64)


def _compute_stratified_main(
    main_key: pd.DataFrame, y_human_primary: np.ndarray, y_proxy_primary: np.ndarray
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute stratified agreement stats (no bootstrap) by tau, severity_band, and valid_votes."""
    cols = (
        ("tau", "by_tau"),
        ("severity_band", "by_severity_band"),
        ("valid_votes", "by_valid_votes"),
    )
    stratified: dict[str, dict[str, dict[str, Any]]] = {}
    for col, out_key in cols:
        if col not in main_key.columns:
            continue
        vals = main_key[col].astype(str).to_numpy()
        stratified[out_key] = {
            val: compute_agreement_stats(
                y_human_primary[vals == val], y_proxy_primary[vals == val], bootstrap_n=0
            )
            for val in sorted(set(vals.tolist()))
        }
    return stratified


def _compute_tie_bounds(
    item_sums: np.ndarray, n_annotators: int, y_proxy: np.ndarray, config: ScoringConfig
) -> dict[str, Any] | None:
    """Compute tie-resolution bounds when an even number of annotators produces ties."""
    if n_annotators < MIN_IAA_ANNOTATORS or n_annotators % 2 != 0:
        return None
    half = n_annotators // 2
    tie_mask = item_sums == half
    if not np.any(tie_mask):
        return None
    opts = {"bootstrap_n": config.bootstrap_n, "seed": config.seed}
    return {
        "n_ties": int(np.sum(tie_mask)),
        "ties_as_valid": compute_agreement_stats(
            (item_sums >= half).astype(np.int64), y_proxy, **opts
        ),
        "ties_as_invalid": compute_agreement_stats(
            (item_sums > half).astype(np.int64), y_proxy, **opts
        ),
    }


def _score_main_audit_subset(
    main_key: pd.DataFrame, main_ratings: dict[str, np.ndarray], config: ScoringConfig
) -> tuple[dict[str, Any], dict[str, int]]:
    """Score the ``is_sentinel == 0`` main audit subset and return ``(section, primary_cm)``."""
    names = list(main_ratings.keys())
    y_proxy = main_key["proxy_valid"].to_numpy(dtype=np.int64)
    matrix = np.column_stack([main_ratings[name] for name in names])
    item_sums = np.sum(matrix, axis=1)
    opts = {"bootstrap_n": config.bootstrap_n, "seed": config.seed}
    unanimous = (item_sums == 0) | (item_sums == len(names))
    section: dict[str, Any] = {
        "per_annotator": {
            name: compute_agreement_stats(main_ratings[name], y_proxy, **opts) for name in names
        },
        "consensus_subset": compute_agreement_stats(
            (item_sums[unanimous] == len(names)).astype(np.int64), y_proxy[unanimous], **opts
        ),
    }
    if len(names) >= MIN_MAJORITY_ANNOTATORS and len(names) % 2 == 1:
        section["majority_vote"] = compute_agreement_stats(
            (item_sums >= math.ceil(len(names) / 2)).astype(np.int64), y_proxy, **opts
        )
    tie_bounds = _compute_tie_bounds(item_sums, len(names), y_proxy, config)
    if tie_bounds is not None:
        section["tie_bounds"] = tie_bounds

    primary_name, primary_mask, y_primary = _resolve_primary_ground_truth(matrix, names)
    section["primary_ground_truth"] = primary_name
    section["stratified"] = _compute_stratified_main(
        main_key.loc[primary_mask].reset_index(drop=True), y_primary, y_proxy[primary_mask]
    )
    primary_cm = (
        section[primary_name]["confusion_matrix"]
        if primary_name in section
        else section["per_annotator"][primary_name]["confusion_matrix"]
    )
    return section, primary_cm


def _score_sentinel_subset(
    sentinel_key: pd.DataFrame, sentinel_ratings: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Score the ``is_sentinel == 1`` beyond-cap sentinel controls using primary ground truth."""
    names = list(sentinel_ratings.keys())
    y_proxy = sentinel_key["proxy_valid"].to_numpy(dtype=np.int64)
    matrix = np.column_stack([sentinel_ratings[name] for name in names])
    primary_name, primary_mask, y_human = _resolve_primary_ground_truth(matrix, names)
    tp, tn, fp, fn = _confusion_counts(y_human, y_proxy[primary_mask])
    n_eval = tp + tn + fp + fn
    return {
        "n_sentinels": len(sentinel_key),
        "n_evaluated": n_eval,
        "primary_ground_truth": primary_name,
        "human_invalid_rate": _round_opt(_safe_div(tn + fp, n_eval)),
        "proxy_invalid_rate": _round_opt(_safe_div(tn + fn, n_eval)),
        "proxy_false_acceptance_rate": _round_opt(_safe_div(fp, fp + tn)),
        "confusion_matrix": {"tp": tp, "tn": tn, "fp": fp, "fn": fn},
        "wilson_ci_95": {"proxy_false_acceptance_rate": wilson_ci_95(fp, fp + tn)},
    }


def score_human_validation(
    annotator_dfs: Sequence[pd.DataFrame] | Mapping[str, pd.DataFrame],
    key_df: pd.DataFrame,
    config: ScoringConfig | None = None,
) -> dict[str, Any]:
    """Validate and score one or more human annotation sheets against ``proxy_key.csv``."""
    cfg = config if config is not None else ScoringConfig()
    norm_key, aligned = validate_and_align_annotations(annotator_dfs, key_df)
    is_sentinel = norm_key["is_sentinel"].to_numpy(dtype=np.int64)
    main_mask, sentinel_mask = is_sentinel == 0, is_sentinel == 1
    if not np.any(main_mask):
        msg = "No main-audit rows (is_sentinel == 0) found in proxy_key.csv."
        raise ValueError(msg)

    main_section, primary_cm = _score_main_audit_subset(
        norm_key.loc[main_mask].reset_index(drop=True),
        {name: arr[main_mask] for name, arr in aligned.items()},
        cfg,
    )
    result: dict[str, Any] = {
        "n_annotators": len(aligned),
        "annotator_names": list(aligned.keys()),
        "n_total_items": len(norm_key),
        "n_main_items": int(np.sum(main_mask)),
        "n_sentinel_items": int(np.sum(sentinel_mask)),
        "main_audit": main_section,
    }
    if len(aligned) >= MIN_IAA_ANNOTATORS:
        iaa: dict[str, Any] = {
            "overall": compute_iaa(aligned),
            "main_audit": compute_iaa({name: arr[main_mask] for name, arr in aligned.items()}),
        }
        if np.any(sentinel_mask):
            iaa["sentinel_controls"] = compute_iaa(
                {name: arr[sentinel_mask] for name, arr in aligned.items()}
            )
        result["inter_annotator_agreement"] = iaa
    if np.any(sentinel_mask):
        result["sentinel_controls"] = _score_sentinel_subset(
            norm_key.loc[sentinel_mask].reset_index(drop=True),
            {name: arr[sentinel_mask] for name, arr in aligned.items()},
        )
    if cfg.population_valid_rate is not None:
        result["population_adjusted"] = compute_population_adjusted_stats(
            primary_cm, cfg.population_valid_rate
        )
    return result
