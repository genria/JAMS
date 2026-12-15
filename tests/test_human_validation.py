# Copyright (c) 2026 JAMS Authors.
"""Unit tests for Exp 5 balanced sampling, sentinels, multi-annotator IAA, and scoring."""

from __future__ import annotations

import json
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from jams.data import NUM_CLASSES, ImagePool, build_pool
from jams.figures import _format_human_val_section
from jams.human_validation import (
    BOOTSTRAP_METRICS,
    KEY_EXPORT_FIELDS,
    SENTINEL_BAND_NAME,
    ExportConfig,
    ScoringConfig,
    compute_agreement_stats,
    compute_population_adjusted_stats,
    export_validation_bundle,
    sample_balanced_main_audit,
    score_human_validation,
    wilson_ci_95,
)
from jams.seeding import make_rng
from jams.transforms import DEFAULT_INITIAL_CAPS, TRANSFORM_NAMES

if TYPE_CHECKING:
    from pathlib import Path

TOL = 1e-6
WILSON_SYMMETRY_TOL = 2e-6
EXPECTED_PANEL_SIZE = (264, 152)
EXPECTED_SENTINEL_TOTAL = 20
EXPECTED_SENTINEL_SPLIT = {"gaussian_noise": 7, "translation": 7, "brightness": 6}
EXPECTED_ANNOTATORS = 3
EXPECTED_MAIN_SAMPLES = 20
EXPECTED_PER_TAU_CLASS = 2
EXPECTED_MAIN_ITEMS = 8
EXPECTED_DISAGREEMENTS = 2
EXPECTED_CONSENSUS_ITEMS = 6
EXPECTED_SENTINEL_ITEMS = 4
EXPECTED_TIES = 2


class _AlternatingStubProxy:
    """Deterministic stub returning alternating valid/invalid decisions based on true labels."""

    def __init__(self, mode: str = "even_valid") -> None:
        self.mode = mode

    @property
    def model_names(self) -> tuple[str, ...]:
        """Return stub model identifiers."""
        return ("stub_a", "stub_b", "stub_c")

    def evaluate(
        self,
        images: torch.Tensor,
        true_labels: np.ndarray,
        batch_size: int = 64,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return deterministic ``(valid_mask, valid_votes)`` without loading model weights."""
        _ = (images, batch_size)
        if self.mode == "all_valid":
            return np.ones(len(true_labels), dtype=bool), np.full(
                len(true_labels), 3, dtype=np.int64
            )
        if self.mode == "all_invalid":
            return np.zeros(len(true_labels), dtype=bool), np.zeros(
                len(true_labels), dtype=np.int64
            )
        valid_mask = (true_labels % 2) == 0
        return valid_mask, np.where(valid_mask, 3, 1).astype(np.int64)


def _make_synthetic_pools(
    n_val: int = 20,
    n_eval: int = 60,
    seed: int = 11,
) -> tuple[ImagePool, ImagePool]:
    """Create disjoint synthetic ``val_pool`` and ``eval_pool`` tensors."""
    rng = make_rng(seed)
    total = n_val + n_eval
    all_images = torch.from_numpy(rng.uniform(0.0, 1.0, size=(total, 3, 32, 32)).astype(np.float32))
    all_labels = np.arange(total, dtype=np.int64) % NUM_CLASSES
    val_pool = build_pool(all_images, all_labels, list(range(n_val)), name="val_pool")
    eval_pool = build_pool(all_images, all_labels, list(range(n_val, total)), name="eval_pool")
    return val_pool, eval_pool


def _make_three_annotator_fixture() -> tuple[pd.DataFrame, list[pd.DataFrame]]:
    """Build a hand-verified 8-item main-audit fixture with 3 annotators."""
    sample_ids = [f"sample_{i:03d}" for i in range(1, EXPECTED_MAIN_ITEMS + 1)]
    key_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "tau": ["rotation"] * 4 + ["blur"] * 4,
            "severity_band": ["low", "medium", "high", "high"] * 2,
            "proxy_valid": [1, 1, 1, 1, 0, 0, 0, 0],
            "valid_votes": [3, 3, 2, 2, 1, 1, 0, 0],
            "is_sentinel": [0] * EXPECTED_MAIN_ITEMS,
        }
    )
    ann_1 = pd.DataFrame({"sample_id": sample_ids, "human_valid": [1, 1, 1, 0, 0, 0, 0, 1]})
    ann_2 = pd.DataFrame({"sample_id": sample_ids, "human_valid": [1, 1, 0, 0, 0, 0, 1, 1]})
    ann_3 = pd.DataFrame({"sample_id": sample_ids, "human_valid": [1, 1, 1, 0, 0, 0, 0, 1]})
    return key_df, [ann_1, ann_2, ann_3]


def test_balanced_main_audit_exact_fifty_fifty_per_transform() -> None:
    """Verify main audit achieves exact 50/50 proxy_valid/invalid per transform with no reuse."""
    _, eval_pool = _make_synthetic_pools(n_val=10, n_eval=50)
    cfg = ExportConfig(n_samples=EXPECTED_MAIN_SAMPLES, batch_size=8, sentinel_count=0, seed=42)

    records = sample_balanced_main_audit(
        eval_pool, DEFAULT_INITIAL_CAPS, _AlternatingStubProxy("even_valid"), cfg, rng=make_rng(42)
    )
    assert len(records) == EXPECTED_MAIN_SAMPLES
    assert all(rec["is_sentinel"] == 0 for rec in records)

    for tau in TRANSFORM_NAMES:
        tau_recs = [rec for rec in records if rec["tau"] == tau]
        assert sum(rec["proxy_valid"] == 1 for rec in tau_recs) == EXPECTED_PER_TAU_CLASS
        assert sum(rec["proxy_valid"] == 0 for rec in tau_recs) == EXPECTED_PER_TAU_CLASS
        assert len({rec["source_idx"] for rec in tau_recs}) == len(tau_recs)


def test_balanced_main_audit_raises_when_quota_unmet() -> None:
    """Verify RuntimeError is raised rather than silently backfilling when a bucket starves."""
    _, eval_pool = _make_synthetic_pools(n_val=10, n_eval=30)
    cfg = ExportConfig(n_samples=EXPECTED_MAIN_SAMPLES, batch_size=8, sentinel_count=0, seed=42)

    with pytest.raises(RuntimeError, match="Exhausted eval_pool"):
        sample_balanced_main_audit(
            eval_pool,
            DEFAULT_INITIAL_CAPS,
            _AlternatingStubProxy("all_valid"),
            cfg,
            rng=make_rng(42),
        )

    with pytest.raises(RuntimeError, match="Exhausted eval_pool"):
        sample_balanced_main_audit(
            eval_pool,
            DEFAULT_INITIAL_CAPS,
            _AlternatingStubProxy("all_invalid"),
            cfg,
            rng=make_rng(42),
        )

    bad_cfg = ExportConfig(n_samples=15, batch_size=8, sentinel_count=0, seed=42)
    with pytest.raises(ValueError, match="divisible by"):
        sample_balanced_main_audit(
            eval_pool,
            DEFAULT_INITIAL_CAPS,
            _AlternatingStubProxy("even_valid"),
            bad_cfg,
            rng=make_rng(42),
        )


def test_export_zero_val_pool_leakage_sentinels_and_sheets(tmp_path: Path) -> None:
    """Verify eval_pool isolation, sentinel split, multi-annotator sheets, and PNG dimensions."""
    val_pool, eval_pool = _make_synthetic_pools(n_val=20, n_eval=80)
    cfg = ExportConfig(
        n_samples=EXPECTED_MAIN_SAMPLES,
        n_annotators=EXPECTED_ANNOTATORS,
        batch_size=16,
        sentinel_count=EXPECTED_SENTINEL_TOTAL,
        sentinel_specs={
            "gaussian_noise": (3.0, 5.0),
            "translation": (4.0, 6.0),
            "brightness": (3.0, 5.0),
        },
        seed=42,
    )
    key_df, sheet_paths = export_validation_bundle(
        eval_pool, DEFAULT_INITIAL_CAPS, _AlternatingStubProxy("even_valid"), cfg, tmp_path
    )

    exported_sources = set(key_df["source_idx"].astype(int).tolist())
    assert exported_sources.issubset(set(eval_pool.indices.tolist()))
    assert exported_sources.isdisjoint(set(val_pool.indices.tolist()))
    assert list(key_df.columns) == [
        "sample_id",
        "source_idx",
        "true_class",
        *KEY_EXPORT_FIELDS[1:],
    ]
    assert len(key_df) == EXPECTED_MAIN_SAMPLES + EXPECTED_SENTINEL_TOTAL

    sentinels = key_df[key_df["is_sentinel"] == 1]
    assert len(sentinels) == EXPECTED_SENTINEL_TOTAL
    assert (sentinels["s_bar"] > 1.0).all()
    assert (sentinels["severity_band"] == SENTINEL_BAND_NAME).all()
    assert sentinels["tau"].value_counts().to_dict() == EXPECTED_SENTINEL_SPLIT
    assert key_df.index[key_df["is_sentinel"] == 1].tolist() != list(
        range(EXPECTED_MAIN_SAMPLES, EXPECTED_MAIN_SAMPLES + EXPECTED_SENTINEL_TOTAL)
    )
    assert set(sentinels["proxy_valid"].unique().tolist()) == {0, 1}

    assert len(sheet_paths) == EXPECTED_ANNOTATORS
    ref_sheet = pd.read_csv(sheet_paths[0], keep_default_na=False)
    assert list(ref_sheet.columns) == ["sample_id", "true_class", "human_valid"]
    assert ref_sheet["sample_id"].tolist() == key_df["sample_id"].tolist()
    assert (ref_sheet["human_valid"] == "").all()
    for path in sheet_paths[1:]:
        assert pd.read_csv(path, keep_default_na=False).equals(ref_sheet)

    with Image.open(tmp_path / "images" / "sample_001.png") as panel:
        assert panel.size == EXPECTED_PANEL_SIZE

    instructions = (tmp_path / "INSTRUCTIONS.md").read_text(encoding="utf-8")
    assert "human_eval_sheet_annotator_1.csv" in instructions
    assert "human_eval_sheet_annotator_3.csv" in instructions
    assert "score_human_validation.py" in instructions


def test_multi_annotator_iaa_and_majority_vote() -> None:
    """Verify hand-computed Fleiss' kappa, Cohen's kappa, majority vote, and CIs."""
    key_df, annotators = _make_three_annotator_fixture()
    cfg = ScoringConfig(bootstrap_n=500, seed=42)
    res_a = score_human_validation(annotators, key_df, config=cfg)
    assert res_a == score_human_validation(annotators, key_df, config=cfg)

    iaa = res_a["inter_annotator_agreement"]["main_audit"]
    assert iaa["n_annotators"] == EXPECTED_ANNOTATORS
    assert iaa["n_items"] == EXPECTED_MAIN_ITEMS
    assert iaa["n_disagreements"] == EXPECTED_DISAGREEMENTS
    assert abs(iaa["raw_agreement"] - 0.75) < TOL
    assert abs(iaa["pairwise_cohen_kappa"]["annotator_1_vs_annotator_3"] - 1.0) < TOL
    assert abs(iaa["pairwise_cohen_kappa"]["annotator_1_vs_annotator_2"] - 0.5) < TOL
    assert abs(iaa["pairwise_cohen_kappa"]["annotator_2_vs_annotator_3"] - 0.5) < TOL
    assert abs(iaa["mean_pairwise_cohen_kappa"] - (2.0 / 3.0)) < TOL
    assert abs(iaa["fleiss_kappa"] - (2.0 / 3.0)) < TOL

    main_sec = res_a["main_audit"]
    assert main_sec["primary_ground_truth"] == "majority_vote"
    maj = main_sec["majority_vote"]
    assert maj["confusion_matrix"] == {"tp": 3, "tn": 3, "fp": 1, "fn": 1}
    assert abs(maj["agreement"] - 0.75) < TOL
    assert abs(maj["precision"] - 0.75) < TOL
    assert abs(maj["recall"] - 0.75) < TOL
    assert abs(maj["specificity"] - 0.75) < TOL
    assert abs(maj["false_positive_rate"] - 0.25) < TOL
    assert abs(maj["cohen_kappa"] - 0.5) < TOL
    assert abs(maj["pabak"] - 0.5) < TOL
    assert abs(maj["mcc"] - 0.5) < TOL

    expected_fpr_ci = wilson_ci_95(1, 4)
    assert expected_fpr_ci is not None
    assert maj["wilson_ci_95"]["false_positive_rate"] == expected_fpr_ci
    spec_ci = maj["wilson_ci_95"]["specificity"]
    assert spec_ci is not None
    assert abs(spec_ci[0] - (1.0 - expected_fpr_ci[1])) < WILSON_SYMMETRY_TOL
    assert abs(spec_ci[1] - (1.0 - expected_fpr_ci[0])) < WILSON_SYMMETRY_TOL
    for metric in BOOTSTRAP_METRICS:
        bounds = maj["bootstrap_ci_95"][metric]
        assert bounds is not None
        assert bounds[0] <= bounds[1]

    cons = main_sec["consensus_subset"]
    assert cons["n_annotated"] == EXPECTED_CONSENSUS_ITEMS
    assert cons["confusion_matrix"] == {"tp": 2, "tn": 2, "fp": 1, "fn": 1}
    assert abs(cons["agreement"] - (2.0 / 3.0)) < TOL
    assert "bootstrap_ci_95" not in main_sec["stratified"]["by_tau"]["rotation"]


def test_unanimous_annotators_and_even_tie_bounds() -> None:
    """Verify unanimous Fleiss' kappa edge case and even-annotator tie_bounds handling."""
    key_df, annotators = _make_three_annotator_fixture()
    all_ones = pd.DataFrame(
        {"sample_id": key_df["sample_id"], "human_valid": [1] * EXPECTED_MAIN_ITEMS}
    )
    unanimous_res = score_human_validation(
        [all_ones, all_ones, all_ones], key_df, config=ScoringConfig(bootstrap_n=0)
    )
    assert unanimous_res["inter_annotator_agreement"]["main_audit"]["fleiss_kappa"] == 1.0
    assert unanimous_res["main_audit"]["majority_vote"]["specificity"] is None
    assert unanimous_res["main_audit"]["majority_vote"]["false_positive_rate"] is None

    even_res = score_human_validation(annotators[:2], key_df, config=ScoringConfig(bootstrap_n=0))
    assert even_res["main_audit"]["primary_ground_truth"] == "consensus_subset"
    assert "majority_vote" not in even_res["main_audit"]
    assert even_res["main_audit"]["tie_bounds"]["n_ties"] == EXPECTED_TIES
    assert even_res["main_audit"]["tie_bounds"]["ties_as_valid"]["n_annotated"] == (
        EXPECTED_MAIN_ITEMS
    )
    assert even_res["main_audit"]["tie_bounds"]["ties_as_invalid"]["n_annotated"] == (
        EXPECTED_MAIN_ITEMS
    )


def test_validation_errors_on_malformed_annotator_sheets() -> None:
    """Verify duplicate IDs, blanks, non-binary labels, and ID mismatches raise ValueError."""
    key_df = pd.DataFrame(
        {"sample_id": ["sample_001", "sample_002", "sample_003"], "proxy_valid": [1, 0, 1]}
    )

    dup_df = pd.DataFrame(
        {"sample_id": ["sample_001", "sample_001", "sample_003"], "human_valid": [1, 0, 1]}
    )
    with pytest.raises(ValueError, match="duplicate"):
        score_human_validation([dup_df], key_df)

    missing_df = pd.DataFrame(
        {"sample_id": ["sample_001", "sample_002", "sample_003"], "human_valid": [1, None, 1]}
    )
    with pytest.raises(ValueError, match="missing"):
        score_human_validation([missing_df], key_df)

    blank_df = pd.DataFrame(
        {"sample_id": ["sample_001", "sample_002", "sample_003"], "human_valid": ["1", " ", "0"]}
    )
    with pytest.raises(ValueError, match="blank"):
        score_human_validation([blank_df], key_df)

    non_binary_df = pd.DataFrame(
        {"sample_id": ["sample_001", "sample_002", "sample_003"], "human_valid": [1, 2, 0]}
    )
    with pytest.raises(ValueError, match="non-binary"):
        score_human_validation([non_binary_df], key_df)

    mismatch_df = pd.DataFrame(
        {"sample_id": ["sample_001", "sample_002", "sample_999"], "human_valid": [1, 0, 1]}
    )
    with pytest.raises(ValueError, match="does not match"):
        score_human_validation([mismatch_df], key_df)


def test_sentinel_separation_and_bayes_population_adjustment() -> None:
    """Verify sentinels never contaminate main_audit and Bayes post-stratification is exact."""
    n_main = 200
    n_sent = EXPECTED_SENTINEL_ITEMS
    sample_ids = [f"sample_{i:03d}" for i in range(1, n_main + n_sent + 1)]
    # Main CM: TP=80, FP=20, TN=90, FN=10; sentinels: 4 human-invalid, proxy accepts 1 (FPR=0.25).
    main_proxy = [1] * 100 + [0] * 100
    main_human = [1] * 80 + [0] * 20 + [0] * 90 + [1] * 10
    key_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "tau": ["rotation"] * n_main + ["gaussian_noise"] * n_sent,
            "severity_band": ["high"] * n_main + [SENTINEL_BAND_NAME] * n_sent,
            "proxy_valid": [*main_proxy, 1, 0, 0, 0],
            "valid_votes": [3] * 100 + [0] * 100 + [2, 0, 0, 0],
            "is_sentinel": [0] * n_main + [1] * n_sent,
        }
    )
    ann_df = pd.DataFrame({"sample_id": sample_ids, "human_valid": [*main_human, 0, 0, 0, 0]})

    res = score_human_validation(
        [ann_df, ann_df, ann_df],
        key_df,
        config=ScoringConfig(population_valid_rate=0.85, bootstrap_n=0),
    )

    assert res["n_main_items"] == n_main
    assert res["n_sentinel_items"] == n_sent
    assert res["main_audit"]["majority_vote"]["confusion_matrix"] == {
        "tp": 80,
        "tn": 90,
        "fp": 20,
        "fn": 10,
    }
    sent = res["sentinel_controls"]
    assert sent["n_sentinels"] == n_sent
    assert abs(sent["human_invalid_rate"] - 1.0) < TOL
    assert abs(sent["proxy_invalid_rate"] - 0.75) < TOL
    assert abs(sent["proxy_false_acceptance_rate"] - 0.25) < TOL
    assert sent["confusion_matrix"] == {"tp": 0, "tn": 3, "fp": 1, "fn": 0}
    assert sent["wilson_ci_95"]["proxy_false_acceptance_rate"] == wilson_ci_95(1, 4)

    pop = res["population_adjusted"]
    assert abs(pop["population_proxy_valid_rate"] - 0.85) < TOL
    assert abs(pop["agreement"] - 0.815) < TOL
    assert abs(pop["precision"] - 0.8) < TOL
    assert abs(pop["npv"] - 0.9) < TOL
    assert abs(pop["recall"] - (0.68 / 0.695)) < TOL
    assert abs(pop["specificity"] - (0.135 / 0.305)) < TOL
    assert abs(pop["false_positive_rate"] - (0.17 / 0.305)) < TOL
    assert compute_population_adjusted_stats({"tp": 80, "tn": 90, "fp": 20, "fn": 10}, 0.85) == pop

    with pytest.raises(ValueError, match="strictly in"):
        compute_population_adjusted_stats({"tp": 1, "tn": 1, "fp": 0, "fn": 0}, 1.0)

    all_valid_stats = compute_agreement_stats(
        np.ones(4, dtype=np.int64), np.ones(4, dtype=np.int64), bootstrap_n=0
    )
    assert math.isclose(all_valid_stats["cohen_kappa"], 1.0, abs_tol=TOL)


def test_format_human_val_section_new_and_legacy_schemas(tmp_path: Path) -> None:
    """Verify _format_human_val_section renders both new multi-annotator and legacy JSON cleanly."""
    legacy_path = tmp_path / "legacy_hv.json"
    legacy_path.write_text(
        json.dumps(
            {
                "n_annotated": 100,
                "agreement": 0.75,
                "precision": 0.986667,
                "recall": 0.755102,
                "cohen_kappa": 0.038462,
                "confusion_matrix": {"tp": 74, "tn": 1, "fp": 1, "fn": 24},
            }
        ),
        encoding="utf-8",
    )
    legacy_text = "\n".join(_format_human_val_section(legacy_path))
    assert "Annotated samples: `100`" in legacy_text
    assert "Raw agreement: `0.7500` (75.0%)" in legacy_text
    assert "TP=74, TN=1, FP=1, FN=24" in legacy_text

    sample_ids = [f"sample_{i:03d}" for i in range(1, 11)]
    key_df = pd.DataFrame(
        {
            "sample_id": sample_ids,
            "tau": ["rotation"] * 8 + ["gaussian_noise"] * 2,
            "severity_band": ["high"] * 8 + [SENTINEL_BAND_NAME] * 2,
            "proxy_valid": [1, 1, 1, 1, 0, 0, 0, 0, 0, 1],
            "valid_votes": [3, 3, 2, 2, 1, 1, 0, 0, 0, 2],
            "is_sentinel": [0] * 8 + [1] * 2,
        }
    )
    ann_1 = pd.DataFrame({"sample_id": sample_ids, "human_valid": [1, 1, 1, 0, 0, 0, 0, 1, 0, 0]})
    ann_2 = pd.DataFrame({"sample_id": sample_ids, "human_valid": [1, 1, 0, 0, 0, 0, 1, 1, 0, 0]})
    ann_3 = pd.DataFrame({"sample_id": sample_ids, "human_valid": [1, 1, 1, 0, 0, 0, 0, 1, 0, 0]})
    new_payload = score_human_validation(
        [ann_1, ann_2, ann_3],
        key_df,
        config=ScoringConfig(population_valid_rate=0.80, bootstrap_n=0),
    )
    new_path = tmp_path / "new_hv.json"
    new_path.write_text(json.dumps(new_payload), encoding="utf-8")
    new_text = "\n".join(_format_human_val_section(new_path))

    assert "majority_vote" in new_text
    assert "Fleiss' kappa" in new_text
    assert "PABAK" in new_text
    assert "95% Wilson CI" in new_text
    assert "Beyond-cap sentinel controls" in new_text
    assert "Population-adjusted" in new_text
