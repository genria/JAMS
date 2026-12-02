# Copyright (c) 2026 JAMS Authors.
"""Unit tests for per-run metrics, HDBSCAN clustering, and statistical tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from jams.metrics import (
    RunTimingStats,
    cluster_pooled_faults,
    compute_run_metrics,
    holm_bonferroni,
    vargha_delaney_a12,
)

TOL_STRICT = 1e-6
TOL_LOOSE = 1e-4
EXPECTED_B = 5
EXPECTED_V = 4
EXPECTED_E = 3
EXPECTED_E_VALID = 2
EXPECTED_S = 2
EXPECTED_S_VALID = 1
EXPECTED_CLUSTERS = 2
EXPECTED_P_CUTOFF = 0.02


def test_per_run_metrics_hand_computed() -> None:
    """Verify V, E, E_valid, S, S_valid, Valid, and severity-band rates on a 5-row example."""
    rows = [
        {
            "step": 0,
            "source_idx": 10,
            "true_label": 0,
            "source_pred": 0,
            "source_ugini": 0.2,
            "tau": "rotation",
            "s_bar": 0.20,
            "s_physical": 6.0,
            "transform_seed": 1,
            "followup_pred": 1,
            "violation": 1,
            "error_revealing": 1,
            "valid": 1,
            "valid_votes": 3,
            "error_revealing_valid": 1,
        },
        {
            "step": 1,
            "source_idx": 11,
            "true_label": 0,
            "source_pred": 0,
            "source_ugini": 0.3,
            "tau": "rotation",
            "s_bar": 0.50,
            "s_physical": 15.0,
            "transform_seed": 2,
            "followup_pred": 1,
            "violation": 1,
            "error_revealing": 1,
            "valid": 1,
            "valid_votes": 2,
            "error_revealing_valid": 1,
        },
        {
            "step": 2,
            "source_idx": 12,
            "true_label": 2,
            "source_pred": 2,
            "source_ugini": 0.1,
            "tau": "blur",
            "s_bar": 0.80,
            "s_physical": 1.6,
            "transform_seed": 3,
            "followup_pred": 3,
            "violation": 1,
            "error_revealing": 1,
            "valid": 0,
            "valid_votes": 1,
            "error_revealing_valid": 0,
        },
        {
            "step": 3,
            "source_idx": 13,
            "true_label": 4,
            "source_pred": 5,
            "source_ugini": 0.5,
            "tau": "brightness",
            "s_bar": 0.90,
            "s_physical": 0.36,
            "transform_seed": 4,
            "followup_pred": 6,
            "violation": 1,
            "error_revealing": 0,
            "valid": 1,
            "valid_votes": 2,
            "error_revealing_valid": 0,
        },
        {
            "step": 4,
            "source_idx": 14,
            "true_label": 7,
            "source_pred": 7,
            "source_ugini": 0.05,
            "tau": "translation",
            "s_bar": 0.10,
            "s_physical": 0.4,
            "transform_seed": 5,
            "followup_pred": 7,
            "violation": 0,
            "error_revealing": 0,
            "valid": 1,
            "valid_votes": 3,
            "error_revealing_valid": 0,
        },
    ]
    df = pd.DataFrame(rows)
    metrics = compute_run_metrics(df, RunTimingStats(t_sel_s=0.5, t_query_s=1.0))

    assert metrics["B_actual"] == EXPECTED_B
    assert metrics["V"] == EXPECTED_V
    assert metrics["E"] == EXPECTED_E
    assert metrics["E_valid"] == EXPECTED_E_VALID
    assert metrics["S"] == EXPECTED_S
    assert metrics["S_valid"] == EXPECTED_S_VALID
    assert abs(metrics["Valid"] - 0.8) < TOL_STRICT
    assert abs(metrics["median_s_E"] - 0.50) < TOL_STRICT
    assert abs(metrics["median_s_E_valid"] - 0.35) < TOL_STRICT
    assert metrics["severity_bands"]["low"]["N"] == EXPECTED_E_VALID
    assert metrics["severity_bands"]["low"]["E_valid"] == 1
    assert abs(metrics["severity_bands"]["low"]["rate"] - 0.5) < TOL_STRICT
    assert metrics["severity_bands"]["medium"]["N"] == 1
    assert metrics["severity_bands"]["medium"]["E_valid"] == 1
    assert metrics["severity_bands"]["high"]["N"] == EXPECTED_E_VALID
    assert metrics["severity_bands"]["high"]["E_valid"] == 0
    assert abs(metrics["B_eff"] - 7.5) < TOL_LOOSE


def test_hdbscan_clusters_and_excludes_noise() -> None:
    """Verify HDBSCAN detects two tight clusters, counts selector hits, and excludes noise."""
    embedding_lookup: dict[int, np.ndarray] = {}
    for i in range(5):
        embedding_lookup[i] = np.array([0.0 + 0.001 * i, 0.0], dtype=np.float32)
    for i in range(5, 10):
        embedding_lookup[i] = np.array([10.0 + 0.001 * i, 10.0], dtype=np.float32)
    embedding_lookup[99] = np.array([-50.0, 50.0], dtype=np.float32)

    df_a = pd.DataFrame(
        [
            {"source_idx": 0, "tau": "rotation", "s_bar": 0.5},
            {"source_idx": 1, "tau": "rotation", "s_bar": 0.5},
            {"source_idx": 2, "tau": "rotation", "s_bar": 0.5},
            {"source_idx": 5, "tau": "blur", "s_bar": 0.8},
            {"source_idx": 6, "tau": "blur", "s_bar": 0.8},
        ]
    )
    df_b = pd.DataFrame(
        [
            {"source_idx": 3, "tau": "rotation", "s_bar": 0.5},
            {"source_idx": 4, "tau": "rotation", "s_bar": 0.5},
            {"source_idx": 7, "tau": "blur", "s_bar": 0.8},
            {"source_idx": 8, "tau": "blur", "s_bar": 0.8},
            {"source_idx": 9, "tau": "blur", "s_bar": 0.8},
            {"source_idx": 99, "tau": "brightness", "s_bar": 0.1},
        ]
    )
    df_noise_only = pd.DataFrame([{"source_idx": 99, "tau": "brightness", "s_bar": 0.1}])

    counts, noise_frac, total_clusters = cluster_pooled_faults(
        {"A": df_a, "B": df_b, "C": df_noise_only},
        embedding_lookup,
        median_dist=1.0,
        min_cluster_size=3,
    )

    assert total_clusters == EXPECTED_CLUSTERS
    assert counts["A"] == EXPECTED_CLUSTERS
    assert counts["B"] == EXPECTED_CLUSTERS
    assert counts["C"] == 0
    assert noise_frac > 0.0


def test_mannwhitney_holm_and_a12() -> None:
    """Verify Holm-Bonferroni step-down adjustment and Vargha-Delaney A12."""
    adj = holm_bonferroni([0.01, 0.04, 0.03, 0.20])
    assert abs(adj[0] - 0.04) < TOL_STRICT
    assert abs(adj[2] - 0.09) < TOL_STRICT
    assert abs(adj[1] - 0.09) < TOL_STRICT
    assert abs(adj[3] - 0.20) < TOL_STRICT

    x_high = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    x_low = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    a12, mag, p_val = vargha_delaney_a12(x_high, x_low)
    assert abs(a12 - 1.0) < TOL_STRICT
    assert mag == "large"
    assert p_val < EXPECTED_P_CUTOFF

    a12_tie, mag_tie, _ = vargha_delaney_a12(x_high, x_high)
    assert abs(a12_tie - 0.5) < TOL_STRICT
    assert mag_tie == "negligible"
