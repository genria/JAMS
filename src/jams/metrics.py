# Copyright (c) 2026 JAMS Authors.
"""Per-run metrics, HDBSCAN distinct fault clustering, and statistical tests."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.cluster import HDBSCAN

from jams.transforms import TRANSFORM_TO_IDX

if TYPE_CHECKING:
    import pandas as pd

SEVERITY_BANDS: tuple[tuple[str, float, float, bool], ...] = (
    ("low", 0.0, 0.33, False),
    ("medium", 0.33, 0.67, False),
    ("high", 0.67, 1.0, True),
)

A12_NEGLIGIBLE = 0.06
A12_SMALL = 0.14
A12_MEDIUM = 0.21


@dataclass(frozen=True)
class RunTimingStats:
    """Timing and diagnostic counters recorded alongside per-test outcomes."""

    t_sel_s: float
    t_query_s: float
    cap_relax_count: int = 0
    fallback_count: int = 0
    hit_query_cap: bool = False


def _distinct_signatures(df: pd.DataFrame) -> int:
    """Count distinct ``(true_label, followup_pred, tau)`` tuples in ``df``."""
    if df.empty:
        return 0
    return int(df[["true_label", "followup_pred", "tau"]].drop_duplicates().shape[0])


def _safe_median(series: pd.Series) -> float | None:
    """Return float median of a non-empty series, else ``None``."""
    if series.empty:
        return None
    val = float(series.median())
    return None if math.isnan(val) else round(val, 6)


def compute_severity_band_metrics(df: pd.DataFrame) -> dict[str, dict[str, float | int]]:
    """Compute test counts, valid fault counts, and valid fault rates per severity band.

    Args:
        df: Per-test DataFrame from ``tests.csv``.

    Returns:
        Dictionary keyed by ``'low'``, ``'medium'``, ``'high'``.

    """
    result: dict[str, dict[str, float | int]] = {}
    s_vals = (
        df["s_bar"].to_numpy(dtype=np.float64) if not df.empty else np.array([], dtype=np.float64)
    )
    ev_vals = (
        df["error_revealing_valid"].to_numpy(dtype=np.int64)
        if not df.empty
        else np.array([], dtype=np.int64)
    )
    for band_name, low, high, include_high in SEVERITY_BANDS:
        mask = (s_vals >= low) & (s_vals <= high if include_high else s_vals < high)
        n_band = int(np.sum(mask))
        ev_band = int(np.sum(ev_vals[mask])) if n_band > 0 else 0
        rate = float(ev_band / n_band) if n_band > 0 else 0.0
        result[band_name] = {"N": n_band, "E_valid": ev_band, "rate": round(rate, 6)}
    return result


def compute_run_metrics(tests_df: pd.DataFrame, timing: RunTimingStats) -> dict[str, Any]:
    """Compute all scalar per-run metrics from a ``tests.csv`` DataFrame.

    Args:
        tests_df: DataFrame with all per-test columns.
        timing: Wall-clock timing and selector diagnostic counters.

    Returns:
        Dictionary suitable for writing to ``metrics.json``.

    """
    b_actual = len(tests_df)
    e_df = tests_df[tests_df["error_revealing"] == 1] if b_actual > 0 else tests_df
    ev_df = tests_df[tests_df["error_revealing_valid"] == 1] if b_actual > 0 else tests_df

    l_s = (timing.t_query_s / b_actual) if b_actual > 0 else 0.0
    b_eff = (b_actual + timing.t_sel_s / l_s) if l_s > 0.0 else float(b_actual)

    return {
        "B_actual": b_actual,
        "V": int(tests_df["violation"].sum()) if b_actual > 0 else 0,
        "E": len(e_df),
        "Valid": round(float(tests_df["valid"].mean()) if b_actual > 0 else 0.0, 6),
        "E_valid": len(ev_df),
        "S": _distinct_signatures(e_df),
        "S_valid": _distinct_signatures(ev_df),
        "median_s_E": _safe_median(e_df["s_bar"]) if not e_df.empty else None,
        "median_s_E_valid": _safe_median(ev_df["s_bar"]) if not ev_df.empty else None,
        "T_sel_s": round(float(timing.t_sel_s), 6),
        "T_query_s": round(float(timing.t_query_s), 6),
        "T_total_s": round(float(timing.t_sel_s + timing.t_query_s), 6),
        "l_ms": round(float(l_s * 1000.0), 6),
        "B_eff": round(float(b_eff), 4),
        "cap_relax_count": int(timing.cap_relax_count),
        "fallback_count": int(timing.fallback_count),
        "hit_query_cap": bool(timing.hit_query_cap),
        "severity_bands": compute_severity_band_metrics(tests_df),
    }


def compute_triple_distance_matrix(
    embeddings: np.ndarray,
    tau_indices: np.ndarray,
    s_bars: np.ndarray,
    median_dist: float,
) -> np.ndarray:
    """Compute pairwise joint triple distance matrix ``d(q, q')``.

    Args:
        embeddings: Float32/64 array of shape ``(N, D)``.
        tau_indices: Int64 array of transformation indices of shape ``(N,)``.
        s_bars: Float32/64 array of normalized severities of shape ``(N,)``.
        median_dist: Validation-pool median pairwise embedding distance ``m_x``.

    Returns:
        Symmetric float64 distance matrix of shape ``(N, N)`` with zero diagonal.

    """
    n_items = int(embeddings.shape[0])
    if n_items == 0:
        return np.zeros((0, 0), dtype=np.float64)

    emb64 = embeddings.astype(np.float64)
    sq_norms = np.sum(emb64 * emb64, axis=1, keepdims=True)
    sq_dists = np.maximum(sq_norms + sq_norms.T - 2.0 * (emb64 @ emb64.T), 0.0)
    emb_dist = np.sqrt(sq_dists) / max(float(median_dist), 1e-12)
    tau_dist = (tau_indices[:, None] != tau_indices[None, :]).astype(np.float64)
    s_dist = np.abs(s_bars[:, None].astype(np.float64) - s_bars[None, :].astype(np.float64))
    dist = (emb_dist + tau_dist + s_dist) / 3.0
    np.fill_diagonal(dist, 0.0)
    return 0.5 * (dist + dist.T)


def _collect_pooled_points(
    faults_by_selector: dict[str, pd.DataFrame],
    embedding_lookup: dict[int, np.ndarray],
) -> tuple[list[str], list[np.ndarray], list[int], list[float]]:
    """Flatten fault rows across all selectors into parallel lists."""
    owners: list[str] = []
    embs: list[np.ndarray] = []
    taus: list[int] = []
    s_bars: list[float] = []
    for sel_name, df in faults_by_selector.items():
        if df.empty:
            continue
        for row in df.itertuples(index=False):
            owners.append(sel_name)
            embs.append(embedding_lookup[int(row.source_idx)])
            taus.append(TRANSFORM_TO_IDX[str(row.tau)])
            s_bars.append(float(row.s_bar))
    return owners, embs, taus, s_bars


def _count_hits_per_selector(
    owners: list[str],
    labels: np.ndarray,
    selector_names: list[str],
) -> dict[str, int]:
    """Count distinct non-noise HDBSCAN cluster IDs hit per selector."""
    hit_sets: dict[str, set[int]] = {name: set() for name in selector_names}
    for owner, cluster_id in zip(owners, labels, strict=True):
        if int(cluster_id) >= 0:
            hit_sets[owner].add(int(cluster_id))
    return {name: len(c_set) for name, c_set in hit_sets.items()}


def cluster_pooled_faults(
    faults_by_selector: dict[str, pd.DataFrame],
    embedding_lookup: dict[int, np.ndarray],
    median_dist: float,
    min_cluster_size: int = 5,
) -> tuple[dict[str, int], float, int]:
    """Pool faults across selectors, cluster with HDBSCAN, and count hit clusters.

    Noise points (``label == -1``) are excluded when counting clusters.

    Args:
        faults_by_selector: Mapping from selector name to fault rows DataFrame
            (filtered to ``error_revealing == 1`` or ``error_revealing_valid == 1``).
        embedding_lookup: Mapping from original ``source_idx`` to 32-d embedding vector.
        median_dist: Validation-pool ``m_x``.
        min_cluster_size: HDBSCAN ``min_cluster_size`` parameter.

    Returns:
        Tuple of ``(selector_cluster_counts, noise_fraction, total_clusters)``.

    """
    owners, embs, taus, s_bars = _collect_pooled_points(faults_by_selector, embedding_lookup)
    if len(owners) < min_cluster_size:
        return dict.fromkeys(faults_by_selector, 0), (1.0 if owners else 0.0), 0

    dist_matrix = compute_triple_distance_matrix(
        np.stack(embs, axis=0),
        np.asarray(taus, dtype=np.int64),
        np.asarray(s_bars, dtype=np.float64),
        median_dist,
    )
    labels = HDBSCAN(
        metric="precomputed", min_cluster_size=min_cluster_size, copy=True
    ).fit_predict(dist_matrix)
    non_noise = labels[labels >= 0]
    total_clusters = int(np.unique(non_noise).size) if non_noise.size > 0 else 0
    counts = _count_hits_per_selector(owners, labels, list(faults_by_selector.keys()))
    return counts, round(float(np.mean(labels == -1)), 6), total_clusters


def a12_magnitude(a12: float) -> str:
    """Map Vargha-Delaney ``A12`` value to its symmetric magnitude label."""
    delta = abs(a12 - 0.5)
    if delta < A12_NEGLIGIBLE:
        return "negligible"
    if delta < A12_SMALL:
        return "small"
    if delta < A12_MEDIUM:
        return "medium"
    return "large"


def vargha_delaney_a12(x_jams: np.ndarray, x_other: np.ndarray) -> tuple[float, str, float]:
    """Compute two-sided Mann-Whitney U p-value and Vargha-Delaney ``A12`` effect size.

    Args:
        x_jams: 1D array of JAMS per-seed metric values.
        x_other: 1D array of baseline per-seed metric values.

    Returns:
        Tuple of ``(a12, magnitude_label, p_value)``.

    """
    arr_j = np.asarray(x_jams, dtype=np.float64)
    arr_o = np.asarray(x_other, dtype=np.float64)
    u_stat, p_val = mannwhitneyu(arr_j, arr_o, alternative="two-sided")
    a12 = float(u_stat) / float(arr_j.size * arr_o.size)
    return round(a12, 6), a12_magnitude(a12), float(p_val)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni adjustment to a family of p-values.

    Args:
        p_values: Raw p-values in arbitrary order.

    Returns:
        Adjusted p-values in the exact same order, clipped to ``[0.0, 1.0]``.

    """
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda item: item[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank_idx, (orig_idx, p_raw) in enumerate(indexed):
        factor = m - rank_idx
        val = min(1.0, p_raw * factor)
        running_max = max(running_max, val)
        adjusted[orig_idx] = running_max
    return adjusted


def compare_against_jams(
    jams_values: np.ndarray,
    other_values: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    """Run Mann-Whitney U, Holm-Bonferroni, and ``A12`` comparing JAMS vs. each baseline.

    Args:
        jams_values: Per-seed metric values for JAMS (M8).
        other_values: Mapping from baseline selector name to per-seed values.

    Returns:
        List of comparison dictionaries ordered by baseline name.

    """
    rows: list[dict[str, Any]] = []
    raw_ps: list[float] = []
    for name, vals in other_values.items():
        a12, mag, p_raw = vargha_delaney_a12(jams_values, vals)
        raw_ps.append(p_raw)
        rows.append(
            {
                "other_selector": name,
                "jams_mean": round(float(np.mean(jams_values)), 4),
                "other_mean": round(float(np.mean(vals)), 4),
                "p_raw": p_raw,
                "a12": a12,
                "a12_magnitude": mag,
            }
        )
    adj_ps = holm_bonferroni(raw_ps)
    for row, p_adj in zip(rows, adj_ps, strict=True):
        row["p_adj"] = p_adj
    return rows
