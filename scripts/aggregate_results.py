# Copyright (c) 2026 JAMS Authors.
"""Exp 4: Aggregate raw per-seed outputs into CSV/Markdown tables, figures, and statistics."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from jams.data import build_pool, load_cifar10_test_tensors, load_split, select_stratified_subset
from jams.features import load_pool_features
from jams.figures import generate_figures_and_report
from jams.metrics import cluster_pooled_faults, compare_against_jams

LOGGER = logging.getLogger(__name__)

PRIMARY_METRICS: tuple[str, ...] = ("E_valid", "F_valid", "S_valid")
HDBSCAN_SIZES: tuple[int, ...] = (3, 5, 10)
DEFAULT_MCS = 5
ABLATION_SELECTORS: tuple[str, ...] = ("M8", "A1", "A2", "A3", "A4")


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Aggregate raw JAMS results into summary tables.")
    parser.add_argument("--results-dir", type=Path, required=True, help="Root results directory.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Summary output directory.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=Path("artifacts"),
        help="Artifacts directory containing splits and cached features.",
    )
    parser.add_argument(
        "--no-figures",
        action="store_true",
        help="Skip optional matplotlib figure generation.",
    )
    return parser.parse_args()


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a plain GitHub-flavored Markdown table."""
    if df.empty:
        return "_No rows available._\n"
    headers = [str(col) for col in df.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in df.itertuples(index=False):
        cells = ["" if pd.isna(val) else str(val) for val in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _save_table(df: pd.DataFrame, output_dir: Path, stem: str) -> None:
    """Write a summary table in both ``.csv`` and ``.md`` formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / f"{stem}.csv", index=False)
    (output_dir / f"{stem}.md").write_text(_df_to_markdown(df), encoding="utf-8")


def _sample_std(values: pd.Series) -> float:
    """Return sample standard deviation (``ddof=1`` when ``n > 1``, else ``0.0``)."""
    clean = values.dropna().to_numpy(dtype=np.float64)
    if clean.size <= 1:
        return 0.0
    return float(np.std(clean, ddof=1))


def _fmt_mean_std(values: pd.Series, decimals: int = 2) -> str:
    """Format a numeric series as ``mean ± std`` using sample standard deviation."""
    clean = values.dropna().to_numpy(dtype=np.float64)
    if clean.size == 0:
        return "NaN"
    mean = float(np.mean(clean))
    std = float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0
    return f"{mean:.{decimals}f} ± {std:.{decimals}f}"


def _load_embedding_lookup(
    artifacts_dir: Path,
    *,
    smoke_present: bool,
) -> tuple[dict[int, np.ndarray], float]:
    """Load mapping from CIFAR-10 ``source_idx`` to 32-d embedding and ``m_x``."""
    split = load_split(artifacts_dir / "splits" / "cifar10_split.json")
    feat_dir = artifacts_dir / "features"
    smoke_feat_dir = artifacts_dir / "smoke" / "features"

    if (feat_dir / "features_meta.json").exists():
        eval_feats = load_pool_features(feat_dir, "eval_pool")
        val_feats = load_pool_features(feat_dir, "val_pool")
        lookup = {
            int(idx): vec
            for idx, vec in zip(split["eval_indices"], eval_feats.embeddings, strict=True)
        }
        lookup.update(
            {
                int(idx): vec
                for idx, vec in zip(split["val_indices"], val_feats.embeddings, strict=True)
            }
        )
        return lookup, eval_feats.median_dist

    if smoke_present and (smoke_feat_dir / "features_meta.json").exists():
        eval_feats = load_pool_features(smoke_feat_dir, "eval_pool")
        all_images, all_labels = load_cifar10_test_tensors(artifacts_dir / "data")
        full_eval = build_pool(all_images, all_labels, split["eval_indices"], name="eval_pool")
        sub_eval = select_stratified_subset(full_eval, int(eval_feats.embeddings.shape[0]), seed=42)
        lookup = {
            int(idx): vec for idx, vec in zip(sub_eval.indices, eval_feats.embeddings, strict=True)
        }
        return lookup, eval_feats.median_dist

    msg = f"No cached feature bundle found under {feat_dir} or {smoke_feat_dir}."
    raise FileNotFoundError(msg)


def _discover_runs(results_dir: Path) -> list[dict[str, Any]]:
    """Discover all raw run directories containing ``metrics.json`` and ``tests.csv``."""
    runs: list[dict[str, Any]] = []
    for metrics_path in sorted(results_dir.glob("*/*/*/*/seed_*/metrics.json")):
        run_dir = metrics_path.parent
        tests_path = run_dir / "tests.csv"
        if not tests_path.exists():
            continue
        experiment = run_dir.parent.parent.parent.parent.name
        if experiment in {"summary", "human_validation"}:
            continue
        budget_tag = run_dir.parent.parent.name
        runs.append(
            {
                "experiment": experiment,
                "mut": run_dir.parent.parent.parent.name,
                "budget_tag": budget_tag,
                "budget": int(budget_tag[1:]) if budget_tag.startswith("B") else -1,
                "selector": run_dir.parent.name,
                "seed": int(run_dir.name.removeprefix("seed_")),
                "tests_path": tests_path,
                "metrics": json.loads(metrics_path.read_text(encoding="utf-8")),
            }
        )
    return runs


def _build_clustering_runs(runs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expand ``runs`` with Exp 1 ``M8`` reference entries for each ``exp2_ablations`` slice."""
    expanded = list(runs)
    m8_index: dict[tuple[str, str, int], dict[str, Any]] = {
        (run["mut"], run["budget_tag"], run["seed"]): run
        for run in runs
        if run["experiment"] == "exp1_main" and run["selector"] == "M8"
    }
    ablation_slices = {
        (run["mut"], run["budget_tag"], run["seed"])
        for run in runs
        if run["experiment"] == "exp2_ablations"
    }
    for slice_key in sorted(ablation_slices):
        m8_run = m8_index.get(slice_key)
        if m8_run is not None:
            ref_run = dict(m8_run)
            ref_run["experiment"] = "exp2_ablations"
            expanded.append(ref_run)
    return expanded


def _cluster_single_group(
    group_key: tuple[str, str, str, int],
    group_runs: list[dict[str, Any]],
    embedding_lookup: dict[int, np.ndarray],
    median_dist: float,
) -> tuple[dict[tuple[str, str, str, int, str, int], dict[str, int]], list[dict[str, Any]]]:
    """Compute HDBSCAN cluster hits for one ``(experiment, mut, budget_tag, seed)`` group."""
    e_by_sel: dict[str, pd.DataFrame] = {}
    ev_by_sel: dict[str, pd.DataFrame] = {}
    for run in group_runs:
        df = pd.read_csv(run["tests_path"])
        e_by_sel[run["selector"]] = df[df["error_revealing"] == 1]
        ev_by_sel[run["selector"]] = df[df["error_revealing_valid"] == 1]

    group_f: dict[tuple[str, str, str, int, str, int], dict[str, int]] = {}
    sens_rows: list[dict[str, Any]] = []
    for mcs in HDBSCAN_SIZES:
        res_e = cluster_pooled_faults(e_by_sel, embedding_lookup, median_dist, min_cluster_size=mcs)
        res_ev = cluster_pooled_faults(
            ev_by_sel, embedding_lookup, median_dist, min_cluster_size=mcs
        )
        for run in group_runs:
            sel = run["selector"]
            group_f[(group_key[0], group_key[1], group_key[2], group_key[3], sel, mcs)] = {
                "F": res_e[0][sel],
                "F_valid": res_ev[0][sel],
            }
            sens_rows.append(
                {
                    "group": group_key[0],
                    "mut": group_key[1],
                    "budget_tag": group_key[2],
                    "seed": group_key[3],
                    "selector": sel,
                    "min_cluster_size": mcs,
                    "F": res_e[0][sel],
                    "F_valid": res_ev[0][sel],
                    "noise_fraction_E": res_e[1],
                    "noise_fraction_E_valid": res_ev[1],
                    "total_clusters_E": res_e[2],
                    "total_clusters_E_valid": res_ev[2],
                }
            )
    return group_f, sens_rows


def _compute_hdbscan_for_groups(
    expanded_runs: list[dict[str, Any]],
    embedding_lookup: dict[int, np.ndarray],
    median_dist: float,
) -> tuple[dict[tuple[str, str, str, int, str, int], dict[str, int]], list[dict[str, Any]]]:
    """Compute HDBSCAN ``F`` and ``F_valid`` independently per experiment across ``{3, 5, 10}``."""
    grouped: dict[tuple[str, str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for run in expanded_runs:
        grouped[(run["experiment"], run["mut"], run["budget_tag"], run["seed"])].append(run)

    per_run_f: dict[tuple[str, str, str, int, str, int], dict[str, int]] = {}
    sensitivity_rows: list[dict[str, Any]] = []
    for group_key, group_runs in sorted(grouped.items()):
        group_f, sens_rows = _cluster_single_group(
            group_key, group_runs, embedding_lookup, median_dist
        )
        per_run_f.update(group_f)
        sensitivity_rows.extend(sens_rows)
    return per_run_f, sensitivity_rows


def _build_master_frame(
    expanded_runs: list[dict[str, Any]],
    per_run_f: dict[tuple[str, str, str, int, str, int], dict[str, int]],
) -> pd.DataFrame:
    """Flatten all per-seed run metrics + default HDBSCAN counts into one DataFrame."""
    records: list[dict[str, Any]] = []
    for run in expanded_runs:
        m = run["metrics"]
        f_info = per_run_f.get(
            (
                run["experiment"],
                run["mut"],
                run["budget_tag"],
                run["seed"],
                run["selector"],
                DEFAULT_MCS,
            ),
            {"F": 0, "F_valid": 0},
        )
        bands = m.get("severity_bands", {})
        rec: dict[str, Any] = {
            "experiment": run["experiment"],
            "mut": run["mut"],
            "budget_tag": run["budget_tag"],
            "budget": run["budget"],
            "selector": run["selector"],
            "seed": run["seed"],
            "B_actual": m["B_actual"],
            "V": m["V"],
            "E": m["E"],
            "E_valid": m["E_valid"],
            "S": m["S"],
            "S_valid": m["S_valid"],
            "F": f_info["F"],
            "F_valid": f_info["F_valid"],
            "Valid": m["Valid"],
            "median_s_E": m["median_s_E"],
            "median_s_E_valid": m["median_s_E_valid"],
            "T_sel_s": m["T_sel_s"],
            "T_query_s": m["T_query_s"],
            "T_total_s": m["T_total_s"],
            "l_ms": m["l_ms"],
            "B_eff": m["B_eff"],
            "hit_query_cap": m.get("hit_query_cap", False),
        }
        for band_name in ("low", "medium", "high"):
            b_data = bands.get(band_name, {"N": 0, "E_valid": 0, "rate": 0.0})
            n_band = int(b_data["N"])
            rec[f"{band_name}_N"] = n_band
            rec[f"{band_name}_E_valid"] = b_data["E_valid"]
            rec[f"{band_name}_rate"] = float(b_data["rate"]) if n_band > 0 else float("nan")
        records.append(rec)
    return pd.DataFrame(records)


def _write_main_tables(master: pd.DataFrame, output_dir: Path) -> None:
    """Write ``main_table_{mut}.csv/.md`` for each evaluated MUT."""
    main_df = master[master["experiment"].isin(["exp1_main", "smoke"])]
    for mut, mut_df in main_df.groupby("mut", sort=True):
        rows = [
            {
                "budget": budget_tag,
                "selector": selector,
                "V": _fmt_mean_std(sub["V"]),
                "E": _fmt_mean_std(sub["E"]),
                "E_valid": _fmt_mean_std(sub["E_valid"]),
                "S": _fmt_mean_std(sub["S"]),
                "S_valid": _fmt_mean_std(sub["S_valid"]),
                "F": _fmt_mean_std(sub["F"]),
                "F_valid": _fmt_mean_std(sub["F_valid"]),
                "Valid": _fmt_mean_std(sub["Valid"], decimals=4),
                "median_s_E_valid": _fmt_mean_std(sub["median_s_E_valid"], decimals=3),
                "T_sel_s": _fmt_mean_std(sub["T_sel_s"], decimals=3),
                "l_ms": _fmt_mean_std(sub["l_ms"], decimals=3),
                "B_eff": _fmt_mean_std(sub["B_eff"], decimals=1),
            }
            for (budget_tag, selector), sub in mut_df.groupby(["budget_tag", "selector"], sort=True)
        ]
        _save_table(pd.DataFrame(rows), output_dir, f"main_table_{mut}")


def _write_stats_vs_jams(master: pd.DataFrame, output_dir: Path) -> None:
    """Write ``stats_vs_jams.csv/.md`` comparing M8 against baselines within each experiment."""
    rows: list[dict[str, Any]] = []
    for (exp_name, mut, budget_tag), group in master.groupby(
        ["experiment", "mut", "budget_tag"], sort=True
    ):
        jams_sub = group[group["selector"] == "M8"]
        if jams_sub.empty:
            continue
        for metric_name in PRIMARY_METRICS:
            jams_vals = jams_sub[metric_name].to_numpy(dtype=np.float64)
            others = {
                str(sel): sel_df[metric_name].to_numpy(dtype=np.float64)
                for sel, sel_df in group.groupby("selector", sort=True)
                if sel != "M8"
            }
            if not others:
                continue
            rows.extend(
                {
                    "experiment": exp_name,
                    "mut": mut,
                    "budget_tag": budget_tag,
                    "metric": metric_name,
                    "other_selector": comp["other_selector"],
                    "jams_mean": comp["jams_mean"],
                    "other_mean": comp["other_mean"],
                    "p_raw": round(float(comp["p_raw"]), 6),
                    "p_adj": round(float(comp["p_adj"]), 6),
                    "a12": comp["a12"],
                    "a12_magnitude": comp["a12_magnitude"],
                }
                for comp in compare_against_jams(jams_vals, others)
            )
    _save_table(pd.DataFrame(rows), output_dir, "stats_vs_jams")


def _write_budget_sweep(master: pd.DataFrame, output_dir: Path) -> None:
    """Write ``budget_sweep.csv/.md`` across budgets."""
    sweep_df = master[master["experiment"].isin(["exp1_main", "smoke"])]
    rows = [
        {
            "mut": mut,
            "budget": budget,
            "selector": selector,
            "E_valid_mean": round(float(sub["E_valid"].mean()), 3),
            "E_valid_std": round(_sample_std(sub["E_valid"]), 3),
            "F_valid_mean": round(float(sub["F_valid"].mean()), 3),
            "S_valid_mean": round(float(sub["S_valid"].mean()), 3),
        }
        for (mut, budget, selector), sub in sweep_df.groupby(
            ["mut", "budget", "selector"], sort=True
        )
    ]
    _save_table(pd.DataFrame(rows), output_dir, "budget_sweep")


def _mean_band_rate(series: pd.Series) -> float:
    """Compute mean severity-band rate across seeds with ``N > 0``, else ``NaN``."""
    clean = series.dropna()
    if clean.empty:
        return float("nan")
    return round(float(clean.mean()), 4)


def _write_severity_bands(master: pd.DataFrame, output_dir: Path) -> None:
    """Write ``severity_bands.csv/.md`` (reporting ``NaN`` when a band has ``N == 0``)."""
    sub_df = master[master["experiment"].isin(["exp1_main", "smoke"])]
    rows = [
        {
            "mut": mut,
            "budget": budget_tag,
            "selector": selector,
            "low_N": round(float(grp["low_N"].mean()), 2),
            "low_rate": _mean_band_rate(grp["low_rate"]),
            "medium_N": round(float(grp["medium_N"].mean()), 2),
            "medium_rate": _mean_band_rate(grp["medium_rate"]),
            "high_N": round(float(grp["high_N"].mean()), 2),
            "high_rate": _mean_band_rate(grp["high_rate"]),
        }
        for (mut, budget_tag, selector), grp in sub_df.groupby(
            ["mut", "budget_tag", "selector"], sort=True
        )
    ]
    _save_table(pd.DataFrame(rows), output_dir, "severity_bands")


def _write_ablations(master: pd.DataFrame, output_dir: Path) -> None:
    """Write ``ablations.csv/.md`` strictly for Exp 2 (or smoke) ablation slices."""
    exp2_df = master[master["experiment"] == "exp2_ablations"]
    abl_df = (
        exp2_df
        if not exp2_df.empty
        else master[
            (master["experiment"] == "smoke") & (master["selector"].isin(ABLATION_SELECTORS))
        ]
    )
    rows = [
        {
            "mut": mut,
            "budget": budget_tag,
            "selector": selector,
            "E_valid": _fmt_mean_std(grp["E_valid"]),
            "F_valid": _fmt_mean_std(grp["F_valid"]),
            "S_valid": _fmt_mean_std(grp["S_valid"]),
            "Valid": _fmt_mean_std(grp["Valid"], decimals=4),
        }
        for (mut, budget_tag, selector), grp in abl_df.groupby(
            ["mut", "budget_tag", "selector"], sort=True
        )
    ]
    _save_table(pd.DataFrame(rows), output_dir, "ablations")


def _write_time_budget(master: pd.DataFrame, output_dir: Path) -> None:
    """Write ``time_budget.csv/.md`` for Exp 3."""
    tb_df = master[master["experiment"] == "exp3_time_budget"]
    rows = [
        {
            "mut": mut,
            "selector": selector,
            "B_actual": _fmt_mean_std(grp["B_actual"], decimals=1),
            "E_valid": _fmt_mean_std(grp["E_valid"]),
            "F_valid": _fmt_mean_std(grp["F_valid"]),
            "S_valid": _fmt_mean_std(grp["S_valid"]),
            "T_sel_s": _fmt_mean_std(grp["T_sel_s"], decimals=3),
            "T_query_s": _fmt_mean_std(grp["T_query_s"], decimals=3),
        }
        for (mut, selector), grp in tb_df.groupby(["mut", "selector"], sort=True)
    ]
    _save_table(pd.DataFrame(rows), output_dir, "time_budget")


def _write_hdbscan_sensitivity(sensitivity_rows: list[dict[str, Any]], output_dir: Path) -> None:
    """Write ``hdbscan_sensitivity.csv/.md`` across ``min_cluster_size in {3, 5, 10}``."""
    sens_df = pd.DataFrame(sensitivity_rows)
    if sens_df.empty:
        _save_table(sens_df, output_dir, "hdbscan_sensitivity")
        return
    rows = [
        {
            "group": group_name,
            "mut": mut,
            "budget": budget_tag,
            "min_cluster_size": mcs,
            "selector": selector,
            "F_mean": round(float(grp["F"].mean()), 3),
            "F_valid_mean": round(float(grp["F_valid"].mean()), 3),
            "noise_fraction_E_valid": round(float(grp["noise_fraction_E_valid"].mean()), 4),
        }
        for (group_name, mut, budget_tag, mcs, selector), grp in sens_df.groupby(
            ["group", "mut", "budget_tag", "min_cluster_size", "selector"], sort=True
        )
    ]
    out_df = pd.DataFrame(rows)
    out_df["rank_F_valid"] = out_df.groupby(["group", "mut", "budget", "min_cluster_size"])[
        "F_valid_mean"
    ].rank(ascending=False, method="min")
    _save_table(out_df, output_dir, "hdbscan_sensitivity")


def main() -> int:
    """Aggregate all raw run outputs into summary CSV/Markdown tables, figures, and report."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    runs = _discover_runs(args.results_dir)
    if not runs:
        LOGGER.warning("No raw runs found under %s", args.results_dir)
        return 0

    raw_counts = dict(Counter(run["experiment"] for run in runs))
    expanded_runs = _build_clustering_runs(runs)
    smoke_present = any(r["experiment"] == "smoke" for r in runs)
    embedding_lookup, median_dist = _load_embedding_lookup(
        args.artifacts_dir, smoke_present=smoke_present
    )
    per_run_f, sensitivity_rows = _compute_hdbscan_for_groups(
        expanded_runs, embedding_lookup, median_dist
    )
    master = _build_master_frame(expanded_runs, per_run_f)

    _write_main_tables(master, args.output_dir)
    _write_stats_vs_jams(master, args.output_dir)
    _write_budget_sweep(master, args.output_dir)
    _write_severity_bands(master, args.output_dir)
    _write_ablations(master, args.output_dir)
    _write_time_budget(master, args.output_dir)
    _write_hdbscan_sensitivity(sensitivity_rows, args.output_dir)

    if args.no_figures:
        report_lines = [
            "# JAMS Aggregated Summary Report",
            "",
            f"- Total raw runs aggregated: `{len(runs)}`",
            f"- Experiments: `{sorted(raw_counts.keys())}`",
            f"- MUTs: `{sorted(master['mut'].unique().tolist())}`",
            f"- Selectors: `{sorted(master['selector'].unique().tolist())}`",
            "",
            "All tables were regenerated strictly from raw per-seed files.",
        ]
        (args.output_dir / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    else:
        generate_figures_and_report(
            args.output_dir,
            args.artifacts_dir / "assets_report.json",
            run_counts=raw_counts,
        )
    LOGGER.info("Wrote summary outputs to %s", args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
