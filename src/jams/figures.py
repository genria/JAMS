# Copyright (c) 2026 JAMS Authors.
"""Summary matplotlib figures and enriched Markdown report generation."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes

LOGGER = logging.getLogger(__name__)

SWEEP_MUTS: tuple[str, ...] = ("resnet56", "vit_s16", "vit_l16")
ABLATION_SELECTORS: tuple[str, ...] = ("M8", "A1", "A2", "A3", "A4")
TIME_SELECTORS: tuple[str, ...] = ("M1", "M2", "M3", "M4", "M5", "M6", "M7", "M8")

SELECTOR_COLORS: dict[str, str] = {
    "M1": "#7f7f7f",
    "M2": "#bcbd22",
    "M3": "#1f77b4",
    "M4": "#17becf",
    "M3_high": "#aec7e8",
    "M4_high": "#9edae5",
    "M5": "#8c564b",
    "M6": "#ff7f0e",
    "M7": "#9467bd",
    "M8": "#d62728",
    "A1": "#2ca02c",
    "A2": "#ff9896",
    "A3": "#c5b0d5",
    "A4": "#c49c94",
}
EXP1_SELECTORS: tuple[str, ...] = tuple(sel for sel in SELECTOR_COLORS if not sel.startswith("A"))

SEVERITY_BANDS: tuple[tuple[str, str, str], ...] = (
    ("low_rate", "Low [0, 0.33)", "#66c2a5"),
    ("medium_rate", "Medium [0.33, 0.67)", "#fc8d62"),
    ("high_rate", "High [0.67, 1.0]", "#8da0cb"),
)
BAR_METRICS: tuple[tuple[str, str], ...] = (
    ("E_valid", "Valid Faults (E_valid)"),
    ("S_valid", "Distinct Signatures (S_valid)"),
)
HDBSCAN_SIZES: tuple[tuple[int, str], ...] = (
    (3, "#4c72b0"),
    (5, "#dd8452"),
    (10, "#55a868"),
)

DPI = 180
BAR_WIDTH = 0.26
MEAN_STD_PARTS = 2
HIGHLIGHT_BUDGET = 2000


def _parse_mean_std(text: str) -> tuple[float, float]:
    """Parse a formatted ``mean ± std`` cell into ``(mean, std)`` floats."""
    parts = str(text).split("±")
    if len(parts) == MEAN_STD_PARTS:
        return float(parts[0].strip()), float(parts[1].strip())
    return float(parts[0].strip()), 0.0


def _draw_sweep_panel(ax: Axes, sub: pd.DataFrame, metric_col: str, mut: str) -> None:
    """Draw budget-sweep lines for all Exp 1 selectors on one MUT panel."""
    for sel in EXP1_SELECTORS:
        sel_df = sub[sub["selector"] == sel].sort_values("budget")
        if sel_df.empty:
            continue
        is_jams = sel == "M8"
        ax.plot(
            sel_df["budget"].to_numpy(),
            sel_df[metric_col].to_numpy(),
            marker="o" if is_jams else "s",
            linewidth=2.6 if is_jams else 1.5,
            markersize=6 if is_jams else 4,
            linestyle="--" if sel.endswith("_high") else "-",
            color=SELECTOR_COLORS.get(sel, "#333333"),
            label=sel,
            zorder=5 if is_jams else 3,
        )
    ax.set_title(mut, fontsize=11, fontweight="bold")
    ax.set_xlabel("Follow-up Query Budget (B)")
    ax.grid(visible=True, linestyle=":", alpha=0.5)


def _plot_budget_sweep_metric(
    sweep_df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> bool:
    """Plot budget-sweep curves across available sweep MUTs."""
    muts = [m for m in SWEEP_MUTS if not sweep_df[sweep_df["mut"] == m].empty]
    if not muts:
        return False
    fig, axes_raw = plt.subplots(1, len(muts), figsize=(5 * len(muts), 4.6))
    axes = [axes_raw] if len(muts) == 1 else list(axes_raw)
    for ax, mut in zip(axes, muts, strict=True):
        _draw_sweep_panel(ax, sweep_df[sweep_df["mut"] == mut], metric_col, mut)
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return True


def _draw_severity_panel(ax: Axes, indexed: pd.DataFrame, mut: str, x_pos: np.ndarray) -> None:
    """Draw grouped Low/Medium/High valid fault rate bars for one MUT."""
    for idx_b, (col, label, color) in enumerate(SEVERITY_BANDS):
        vals = [
            0.0
            if (sel not in indexed.index or pd.isna(indexed.loc[sel, col]))
            else float(indexed.loc[sel, col])
            for sel in EXP1_SELECTORS
        ]
        ax.bar(x_pos + (idx_b - 1) * BAR_WIDTH, vals, width=BAR_WIDTH, label=label, color=color)
    ax.set_title(f"{mut} (B=2000)", fontsize=11, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(EXP1_SELECTORS, rotation=45, ha="right", fontsize=8)
    ax.grid(visible=True, axis="y", linestyle=":", alpha=0.5)


def _plot_severity_bands(sev_df: pd.DataFrame, out_path: Path) -> bool:
    """Plot Low/Medium/High severity-band valid fault rates at ``B2000``."""
    muts = [
        m
        for m in SWEEP_MUTS
        if not sev_df[(sev_df["mut"] == m) & (sev_df["budget"] == "B2000")].empty
    ]
    if not muts:
        return False
    fig, axes_raw = plt.subplots(1, len(muts), figsize=(5.3 * len(muts), 4.8), sharey=True)
    axes = [axes_raw] if len(muts) == 1 else list(axes_raw)
    x_pos = np.arange(len(EXP1_SELECTORS))

    for ax, mut in zip(axes, muts, strict=True):
        indexed = sev_df[(sev_df["mut"] == mut) & (sev_df["budget"] == "B2000")].set_index(
            "selector"
        )
        _draw_severity_panel(ax, indexed, mut, x_pos)
    axes[0].set_ylabel("Valid Fault Rate (E_valid / N_band)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle(
        "Severity-Band Valid Fault Rates Across Selectors (B=2000)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return True


def _draw_metric_bar_panel(
    ax: Axes,
    indexed: pd.DataFrame,
    selectors: tuple[str, ...],
    metric: str,
    title: str,
) -> None:
    """Draw a single mean ± std bar chart panel for ``selectors``."""
    x_pos = np.arange(len(selectors))
    means, stds = zip(
        *[
            _parse_mean_std(indexed.loc[sel, metric]) if sel in indexed.index else (0.0, 0.0)
            for sel in selectors
        ],
        strict=True,
    )
    colors = [SELECTOR_COLORS.get(sel, "#555555") for sel in selectors]
    ax.bar(x_pos, means, yerr=stds, capsize=3, color=colors, edgecolor="#222222", alpha=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(selectors)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.grid(visible=True, axis="y", linestyle=":", alpha=0.5)


def _plot_ablations(abl_df: pd.DataFrame, out_path: Path) -> bool:
    """Plot JAMS (M8) vs. ablations A1-A4 on ``E_valid`` and ``S_valid`` at ``B4000``."""
    muts = [
        m
        for m in ("resnet56", "vit_s16")
        if not abl_df[(abl_df["mut"] == m) & (abl_df["budget"] == "B4000")].empty
    ]
    if not muts:
        return False
    fig, axes_raw = plt.subplots(
        len(muts), len(BAR_METRICS), figsize=(11, 3.75 * len(muts)), squeeze=False
    )
    for row_i, mut in enumerate(muts):
        sub = abl_df[(abl_df["mut"] == mut) & (abl_df["budget"] == "B4000")].set_index("selector")
        for col_j, (metric, ylabel) in enumerate(BAR_METRICS):
            _draw_metric_bar_panel(
                axes_raw[row_i][col_j],
                sub,
                ABLATION_SELECTORS,
                metric,
                f"{mut} — {ylabel} (B=4000)",
            )

    fig.suptitle("Exp 2: JAMS (M8) vs. Ablations (A1-A4) at B=4000", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return True


def _plot_time_budget(time_df: pd.DataFrame, out_path: Path) -> bool:
    """Plot Exp 3 wall-clock time-budgeted ``E_valid`` and ``S_valid`` comparisons."""
    if time_df.empty:
        return False
    muts = [m for m in ("resnet56", "vit_l16") if not time_df[time_df["mut"] == m].empty]
    if not muts:
        return False
    fig, axes_raw = plt.subplots(
        len(muts), len(BAR_METRICS), figsize=(12, 3.75 * len(muts)), squeeze=False
    )
    for row_i, mut in enumerate(muts):
        sub = time_df[time_df["mut"] == mut].set_index("selector")
        for col_j, (metric, ylabel) in enumerate(BAR_METRICS):
            _draw_metric_bar_panel(
                axes_raw[row_i][col_j], sub, TIME_SELECTORS, metric, f"{mut} — {ylabel}"
            )

    fig.suptitle(
        "Exp 3: Fixed Wall-Clock Time Budget (Matched to M8 at B=1000)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return True


def _draw_hdbscan_panel(ax: Axes, sub: pd.DataFrame, mut: str, x_pos: np.ndarray) -> None:
    """Draw grouped HDBSCAN ``F_valid`` bars for ``min_cluster_size in {3, 5, 10}``."""
    for idx_m, (mcs, color) in enumerate(HDBSCAN_SIZES):
        mcs_sub = sub[sub["min_cluster_size"] == mcs].set_index("selector")
        vals = [
            float(mcs_sub.loc[sel, "F_valid_mean"]) if sel in mcs_sub.index else 0.0
            for sel in EXP1_SELECTORS
        ]
        ax.bar(
            x_pos + (idx_m - 1) * BAR_WIDTH,
            vals,
            width=BAR_WIDTH,
            label=f"min_cluster_size={mcs}",
            color=color,
        )
    ax.set_title(f"{mut} (B=2000)", fontsize=11, fontweight="bold")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(EXP1_SELECTORS, rotation=45, ha="right", fontsize=8)
    ax.grid(visible=True, axis="y", linestyle=":", alpha=0.5)


def _plot_hdbscan_sensitivity(hdb_df: pd.DataFrame, out_path: Path) -> bool:
    """Plot HDBSCAN ``F_valid`` sensitivity across ``min_cluster_size in {3, 5, 10}``."""
    muts = [
        m
        for m in ("resnet56", "vit_s16")
        if not hdb_df[
            (hdb_df["group"] == "exp1_main") & (hdb_df["mut"] == m) & (hdb_df["budget"] == "B2000")
        ].empty
    ]
    if not muts:
        return False
    fig, axes_raw = plt.subplots(1, len(muts), figsize=(6.5 * len(muts), 4.8), sharey=False)
    axes = [axes_raw] if len(muts) == 1 else list(axes_raw)
    x_pos = np.arange(len(EXP1_SELECTORS))

    for ax, mut in zip(axes, muts, strict=True):
        sub = hdb_df[
            (hdb_df["group"] == "exp1_main")
            & (hdb_df["mut"] == mut)
            & (hdb_df["budget"] == "B2000")
        ]
        _draw_hdbscan_panel(ax, sub, mut, x_pos)

    axes[0].set_ylabel("Mean Distinct Fault Clusters (F_valid)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle("HDBSCAN Sensitivity Analysis (B=2000)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    return True


def _fmt_metric(value: float | None) -> str:
    """Format an optional metric float to four decimals, or ``N/A`` when ``None``."""
    return "N/A" if value is None else f"{value:.4f}"


def _fmt_ci(ci: list[float] | None) -> str:
    """Format an optional 2-element confidence interval, or ``N/A`` when ``None``."""
    return "N/A" if ci is None else f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def _format_human_val_new_schema(hv: dict[str, Any]) -> list[str]:
    """Render Markdown summary lines for the multi-annotator Exp 5 JSON schema."""
    main_audit: dict[str, Any] = hv["main_audit"]
    primary_key = str(main_audit["primary_ground_truth"])
    if primary_key in main_audit:
        primary = main_audit[primary_key]
    else:
        primary = main_audit["per_annotator"][primary_key]

    cm = primary["confusion_matrix"]
    fpr_ci = primary.get("wilson_ci_95", {}).get("false_positive_rate")
    lines = [
        (
            f"- Main audit samples (`{primary_key}`, `{hv.get('n_annotators', 1)}` annotator(s)): "
            f"`{primary['n_annotated']}` (`proxy_valid={primary['n_proxy_valid']}`, "
            f"`proxy_invalid={primary['n_proxy_invalid']}`)"
        ),
    ]

    iaa_root = hv.get("inter_annotator_agreement")
    if isinstance(iaa_root, dict) and "main_audit" in iaa_root:
        iaa = iaa_root["main_audit"]
        lines.append(
            f"- Inter-annotator agreement (main audit): "
            f"Fleiss' kappa = `{_fmt_metric(iaa.get('fleiss_kappa'))}`, "
            f"mean pairwise Cohen's kappa = `{_fmt_metric(iaa.get('mean_pairwise_cohen_kappa'))}`, "
            f"unanimous agreement = `{_fmt_metric(iaa.get('raw_agreement'))}`"
        )

    lines.extend(
        [
            (
                f"- Primary ground-truth agreement (`{primary_key}`): "
                f"`{_fmt_metric(primary.get('agreement'))}`, "
                f"Cohen's kappa = `{_fmt_metric(primary.get('cohen_kappa'))}`, "
                f"PABAK = `{_fmt_metric(primary.get('pabak'))}`"
            ),
            (
                f"- Proxy diagnostics: precision = `{_fmt_metric(primary.get('precision'))}`, "
                f"recall = `{_fmt_metric(primary.get('recall'))}`, "
                f"specificity = `{_fmt_metric(primary.get('specificity'))}`, "
                f"FPR = `{_fmt_metric(primary.get('false_positive_rate'))}` "
                f"(95% Wilson CI `{_fmt_ci(fpr_ci)}`)"
            ),
            f"- Confusion matrix: `TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}`",
        ]
    )

    sentinels = hv.get("sentinel_controls")
    if isinstance(sentinels, dict):
        s_ci = sentinels.get("wilson_ci_95", {}).get("proxy_false_acceptance_rate")
        lines.append(
            f"- Beyond-cap sentinel controls (`n={sentinels['n_sentinels']}`): "
            f"human-invalid rate = `{_fmt_metric(sentinels.get('human_invalid_rate'))}`, "
            f"proxy-invalid rate = `{_fmt_metric(sentinels.get('proxy_invalid_rate'))}`, "
            "proxy false-acceptance rate = "
            f"`{_fmt_metric(sentinels.get('proxy_false_acceptance_rate'))}` "
            f"(95% Wilson CI `{_fmt_ci(s_ci)}`)"
        )

    pop_adj = hv.get("population_adjusted") or main_audit.get("population_adjusted")
    if isinstance(pop_adj, dict):
        lines.append(
            "- Population-adjusted (Bayes post-stratified at "
            f"`pi_1={_fmt_metric(pop_adj.get('population_proxy_valid_rate'))}`): "
            f"agreement = `{_fmt_metric(pop_adj.get('agreement'))}`, "
            f"specificity = `{_fmt_metric(pop_adj.get('specificity'))}`, "
            f"FPR = `{_fmt_metric(pop_adj.get('false_positive_rate'))}`"
        )
    return lines


def _format_human_val_section(human_val_path: Path) -> list[str]:
    """Build Markdown lines summarizing Exp 5 human-validation agreement."""
    if not human_val_path.exists():
        return ["_Human validation agreement not yet scored._"]
    hv: dict[str, Any] = json.loads(human_val_path.read_text(encoding="utf-8"))
    if "main_audit" in hv:
        return _format_human_val_new_schema(hv)
    cm = hv["confusion_matrix"]
    return [
        f"- Annotated samples: `{hv['n_annotated']}`",
        f"- Raw agreement: `{hv['agreement']:.4f}` ({hv['agreement'] * 100:.1f}%)",
        f"- Proxy precision vs. human: `{hv['precision']:.4f}`",
        f"- Proxy recall vs. human: `{hv['recall']:.4f}`",
        f"- Cohen's kappa: `{hv['cohen_kappa']:.4f}`",
        f"- Confusion matrix: `TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}`",
    ]


def _format_overview_lines(run_counts: dict[str, int] | None) -> list[str]:
    """Format dynamic overview lines summarizing aggregated raw runs."""
    lines = ["# JAMS Experimental Summary Report", "", "## Overview", ""]
    if run_counts:
        total = sum(run_counts.values())
        parts = ", ".join(f"`{exp}` ({cnt:,} runs)" for exp, cnt in sorted(run_counts.items()))
        lines.append(f"- Experiments aggregated: {parts} — **{total:,} total raw runs**.")
    lines.append(
        "- All summary CSV/Markdown tables and figures were generated strictly from raw outputs."
    )
    lines.append("")
    return lines


def _format_exp1_highlights(sweep_df: pd.DataFrame) -> list[str]:
    """Format Markdown table highlighting Exp 1 results at ``B=2000``."""
    b2000 = sweep_df[sweep_df["budget"] == HIGHLIGHT_BUDGET]
    if b2000.empty:
        return []
    lines = [
        "## Exp 1 Highlights (B=2000)",
        "",
        "| MUT | Best E_valid Selector | Best E_valid | JAMS (M8) E_valid | JAMS S_valid |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mut in sorted(b2000["mut"].unique()):
        sub = b2000[b2000["mut"] == mut]
        best = sub.loc[sub["E_valid_mean"].idxmax()]
        jams_rows = sub[sub["selector"] == "M8"]
        if jams_rows.empty:
            continue
        jams_row = jams_rows.iloc[0]
        lines.append(
            f"| {mut} | {best['selector']} | {best['E_valid_mean']:.1f} | "
            f"{jams_row['E_valid_mean']:.1f} | {jams_row['S_valid_mean']:.1f} |"
        )
    lines.append("")
    return lines


def _format_exp3_highlights(time_df: pd.DataFrame) -> list[str]:
    """Format Markdown highlights for Exp 3 wall-clock time-budget runs."""
    if time_df.empty:
        return []
    lines = ["## Exp 3 Highlights (Wall-Clock Time Budget)", ""]
    for mut in sorted(time_df["mut"].unique()):
        sub = time_df[(time_df["mut"] == mut) & (time_df["selector"] == "M8")]
        if sub.empty:
            continue
        jams_row = sub.iloc[0]
        lines.append(
            f"- `{mut}`: JAMS (`M8`) completed `B={jams_row['B_actual']}` queries -> "
            f"`E_valid={jams_row['E_valid']}`, `S_valid={jams_row['S_valid']}`, "
            f"`F_valid={jams_row['F_valid']}`."
        )
    lines.append("")
    return lines


def _write_enriched_report(
    summary_dir: Path,
    assets_report_path: Path,
    tables: tuple[pd.DataFrame, pd.DataFrame],
    figure_names: list[str],
    run_counts: dict[str, int] | None = None,
) -> None:
    """Write an enriched ``report.md`` summarizing Exp 0-5 outputs and figures."""
    sweep_df, time_df = tables
    lines = _format_overview_lines(run_counts)

    if assets_report_path.exists():
        assets = json.loads(assets_report_path.read_text(encoding="utf-8"))
        lines.extend(["## Exp 0: Asset Verification", ""])
        for mut_name, info in sorted(assets.get("muts", {}).items()):
            lines.append(
                f"- `{mut_name}`: clean `val_pool` acc = `{info['val_clean_acc']:.4f}` "
                f"(target >= `{info['threshold']:.2f}`, passed=`{info['passed']}`)"
            )
        lines.append("")

    lines.extend(_format_exp1_highlights(sweep_df))
    lines.extend(_format_exp3_highlights(time_df))
    lines.extend(["## Exp 5: Human Validation of Semantic Validity Proxy", ""])
    lines.extend(_format_human_val_section(summary_dir / "human_validation_agreement.json"))
    lines.append("")

    if figure_names:
        lines.extend(["## Generated Figures", ""])
        lines.extend(f"- [{name}](figures/{name})" for name in figure_names)
        lines.append("")

    (summary_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote enriched summary report to %s", summary_dir / "report.md")


def _safe_read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file into a DataFrame, returning an empty DataFrame if absent or empty."""
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def generate_figures_and_report(
    summary_dir: Path,
    assets_report_path: Path,
    run_counts: dict[str, int] | None = None,
) -> list[str]:
    """Generate all available matplotlib figures and enriched ``report.md``.

    Args:
        summary_dir: Directory containing Exp 4 summary CSV files.
        assets_report_path: Path to Exp 0 ``assets_report.json``.
        run_counts: Optional mapping from experiment name to raw run count.

    Returns:
        List of generated figure filenames relative to ``summary_dir / 'figures'``.

    """
    mpl.use("Agg")
    figures_dir = summary_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sweep_df = _safe_read_csv(summary_dir / "budget_sweep.csv")
    sev_df = _safe_read_csv(summary_dir / "severity_bands.csv")
    abl_df = _safe_read_csv(summary_dir / "ablations.csv")
    time_df = _safe_read_csv(summary_dir / "time_budget.csv")
    hdb_df = _safe_read_csv(summary_dir / "hdbscan_sensitivity.csv")

    figure_jobs: list[tuple[str, bool]] = []
    if not sweep_df.empty:
        figure_jobs.extend(
            [
                (
                    "budget_sweep_e_valid.png",
                    _plot_budget_sweep_metric(
                        sweep_df,
                        "E_valid_mean",
                        "Mean Valid Faults (E_valid)",
                        "Exp 1: Budget Sweep — Valid Error-Revealing Faults (E_valid)",
                        figures_dir / "budget_sweep_e_valid.png",
                    ),
                ),
                (
                    "budget_sweep_s_valid.png",
                    _plot_budget_sweep_metric(
                        sweep_df,
                        "S_valid_mean",
                        "Mean Distinct Signatures (S_valid)",
                        "Exp 1: Budget Sweep — Distinct Fault Signatures (S_valid)",
                        figures_dir / "budget_sweep_s_valid.png",
                    ),
                ),
                (
                    "budget_sweep_f_valid.png",
                    _plot_budget_sweep_metric(
                        sweep_df,
                        "F_valid_mean",
                        "Mean Distinct Clusters (F_valid)",
                        "Exp 1: Budget Sweep — HDBSCAN Distinct Fault Clusters (F_valid)",
                        figures_dir / "budget_sweep_f_valid.png",
                    ),
                ),
            ]
        )
    if not sev_df.empty:
        figure_jobs.append(
            ("severity_bands.png", _plot_severity_bands(sev_df, figures_dir / "severity_bands.png"))
        )
    if not abl_df.empty:
        figure_jobs.append(
            ("ablations.png", _plot_ablations(abl_df, figures_dir / "ablations.png"))
        )
    if not time_df.empty:
        figure_jobs.append(
            ("time_budget.png", _plot_time_budget(time_df, figures_dir / "time_budget.png"))
        )
    if not hdb_df.empty:
        figure_jobs.append(
            (
                "hdbscan_sensitivity.png",
                _plot_hdbscan_sensitivity(hdb_df, figures_dir / "hdbscan_sensitivity.png"),
            )
        )

    figure_names = [name for name, created in figure_jobs if created]
    _write_enriched_report(
        summary_dir, assets_report_path, (sweep_df, time_df), figure_names, run_counts
    )
    LOGGER.info("Generated %d figures in %s", len(figure_names), figures_dir)
    return figure_names
