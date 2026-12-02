# Copyright (c) 2026 JAMS Authors.
"""Generate optional matplotlib figures and a concise summary report from Exp 4/5 outputs."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

if TYPE_CHECKING:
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


def _parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Generate JAMS summary figures and report.")
    parser.add_argument(
        "--summary-dir",
        type=Path,
        default=Path("results/summary"),
        help="Directory containing Exp 4 summary CSV files.",
    )
    parser.add_argument(
        "--assets-report",
        type=Path,
        default=Path("artifacts/assets_report.json"),
        help="Path to Exp 0 assets_report.json.",
    )
    return parser.parse_args()


def _parse_mean_std(text: str) -> tuple[float, float]:
    """Parse a formatted ``mean ± std`` cell into ``(mean, std)`` floats."""
    parts = str(text).split("±")
    if len(parts) == MEAN_STD_PARTS:
        return float(parts[0].strip()), float(parts[1].strip())
    return float(parts[0].strip()), 0.0


def _plot_budget_sweep_metric(
    sweep_df: pd.DataFrame,
    metric_col: str,
    ylabel: str,
    title: str,
    out_path: Path,
) -> None:
    """Plot budget-sweep curves across ``resnet56``, ``vit_s16``, and ``vit_l16``."""
    fig, axes = plt.subplots(1, len(SWEEP_MUTS), figsize=(15, 4.6), sharey=False)
    for ax, mut in zip(axes, SWEEP_MUTS, strict=True):
        sub = sweep_df[sweep_df["mut"] == mut]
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
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.11, 1, 0.94))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _plot_severity_bands(sev_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Low/Medium/High severity-band valid fault rates at ``B2000``."""
    fig, axes = plt.subplots(1, len(SWEEP_MUTS), figsize=(16, 4.8), sharey=True)
    x_pos = np.arange(len(EXP1_SELECTORS))

    for ax, mut in zip(axes, SWEEP_MUTS, strict=True):
        indexed = sev_df[(sev_df["mut"] == mut) & (sev_df["budget"] == "B2000")].set_index(
            "selector"
        )
        for idx_b, (col, label, color) in enumerate(SEVERITY_BANDS):
            vals = [
                float(indexed.loc[sel, col]) if sel in indexed.index else 0.0
                for sel in EXP1_SELECTORS
            ]
            ax.bar(x_pos + (idx_b - 1) * BAR_WIDTH, vals, width=BAR_WIDTH, label=label, color=color)
        ax.set_title(f"{mut} (B=2000)", fontsize=11, fontweight="bold")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(EXP1_SELECTORS, rotation=45, ha="right", fontsize=8)
        ax.grid(visible=True, axis="y", linestyle=":", alpha=0.5)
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


def _plot_ablations(abl_df: pd.DataFrame, out_path: Path) -> None:
    """Plot JAMS (M8) vs. ablations A1-A4 on ``E_valid`` and ``S_valid`` at ``B4000``."""
    muts = ("resnet56", "vit_s16")
    fig, axes = plt.subplots(len(muts), len(BAR_METRICS), figsize=(11, 7.5))

    for row_i, mut in enumerate(muts):
        sub = abl_df[(abl_df["mut"] == mut) & (abl_df["budget"] == "B4000")].set_index("selector")
        for col_j, (metric, ylabel) in enumerate(BAR_METRICS):
            _draw_metric_bar_panel(
                axes[row_i][col_j],
                sub,
                ABLATION_SELECTORS,
                metric,
                f"{mut} — {ylabel} (B=4000)",
            )

    fig.suptitle("Exp 2: JAMS (M8) vs. Ablations (A1-A4) at B=4000", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _plot_time_budget(time_df: pd.DataFrame, out_path: Path) -> None:
    """Plot Exp 3 wall-clock time-budgeted ``E_valid`` and ``S_valid`` comparisons."""
    muts = ("resnet56", "vit_l16")
    fig, axes = plt.subplots(len(muts), len(BAR_METRICS), figsize=(12, 7.5))

    for row_i, mut in enumerate(muts):
        sub = time_df[time_df["mut"] == mut].set_index("selector")
        for col_j, (metric, ylabel) in enumerate(BAR_METRICS):
            _draw_metric_bar_panel(
                axes[row_i][col_j], sub, TIME_SELECTORS, metric, f"{mut} — {ylabel}"
            )

    fig.suptitle(
        "Exp 3: Fixed Wall-Clock Time Budget (Matched to M8 at B=1000)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _plot_hdbscan_sensitivity(hdb_df: pd.DataFrame, out_path: Path) -> None:
    """Plot HDBSCAN ``F_valid`` sensitivity across ``min_cluster_size in {3, 5, 10}``."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=False)
    x_pos = np.arange(len(EXP1_SELECTORS))

    for ax, mut in zip(axes, ("resnet56", "vit_s16"), strict=True):
        sub = hdb_df[
            (hdb_df["group"] == "exp1_plus_ablations")
            & (hdb_df["mut"] == mut)
            & (hdb_df["budget"] == "B2000")
        ]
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

    axes[0].set_ylabel("Mean Distinct Fault Clusters (F_valid)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0))
    fig.suptitle("HDBSCAN Sensitivity Analysis (B=2000)", fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=(0, 0.09, 1, 0.94))
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)


def _format_human_val_section(human_val_path: Path) -> list[str]:
    """Build Markdown lines summarizing Exp 5 human-validation agreement."""
    if not human_val_path.exists():
        return ["_Human validation agreement not yet scored._"]
    hv: dict[str, Any] = json.loads(human_val_path.read_text(encoding="utf-8"))
    cm = hv["confusion_matrix"]
    return [
        f"- Annotated samples: `{hv['n_annotated']}`",
        f"- Raw agreement: `{hv['agreement']:.4f}` ({hv['agreement'] * 100:.1f}%)",
        f"- Proxy precision vs. human: `{hv['precision']:.4f}`",
        f"- Proxy recall vs. human: `{hv['recall']:.4f}`",
        f"- Cohen's kappa: `{hv['cohen_kappa']:.4f}`",
        f"- Confusion matrix: `TP={cm['tp']}, TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}`",
    ]


def _write_enriched_report(
    summary_dir: Path,
    assets_report_path: Path,
    sweep_df: pd.DataFrame,
    time_df: pd.DataFrame,
    figure_names: list[str],
) -> None:
    """Write an enriched ``report.md`` summarizing Exp 0-5 outputs and figures."""
    overview_line = (
        "- Experiments aggregated: `exp1_main` (1,700 runs), `exp2_ablations` (160 runs), "
        "`exp3_time_budget` (160 runs) — **2,020 total raw runs** across 10 seeds (`0..9`)."
    )
    lines = [
        "# JAMS Experimental Summary Report",
        "",
        "## Overview",
        "",
        overview_line,
        "- All summary CSV/Markdown tables and figures were generated strictly from raw outputs.",
        "",
    ]

    if assets_report_path.exists():
        assets = json.loads(assets_report_path.read_text(encoding="utf-8"))
        lines.extend(["## Exp 0: Asset Verification", ""])
        for mut_name, info in sorted(assets.get("muts", {}).items()):
            lines.append(
                f"- `{mut_name}`: clean `val_pool` acc = `{info['val_clean_acc']:.4f}` "
                f"(target >= `{info['threshold']:.2f}`, passed=`{info['passed']}`)"
            )
        lines.append("")

    lines.extend(["## Exp 1 Highlights (B=2000)", ""])
    lines.append(
        "| MUT | Best E_valid Selector | Best E_valid | JAMS (M8) E_valid | JAMS S_valid |"
    )
    lines.append("| --- | --- | --- | --- | --- |")
    b2000 = sweep_df[sweep_df["budget"] == HIGHLIGHT_BUDGET]
    for mut in sorted(b2000["mut"].unique()):
        sub = b2000[b2000["mut"] == mut]
        best = sub.loc[sub["E_valid_mean"].idxmax()]
        jams_row = sub[sub["selector"] == "M8"].iloc[0]
        lines.append(
            f"| {mut} | {best['selector']} | {best['E_valid_mean']:.1f} | "
            f"{jams_row['E_valid_mean']:.1f} | {jams_row['S_valid_mean']:.1f} |"
        )
    lines.append("")

    lines.extend(["## Exp 3 Highlights (Wall-Clock Time Budget)", ""])
    for mut in ("resnet56", "vit_l16"):
        sub = time_df[time_df["mut"] == mut]
        jams_row = sub[sub["selector"] == "M8"].iloc[0]
        lines.append(
            f"- `{mut}`: JAMS (`M8`) completed `B={jams_row['B_actual']}` queries -> "
            f"`E_valid={jams_row['E_valid']}`, `S_valid={jams_row['S_valid']}`, "
            f"`F_valid={jams_row['F_valid']}`."
        )
    lines.append("")

    lines.extend(["## Exp 5: Human Validation of Semantic Validity Proxy", ""])
    lines.extend(_format_human_val_section(summary_dir / "human_validation_agreement.json"))
    lines.append("")

    lines.extend(["## Generated Figures", ""])
    lines.extend(f"- [{name}](figures/{name})" for name in figure_names)
    lines.append("")

    (summary_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")
    LOGGER.info("Wrote enriched summary report to %s", summary_dir / "report.md")


def main() -> int:
    """Generate all optional matplotlib figures and enriched summary report."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    mpl.use("Agg")
    args = _parse_args()
    summary_dir: Path = args.summary_dir
    figures_dir = summary_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    sweep_df = pd.read_csv(summary_dir / "budget_sweep.csv")
    sev_df = pd.read_csv(summary_dir / "severity_bands.csv")
    abl_df = pd.read_csv(summary_dir / "ablations.csv")
    time_df = pd.read_csv(summary_dir / "time_budget.csv")
    hdb_df = pd.read_csv(summary_dir / "hdbscan_sensitivity.csv")

    _plot_budget_sweep_metric(
        sweep_df,
        "E_valid_mean",
        "Mean Valid Faults (E_valid)",
        "Exp 1: Budget Sweep — Valid Error-Revealing Faults (E_valid)",
        figures_dir / "budget_sweep_e_valid.png",
    )
    _plot_budget_sweep_metric(
        sweep_df,
        "S_valid_mean",
        "Mean Distinct Signatures (S_valid)",
        "Exp 1: Budget Sweep — Distinct Fault Signatures (S_valid)",
        figures_dir / "budget_sweep_s_valid.png",
    )
    _plot_budget_sweep_metric(
        sweep_df,
        "F_valid_mean",
        "Mean Distinct Clusters (F_valid)",
        "Exp 1: Budget Sweep — HDBSCAN Distinct Fault Clusters (F_valid)",
        figures_dir / "budget_sweep_f_valid.png",
    )
    _plot_severity_bands(sev_df, figures_dir / "severity_bands.png")
    _plot_ablations(abl_df, figures_dir / "ablations.png")
    _plot_time_budget(time_df, figures_dir / "time_budget.png")
    _plot_hdbscan_sensitivity(hdb_df, figures_dir / "hdbscan_sensitivity.png")

    figure_names = [
        "budget_sweep_e_valid.png",
        "budget_sweep_s_valid.png",
        "budget_sweep_f_valid.png",
        "severity_bands.png",
        "ablations.png",
        "time_budget.png",
        "hdbscan_sensitivity.png",
    ]
    _write_enriched_report(summary_dir, args.assets_report, sweep_df, time_df, figure_names)
    LOGGER.info("Generated %d figures in %s", len(figure_names), figures_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
