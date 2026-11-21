"""Publication-styled Matplotlib visual diagnostics and GFM markdown report builder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "navy": "#1B365D",
    "teal": "#008080",
    "amber": "#D97706",
    "crimson": "#B91C1C",
    "slate": "#475569",
    "sage": "#2E7D32",
    "light_gray": "#CBD5E1",
}


def _apply_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#334155",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#CBD5E1",
        }
    )


def _clean_spines(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def generate_benchmark_plots(
    history_mt: List[Dict[str, float]],
    diffusion_eval: Dict[str, Dict[str, float]],
    pred_df: pd.DataFrame,
    prioritized_df: pd.DataFrame,
    out_dir: str | Path,
) -> Dict[str, Path]:
    """Generate 4 publication-grade diagnostic plots and return their file paths."""
    _apply_pub_style()
    fig_dir = Path(out_dir) / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    # 1. Multi-Task Training Convergence
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), layout="constrained")
    ep = [h["epoch"] for h in history_mt]
    axes[0].plot(ep, [h["train_loss"] for h in history_mt], color=PALETTE["navy"], lw=2.0, label="Train NLL+MSE")
    axes[0].plot(ep, [h["val_loss"] for h in history_mt], color=PALETTE["teal"], lw=2.0, linestyle="--", label="Val Loss")
    axes[0].set_title("Multi-Task Homoscedastic Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    _clean_spines(axes[0])

    axes[1].plot(ep, [h["val_potency_rmse"] for h in history_mt], color=PALETTE["amber"], lw=2.0, label="Val pIC50 RMSE")
    axes[1].set_title("Validation Potency RMSE Trajectory")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("RMSE (pIC50 units)")
    axes[1].legend()
    _clean_spines(axes[1])

    p1 = fig_dir / "multitask_training_curves.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    paths["training_curves"] = p1

    # 2. Holdout Test Parity Plot (SE3_MultiTask3DNet vs. Consensus_3D_Ensemble)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), layout="constrained")
    test_sub = pred_df[pred_df["split"] == "test"]
    train_sub = pred_df[pred_df["split"] != "test"]
    for ax, col, title in [
        (axes[0], "pred_SE3_MultiTask3DNet", "SE(3) MultiTask3DNet"),
        (axes[1], "pred_Consensus_3D_Ensemble", "Consensus 3D + Delta-ML Ensemble"),
    ]:
        ax.scatter(
            train_sub["pIC50"], train_sub[col],
            color=PALETTE["light_gray"], edgecolor=PALETTE["slate"], alpha=0.65, s=36, label="Train/Val"
        )
        ax.scatter(
            test_sub["pIC50"], test_sub[col],
            color=PALETTE["teal"], edgecolor="#0F172A", alpha=0.90, s=52, label="Scaffold Holdout Test"
        )
        lo = min(pred_df["pIC50"].min(), pred_df[col].min()) - 0.3
        hi = max(pred_df["pIC50"].max(), pred_df[col].max()) + 0.3
        ax.plot([lo, hi], [lo, hi], color=PALETTE["crimson"], linestyle="--", lw=1.4, label="Identity (y=x)")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(title)
        ax.set_xlabel("Experimental pIC50")
        ax.set_ylabel("Predicted pIC50")
        ax.legend(fontsize=8)
        _clean_spines(ax)

    p2 = fig_dir / "parity_holdout_test.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    paths["parity"] = p2

    # 3. Physics-Guided vs Unconstrained Diffusion Constraint Satisfaction
    fig, ax = plt.subplots(figsize=(7.2, 4.2), layout="constrained")
    metrics_keys = ["bond_length_rmse", "bond_violation_rate", "intra_clashes", "inter_clashes"]
    labels = ["Bond RMSE (Å)", "Bond Viol. Rate", "Intra Clashes", "Pocket Clashes"]
    free_vals = [diffusion_eval["unconstrained_eval"][k] for k in metrics_keys]
    guided_vals = [diffusion_eval["guided_eval"][k] for k in metrics_keys]

    x_pos = np.arange(len(labels))
    w = 0.34
    ax.bar(x_pos - w / 2, free_vals, width=w, color=PALETTE["amber"], label="Unconstrained SE(3) DDPM")
    ax.bar(x_pos + w / 2, guided_vals, width=w, color=PALETTE["navy"], label="Physics-Guided SE(3) DDPM")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean Violation / Error")
    ax.set_title("3D Diffusion Physical & Geometric Constraint Satisfaction")
    ax.legend()
    _clean_spines(ax)

    p3 = fig_dir / "diffusion_physical_constraints.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    paths["diffusion_constraints"] = p3

    # 4. Pareto Frontier & MPO Prioritization Trade-Off
    fig, ax = plt.subplots(figsize=(7.6, 4.8), layout="constrained")
    tier_colors = {
        "Tier 1 (High Priority)": PALETTE["sage"],
        "Tier 2 (Moderate)": PALETTE["teal"],
        "Tier 3 (Low / Alert-Flagged)": PALETTE["crimson"],
    }
    for tier, color in tier_colors.items():
        sub = prioritized_df[prioritized_df["priority_tier"] == tier]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["QED"],
            sub["pred_Consensus_3D_Ensemble"],
            c=color,
            s=40 + 70 * sub["mpo_priority_score"],
            alpha=0.82,
            edgecolor="#0F172A",
            linewidth=0.6,
            label=f"{tier} (n={len(sub)})",
        )
    pareto1 = prioritized_df[prioritized_df["pareto_rank"] == 1].sort_values("QED")
    if len(pareto1) > 1:
        ax.plot(
            pareto1["QED"],
            pareto1["pred_Consensus_3D_Ensemble"],
            color=PALETTE["navy"],
            linestyle="--",
            lw=1.6,
            label="Pareto Front (Rank 1)",
        )
    for _, row in pareto1.head(4).iterrows():
        ax.annotate(
            str(row["compound_id"]),
            (row["QED"], row["pred_Consensus_3D_Ensemble"]),
            xytext=(5, 4),
            textcoords="offset points",
            fontsize=8,
            color="#0F172A",
        )
    ax.set_xlabel("Quantitative Estimate of Drug-likeness (QED)")
    ax.set_ylabel("Predicted Potency (Consensus pIC50)")
    ax.set_title("Multi-Parameter Pareto Frontier & Candidate Prioritization")
    ax.legend(fontsize=8)
    _clean_spines(ax)

    p4 = fig_dir / "pareto_mpo_prioritization.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    paths["pareto"] = p4

    return paths


def _df_to_gfm(df: pd.DataFrame, max_rows: int = 12) -> str:
    sub = df.head(max_rows)
    headers = list(sub.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---:" if pd.api.types.is_numeric_dtype(sub[c]) else ":---" for c in headers]) + " |",
    ]
    for _, row in sub.iterrows():
        vals = []
        for c in headers:
            v = row[c]
            if isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_markdown_report(
    out_path: str | Path,
    source_note: str,
    n_total: int,
    split_counts: Dict[str, int],
    benchmark_df: pd.DataFrame,
    diffusion_eval: Dict[str, Dict[str, float]],
    prioritized_df: pd.DataFrame,
    plot_paths: Dict[str, Path],
) -> Path:
    """Write an authoritative GFM Markdown benchmark & prioritization report."""
    report_path = Path(out_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    top_cols = [
        "compound_id",
        "pIC50",
        "pred_Consensus_3D_Ensemble",
        "PLIF_score",
        "QED",
        "SA_Score",
        "strain_energy",
        "pareto_rank",
        "mpo_priority_score",
        "priority_tier",
    ]
    top_df = prioritized_df[[c for c in top_cols if c in prioritized_df.columns]]

    free = diffusion_eval["unconstrained_eval"]
    guided = diffusion_eval["guided_eval"]

    lines = [
        "# 3D Molecular Structure, Interaction Modeling, and Candidate Prioritization Report",
        "",
        "## 1. Curated Structural Dataset & Split Hygiene",
        f"- **Data Source**: {source_note}",
        f"- **Curated Series Size**: $N = {n_total}$ standardized 3D ligand-pocket complexes",
        f"- **Bemis-Murcko Scaffold Partitioning**: Train = {split_counts.get('train', 0)}, Validation = {split_counts.get('val', 0)}, Held-out Test = {split_counts.get('test', 0)}",
        "",
        "## 2. Holdout Test Model Benchmark (SE(3) Neural, 3D/PLIF, & Hybrid Delta-ML)",
        "",
        _df_to_gfm(benchmark_df, max_rows=10),
        "",
        f"![Multi-Task Training Curves]({plot_paths['training_curves'].as_posix()})",
        "",
        f"![Holdout Test Parity]({plot_paths['parity'].as_posix()})",
        "",
        "## 3. Constraint-Aware SE(3) Diffusion Validation",
        "",
        "| Sampling Mode | Bond Length RMSE (Å) | Bond Violation Rate | Intra Clashes | Pocket Clashes |",
        "| :--- | ---: | ---: | ---: | ---: |",
        f"| Unconstrained SE(3) DDPM | {free['bond_length_rmse']:.3f} | {free['bond_violation_rate']:.3f} | {free['intra_clashes']:.2f} | {free['inter_clashes']:.2f} |",
        f"| Physics-Guided SE(3) DDPM | {guided['bond_length_rmse']:.3f} | {guided['bond_violation_rate']:.3f} | {guided['intra_clashes']:.2f} | {guided['inter_clashes']:.2f} |",
        "",
        f"![Diffusion Physical Constraints]({plot_paths['diffusion_constraints'].as_posix()})",
        "",
        "## 4. Pareto Frontier & MPO Candidate Prioritization (Top 12)",
        "",
        _df_to_gfm(top_df, max_rows=12),
        "",
        f"![Pareto MPO Prioritization]({plot_paths['pareto'].as_posix()})",
        "",
    ]

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path
