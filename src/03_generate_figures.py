"""Generate 6 publication-quality 300-DPI PNG and vector PDF figures."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
RES_DIR = ROOT_DIR / "results"
TABLES_DIR = RES_DIR / "tables"
FIG_DIR = RES_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linestyle": "--",
    "grid.alpha": 0.35,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

POL_COLORS = {
    "Frozen": "#4B5563",
    "Expand-14d": "#0072B2",
    "Expand-7d": "#56B4E9",
    "Slide-14d": "#009E73",
    "Slide-7d": "#E69F00",
    "Drift-KS": "#CC79A7",
    "Drift-PH": "#D55E00",
}

MOD_COLORS = {
    "L2-LR": "#6B7280",
    "SGD-Online": "#CC79A7",
    "RF": "#009E73",
    "HistGBDT": "#E69F00",
    "XGBoost": "#0072B2",
    "TemporalMLP": "#702D43",
}


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_fig1(daily_df: pd.DataFrame) -> None:
    dd0 = daily_df[daily_df["delay_days"] == 0]
    policies = ["Frozen", "Expand-14d", "Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))

    for p in policies:
        g = dd0[dd0["policy"] == p].groupby("day")[["nll", "auroc"]].mean().sort_index()
        nll_sm = g["nll"].rolling(5, min_periods=1).mean()
        auc_sm = g["auroc"].rolling(5, min_periods=1).mean()
        ls = "--" if p == "Frozen" else "-"
        lw = 2.0 if p in {"Frozen", "Expand-7d", "Slide-14d", "Drift-PH"} else 1.5
        axes[0].plot(g.index, nll_sm, label=p, color=POL_COLORS[p], linestyle=ls, linewidth=lw)
        axes[1].plot(g.index, auc_sm, label=p, color=POL_COLORS[p], linestyle=ls, linewidth=lw)

    axes[0].set_title("(A) 60-Step Rolling NLL Trajectory (Delay = 0)")
    axes[0].set_xlabel("Evaluation Step / Virtual Day (5-Step Rolling Mean)")
    axes[0].set_ylabel("Negative Log-Likelihood (Lower is Better)")
    axes[0].set_xlim(1, 60)

    axes[1].set_title("(B) 60-Step Rolling AUROC Trajectory (Delay = 0)")
    axes[1].set_xlabel("Evaluation Step / Virtual Day (5-Step Rolling Mean)")
    axes[1].set_ylabel("AUROC (Higher is Better)")
    axes[1].set_xlim(1, 60)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=7, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "fig1_60day_drift_trajectories")


def make_fig2(t2_df: pd.DataFrame, t1_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.7))

    for _, r in t2_df.iterrows():
        m = r["model"]
        p = r["policy"]
        marker = "s" if p == "Frozen" else "o"
        size = 62 if p == "Frozen" else 42
        axes[0].scatter(r["mean_warm_compute_sec"], r["mean_nll"], color=MOD_COLORS[m], marker=marker, s=size, alpha=0.88, edgecolor="white", linewidth=0.6)
    axes[0].set_xscale("log")
    axes[0].set_title("(A) Warm-Normalized CPU Compute vs. NLL (42 Pairs)")
    axes[0].set_xlabel("Init + Update CPU Time (Warm-Normalized Sec., Log Scale)")
    axes[0].set_ylabel("Mean Daily NLL (Lower is Better)")

    m_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=MOD_COLORS[m], markersize=7, label=m) for m in MOD_COLORS]
    m_handles.append(plt.Line2D([0], [0], marker="s", color="w", markerfacecolor="#444444", markersize=7, label="Frozen (Square)"))
    axes[0].legend(handles=m_handles, loc="upper center", ncol=3, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, -0.18))

    # Panel B: Policy mean retrains vs NLL improvement (Frozen - Policy)
    f_nll = float(t1_df[t1_df["policy"] == "Frozen"]["mean_nll"].iloc[0])
    sub = t1_df[t1_df["policy"] != "Frozen"].copy()
    sub["gain"] = f_nll - sub["mean_nll"]
    axes[1].axhline(0.0, color="#333333", linestyle="--", linewidth=1.1, label="Zero Gain vs. Frozen")
    offsets = {
        "Expand-14d": (14, 12),
        "Expand-7d": (0, 12),
        "Slide-14d": (0, -15),
        "Slide-7d": (-16, -15),
        "Drift-KS": (-4, 12),
        "Drift-PH": (0, 12),
    }
    for _, r in sub.iterrows():
        p = r["policy"]
        axes[1].scatter(r["mean_retrains"], r["gain"], color=POL_COLORS[p], s=110, edgecolor="white", linewidth=0.9, zorder=4)
        dx, dy = offsets.get(p, (0, 10))
        axes[1].annotate(p, (r["mean_retrains"], r["gain"]), xytext=(dx, dy), textcoords="offset points", ha="center", fontsize=8.3, fontweight="bold", color="#28211E")

    axes[1].set_title("(B) Retraining Frequency vs. NLL Gain Over Frozen")
    axes[1].set_xlabel("Mean Retrains per 60-Step Trajectory")
    axes[1].set_ylabel("NLL Gain (Frozen - Policy; Positive Helps)")
    max_r = float(sub["mean_retrains"].max())
    axes[1].set_xlim(max(0.0, float(sub["mean_retrains"].min()) - 2.0), max_r + 2.5)
    ymin, ymax = axes[1].get_ylim()
    span = max(ymax - ymin, 0.02)
    axes[1].set_ylim(ymin - 0.16 * span, ymax + 0.18 * span)
    axes[1].legend(loc="lower center", frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, -0.27))

    fig.tight_layout()
    save_fig(fig, "fig2_compute_accuracy_pareto")


def make_fig3(t2_df: pd.DataFrame, d0: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Per-stream dumbbell (Frozen vs Expand-7d vs Slide-14d)
    st_piv = d0[d0["policy"].isin(["Frozen", "Expand-7d", "Slide-14d"])].groupby(["stream", "policy"])["mean_nll"].mean().unstack()
    st_piv["gain"] = st_piv["Frozen"] - st_piv["Slide-14d"]
    st_piv = st_piv.sort_values("gain", ascending=True)
    y_pos = np.arange(len(st_piv))

    for i, (sname, row) in enumerate(st_piv.iterrows()):
        vals = [row["Frozen"], row["Expand-7d"], row["Slide-14d"]]
        axes[0].plot([min(vals), max(vals)], [i, i], color="#9CA3AF", linewidth=1.8, zorder=1)
    axes[0].scatter(st_piv["Frozen"], y_pos, color=POL_COLORS["Frozen"], s=64, label="Frozen", zorder=3)
    axes[0].scatter(st_piv["Expand-7d"], y_pos, color=POL_COLORS["Expand-7d"], s=64, label="Expand-7d", zorder=4)
    axes[0].scatter(st_piv["Slide-14d"], y_pos, color=POL_COLORS["Slide-14d"], s=64, label="Slide-14d", zorder=5)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(st_piv.index)
    axes[0].set_xlabel("Mean 60-Day NLL (Lower is Better)")
    axes[0].set_title("(A) Per-Stream NLL: Frozen vs. Expanding vs. Sliding")
    axes[0].legend(loc="upper center", ncol=3, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, -0.17))

    # Panel B: Model x Policy delta NLL heatmap (Policy - Frozen; negative green = better)
    models = ["L2-LR", "SGD-Online", "RF", "HistGBDT", "XGBoost", "TemporalMLP"]
    pols = ["Expand-14d", "Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
    mat = t2_df[t2_df["policy"].isin(pols)].pivot(index="model", columns="policy", values="delta_nll_vs_frozen").loc[models, pols].to_numpy()
    vmax = float(max(abs(np.nanmin(mat)), abs(np.nanmax(mat)), 0.05))
    im = axes[1].imshow(mat, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
    axes[1].set_xticks(np.arange(len(pols)))
    axes[1].set_xticklabels(pols, rotation=24, ha="right")
    axes[1].set_yticks(np.arange(len(models)))
    axes[1].set_yticklabels(models)
    for i in range(len(models)):
        for j in range(len(pols)):
            v = mat[i, j]
            txt_color = "white" if abs(v) > 0.62 * vmax else "#1F2937"
            axes[1].text(j, i, f"{v:+.3f}", ha="center", va="center", fontsize=7.6, color=txt_color, fontweight="bold")
    cbar = fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
    cbar.set_label("Delta NLL vs. Frozen (Green = Helps)")
    axes[1].set_title("(B) Model x Policy Delta NLL Heatmap")

    fig.tight_layout()
    save_fig(fig, "fig3_sliding_vs_expanding")


def make_fig4(t3_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    pols = ["Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
    delays = [0, 3, 7, 14]

    axes[0].axhline(0.0, color="#333333", linestyle="--", linewidth=1.0, label="Frozen Baseline")
    for p in pols:
        sub = t3_df[t3_df["policy"] == p].sort_values("delay_days")
        axes[0].plot(sub["delay_days"], sub["delta_nll_vs_frozen"], marker="o", linewidth=2.0, markersize=6, color=POL_COLORS[p], label=p)
    axes[0].set_xticks(delays)
    axes[0].set_xlabel("Label Arrival Delay (Days)")
    axes[0].set_ylabel("Delta NLL vs. Frozen (Positive Hurts)")
    axes[0].set_title("(A) NLL Impact Across Label-Delay Regimes")

    for p in pols:
        sub = t3_df[t3_df["policy"] == p].sort_values("delay_days")
        axes[1].plot(sub["delay_days"], sub["regret_rate_pct"], marker="s", linewidth=2.0, markersize=6, color=POL_COLORS[p], label=p)
    axes[1].set_xticks(delays)
    axes[1].set_xlabel("Label Arrival Delay (Days)")
    axes[1].set_ylabel("Retraining Regret Rate (% Worse Than Frozen)")
    axes[1].set_title("(B) Share of Trajectories Where Retraining Hurts")
    axes[1].set_ylim(-2, 102)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=6, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "fig4_label_delay_collapse")


def make_fig5(daily_df: pd.DataFrame, t3_df: pd.DataFrame, metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))

    # Panel A: Daily KS drift vs Frozen NLL across all 8 streams
    fd = daily_df[(daily_df["delay_days"] == 0) & (daily_df["policy"] == "Frozen")]
    st_list = sorted(fd["stream"].unique())
    cmap = plt.get_cmap("tab10")
    for idx, s in enumerate(st_list):
        sub = fd[fd["stream"] == s]
        axes[0].scatter(sub["ks_drift"], sub["nll"], s=14, alpha=0.45, color=cmap(idx % 10), label=s)
    rho = metrics["headline"]["spearman_ks_vs_frozen_nll"]
    axes[0].set_title(f"(A) Unsupervised KS Drift vs. Frozen NLL (rho = {rho:+.3f})")
    axes[0].set_xlabel("Max Numeric KS Statistic vs. Training Window")
    axes[0].set_ylabel("Daily Frozen Model NLL")
    axes[0].set_ylim(0, min(float(fd["nll"].quantile(0.99)) * 1.15, 2.5))
    axes[0].legend(loc="upper center", ncol=4, fontsize=7.4, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, -0.18), markerscale=1.4)

    # Panel B: Selective Prediction Risk@80% across label delays
    pols = ["Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
    delays = [0, 3, 7, 14]
    x = np.arange(len(delays))
    width = 0.16
    frozen_risk = metrics["headline"]["frozen_core_risk80"] * 100.0
    axes[1].axhline(frozen_risk, color="#333333", linestyle="--", linewidth=1.2, label=f"Frozen ({frozen_risk:.1f}%)")
    for j, p in enumerate(pols):
        sub = t3_df[t3_df["policy"] == p].sort_values("delay_days")
        vals = sub["mean_risk_at_80"].to_numpy() * 100.0
        axes[1].bar(x + (j - 2) * width, vals, width=width, color=POL_COLORS[p], label=p, edgecolor="white", linewidth=0.4)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"Delay {d}d" for d in delays])
    axes[1].set_ylabel("Error Rate at 80% Coverage (%)")
    axes[1].set_title("(B) Selective Prediction Risk@80% Under Label Delay")
    all_v = t3_df["mean_risk_at_80"].to_numpy() * 100.0
    axes[1].set_ylim(max(0, float(min(all_v.min(), frozen_risk)) - 2.5), float(max(all_v.max(), frozen_risk)) + 3.2)
    axes[1].legend(loc="upper center", ncol=3, fontsize=7.6, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.5, -0.18))

    fig.tight_layout()
    save_fig(fig, "fig5_drift_triggers_and_abstention")


def make_fig6(t6_df: pd.DataFrame, metrics: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.4), sharey=True)
    for ax, outcome, r2_key, title_lbl in [
        (axes[0], "Delta NLL", "ols_adj_r2_nll", "Delta NLL (Policy - Frozen)"),
        (axes[1], "Delta Brier", "ols_adj_r2_brier", "Delta Brier (Policy - Frozen)"),
    ]:
        sub = t6_df[t6_df["outcome"] == outcome].copy().iloc[::-1].reset_index(drop=True)
        y_pos = np.arange(len(sub))
        ax.axvline(0.0, color="#374151", linestyle="--", linewidth=1.0)
        for i, r in sub.iterrows():
            col = "#702D43" if r["q_bh"] < 0.05 and r["beta"] > 0 else ("#009E73" if r["q_bh"] < 0.05 else "#9CA3AF")
            ax.errorbar(r["beta"], i, xerr=[[r["beta"] - r["ci_low"]], [r["ci_high"] - r["beta"]]], fmt="o", color=col, ecolor=col, elinewidth=1.6, capsize=3, markersize=5.5)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["predictor"])
        ax.set_xlabel("HC3 OLS Coefficient (95% CI)")
        ax.set_title(f"{title_lbl}  (Adj. R^2 = {metrics['headline'][r2_key]:.3f})")

    leg = [
        plt.Line2D([0], [0], marker="o", color="#702D43", markersize=6, label="Worsens Regret (q_BH < 0.05)"),
        plt.Line2D([0], [0], marker="o", color="#009E73", markersize=6, label="Reduces Regret (q_BH < 0.05)"),
        plt.Line2D([0], [0], marker="o", color="#9CA3AF", markersize=6, label="Not Significant (q_BH >= 0.05)"),
    ]
    fig.legend(handles=leg, loc="upper center", ncol=3, frameon=True, edgecolor="#D8CABD", bbox_to_anchor=(0.56, 1.04))
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    save_fig(fig, "fig6_regret_predictors")


def main() -> None:
    daily_df = pd.read_csv(DATA_DIR / "daily_evaluations.csv")
    traj_df = pd.read_csv(DATA_DIR / "trajectory_summary.csv")
    t1_df = pd.read_csv(TABLES_DIR / "table1_policy_leaderboard.csv")
    t2_df = pd.read_csv(TABLES_DIR / "table2_model_x_policy.csv")
    t3_df = pd.read_csv(TABLES_DIR / "table3_label_delay_matrix.csv")
    t6_df = pd.read_csv(TABLES_DIR / "table6_regret_predictors.csv")
    metrics = json.loads((RES_DIR / "metrics.json").read_text(encoding="utf-8"))

    d0 = traj_df[traj_df["delay_days"] == 0]
    make_fig1(daily_df)
    make_fig2(t2_df, t1_df)
    make_fig3(t2_df, d0)
    make_fig4(t3_df)
    make_fig5(daily_df, t3_df, metrics)
    make_fig6(t6_df, metrics)
    print(f"[DONE] Saved all 6 figures (PNG + PDF) in {FIG_DIR}")


if __name__ == "__main__":
    main()
