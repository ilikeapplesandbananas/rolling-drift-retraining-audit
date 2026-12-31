"""Statistical analysis, non-parametric tests, HC3 OLS regret modeling, and table generation."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, spearmanr, t as student_t, wilcoxon

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
RES_DIR = ROOT_DIR / "results"
TABLES_DIR = RES_DIR / "tables"
TABLES_DIR.mkdir(parents=True, exist_ok=True)

ALL_MODELS = ["L2-LR", "SGD-Online", "RF", "HistGBDT", "XGBoost", "TemporalMLP"]
ALL_POLICIES = ["Frozen", "Expand-14d", "Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
DELAY_POLICIES = ["Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]


def bh_fdr(p_values: list[float]) -> list[float]:
    n = len(p_values)
    if n == 0:
        return []
    order = np.argsort(p_values)
    ranked = np.array(p_values, dtype=float)[order]
    q = np.empty(n, dtype=float)
    min_so_far = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        min_so_far = min(min_so_far, val)
        q[i] = min_so_far
    out = np.empty(n, dtype=float)
    out[order] = np.clip(q, 0.0, 1.0)
    return out.tolist()


def cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return 0.0
    diff = a[:, None] - b[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(a) * len(b)))


def hc3_ols(X: np.ndarray, y: np.ndarray, names: list[str], outcome: str) -> tuple[list[dict], float]:
    n, k = X.shape
    Xd = np.column_stack([np.ones(n), X])
    all_names = ["Intercept"] + names
    XtX_inv = np.linalg.pinv(Xd.T @ Xd)
    beta = XtX_inv @ (Xd.T @ y)
    resid = y - Xd @ beta
    H_diag = np.einsum("ij,jk,ik->i", Xd, XtX_inv, Xd)
    denom = np.clip(1.0 - H_diag, 1e-4, 1.0)
    scale = (resid ** 2) / (denom ** 2)
    cov = XtX_inv @ (Xd.T * scale) @ Xd @ XtX_inv
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    t_stat = beta / se
    df = max(1, n - Xd.shape[1])
    p_vals = [float(2.0 * student_t.sf(abs(tv), df)) for tv in t_stat]
    q_vals = bh_fdr(p_vals[1:])

    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-18)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / max(1, n - Xd.shape[1])

    rows = []
    for i in range(1, len(all_names)):
        b_i = float(beta[i])
        se_i = float(se[i])
        ci_half = float(student_t.ppf(0.975, df) * se_i)
        rows.append({
            "outcome": outcome,
            "predictor": all_names[i],
            "beta": round(b_i, 5),
            "se_hc3": round(se_i, 5),
            "ci_low": round(b_i - ci_half, 5),
            "ci_high": round(b_i + ci_half, 5),
            "t_stat": round(float(t_stat[i]), 3),
            "p_raw": float(p_vals[i]),
            "q_bh": float(q_vals[i - 1]),
        })
    return rows, round(float(adj_r2), 4)


def sanitize(obj):
    if isinstance(obj, dict):
        return {k: sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def main() -> None:
    stream_df = pd.read_csv(DATA_DIR / "stream_summary.csv")
    daily_df = pd.read_csv(DATA_DIR / "daily_evaluations.csv")
    traj_df = pd.read_csv(DATA_DIR / "trajectory_summary.csv")

    # Join Frozen baseline (delay=0) to every trajectory for delta and regret computation
    frozen_ref = (
        traj_df[(traj_df["delay_days"] == 0) & (traj_df["policy"] == "Frozen")]
        [["stream", "model", "mean_nll", "mean_brier", "mean_auroc", "mean_ece_10", "total_compute_sec"]]
        .rename(columns={
            "mean_nll": "frozen_nll",
            "mean_brier": "frozen_brier",
            "mean_auroc": "frozen_auroc",
            "mean_ece_10": "frozen_ece_10",
            "total_compute_sec": "frozen_compute",
        })
    )
    traj_df = traj_df.merge(frozen_ref, on=["stream", "model"], how="left")
    traj_df["delta_nll"] = traj_df["mean_nll"] - traj_df["frozen_nll"]
    traj_df["delta_brier"] = traj_df["mean_brier"] - traj_df["frozen_brier"]
    traj_df["delta_auroc"] = traj_df["mean_auroc"] - traj_df["frozen_auroc"]
    traj_df["hurts_nll"] = (traj_df["delta_nll"] > 0.0).astype(int)

    # Incremental update compute (0.00s for Frozen) and warm-normalized total compute
    traj_df["retrain_compute_sec"] = (traj_df["total_compute_sec"] - traj_df["init_compute_sec"]).clip(lower=0.0)
    warm_init = (
        traj_df[traj_df["delay_days"] == 0]
        .groupby(["stream", "model"])["init_compute_sec"]
        .median()
        .reset_index()
        .rename(columns={"init_compute_sec": "warm_init_sec"})
    )
    traj_df = traj_df.merge(warm_init, on=["stream", "model"], how="left")
    traj_df["warm_total_compute_sec"] = traj_df["warm_init_sec"] + traj_df["retrain_compute_sec"]

    # Table 1: Policy leaderboard at delay=0 (6 models x 8 streams = 48 trajectories per policy)
    d0 = traj_df[traj_df["delay_days"] == 0].copy()
    t1_rows = []
    for p in ALL_POLICIES:
        sub = d0[d0["policy"] == p]
        regret_pct = 0.0 if p == "Frozen" else float(100.0 * sub["hurts_nll"].mean())
        t1_rows.append({
            "policy": p,
            "n_trajectories": int(len(sub)),
            "mean_auroc": round(float(sub["mean_auroc"].mean()), 4),
            "mean_nll": round(float(sub["mean_nll"].mean()), 4),
            "delta_nll_vs_frozen": round(float(sub["delta_nll"].mean()), 4),
            "mean_brier": round(float(sub["mean_brier"].mean()), 4),
            "mean_ece_10": round(float(sub["mean_ece_10"].mean()), 4),
            "mean_risk_at_80": round(float(sub["mean_risk_at_80"].mean()), 4),
            "mean_retrains": round(float(sub["retrain_count"].mean()), 2),
            "mean_retrain_sec": round(float(sub["retrain_compute_sec"].mean()), 2),
            "median_retrain_sec": round(float(sub["retrain_compute_sec"].median()), 2),
            "iqr_retrain_sec_low": round(float(sub["retrain_compute_sec"].quantile(0.25)), 2),
            "iqr_retrain_sec_high": round(float(sub["retrain_compute_sec"].quantile(0.75)), 2),
            "mean_warm_compute_sec": round(float(sub["warm_total_compute_sec"].mean()), 2),
            "mean_compute_sec": round(float(sub["total_compute_sec"].mean()), 2),
            "regret_rate_pct": round(regret_pct, 2),
        })
    t1_df = pd.DataFrame(t1_rows).sort_values("mean_nll", ascending=True).reset_index(drop=True)
    t1_df.to_csv(TABLES_DIR / "table1_policy_leaderboard.csv", index=False)

    # Table 2: Model x Policy matrix at delay=0
    t2_rows = []
    for m in ALL_MODELS:
        for p in ALL_POLICIES:
            sub = d0[(d0["model"] == m) & (d0["policy"] == p)]
            t2_rows.append({
                "model": m,
                "policy": p,
                "mean_auroc": round(float(sub["mean_auroc"].mean()), 4),
                "mean_nll": round(float(sub["mean_nll"].mean()), 4),
                "delta_nll_vs_frozen": round(float(sub["delta_nll"].mean()), 4),
                "mean_brier": round(float(sub["mean_brier"].mean()), 4),
                "mean_retrain_sec": round(float(sub["retrain_compute_sec"].mean()), 2),
                "mean_warm_compute_sec": round(float(sub["warm_total_compute_sec"].mean()), 2),
                "mean_compute_sec": round(float(sub["total_compute_sec"].mean()), 2),
                "mean_retrains": round(float(sub["retrain_count"].mean()), 2),
                "regret_rate_pct": round(0.0 if p == "Frozen" else float(100.0 * sub["hurts_nll"].mean()), 2),
            })
    t2_df = pd.DataFrame(t2_rows)
    t2_df.to_csv(TABLES_DIR / "table2_model_x_policy.csv", index=False)

    # 5-batch-model sensitivity (excluding SGD-Online)
    b5_d0 = d0[d0["model"] != "SGD-Online"].copy()
    b5_rows = []
    for p in ALL_POLICIES:
        sub = b5_d0[b5_d0["policy"] == p]
        b5_rows.append({
            "policy": p,
            "mean_auroc": round(float(sub["mean_auroc"].mean()), 4),
            "mean_nll": round(float(sub["mean_nll"].mean()), 4),
            "delta_nll_vs_frozen": round(float(sub["delta_nll"].mean()), 4),
            "mean_brier": round(float(sub["mean_brier"].mean()), 4),
            "mean_retrain_sec": round(float(sub["retrain_compute_sec"].mean()), 2),
            "regret_rate_pct": round(0.0 if p == "Frozen" else float(100.0 * sub["hurts_nll"].mean()), 2),
        })
    b5_df = pd.DataFrame(b5_rows).sort_values("mean_nll", ascending=True).reset_index(drop=True)
    b5_map = {r["policy"]: r for r in b5_rows}

    # 7 ordered-stream sensitivity (excluding stationary negative control credit-default)
    ord7_streams = set(stream_df[stream_df["stream_role"] == "ordered_stream"]["stream"])
    o7_d0 = d0[d0["stream"].isin(ord7_streams)].copy()
    o7_rows = []
    for p in ALL_POLICIES:
        sub = o7_d0[o7_d0["policy"] == p]
        o7_rows.append({
            "policy": p,
            "mean_auroc": round(float(sub["mean_auroc"].mean()), 4),
            "mean_nll": round(float(sub["mean_nll"].mean()), 4),
            "delta_nll_vs_frozen": round(float(sub["delta_nll"].mean()), 4),
            "mean_brier": round(float(sub["mean_brier"].mean()), 4),
            "mean_retrain_sec": round(float(sub["retrain_compute_sec"].mean()), 2),
            "median_retrain_sec": round(float(sub["retrain_compute_sec"].median()), 2),
            "regret_rate_pct": round(0.0 if p == "Frozen" else float(100.0 * sub["hurts_nll"].mean()), 2),
        })
    o7_df = pd.DataFrame(o7_rows).sort_values("mean_nll", ascending=True).reset_index(drop=True)
    o7_map = {r["policy"]: r for r in o7_rows}

    # Table 3: Label-delay matrix across 4 core models (L2-LR, HistGBDT, XGBoost, TemporalMLP) x 8 streams
    core_models = ["L2-LR", "HistGBDT", "XGBoost", "TemporalMLP"]
    delay_sub = traj_df[traj_df["model"].isin(core_models) & traj_df["policy"].isin(DELAY_POLICIES)].copy()
    frozen_core = traj_df[(traj_df["delay_days"] == 0) & (traj_df["policy"] == "Frozen") & (traj_df["model"].isin(core_models))]
    frozen_core_nll = float(frozen_core["mean_nll"].mean())
    frozen_core_auroc = float(frozen_core["mean_auroc"].mean())
    frozen_core_brier = float(frozen_core["mean_brier"].mean())
    frozen_core_risk80 = float(frozen_core["mean_risk_at_80"].mean())

    t3_rows = []
    for dly in [0, 3, 7, 14]:
        for p in DELAY_POLICIES:
            sub = delay_sub[(delay_sub["delay_days"] == dly) & (delay_sub["policy"] == p)]
            t3_rows.append({
                "delay_days": dly,
                "policy": p,
                "n_trajectories": int(len(sub)),
                "mean_auroc": round(float(sub["mean_auroc"].mean()), 4),
                "mean_nll": round(float(sub["mean_nll"].mean()), 4),
                "delta_nll_vs_frozen": round(float(sub["delta_nll"].mean()), 4),
                "mean_brier": round(float(sub["mean_brier"].mean()), 4),
                "mean_risk_at_80": round(float(sub["mean_risk_at_80"].mean()), 4),
                "mean_retrains": round(float(sub["retrain_count"].mean()), 2),
                "regret_rate_pct": round(float(100.0 * sub["hurts_nll"].mean()), 2),
            })
    t3_df = pd.DataFrame(t3_rows)
    t3_df.to_csv(TABLES_DIR / "table3_label_delay_matrix.csv", index=False)

    # Table 4: Stream stratification at delay=0
    t4_rows = []
    for _, sr in stream_df.iterrows():
        sname = sr["stream"]
        sd0 = d0[d0["stream"] == sname]
        f_nll = float(sd0[sd0["policy"] == "Frozen"]["mean_nll"].mean())
        f_auc = float(sd0[sd0["policy"] == "Frozen"]["mean_auroc"].mean())
        p_nlls = sd0.groupby("policy")["mean_nll"].mean()
        best_pol = str(p_nlls.idxmin())
        best_nll = float(p_nlls.min())
        slide14_nll = float(p_nlls["Slide-14d"])
        exp7_nll = float(p_nlls["Expand-7d"])
        mean_ks = float(sd0[sd0["policy"] == "Frozen"]["mean_ks_drift"].mean())
        t4_rows.append({
            "stream": sname,
            "openml_id": int(sr["openml_id"]),
            "n_rows": int(sr["n_rows"]),
            "avg_day_rows": int(sr["avg_day_rows"]),
            "n_features": int(sr["n_features"]),
            "base_rate_shift": round(float(sr["base_rate_shift"]), 4),
            "mean_ks_drift": round(mean_ks, 4),
            "frozen_auroc": round(f_auc, 4),
            "frozen_nll": round(f_nll, 4),
            "best_policy": best_pol,
            "best_nll": round(best_nll, 4),
            "nll_gain": round(f_nll - best_nll, 4),
            "slide14_minus_expand7": round(slide14_nll - exp7_nll, 4),
        })
    t4_df = pd.DataFrame(t4_rows).sort_values("nll_gain", ascending=False).reset_index(drop=True)
    t4_df.to_csv(TABLES_DIR / "table4_stream_stratification.csv", index=False)

    # Table 5: Temporal decay phases (Days 1-15, 16-30, 31-45, 46-60) at delay=0
    dd0 = daily_df[daily_df["delay_days"] == 0].copy()
    dd0["phase"] = pd.cut(dd0["day"], bins=[0, 15, 30, 45, 60], labels=["Days 1-15", "Days 16-30", "Days 31-45", "Days 46-60"])
    t5_rows = []
    for p in ALL_POLICIES:
        for ph in ["Days 1-15", "Days 16-30", "Days 31-45", "Days 46-60"]:
            sub = dd0[(dd0["policy"] == p) & (dd0["phase"] == ph)]
            t5_rows.append({
                "policy": p,
                "phase": ph,
                "mean_nll": round(float(sub["nll"].mean()), 4),
                "mean_auroc": round(float(sub["auroc"].mean()), 4),
                "mean_brier": round(float(sub["brier"].mean()), 4),
                "mean_ece_10": round(float(sub["ece_10"].mean()), 4),
            })
    t5_df = pd.DataFrame(t5_rows)
    t5_df.to_csv(TABLES_DIR / "table5_temporal_decay_phases.csv", index=False)

    # Table 6: HC3 robust OLS predicting Retraining Regret (Delta NLL and Delta Brier) across all adaptive trajectories
    reg_df = traj_df[traj_df["policy"] != "Frozen"].copy()
    reg_df = reg_df.merge(stream_df[["stream", "base_rate_shift"]], on="stream", how="left")
    reg_df["abs_br_shift"] = reg_df["base_rate_shift"].abs()
    reg_df["log_features"] = np.log1p(reg_df["n_features"])
    reg_df["delay_std"] = (reg_df["delay_days"] - reg_df["delay_days"].mean()) / max(reg_df["delay_days"].std(), 1e-9)
    reg_df["ks_std"] = (reg_df["mean_ks_drift"] - reg_df["mean_ks_drift"].mean()) / max(reg_df["mean_ks_drift"].std(), 1e-9)
    reg_df["br_std"] = (reg_df["abs_br_shift"] - reg_df["abs_br_shift"].mean()) / max(reg_df["abs_br_shift"].std(), 1e-9)
    reg_df["feat_std"] = (reg_df["log_features"] - reg_df["log_features"].mean()) / max(reg_df["log_features"].std(), 1e-9)

    pred_cols = ["ks_std", "br_std", "delay_std", "feat_std"]
    pred_labels = ["KS Drift (std)", "|Base-Rate Shift| (std)", "Label Delay Days (std)", "log(1 + Features) (std)"]
    # Model dummies (ref = L2-LR)
    for m in ["SGD-Online", "RF", "HistGBDT", "XGBoost", "TemporalMLP"]:
        col = f"m_{m}"
        reg_df[col] = (reg_df["model"] == m).astype(float)
        pred_cols.append(col)
        pred_labels.append(f"Model: {m} (vs L2-LR)")
    # Policy dummies (ref = Expand-14d)
    for p in ["Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]:
        col = f"p_{p}"
        reg_df[col] = (reg_df["policy"] == p).astype(float)
        pred_cols.append(col)
        pred_labels.append(f"Policy: {p} (vs Expand-14d)")

    X_reg = reg_df[pred_cols].to_numpy(dtype=float)
    ols_nll, adj_r2_nll = hc3_ols(X_reg, reg_df["delta_nll"].to_numpy(dtype=float), pred_labels, "Delta NLL")
    ols_brier, adj_r2_brier = hc3_ols(X_reg, reg_df["delta_brier"].to_numpy(dtype=float), pred_labels, "Delta Brier")
    t6_df = pd.DataFrame(ols_nll + ols_brier)
    t6_df.to_csv(TABLES_DIR / "table6_regret_predictors.csv", index=False)

    # Table 7a: Friedman omnibus tests (stream-level blocks at delay=0)
    t7a_rows = []
    stream_pol = d0.groupby(["stream", "policy"])[["mean_nll", "mean_auroc", "mean_brier", "mean_ece_10"]].mean().reset_index()
    for metric in ["mean_nll", "mean_auroc", "mean_brier", "mean_ece_10"]:
        piv = stream_pol.pivot(index="stream", columns="policy", values=metric)[ALL_POLICIES].dropna()
        stat, pval = friedmanchisquare(*[piv[c].to_numpy() for c in ALL_POLICIES])
        t7a_rows.append({
            "test_type": "Friedman (7 Policies)",
            "regime": "Delay=0",
            "metric": metric.replace("mean_", ""),
            "n_blocks": int(len(piv)),
            "statistic": round(float(stat), 3),
            "p_raw": float(pval),
        })

    stream_mod = d0.groupby(["stream", "model"])[["mean_nll", "mean_auroc", "mean_brier", "mean_ece_10"]].mean().reset_index()
    for metric in ["mean_nll", "mean_auroc", "mean_brier", "mean_ece_10"]:
        piv = stream_mod.pivot(index="stream", columns="model", values=metric)[ALL_MODELS].dropna()
        stat, pval = friedmanchisquare(*[piv[c].to_numpy() for c in ALL_MODELS])
        t7a_rows.append({
            "test_type": "Friedman (6 Models)",
            "regime": "Delay=0",
            "metric": metric.replace("mean_", ""),
            "n_blocks": int(len(piv)),
            "statistic": round(float(stat), 3),
            "p_raw": float(pval),
        })

    # Delay=14 Friedman across 5 adaptive policies
    d14_sp = delay_sub[delay_sub["delay_days"] == 14].groupby(["stream", "policy"])[["mean_nll", "mean_auroc"]].mean().reset_index()
    for metric in ["mean_nll", "mean_auroc"]:
        piv = d14_sp.pivot(index="stream", columns="policy", values=metric)[DELAY_POLICIES].dropna()
        stat, pval = friedmanchisquare(*[piv[c].to_numpy() for c in DELAY_POLICIES])
        t7a_rows.append({
            "test_type": "Friedman (5 Adaptive Policies)",
            "regime": "Delay=14d",
            "metric": metric.replace("mean_", ""),
            "n_blocks": int(len(piv)),
            "statistic": round(float(stat), 3),
            "p_raw": float(pval),
        })
    t7a_df = pd.DataFrame(t7a_rows)
    t7a_df.to_csv(TABLES_DIR / "table7a_friedman_tests.csv", index=False)

    # Table 7b: Paired Wilcoxon signed-rank tests (48 stream x model pairs at delay=0)
    piv_nll = d0.pivot(index=["stream", "model"], columns="policy", values="mean_nll")
    piv_auc = d0.pivot(index=["stream", "model"], columns="policy", values="mean_auroc")
    comparisons = []
    for p in ALL_POLICIES[1:]:
        comparisons.append(("Delay=0", "nll", f"{p} vs Frozen", piv_nll["Frozen"].to_numpy(), piv_nll[p].to_numpy()))
        comparisons.append(("Delay=0", "auroc", f"{p} vs Frozen", piv_auc["Frozen"].to_numpy(), piv_auc[p].to_numpy()))
    comparisons.append(("Delay=0", "nll", "Slide-14d vs Expand-7d", piv_nll["Expand-7d"].to_numpy(), piv_nll["Slide-14d"].to_numpy()))
    comparisons.append(("Delay=0", "nll", "Drift-PH vs Expand-7d", piv_nll["Expand-7d"].to_numpy(), piv_nll["Drift-PH"].to_numpy()))

    w_rows = []
    raw_ps = []
    for reg, met, label, base, alt in comparisons:
        diff = alt - base
        if np.allclose(diff, 0.0):
            stat, pval = 0.0, 1.0
        else:
            res = wilcoxon(alt, base, zero_method="wilcox")
            stat, pval = float(res.statistic), float(res.pvalue)
        raw_ps.append(pval)
        w_rows.append({
            "regime": reg,
            "metric": met,
            "comparison": label,
            "base_mean": round(float(np.mean(base)), 4),
            "alt_mean": round(float(np.mean(alt)), 4),
            "diff": round(float(np.mean(diff)), 4),
            "cliffs_delta": round(cliffs_delta(alt, base), 3),
            "w_stat": round(stat, 1),
            "p_raw": pval,
        })
    q_list = bh_fdr(raw_ps)
    for row, qv in zip(w_rows, q_list):
        row["q_bh"] = float(qv)
    t7b_df = pd.DataFrame(w_rows)
    t7b_df.to_csv(TABLES_DIR / "table7b_wilcoxon_policies.csv", index=False)

    # Unsupervised KS drift vs daily Frozen NLL spike correlation
    f_daily = dd0[dd0["policy"] == "Frozen"].copy()
    rho_ks, p_ks = spearmanr(f_daily["ks_drift"], f_daily["nll"])

    # Headline dictionary
    t1_map = {r["policy"]: r for r in t1_rows}
    best_pol_row = t1_df.iloc[0].to_dict()
    worst_d0_row = t1_df.iloc[-1].to_dict()
    d14_slide7 = t3_df[(t3_df["delay_days"] == 14) & (t3_df["policy"] == "Slide-7d")].iloc[0]
    d14_exp7 = t3_df[(t3_df["delay_days"] == 14) & (t3_df["policy"] == "Expand-7d")].iloc[0]
    d0_slide14 = t3_df[(t3_df["delay_days"] == 0) & (t3_df["policy"] == "Slide-14d")].iloc[0]
    d0_exp7 = t3_df[(t3_df["delay_days"] == 0) & (t3_df["policy"] == "Expand-7d")].iloc[0]

    # Compute % of all delay=0 adaptive trajectories where retraining hurts NLL
    adapt_d0 = d0[d0["policy"] != "Frozen"]
    adapt_all = traj_df[traj_df["policy"] != "Frozen"]

    headline = {
        "best_policy_d0": str(best_pol_row["policy"]),
        "best_nll_d0": float(best_pol_row["mean_nll"]),
        "best_auroc_d0": float(best_pol_row["mean_auroc"]),
        "frozen_nll_d0": float(t1_map["Frozen"]["mean_nll"]),
        "frozen_auroc_d0": float(t1_map["Frozen"]["mean_auroc"]),
        "frozen_brier_d0": float(t1_map["Frozen"]["mean_brier"]),
        "frozen_compute_d0": float(t1_map["Frozen"]["mean_compute_sec"]),
        "expand7_nll_d0": float(t1_map["Expand-7d"]["mean_nll"]),
        "expand7_compute_d0": float(t1_map["Expand-7d"]["mean_compute_sec"]),
        "expand7_retrain_sec_d0": float(t1_map["Expand-7d"]["mean_retrain_sec"]),
        "expand7_median_retrain_sec_d0": float(t1_map["Expand-7d"]["median_retrain_sec"]),
        "slide14_nll_d0": float(t1_map["Slide-14d"]["mean_nll"]),
        "slide7_nll_d0": float(t1_map["Slide-7d"]["mean_nll"]),
        "drift_ks_nll_d0": float(t1_map["Drift-KS"]["mean_nll"]),
        "drift_ks_retrains_d0": float(t1_map["Drift-KS"]["mean_retrains"]),
        "drift_ph_nll_d0": float(t1_map["Drift-PH"]["mean_nll"]),
        "drift_ph_retrains_d0": float(t1_map["Drift-PH"]["mean_retrains"]),
        "drift_ph_retrain_sec_d0": float(t1_map["Drift-PH"]["mean_retrain_sec"]),
        "drift_ph_median_retrain_sec_d0": float(t1_map["Drift-PH"]["median_retrain_sec"]),
        "b5_frozen_nll": float(b5_map["Frozen"]["mean_nll"]),
        "b5_expand7_nll": float(b5_map["Expand-7d"]["mean_nll"]),
        "b5_expand7_auroc": float(b5_map["Expand-7d"]["mean_auroc"]),
        "b5_drift_ph_nll": float(b5_map["Drift-PH"]["mean_nll"]),
        "b5_drift_ph_retrain_sec": float(b5_map["Drift-PH"]["mean_retrain_sec"]),
        "b5_drift_ph_regret_pct": float(b5_map["Drift-PH"]["regret_rate_pct"]),
        "b5_slide7_nll": float(b5_map["Slide-7d"]["mean_nll"]),
        "b5_slide7_regret_pct": float(b5_map["Slide-7d"]["regret_rate_pct"]),
        "o7_frozen_nll": float(o7_map["Frozen"]["mean_nll"]),
        "o7_expand7_nll": float(o7_map["Expand-7d"]["mean_nll"]),
        "o7_drift_ph_nll": float(o7_map["Drift-PH"]["mean_nll"]),
        "o7_slide7_nll": float(o7_map["Slide-7d"]["mean_nll"]),
        "max_single_retrain_sec": round(float(daily_df["train_sec"].max()), 2),
        "max_init_sec": round(float(traj_df["init_compute_sec"].max()), 2),
        "regret_rate_d0_all_pct": round(float(100.0 * adapt_d0["hurts_nll"].mean()), 2),
        "regret_rate_all_pct": round(float(100.0 * adapt_all["hurts_nll"].mean()), 2),
        "worst_policy_d0": str(worst_d0_row["policy"]),
        "worst_nll_d0": float(worst_d0_row["mean_nll"]),
        "frozen_core_nll": round(frozen_core_nll, 4),
        "frozen_core_auroc": round(frozen_core_auroc, 4),
        "frozen_core_brier": round(frozen_core_brier, 4),
        "frozen_core_risk80": round(frozen_core_risk80, 4),
        "d0_exp7_core_nll": float(d0_exp7["mean_nll"]),
        "d0_slide14_core_nll": float(d0_slide14["mean_nll"]),
        "d14_exp7_core_nll": float(d14_exp7["mean_nll"]),
        "d14_slide7_core_nll": float(d14_slide7["mean_nll"]),
        "d14_slide7_regret_pct": float(d14_slide7["regret_rate_pct"]),
        "spearman_ks_vs_frozen_nll": round(float(rho_ks), 4),
        "spearman_ks_p": float(p_ks),
        "ols_adj_r2_nll": adj_r2_nll,
        "ols_adj_r2_brier": adj_r2_brier,
    }

    metrics = {
        "cohort": {
            "n_streams": int(len(stream_df)),
            "total_rows": int(stream_df["n_rows"].sum()),
            "n_days": 60,
            "n_models": 6,
            "n_policies": 7,
            "n_trajectories": int(len(traj_df)),
            "n_delay0_trajectories": int(len(d0)),
            "n_daily_eval_rows": int(len(daily_df)),
        },
        "headline": headline,
        "stream_summary": stream_df.to_dict(orient="records"),
        "table1_policy_leaderboard": t1_df.to_dict(orient="records"),
        "table2_model_x_policy": t2_df.to_dict(orient="records"),
        "batch5_sensitivity_d0": b5_df.to_dict(orient="records"),
        "ordered7_sensitivity_d0": o7_df.to_dict(orient="records"),
        "table3_label_delay_matrix": t3_df.to_dict(orient="records"),
        "table4_stream_stratification": t4_df.to_dict(orient="records"),
        "table5_temporal_decay_phases": t5_df.to_dict(orient="records"),
        "hc3_regressions": t6_df.to_dict(orient="records"),
        "friedman_tests": t7a_df.to_dict(orient="records"),
        "wilcoxon_policies": t7b_df.to_dict(orient="records"),
    }

    (RES_DIR / "metrics.json").write_text(json.dumps(sanitize(metrics), indent=2, allow_nan=False), encoding="utf-8")
    print("[DONE] Saved metrics.json and 8 summary CSV tables.")
    print("HEADLINE:", json.dumps(sanitize(headline), indent=2))


if __name__ == "__main__":
    main()
