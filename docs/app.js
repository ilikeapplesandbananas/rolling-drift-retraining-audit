(function () {
  "use strict";

  const FIG_META = {
    fig1: {
      src: "figures/fig1_60day_drift_trajectories.png",
      alt: "60-Day Rolling NLL and AUROC Trajectories",
      caption: "Figure 1. Two-month (60-day) 5-day rolling mean NLL (A) and AUROC (B) trajectories across all 7 policies at zero label delay, pooled across 6 model families and 8 real OpenML streams."
    },
    fig2: {
      src: "figures/fig2_compute_accuracy_pareto.png",
      alt: "Compute Cost vs NLL Pareto and Retraining Frequency",
      caption: "Figure 2. (A) Warm-normalized 60-day compute (median Day 0 fit + incremental update time, log scale) versus mean daily NLL across all 42 (model, policy) pairs. (B) Mean retrains per trajectory versus NLL gain over Frozen (positive values indicate net benefit)."
    },
    fig3: {
      src: "figures/fig3_sliding_vs_expanding.png",
      alt: "Per-Stream NLL Dumbbell and Model x Policy Heatmap",
      caption: "Figure 3. (A) Per-stream mean 60-day NLL comparing Frozen, Expand-7d, and Slide-14d across all 8 OpenML streams. (B) Model x Policy Delta NLL heatmap relative to Frozen (green denotes improvement; red denotes retraining regret)."
    },
    fig4: {
      src: "figures/fig4_label_delay_collapse.png",
      alt: "Label Delay NLL Impact and Regret Rate Curves",
      caption: "Figure 4. (A) Mean Delta NLL relative to Frozen across 0-, 3-, 7-, and 14-day label delays. (B) Retraining regret rate (% of trajectories finishing worse than Frozen) as label feedback becomes staler."
    },
    fig5: {
      src: "figures/fig5_drift_triggers_and_abstention.png",
      alt: "KS Drift Correlation and Selective Risk@80",
      caption: "Figure 5. (A) Daily unsupervised maximum numeric KS drift versus Frozen NLL across all 8 OpenML streams (axis clipped at 2.5; Spearman rho = +0.128 spans all 2,880 unclipped runs). (B) Selective classification error rate at 80% coverage (Risk@80%) across label delays and adaptation policies."
    },
    fig6: {
      src: "figures/fig6_regret_predictors.png",
      alt: "HC3 OLS Regression Predictors of Retraining Regret",
      caption: "Figure 6. Standardized HC3 robust OLS coefficients (95% CIs) predicting trajectory-level retraining regret (Delta NLL Adj. R^2 = 0.260 and Delta Brier Adj. R^2 = 0.159 relative to Frozen)."
    }
  };

  const DELAY_LEVELS = [0, 3, 7, 14];
  const DELAY_LABELS = ["0 days (Immediate)", "3 days", "7 days (1 week)", "14 days (2 weeks)"];

  const state = {
    data: null,
    filter: "All",
    sortCol: "mean_nll",
    sortAsc: true,
    stSortCol: "nll_gain",
    stSortAsc: false
  };

  function makeCell(text, cls) {
    const td = document.createElement("td");
    td.textContent = text;
    if (cls) td.className = cls;
    return td;
  }

  function renderLeaderboard() {
    if (!state.data) return;
    const tbody = document.getElementById("leaderboard-body");
    tbody.replaceChildren();
    let rows = state.data.leaderboard.slice();
    if (state.filter !== "All") rows = rows.filter((r) => r.policy_type === state.filter);
    rows.sort((a, b) => {
      const va = a[state.sortCol];
      const vb = b[state.sortCol];
      if (typeof va === "string") return state.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return state.sortAsc ? va - vb : vb - va;
    });
    for (const r of rows) {
      const tr = document.createElement("tr");
      if (r.policy === "Drift-PH") tr.className = "highlight-row";
      const dTxt = (r.delta_nll_vs_frozen >= 0 ? "+" : "") + r.delta_nll_vs_frozen.toFixed(4);
      const dCls = r.policy === "Frozen" ? "num" : (r.delta_nll_vs_frozen < 0 ? "num helps-cell" : "num hurts-cell");
      tr.appendChild(makeCell(r.policy, ""));
      tr.appendChild(makeCell(r.policy_type, ""));
      tr.appendChild(makeCell(r.mean_auroc.toFixed(4), "num"));
      tr.appendChild(makeCell(r.mean_nll.toFixed(4), "num"));
      tr.appendChild(makeCell(dTxt, dCls));
      tr.appendChild(makeCell(r.mean_brier.toFixed(4), "num"));
      tr.appendChild(makeCell((r.mean_risk_at_80 * 100).toFixed(1) + "%", "num"));
      tr.appendChild(makeCell(r.mean_retrains.toFixed(2), "num"));
      tr.appendChild(makeCell(r.mean_retrain_sec.toFixed(2) + "s", "num"));
      tr.appendChild(makeCell(r.regret_rate_pct.toFixed(2) + "%", "num"));
      tbody.appendChild(tr);
    }
  }

  function renderDelay() {
    if (!state.data) return;
    const idx = Number(document.getElementById("delay-slider").value);
    const delay = DELAY_LEVELS[idx];
    document.getElementById("delay-label").textContent = DELAY_LABELS[idx];
    const tbody = document.getElementById("delay-body");
    tbody.replaceChildren();
    const rows = state.data.delay_matrix.filter((r) => r.delay_days === delay);
    for (const r of rows) {
      const tr = document.createElement("tr");
      if (r.policy === "Expand-7d") tr.className = "highlight-row";
      const dTxt = (r.delta_nll_vs_frozen >= 0 ? "+" : "") + r.delta_nll_vs_frozen.toFixed(4);
      const dCls = r.delta_nll_vs_frozen <= 0 ? "num helps-cell" : "num hurts-cell";
      tr.appendChild(makeCell(r.policy, ""));
      tr.appendChild(makeCell(r.mean_auroc.toFixed(4), "num"));
      tr.appendChild(makeCell(r.mean_nll.toFixed(4), "num"));
      tr.appendChild(makeCell(dTxt, dCls));
      tr.appendChild(makeCell(r.mean_brier.toFixed(4), "num"));
      tr.appendChild(makeCell((r.mean_risk_at_80 * 100).toFixed(1) + "%", "num"));
      tr.appendChild(makeCell(r.mean_retrains.toFixed(2), "num"));
      tr.appendChild(makeCell(r.regret_rate_pct.toFixed(2) + "%", r.regret_rate_pct >= 50 ? "num hurts-cell" : "num"));
      tbody.appendChild(tr);
    }
  }

  function renderStreams() {
    if (!state.data) return;
    const tbody = document.getElementById("stream-body");
    tbody.replaceChildren();
    const rows = state.data.streams.slice().sort((a, b) => {
      const va = a[state.stSortCol];
      const vb = b[state.stSortCol];
      if (typeof va === "string") return state.stSortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
      return state.stSortAsc ? va - vb : vb - va;
    });
    for (const s of rows) {
      const tr = document.createElement("tr");
      const slTxt = (s.slide14_minus_expand7 >= 0 ? "+" : "") + s.slide14_minus_expand7.toFixed(4);
      const slCls = s.slide14_minus_expand7 < 0 ? "num helps-cell" : "num hurts-cell";
      tr.appendChild(makeCell(s.stream, ""));
      tr.appendChild(makeCell(s.n_rows.toLocaleString(), "num"));
      tr.appendChild(makeCell(String(s.n_features), "num"));
      tr.appendChild(makeCell(s.mean_ks_drift.toFixed(3), "num"));
      tr.appendChild(makeCell(s.frozen_nll.toFixed(4), "num"));
      tr.appendChild(makeCell(s.best_policy, ""));
      tr.appendChild(makeCell(s.best_nll.toFixed(4), "num"));
      tr.appendChild(makeCell("+" + s.nll_gain.toFixed(4), "num helps-cell"));
      tr.appendChild(makeCell(slTxt, slCls));
      tbody.appendChild(tr);
    }
  }

  function bindEvents() {
    document.querySelectorAll("[data-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-filter]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        state.filter = btn.getAttribute("data-filter") || "All";
        renderLeaderboard();
      });
    });

    document.querySelectorAll(".sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.getAttribute("data-col");
        if (state.sortCol === col) state.sortAsc = !state.sortAsc;
        else {
          state.sortCol = col;
          state.sortAsc = ["policy", "mean_nll", "delta_nll_vs_frozen", "mean_brier", "mean_risk_at_80", "mean_retrains", "mean_retrain_sec", "regret_rate_pct"].includes(col);
        }
        renderLeaderboard();
      });
    });

    document.querySelectorAll(".st-sort-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const col = btn.getAttribute("data-col");
        if (state.stSortCol === col) state.stSortAsc = !state.stSortAsc;
        else {
          state.stSortCol = col;
          state.stSortAsc = col === "stream";
        }
        renderStreams();
      });
    });

    document.querySelectorAll("[data-fig]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-fig]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const meta = FIG_META[btn.getAttribute("data-fig")];
        if (meta) {
          const img = document.getElementById("active-figure-img");
          img.src = meta.src;
          img.alt = meta.alt;
          document.getElementById("active-figure-caption").textContent = meta.caption;
        }
      });
    });

    document.getElementById("delay-slider").addEventListener("input", renderDelay);
  }

  document.addEventListener("DOMContentLoaded", async () => {
    bindEvents();
    document.getElementById("active-figure-caption").textContent = FIG_META.fig1.caption;
    const resp = await fetch("data.json", { cache: "no-store" });
    state.data = await resp.json();
    renderLeaderboard();
    renderDelay();
    renderStreams();
  });
})();
