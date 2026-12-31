# When Retraining Hurts: Rolling-Window Concept Drift, Label-Delay Regimes, and Adaptation Economics in Production Machine Learning

[![Project Page](https://img.shields.io/badge/Project%20Page-GitHub%20Pages-702D43)](https://ilikeapplesandbananas.github.io/rolling-drift-retraining-audit/)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF%20(12%20pages)-28211E)](paper/paper.pdf)
[![Dataset](https://img.shields.io/badge/Dataset-48%2C960%20Daily%20Runs-009E73)](data/processed/daily_evaluations.csv)
[![Google Scholar](https://img.shields.io/badge/Google%20Scholar-Profile-4285F4)](https://scholar.google.com/citations?user=VQpqvJ4AAAAJ&hl=en)

**Author:** Mbesa Lephoto, BSc Information Technology (Software Engineering), Eduvos, Johannesburg, South Africa (`con-1522995-q3g8@vossie.net`)  
**Research Period:** June to December 2026 (6 months)

---

## Overview

Production machine learning systems are routinely retrained on fixed schedules under the assumption that fresher data always lowers error. This study runs a strictly causal 60-step (virtual two-month) rolling-window replay spanning **7 ordered archival OpenML streams plus 1 stationary negative control** (`credit-default`; `238,792` records total), **6 model families** (`L2-LR`, `SGD-Online`, `RF`, `HistGBDT`, `XGBoost`, and PyTorch `TemporalMLP`), **7 retraining policies**, and **4 label-arrival delays** (`0`, `3`, `7`, and `14` steps), totaling **816 trajectories** and **48,960 causal evaluations** timed with `time.process_time()` CPU seconds.

* **Interactive Project Page:** [https://ilikeapplesandbananas.github.io/rolling-drift-retraining-audit/](https://ilikeapplesandbananas.github.io/rolling-drift-retraining-audit/)
* **Full Preprint PDF:** [paper/paper.pdf](paper/paper.pdf) (`12` pages, [LaTeX source](paper/paper.tex), [BibTeX](paper/references.bib))

---

## Key Empirical Findings

| Dimension | Core Result | Scope |
|---|---|---|
| **Expanding Beats Sliding & Drift** | **Expand-7d** achieves the lowest pooled delay-zero NLL (**`0.4707`**, AUROC `0.8313`, **`14.58%` regret**) vs. Frozen (`0.5465`, `q_BH = 0.00026`) at **`4.62s` mean (`3.12s` median) CPU update time**. **Drift-PH** cuts compute to **`0.90s` mean (`0.34s` median; `5.1x` faster)** with `4.12` retrains, trading accuracy (`0.5171` NLL, `q_BH = 0.0085` vs. `Expand-7d`). | `6` models x `8` datasets (`48` runs/policy) |
| **When Retraining Hurts** | Adaptive retraining finishes worse than Frozen on **`28.47%` of delay-zero trajectories** and **`36.33%` across all label-delay regimes**. Excluding `SGD-Online` (`0.4692`) or `credit-default` (`0.4750`) preserves `Expand-7d`'s #1 ranking. | `816` total 60-step trajectories |
| **Label-Delay Collapse** | Across 4 core models (Frozen NLL `0.5582`), **only `Expand-7d` stays below Frozen at every delay** (`0d: 0.4755` to `14d: 0.5174`). At delay 14, **`Slide-7d` degrades to `0.5803` (`65.62%` regret)**. | `4` core models (`0`, `3`, `7`, `14`-step delays) |
| **Streams vs. Control** | Drifting streams gain sharply (`electricity +0.2443`, `gas-drift +0.2093`, `bank-marketing +0.1800`), stationary control `credit-default` barely moves (`+0.0068`), and 117s `eeg-eye-state` favors Frozen (`0.8153`). | `7` ordered + `1` stationary control |
| **Weak Covariate Alarms** | Unsupervised KS drift correlates modestly with daily Frozen NLL (**Spearman `rho = +0.2174`, `p = 3.7e-32`**). | Daily Frozen runs (`2,880` evals) |
| **Friedman & HC3 Regret** | Delay-zero stream-level Friedman tests are significant on all 4 metrics (`NLL p = 0.00070`, `AUROC p = 0.0044`, `Brier p = 0.0086`, `ECE-10 p = 0.0078`). HC3 OLS explains **`6.0%`** (`Delta NLL`) and **`6.1%`** (`Delta Brier`); `Slide-7d` raises `Delta NLL` (`+0.0770`, `q_BH = 0.0389`). | Friedman (`N=8`) & HC3 OLS |

---

## Visual Highlights

| 60-Day Rolling Trajectories (Figure 1) | Label-Delay Regret Collapse (Figure 4) |
|---|---|
| ![60-Day Rolling Trajectories](results/figures/fig1_60day_drift_trajectories.png) | ![Label-Delay Collapse](results/figures/fig4_label_delay_collapse.png) |

---

## Repository Structure

```text
rolling-drift-retraining-audit/
|-- src/
|   |-- 01_run_rolling_experiments.py  # 8-stream x 60-day causal rolling drift simulation
|   |-- 02_analyze_results.py          # Non-parametric tests, HC3 OLS, 8 CSV tables
|   |-- 03_generate_figures.py         # Generate 6 color PNG + PDF figures
|-- data/processed/
|   |-- stream_summary.csv             # 8 OpenML stream metadata
|   |-- daily_evaluations.csv          # 48,960 causal daily evaluations
|   |-- trajectory_summary.csv         # 816 60-day trajectory summaries
|-- results/
|   |-- metrics.json                   # Machine-readable statistical summary
|   |-- tables/                        # 8 CSV summary tables
|   |-- figures/                       # 6 empirical figures (300 DPI PNG + vector PDF)
|-- paper/                             # paper.pdf, paper.tex, references.bib
|-- docs/                              # Static GitHub Pages website
|-- CITATION.cff
|-- requirements.txt
```

---

## Reproduction

```bash
pip install -r requirements.txt
python src/01_run_rolling_experiments.py
python src/02_analyze_results.py
python src/03_generate_figures.py
```
