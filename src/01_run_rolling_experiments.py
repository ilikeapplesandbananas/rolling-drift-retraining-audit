"""Run 60-day rolling-window concept drift, retraining policy, and label-delay experiments across 8 OpenML streams."""

from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import math
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

torch.set_num_threads(1)

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_DAYS = 60
BURN_IN_FRAC = 0.20
MAX_EXPAND_ROWS = 25000

ALL_MODELS = ["L2-LR", "SGD-Online", "RF", "HistGBDT", "XGBoost", "TemporalMLP"]
DELAY_MODELS = ["L2-LR", "HistGBDT", "XGBoost", "TemporalMLP"]
ALL_POLICIES = ["Frozen", "Expand-14d", "Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
DELAY_POLICIES = ["Expand-7d", "Slide-14d", "Slide-7d", "Drift-KS", "Drift-PH"]
DELAY_LEVELS = [3, 7, 14]


def set_seed(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 48) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class TorchMLPWrapper:
    def __init__(self, epochs: int = 5, batch_size: int = 1024, lr: float = 3e-3, seed: int = SEED) -> None:
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.seed = seed
        self.model: TabularMLP | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TorchMLPWrapper":
        torch.manual_seed(self.seed)
        X_t = torch.tensor(np.asarray(X, dtype=np.float32))
        y_t = torch.tensor(np.asarray(y, dtype=np.float32))
        self.model = TabularMLP(X_t.shape[1], hidden=48)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = nn.BCEWithLogitsLoss()
        n = X_t.shape[0]
        bs = min(self.batch_size, max(64, n))
        self.model.train()
        for _ in range(self.epochs):
            perm = torch.randperm(n)
            for start in range(0, n, bs):
                idx = perm[start : start + bs]
                opt.zero_grad()
                logits = self.model(X_t[idx])
                loss = loss_fn(logits, y_t[idx])
                loss.backward()
                opt.step()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        assert self.model is not None
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(np.asarray(X, dtype=np.float32))
            logits = self.model(X_t)
            p1 = torch.sigmoid(logits).clamp(1e-6, 1.0 - 1e-6).numpy()
        return np.column_stack([1.0 - p1, p1])


def make_model(name: str):
    if name == "L2-LR":
        return LogisticRegression(C=1.0, max_iter=300, solver="lbfgs")
    if name == "SGD-Online":
        return SGDClassifier(
            loss="log_loss",
            alpha=1e-3,
            learning_rate="invscaling",
            eta0=0.05,
            max_iter=30,
            tol=1e-3,
            random_state=SEED,
        )
    if name == "RF":
        return RandomForestClassifier(n_estimators=60, max_depth=12, min_samples_leaf=4, n_jobs=1, random_state=SEED)
    if name == "HistGBDT":
        return HistGradientBoostingClassifier(max_iter=60, max_depth=6, learning_rate=0.10, early_stopping=False, random_state=SEED)
    if name == "XGBoost":
        return XGBClassifier(
            n_estimators=60,
            max_depth=5,
            learning_rate=0.10,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            eval_metric="logloss",
            n_jobs=1,
            random_state=SEED,
            verbosity=0,
        )
    if name == "TemporalMLP":
        return TorchMLPWrapper(epochs=5, batch_size=1024, lr=3e-3, seed=SEED)
    raise ValueError(f"Unknown model: {name}")


def build_preprocessor(X_df: pd.DataFrame) -> tuple[ColumnTransformer, list[str], list[str]]:
    num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append((
            "num",
            Pipeline([
                ("imp", SimpleImputer(strategy="median")),
                ("sc", StandardScaler()),
            ]),
            num_cols,
        ))
    if cat_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imp", SimpleImputer(strategy="most_frequent")),
                ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=16)),
            ]),
            cat_cols,
        ))
    ct = ColumnTransformer(transformers, remainder="drop")
    return ct, num_cols, cat_cols


def load_streams() -> list[dict]:
    specs = [
        ("electricity", 151, "UP", None, "ordered_stream", "2.5 years (45,312 half-hour ticks; non-monotonic date field noted)"),
        ("airlines", 1169, "1", 36000, "ordered_stream", "Sequential flight-schedule slice (36,000 flights)"),
        ("bike-sharing", 42712, "MEDIAN", None, "ordered_stream", "2 years (17,379 hourly records, native order)"),
        ("bank-marketing", 1461, "2", None, "ordered_stream", "2.5 years (45,211 campaign calls)"),
        ("gas-drift", 1476, "GAS123", None, "ordered_stream", "36 months (13,910 sensor readings)"),
        ("eeg-eye-state", 1471, "2", None, "ordered_stream", "117 seconds (14,980 continuous EEG samples)"),
        ("nasa-phm", 42821, "MEDIAN_LE", 36000, "ordered_stream", "Run-to-failure turbofan cycles (36,000 engine cycles)"),
        ("credit-default", 42477, "1", None, "stationary_control", "Cross-sectional negative control (30,000 clients, no timestamps)"),
    ]
    streams = []
    for name, did, rule, cap, role, span in specs:
        t0 = time.process_time()
        ds = fetch_openml(data_id=did, as_frame=True, parser="auto")
        df = ds.frame.copy()
        target_col = ds.target_names[0] if ds.target_names else df.columns[-1]

        if cap is not None and len(df) > cap:
            df = df.iloc[:cap].reset_index(drop=True)

        y_raw = df[target_col]
        X_df = df.drop(columns=[target_col]).copy()
        if name == "electricity" and "date" in X_df.columns:
            X_df = X_df.drop(columns=["date"])
        if name == "bike-sharing" and "year" in X_df.columns:
            X_df = X_df.drop(columns=["year"])

        # Convert categorical/object columns cleanly
        for col in X_df.columns:
            if not pd.api.types.is_numeric_dtype(X_df[col]):
                X_df[col] = X_df[col].astype("string").fillna("MISSING")

        burn_idx = int(len(df) * BURN_IN_FRAC)
        if rule == "MEDIAN":
            y_num = pd.to_numeric(y_raw, errors="coerce").fillna(0.0).to_numpy()
            thresh = float(np.median(y_num[:burn_idx]))
            y = (y_num > thresh).astype(np.int64)
        elif rule == "MEDIAN_LE":
            y_num = pd.to_numeric(y_raw, errors="coerce").fillna(0.0).to_numpy()
            thresh = float(np.median(y_num[:burn_idx]))
            y = (y_num <= thresh).astype(np.int64)
        elif rule == "GAS123":
            y_str = y_raw.astype(str).str.strip()
            y = y_str.isin(["1", "2", "3"]).astype(np.int64).to_numpy()
        else:
            y_str = y_raw.astype(str).str.strip()
            y = (y_str == rule).astype(np.int64).to_numpy()

        # Chronological burn-in + 60 sequential evaluation steps (virtual operational days)
        rem_idx = np.arange(burn_idx, len(df))
        day_splits = np.array_split(rem_idx, N_DAYS)

        num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
        X_num_raw = X_df[num_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64) if num_cols else None

        dt = time.process_time() - t0
        print(f"[LOAD] {name:16s} (#{did}) [{role}] rows={len(df):6d} burn={burn_idx:5d} day_sz~{len(day_splits[0]):4d} pos={y.mean():.3f} d={X_df.shape[1]:3d} ({dt:.1f}s CPU)", flush=True)
        streams.append({
            "name": name,
            "openml_id": did,
            "stream_role": role,
            "native_span": span,
            "n_rows": len(df),
            "n_features": int(X_df.shape[1]),
            "n_numeric": len(num_cols),
            "n_categorical": int(X_df.shape[1] - len(num_cols)),
            "burn_idx": burn_idx,
            "day_splits": day_splits,
            "X_df": X_df,
            "X_num_raw": X_num_raw,
            "y": y,
        })
    return streams


def compute_ece10(y_true: np.ndarray, p1: np.ndarray) -> float:
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    n = len(y_true)
    for b in range(10):
        lo, hi = bins[b], bins[b + 1]
        mask = (p1 >= lo) & (p1 < hi if b < 9 else p1 <= hi)
        if mask.any():
            ece += (mask.sum() / n) * abs(float(p1[mask].mean()) - float(y_true[mask].mean()))
    return float(ece)


def compute_daily_metrics(y_true: np.ndarray, p1: np.ndarray) -> dict[str, float]:
    p1c = np.clip(p1, 1e-6, 1.0 - 1e-6)
    nll = float(log_loss(y_true, p1c, labels=[0, 1]))
    brier = float(np.mean((p1c - y_true) ** 2))
    ece10 = compute_ece10(y_true, p1c)
    pred = (p1c >= 0.5).astype(np.int64)
    acc = float(np.mean(pred == y_true))
    conf = np.maximum(p1c, 1.0 - p1c)
    k = max(1, int(math.floor(0.80 * len(y_true))))
    top_idx = np.argsort(-conf)[:k]
    risk80 = float(np.mean(pred[top_idx] != y_true[top_idx]))
    auroc = float(roc_auc_score(y_true, p1c)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "auroc": auroc,
        "nll": nll,
        "brier": brier,
        "ece_10": ece10,
        "accuracy": acc,
        "risk_at_80": risk80,
    }


def max_ks_drift(ref_num: np.ndarray | None, cur_num: np.ndarray | None) -> float:
    if ref_num is None or cur_num is None or ref_num.shape[1] == 0:
        return 0.0
    n_cols = ref_num.shape[1]
    # Subsample up to 24 evenly spaced columns for speed on high-dim streams like gas-drift (128 cols)
    col_idx = np.linspace(0, n_cols - 1, min(n_cols, 24), dtype=int)
    ref_sub = ref_num[-min(len(ref_num), 2000):]
    cur_sub = cur_num[:min(len(cur_num), 2000)]
    best = 0.0
    for c in col_idx:
        r_col = ref_sub[:, c]
        u_col = cur_sub[:, c]
        r_col = r_col[np.isfinite(r_col)]
        u_col = u_col[np.isfinite(u_col)]
        if len(r_col) >= 10 and len(u_col) >= 10:
            stat = float(ks_2samp(r_col, u_col).statistic)
            if stat > best:
                best = stat
    return best


def run_trajectory(stream: dict, model_name: str, policy: str, delay: int, caches: dict) -> tuple[list[dict], dict]:
    X_df = stream["X_df"]
    X_num_raw = stream["X_num_raw"]
    y = stream["y"]
    burn_idx = stream["burn_idx"]
    day_splits = stream["day_splits"]
    prep_cache = caches["prep"]
    ks_cache = caches["ks"]

    # Index slices for each available block (block 0 = burn-in, block d = day d)
    block_slices: dict[int, tuple[int, int]] = {0: (0, burn_idx)}
    for d in range(1, N_DAYS + 1):
        arr = day_splits[d - 1]
        block_slices[d] = (int(arr[0]), int(arr[-1]) + 1)

    def get_range(block_ids: list[int], is_expand: bool) -> tuple[int, int]:
        s_i = block_slices[block_ids[0]][0]
        e_i = block_slices[block_ids[-1]][1]
        if is_expand and (e_i - s_i) > MAX_EXPAND_ROWS:
            s_i = e_i - MAX_EXPAND_ROWS
        return s_i, e_i

    def get_prep_and_train(tr_key: tuple[int, int]):
        if tr_key not in prep_cache:
            s_i, e_i = tr_key
            pr, _, _ = build_preprocessor(X_df)
            X_tr_m = np.asarray(pr.fit_transform(X_df.iloc[s_i:e_i]), dtype=np.float32)
            # Evict oldest if cache gets large
            if len(prep_cache) > 96:
                prep_cache.pop(next(iter(prep_cache)))
            prep_cache[tr_key] = (pr, X_tr_m, {})
        return prep_cache[tr_key]

    def get_ev_matrix(tr_key: tuple[int, int], day: int) -> np.ndarray:
        pr, _, ev_map = get_prep_and_train(tr_key)
        if day not in ev_map:
            ev_s, ev_e = block_slices[day]
            ev_map[day] = np.asarray(pr.transform(X_df.iloc[ev_s:ev_e]), dtype=np.float32)
        return ev_map[day]

    def get_ks(tr_key: tuple[int, int], day: int) -> float:
        ck = (tr_key[0], tr_key[1], day)
        if ck not in ks_cache:
            s_i, e_i = tr_key
            ev_s, ev_e = block_slices[day]
            ref_n = X_num_raw[s_i:e_i] if X_num_raw is not None else None
            cur_n = X_num_raw[ev_s:ev_e] if X_num_raw is not None else None
            ks_cache[ck] = max_ks_drift(ref_n, cur_n)
        return ks_cache[ck]

    # Fit Day 0 initial model (time only model fit in CPU seconds; exclude shared preprocessing cache)
    tr_key = (0, burn_idx)
    prep, X_tr, _ = get_prep_and_train(tr_key)
    y_tr = y[tr_key[0]:tr_key[1]]
    clf = make_model(model_name)
    t0 = time.process_time()
    clf.fit(X_tr, y_tr)
    init_time = time.process_time() - t0

    last_train_day = 0
    sgd_last_seen_day = 0
    retrain_count = 0
    total_train_sec = init_time

    # Page-Hinkley state on arrived daily Brier losses
    ph_mean = 0.0
    ph_sum = 0.0
    ph_min = 0.0
    ph_count = 0
    ph_delta = 0.005
    ph_lambda = 0.08
    arrived_brier: dict[int, float] = {}
    daily_rows: list[dict] = []

    for day in range(1, N_DAYS + 1):
        ev_start, ev_end = block_slices[day]
        y_ev = y[ev_start:ev_end]
        ks_val = get_ks(tr_key, day)

        latest_labeled = day - 1 - delay
        retrained_today = 0
        train_sec_today = 0.0
        n_train_today = 0

        if policy == "Drift-PH" and latest_labeled >= 1 and latest_labeled in arrived_brier:
            val = arrived_brier[latest_labeled]
            ph_count += 1
            ph_mean += (val - ph_mean) / ph_count
            ph_sum += val - ph_mean - ph_delta
            if ph_sum < ph_min:
                ph_min = ph_sum

        do_retrain = False
        window_mode = "expand"
        slide_len = 14
        if day >= 2 and latest_labeled >= 1:
            if policy == "Expand-14d" and (day - 1) % 14 == 0:
                do_retrain, window_mode = True, "expand"
            elif policy == "Expand-7d" and (day - 1) % 7 == 0:
                do_retrain, window_mode = True, "expand"
            elif policy == "Slide-14d" and (day - 1) % 7 == 0:
                do_retrain, window_mode, slide_len = True, "slide", 14
            elif policy == "Slide-7d" and (day - 1) % 7 == 0:
                do_retrain, window_mode, slide_len = True, "slide", 7
            elif policy == "Drift-KS" and ks_val > 0.15 and (day - last_train_day) >= 3:
                do_retrain, window_mode, slide_len = True, "slide", 14
            elif policy == "Drift-PH" and (ph_sum - ph_min) > ph_lambda and (day - last_train_day) >= 3:
                do_retrain, window_mode, slide_len = True, "slide", 14
                ph_sum, ph_min, ph_mean, ph_count = 0.0, 0.0, 0.0, 0

        if do_retrain:
            if window_mode == "expand":
                b_ids = list(range(0, latest_labeled + 1))
                cand_key = get_range(b_ids, is_expand=True)
            else:
                b_start = max(1, latest_labeled - slide_len + 1)
                b_ids = list(range(b_start, latest_labeled + 1))
                if len(b_ids) < 3:
                    b_ids = [0] + b_ids
                cand_key = get_range(b_ids, is_expand=True)
            y_cand = y[cand_key[0]:cand_key[1]]
            if len(np.unique(y_cand)) == 2 and len(y_cand) >= 30:
                if model_name == "SGD-Online" and window_mode == "slide":
                    # Update sequentially across ALL newly arrived labeled steps since last update
                    day_batches = []
                    for d_i in range(sgd_last_seen_day + 1, latest_labeled + 1):
                        X_di = get_ev_matrix(tr_key, d_i)
                        ns, ne = block_slices[d_i]
                        day_batches.append((X_di, y[ns:ne]))
                    if day_batches:
                        tr_t0 = time.process_time()
                        for X_di, y_di in day_batches:
                            clf.partial_fit(X_di, y_di)
                            n_train_today += len(y_di)
                        train_sec_today = time.process_time() - tr_t0
                        sgd_last_seen_day = latest_labeled
                else:
                    _, X_cand, _ = get_prep_and_train(cand_key)
                    new_clf = make_model(model_name)
                    tr_t0 = time.process_time()
                    new_clf.fit(X_cand, y_cand)
                    train_sec_today = time.process_time() - tr_t0
                    tr_key = cand_key
                    clf = new_clf
                    n_train_today = len(y_cand)
                    sgd_last_seen_day = latest_labeled
                total_train_sec += train_sec_today
                retrain_count += 1
                retrained_today = 1
                last_train_day = day

        X_ev = get_ev_matrix(tr_key, day)
        p1 = clf.predict_proba(X_ev)[:, 1]
        m = compute_daily_metrics(y_ev, p1)
        arrived_brier[day] = m["brier"]

        daily_rows.append({
            "stream": stream["name"],
            "model": model_name,
            "policy": policy,
            "delay_days": delay,
            "day": day,
            "n_eval": len(y_ev),
            "base_rate": float(y_ev.mean()),
            "ks_drift": ks_val,
            "auroc": m["auroc"],
            "nll": m["nll"],
            "brier": m["brier"],
            "ece_10": m["ece_10"],
            "accuracy": m["accuracy"],
            "risk_at_80": m["risk_at_80"],
            "retrained": retrained_today,
            "train_sec": train_sec_today,
            "n_train": n_train_today,
        })

    df_d = pd.DataFrame(daily_rows)
    traj = {
        "stream": stream["name"],
        "openml_id": stream["openml_id"],
        "n_features": stream["n_features"],
        "model": model_name,
        "policy": policy,
        "delay_days": delay,
        "mean_auroc": float(df_d["auroc"].mean()),
        "mean_nll": float(df_d["nll"].mean()),
        "mean_brier": float(df_d["brier"].mean()),
        "mean_ece_10": float(df_d["ece_10"].mean()),
        "mean_accuracy": float(df_d["accuracy"].mean()),
        "mean_risk_at_80": float(df_d["risk_at_80"].mean()),
        "mean_ks_drift": float(df_d["ks_drift"].mean()),
        "base_rate_std": float(df_d["base_rate"].std()),
        "retrain_count": int(retrain_count),
        "total_compute_sec": float(total_train_sec),
        "init_compute_sec": float(init_time),
    }
    return daily_rows, traj


def run_one_stream(s: dict) -> tuple[str, list[dict], list[dict], float]:
    torch.set_num_threads(1)
    set_seed(SEED)
    ts = time.perf_counter()
    caches = {"prep": {}, "ks": {}}
    s_daily: list[dict] = []
    s_traj: list[dict] = []
    for m in ALL_MODELS:
        for p in ALL_POLICIES:
            d_rows, traj = run_trajectory(s, m, p, delay=0, caches=caches)
            s_daily.extend(d_rows)
            s_traj.append(traj)
    for delay in DELAY_LEVELS:
        for m in DELAY_MODELS:
            for p in DELAY_POLICIES:
                d_rows, traj = run_trajectory(s, m, p, delay=delay, caches=caches)
                s_daily.extend(d_rows)
                s_traj.append(traj)
    return s["name"], s_daily, s_traj, time.perf_counter() - ts


def main() -> None:
    set_seed(SEED)
    t_all = time.perf_counter()
    streams = load_streams()

    stream_summary = []
    for s in streams:
        burn_pos = float(s["y"][: s["burn_idx"]].mean())
        eval_pos = float(s["y"][s["burn_idx"] :].mean())
        stream_summary.append({
            "stream": s["name"],
            "openml_id": s["openml_id"],
            "stream_role": s["stream_role"],
            "native_span": s["native_span"],
            "n_rows": s["n_rows"],
            "burn_in_rows": s["burn_idx"],
            "avg_day_rows": int(round((s["n_rows"] - s["burn_idx"]) / N_DAYS)),
            "n_features": s["n_features"],
            "n_numeric": s["n_numeric"],
            "n_categorical": s["n_categorical"],
            "burn_pos_rate": round(burn_pos, 4),
            "eval_pos_rate": round(eval_pos, 4),
            "base_rate_shift": round(eval_pos - burn_pos, 4),
        })
    pd.DataFrame(stream_summary).to_csv(DATA_DIR / "stream_summary.csv", index=False)

    all_daily: list[dict] = []
    all_traj: list[dict] = []

    with ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(run_one_stream, s) for s in streams]
        for fut in as_completed(futs):
            sname, sd, st, el = fut.result()
            all_daily.extend(sd)
            all_traj.extend(st)
            print(f"[DONE] stream={sname:16s} trajectories={len(all_traj):4d} daily_rows={len(all_daily):5d} stream_sec={el:.1f}s", flush=True)

    pd.DataFrame(all_daily).to_csv(DATA_DIR / "daily_evaluations.csv", index=False)
    pd.DataFrame(all_traj).to_csv(DATA_DIR / "trajectory_summary.csv", index=False)
    print(f"[COMPLETE] Total trajectories={len(all_traj)}, daily_rows={len(all_daily)}, total_time={time.perf_counter()-t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
