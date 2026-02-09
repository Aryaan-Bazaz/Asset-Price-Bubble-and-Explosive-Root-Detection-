#!/usr/bin/env python3
"""
End-to-end bubble pipeline with Moving Block Bootstrap (randomized scaling)
and comparison of baseline vs scaled training.

Put kaggle.json in the same directory as this script (project root).
"""

import os, glob, json, gzip, shutil, math, time, subprocess
from pathlib import Path
import numpy as np
import pandas as pd

# ensure reproducibility
SEED = 123
np.random.seed(SEED)

# Set kaggle config dir to current working directory (where kaggle.json resides)
os.environ['KAGGLE_CONFIG_DIR'] = os.getcwd()

# ---------------- CONFIG ----------------
RUN_FULL_PIPELINE = True   # set False if you already have data_proc/features_with_bubble_radf.csv.gz
RAW = Path("data_raw")
PROC = Path("data_proc")
PROC.mkdir(exist_ok=True)
PLOTS = PROC / "plots"
PLOTS.mkdir(exist_ok=True)
MODELS = PROC / "models"
MODELS.mkdir(exist_ok=True)

# Analysis windows
START, END = "2004-01-01", "2011-12-31"
RANK_START, RANK_END = "2006-01-01", "2008-12-31"
ATTRS = ["Open", "High", "Low", "Close", "Volume"]
MIN_TRADING_DAYS = 500
TARGET_CELLS = 3_000_000
STEP = 50

# RADF / model knobs
TOP_N = 350
WINDOW = 80
B = 1500   # Monte Carlo reps
TEST_SIZE = 0.33

# Imbalance handling
USE_SMOTE = False    # set True if you want SMOTE oversampling (careful about temporal leakage)
KAGGLE_DATASET = "borismarjanovic/price-volume-data-for-all-us-stocks-etfs"

# Randomized scaling (Moving Block Bootstrap) settings
SCALE_UP = True           # set True to create a scaled training dataset
SCALE_FACTOR = 4          # how much larger than original training set (approx)
BLOCK_LENGTH = 20         # block length (days) for moving block bootstrap per symbol

# ---------------- Helpers ----------------
def derive_symbol_from_path(path: str) -> str:
    base = os.path.splitext(os.path.basename(path))[0]
    sym  = base.split('.')[0].upper() if base else "UNKNOWN"
    return sym

def safe_read(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_csv(path, engine="python", sep=None)

def standardize_cols(df: pd.DataFrame, src_path: str) -> pd.DataFrame:
    lower = {c.lower(): c for c in df.columns}
    if not {"symbol", "name", "ticker"} & set(lower.keys()):
        df["Symbol"] = derive_symbol_from_path(src_path)
    ren = {
        "date": "Date", "open": "Open", "high": "High", "low": "Low", "close": "Close",
        "volume": "Volume", "symbol": "Symbol", "name": "Symbol", "ticker": "Symbol"
    }
    out = {}
    for k, v in ren.items():
        if k in lower:
            out[lower[k]] = v
    df = df.rename(columns=out)
    need = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns from {src_path}: {missing}")
    df = df[need].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def discover_files():
    exts = {".txt", ".csv"}
    pats = [
        RAW / "Data" / "ETFs" / "**" / "*.*",
        RAW / "Data" / "Stocks" / "**" / "*.*",
    ]
    candidates = set()
    for pat in pats:
        for p in glob.glob(str(pat), recursive=True):
            if os.path.splitext(p)[1].lower() in exts:
                candidates.add(os.path.normpath(p))
    if candidates:
        per = sorted(candidates)
        print(f"Found {len(per)} unique files under Data/ETFs + Data/Stocks")
        return {"kind": "per", "paths": per}
    any_files = {
        os.path.normpath(p)
        for p in glob.glob(str(RAW / "**" / "*.*"), recursive=True)
        if os.path.splitext(p)[1].lower() in exts
    }
    if not any_files:
        raise FileNotFoundError("No CSV/TXT files found under data_raw/.")
    print(f"Found {len(any_files)} unique files under data_raw/ (fallback agg mode)")
    return {"kind": "agg", "paths": sorted(any_files)}

def download_kaggle_dataset(slug: str, out_dir: Path):
    if out_dir.exists() and any(out_dir.iterdir()):
        print("data_raw not empty; skipping Kaggle download.")
        return
    print("Downloading dataset from Kaggle...")
    cmd = f'kaggle datasets download -d {slug} -p "{out_dir}" --unzip'
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(cmd, shell=True, check=True)
    except subprocess.CalledProcessError:
        print("Kaggle download failed; ensure kaggle.json is placed correctly and you have network access.")
        raise

# -------------- MBB scaling function ----------------
def moving_block_bootstrap_panel(df_train, feature_cols, target_col="is_bubble",
                                 symbol_col="Symbol", block_len=20, scale_factor=4, random_state=SEED):
    """
    For each symbol, perform moving-block bootstrap by sampling blocks of length block_len
    with replacement and concatenating until length ~ original_length * scale_factor.
    Returns X_scaled (np.array), y_scaled (np.array).
    """
    rng = np.random.default_rng(random_state)
    out_rows = []
    for sym, g in df_train.groupby(symbol_col, sort=False):
        g = g.sort_values("Date").reset_index(drop=True)
        n = len(g)
        if n < block_len:
            # fallback: replicate the series times scale_factor
            reps = max(1, int(scale_factor))
            for _ in range(reps):
                out_rows.append(g)
            continue
        # prepare start indices of blocks
        max_start = n - block_len
        starts = np.arange(0, max_start + 1)
        # target number of rows for this symbol
        target_len = int(round(n * scale_factor))
        collected = []
        while sum(len(block) for block in collected) < target_len:
            s = int(rng.choice(starts))
            block = g.iloc[s:s+block_len].copy()
            collected.append(block)
        # stitch and trim to target_len
        stitched = pd.concat(collected, ignore_index=True)
        stitched = stitched.iloc[:target_len].copy()
        out_rows.append(stitched)
    if not out_rows:
        return np.empty((0, len(feature_cols))), np.empty((0,))
    combined = pd.concat(out_rows, ignore_index=True)
    # shuffle rows (can do random order; tree models are order-independent)
    combined = combined.sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    X = combined[feature_cols].to_numpy(dtype=float)
    y = combined[target_col].astype(int).to_numpy()
    return X, y

# ---------------- PHASE 1: Scan & rank ----------------
rank_path = PROC / "liquidity_rank_2006_2008.csv"
if RUN_FULL_PIPELINE:
    print("=== PHASE 1: scanning files for trading_days & median DollarVol (may take time) ===")
    try:
        download_kaggle_dataset(KAGGLE_DATASET, RAW)
    except Exception:
        pass
    src = discover_files()
    paths = src["paths"]
    kind = src["kind"]
    trading_days = {}
    median_dv_lists = {}
    sym_to_paths = {}
    for i, p in enumerate(paths, 1):
        try:
            df_raw = safe_read(p)
            df_std = standardize_cols(df_raw, p)
        except Exception:
            continue
        if kind == "per":
            for s in df_std["Symbol"].dropna().unique():
                sym_to_paths.setdefault(s, []).append(p)
        m = (df_std["Date"] >= START) & (df_std["Date"] <= END)
        if m.any():
            g = df_std.loc[m].groupby("Symbol")["Date"].nunique()
            for s, c in g.items():
                trading_days[s] = trading_days.get(s, 0) + int(c)
        w = (df_std["Date"] >= RANK_START) & (df_std["Date"] <= RANK_END)
        if w.any():
            tmp = df_std.loc[w, ["Symbol", "Close", "Volume"]].copy()
            tmp["DollarVol"] = tmp["Close"] * tmp["Volume"]
            med = tmp.groupby("Symbol")["DollarVol"].median()
            for s, v in med.items():
                median_dv_lists.setdefault(s, []).append(float(v))
        if (i % 1000) == 0:
            print(f"...scanned {i}/{len(paths)} files")
    tdays = pd.Series(trading_days, name="TradingDays_2004_2011")
    eligible = tdays[tdays >= MIN_TRADING_DAYS].index
    med_dv = {s: np.nanmedian(vals) for s, vals in median_dv_lists.items() if len(vals)}
    rank = (pd.Series(med_dv, name="MedianDollarVol_2006_2008")
              .loc[lambda s: s.index.isin(eligible)]
              .sort_values(ascending=False))
    rank.to_csv(rank_path)
    print(f"Eligible symbols: {len(eligible)} | Ranked: {len(rank)}")
    print(f"Saved liquidity rank -> {rank_path}")
else:
    if not rank_path.exists():
        raise FileNotFoundError(f"{rank_path} missing; set RUN_FULL_PIPELINE=True or provide rank CSV.")
    rank = pd.read_csv(rank_path, index_col=0, squeeze=True)

# ---------------- PHASE 2: Build subset ----------------
subset_csv = PROC / "panel_subset_valid.csv"
subset_gz = PROC / "panel_subset_valid.csv.gz"
if RUN_FULL_PIPELINE:
    print("=== PHASE 2: building subset panel (streaming write) ===")
    if subset_csv.exists(): subset_csv.unlink()
    if subset_gz.exists(): subset_gz.unlink()

    def write_selected_symbols(selected_syms):
        wrote_header = False
        rows_valid = 0
        def append_df(df):
            nonlocal wrote_header, rows_valid
            df2 = df[(df["Date"] >= START) & (df["Date"] <= END)].dropna(subset=ATTRS)
            if df2.empty: return
            df2 = df2.sort_values(["Symbol", "Date"])
            df2.to_csv(subset_csv, index=False, header=not wrote_header, mode="a")
            wrote_header = True
            rows_valid += len(df2)
        if kind == "per":
            seen_paths = set()
            for s in selected_syms:
                for p in sym_to_paths.get(s, []):
                    if p in seen_paths: continue
                    seen_paths.add(p)
                    try:
                        df = safe_read(p)
                        df = standardize_cols(df, p)
                        df = df[df["Symbol"] == s]
                        append_df(df)
                    except Exception:
                        continue
        else:
            for i, p in enumerate(paths, 1):
                try:
                    for chunk in pd.read_csv(p, chunksize=500_000):
                        chunk = standardize_cols(chunk, p)
                        dfc = chunk[chunk["Symbol"].isin(selected_syms)]
                        append_df(dfc)
                except Exception:
                    continue
                if (i % 1000) == 0:
                    print(f"...writing pass: processed {i}/{len(paths)} files")
        return rows_valid

    n = 250
    while True:
        syms = list(rank.head(n).index)
        print(f"Selecting top {n} symbols…")
        if subset_csv.exists(): subset_csv.unlink()
        rows = write_selected_symbols(syms)
        cells = rows * len(ATTRS)
        print(f"Valid rows: {rows:,} | Attributes: {len(ATTRS)} | Cells: {cells:,}")
        if cells >= TARGET_CELLS or n >= len(rank):
            break
        n += STEP

    with open(subset_csv, "rb") as f_in, gzip.open(subset_gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"Saved subset -> {subset_gz}")
else:
    if not subset_gz.exists():
        raise FileNotFoundError(f"{subset_gz} missing; set RUN_FULL_PIPELINE=True")

# ---------------- PHASE 3: Features & back-adjust ----------------
feats_full = PROC / "panel_features.csv.gz"
feats_ready = PROC / "panel_features_ready.csv.gz"
if RUN_FULL_PIPELINE:
    print("=== PHASE 3: feature extraction and split/back-adjust ===")
    df = pd.read_csv(subset_gz, parse_dates=["Date"]).sort_values(["Symbol", "Date"]).drop_duplicates(["Symbol", "Date"])
    COMMON_SPLITS = np.array([2.0, 3.0, 4.0, 1.5, 1.25])
    RATIOS = np.concatenate([COMMON_SPLITS, 1.0 / COMMON_SPLITS])
    TOL = 0.03
    def detect_backadjust(g):
        g = g.copy()
        g = g[g["Close"] > 0]
        g["prev_close"] = g["Close"].shift(1)
        ratio = (g["Open"] / g["prev_close"]).astype(float)
        nearest = RATIOS[np.argmin(np.abs(ratio.values[:, None] - RATIOS), axis=1)]
        is_split = np.isfinite(ratio) & (np.abs(ratio - nearest) <= TOL)
        adj = np.ones(len(g), dtype=float)
        for i, flag in enumerate(is_split):
            if flag and i > 0:
                adj[:i] *= nearest[i]
        for c in ["Open", "High", "Low", "Close"]:
            g[c] = g[c] * adj
        g["split_flag"] = is_split.astype(int)
        g["split_ratio"] = np.where(is_split, nearest, np.nan)
        return g.drop(columns=["prev_close"])
    df = df.groupby("Symbol", group_keys=False).apply(detect_backadjust)
    splits = df.loc[df["split_flag"] == 1, ["Symbol", "Date", "split_ratio"]]
    if not splits.empty:
        splits.to_csv(PROC / "suspected_splits.csv", index=False)
    df["logP"] = np.log(df["Close"].replace(0, np.nan))
    df["ret"] = df.groupby("Symbol")["logP"].diff()
    df["vol60"] = df.groupby("Symbol")["ret"].rolling(60, min_periods=60).std().reset_index(level=0, drop=True)
    mv = df.groupby("Symbol")["Volume"].rolling(60, min_periods=60).mean().reset_index(level=0, drop=True)
    sv = df.groupby("Symbol")["Volume"].rolling(60, min_periods=60).std().reset_index(level=0, drop=True)
    df["volZ"] = (df["Volume"] - mv) / sv
    df["mom60"] = df.groupby("Symbol")["logP"].diff(60)
    cols = ["Date", "Symbol", "Open", "High", "Low", "Close", "Volume", "split_flag", "split_ratio", "logP", "ret", "vol60", "volZ", "mom60"]
    full = df[cols]
    ready = full.dropna(subset=["ret", "vol60", "volZ", "mom60"])
    full.to_csv(feats_full, index=False)
    ready.to_csv(feats_ready, index=False)
    print("[OK] saved features:", feats_full, feats_ready)
else:
    if not feats_ready.exists():
        raise FileNotFoundError(f"{feats_ready} missing; set RUN_FULL_PIPELINE=True")

# ---------------- PHASE 4: RADF ----------------
if RUN_FULL_PIPELINE:
    print("=== PHASE 4: compute RADF critical (Monte Carlo) and run RADF per symbol ===")
try:
    from numba import njit, prange, set_num_threads
    set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "4")))
except Exception:
    def njit(*args, **kwargs):
        def wrap(f): return f
        return wrap
    def prange(*args, **kwargs):
        return range(*args)

@njit(cache=True)
def _adf_tstat_no_lag(y):
    n = y.shape[0]
    if n < 12:
        return np.nan
    dy = np.empty(n-1, dtype=np.float64)
    z  = np.empty(n-1, dtype=np.float64)
    for t in range(n-1):
        dy[t] = y[t+1] - y[t]
        z[t]  = y[t]
    S00 = z.shape[0]
    S01 = 0.0; S11 = 0.0
    Sy0 = 0.0; Sy1 = 0.0
    for i in range(z.shape[0]):
        zi = z[i]; yi = dy[i]
        S01 += zi; S11 += zi*zi
        Sy0 += yi; Sy1 += zi*yi
    D = S00*S11 - S01*S01
    if D <= 0.0: return np.nan
    inv00 =  S11 / D; inv01 = -S01 / D; inv11 = S00 / D
    alpha = inv00*Sy0 + inv01*Sy1
    beta  = inv01*Sy0 + inv11*Sy1
    RSS = 0.0
    for i in range(z.shape[0]):
        ri = dy[i] - alpha - beta*z[i]
        RSS += ri*ri
    dof = max(1, z.shape[0]-2)
    sigma2 = RSS / dof
    var_beta = sigma2 * inv11
    if var_beta <= 0.0: return np.nan
    return beta / np.sqrt(var_beta)

@njit(cache=True)
def _radf_series(x, w):
    n = x.shape[0]
    S = np.empty(n, dtype=np.float64)
    for i in range(n): S[i] = np.nan
    if n < w:
        return S
    for t in range(w-1, n):
        S[t] = _adf_tstat_no_lag(x[t-w+1:t+1])
    return S

def _mc_crit_radf(window, B=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    sims = np.cumsum(rng.standard_normal((B, window)), axis=1).astype(np.float64)
    try:
        @njit(cache=True, parallel=True)
        def _batch_adf(paths):
            B_, w_ = paths.shape
            out = np.empty(B_, dtype=np.float64)
            for b in prange(B_):
                out[b] = _adf_tstat_no_lag(paths[b])
            return out
        tstats = _batch_adf(sims)
    except Exception:
        tstats = np.array([_adf_tstat_no_lag(sims[b]) for b in range(sims.shape[0])])
    c95 = float(np.nanquantile(tstats, 0.95))
    return c95

crit_cache = PROC / f"radf_crit95_w{WINDOW}_B{B}_phi1.npy"
if RUN_FULL_PIPELINE:
    if crit_cache.exists():
        CRIT95 = float(np.load(crit_cache))
        print(f"[cache] loaded RADF 95% critical: {CRIT95:.3f} (w={WINDOW}, B={B})")
    else:
        print(f"[build] computing RADF 95% critical (w={WINDOW}, B={B}) …")
        CRIT95 = _mc_crit_radf(WINDOW, B=B, seed=SEED)
        np.save(crit_cache, np.array([CRIT95], dtype=np.float64))
        print(f"[cache] saved RADF 95% critical: {CRIT95:.3f} → {crit_cache}")

# Run RADF per-symbol
radf_prefix = PROC / "radf_"
feats_path = feats_full
rank_df = pd.read_csv(rank_path, header=None, names=["Symbol", "MedianDollarVol"]) if rank_path.exists() else None
SYMS = rank_df["Symbol"].head(TOP_N).tolist() if rank_df is not None else []

def run_symbol_radf(symbol, feat_df, wnd=WINDOW, crit95=CRIT95):
    fp_out = PROC / f"radf_{symbol}.csv"
    if fp_out.exists():
        return {"symbol": symbol, "ok": True, "skipped": True}
    g = feat_df[feat_df["Symbol"].eq(symbol)].dropna(subset=["logP"]).sort_values("Date")
    if g.empty:
        return {"symbol": symbol, "ok": False, "skipped": False}
    x = g["logP"].to_numpy(np.float64)
    S = _radf_series(x, wnd)
    is_bubble = (S > crit95)
    out = pd.DataFrame({
        "Date": g["Date"].to_numpy(),
        "RADF": S,
        "Crit95": crit95,
        "is_bubble": is_bubble.astype(int)
    })
    out.to_csv(fp_out, index=False)
    return {"symbol": symbol, "ok": True, "skipped": False}

if RUN_FULL_PIPELINE:
    feat = pd.read_csv(feats_full, parse_dates=["Date"]).sort_values(["Symbol", "Date"])
    todo = [s for s in SYMS if not (PROC / f"radf_{s}.csv").exists()]
    print(f"[run] RADF for {len(todo)}/{len(SYMS)} symbols (this may take a while)…")
    from joblib import Parallel, delayed
    from tqdm import tqdm
    res = Parallel(n_jobs=max(1, (os.cpu_count() or 4)-1))(delayed(run_symbol_radf)(s, feat) for s in tqdm(todo))
    print("RADF completed for batch.")

# ---------------- PHASE 5: Build bubble tags + join ----------------
joined_path = PROC / "features_with_bubble_radf.csv.gz"
if RUN_FULL_PIPELINE:
    print("=== PHASE 5: building bubble tags and joined panel ===")
    radf_files = sorted(glob.glob(str(PROC / "radf_*.csv")))
    if not radf_files:
        raise FileNotFoundError("No radf_*.csv files found in data_proc/. Run RADF batch first.")
    tags = []
    for fp in radf_files:
        sym = os.path.splitext(os.path.basename(fp))[0].replace("radf_", "").upper()
        g = pd.read_csv(fp, parse_dates=["Date"])
        if not {"RADF", "Crit95"}.issubset(g.columns):
            raise ValueError(f"{fp} missing RADF/Crit95")
        g["Symbol"] = sym
        g["is_bubble"] = (g["RADF"] > g["Crit95"]).astype(int)
        tags.append(g[["Date", "Symbol", "is_bubble", "RADF", "Crit95"]])
    bubble_tags = pd.concat(tags, ignore_index=True).sort_values(["Symbol", "Date"])
    bubble_tags.to_csv(PROC / "bubble_tags_radf.csv.gz", index=False)
    def stamps_from_flags(df):
        df = df.sort_values("Date")
        out, on, st = [], False, None
        for i, flag in enumerate(df["is_bubble"].values):
            if flag and not on:
                on, st = True, df["Date"].iloc[i]
            if on and not flag:
                out.append((st, df["Date"].iloc[i-1])); on=False; st=None
        if on:
            out.append((st, df["Date"].iloc[len(df)-1]))
        return out
    rows = []
    for s, g in bubble_tags.groupby("Symbol"):
        for st, en in stamps_from_flags(g):
            rows.append({"Symbol": s, "start_date": st, "end_date": en})
    pd.DataFrame(rows).to_csv(PROC / "bubble_datestamps_radf.csv", index=False)
    feat_ready = pd.read_csv(feats_ready, parse_dates=["Date"]).sort_values(["Symbol", "Date"])
    have_syms = set(bubble_tags["Symbol"].unique())
    feat_ready = feat_ready[feat_ready["Symbol"].isin(have_syms)].copy()
    panel = feat_ready.merge(bubble_tags[["Date", "Symbol", "is_bubble", "RADF"]], on=["Date", "Symbol"], how="inner")
    panel = panel.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    for col in ["volZ", "mom60", "vol60", "ret", "logP"]:
        if col in panel.columns:
            panel[f"{col}_l1"] = panel.groupby("Symbol")[col].shift(1)
    use_cols = ["volZ_l1", "mom60_l1", "vol60_l1"]
    panel = panel.dropna(subset=use_cols + ["is_bubble"]).reset_index(drop=True)
    panel.to_csv(joined_path, index=False, compression="gzip")
    print("[OK] Joined panel saved ->", joined_path)
else:
    if not joined_path.exists():
        raise FileNotFoundError(f"{joined_path} missing; set RUN_FULL_PIPELINE=True")

# ---------------- PHASE 6: ML training with scaling comparison ----------------
print("=== PHASE 6: ML training (time-aware holdout + scaling comparison) ===")
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve,
                             roc_curve, classification_report, confusion_matrix)
import joblib
import matplotlib.pyplot as plt

panel = pd.read_csv(joined_path, parse_dates=["Date"]).sort_values(["Date", "Symbol"]).reset_index(drop=True)
FEATURES = ["volZ_l1", "mom60_l1", "vol60_l1", "ret_l1"]
TARGET = "is_bubble"
for f in FEATURES + [TARGET]:
    if f not in panel.columns:
        raise ValueError(f"Column {f} not found in joined panel. Available: {list(panel.columns)[:30]}")

df_all = panel.dropna(subset=FEATURES + [TARGET]).copy()
X_all = df_all[FEATURES].to_numpy(dtype=float)
y_all = df_all[TARGET].astype(int).to_numpy()

cut = int(math.floor((1 - TEST_SIZE) * len(X_all)))
X_train_raw, X_test_raw = X_all[:cut], X_all[cut:]
y_train, y_test = y_all[:cut], y_all[cut:]
df_train_panel = df_all.iloc[:cut].reset_index(drop=True)   # includes Symbol, Date, features, target
print(f"Train rows: {len(X_train_raw):,} | Test rows: {len(X_test_raw):,} | Pos in train: {int(y_train.sum())}")

# baseline logistic for reference
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_raw)
log_clf = LogisticRegression(max_iter=2000, class_weight='balanced', solver='lbfgs', random_state=SEED)
log_clf.fit(X_train_scaled, y_train)
X_test_scaled = scaler.transform(X_test_raw)
log_proba = log_clf.predict_proba(X_test_scaled)[:, 1]
print("[Baseline Logistic] ROC AUC:", roc_auc_score(y_test, log_proba), "PR AUC:", average_precision_score(y_test, log_proba))
joblib.dump(scaler, MODELS / "scaler_baseline.joblib")
joblib.dump(log_clf, MODELS / "logistic_baseline.joblib")

# compute scale_pos_weight
pos = int(y_train.sum())
neg = len(y_train) - pos
scale_pos_weight = (neg / pos) if pos > 0 else 1.0
print(f"Train pos={pos}, neg={neg}, scale_pos_weight={scale_pos_weight:.3f}")

# optional SMOTE on training for CV (not recommended for time-series but available)
X_train_for_cv = X_train_raw
y_train_for_cv = y_train
if USE_SMOTE:
    try:
        from imblearn.over_sampling import SMOTE
        sm = SMOTE(random_state=SEED, n_jobs=-1)
        X_train_for_cv, y_train_for_cv = sm.fit_resample(X_train_raw, y_train)
        print("SMOTE applied; new train shape:", X_train_for_cv.shape)
    except Exception:
        print("SMOTE requested but imbalanced-learn not installed. Install to use SMOTE.")
        raise

# LightGBM CV on original training portion (time-aware)
try:
    import lightgbm as lgb
    from lightgbm import LGBMClassifier
except Exception:
    raise ImportError("Install lightgbm: pip install lightgbm")

tscv = TimeSeriesSplit(n_splits=4)
lgb_params_base = {"objective": "binary", "random_state": SEED, "n_jobs": -1}
if not USE_SMOTE:
    lgb_params_base["scale_pos_weight"] = scale_pos_weight
lgb_clf = LGBMClassifier(**lgb_params_base)

param_grid = {
    "n_estimators": [200, 500],
    "num_leaves": [31, 63],
    "learning_rate": [0.05, 0.02],
    "min_child_samples": [20, 50]
}

gsearch = GridSearchCV(lgb_clf, param_grid, scoring="roc_auc", cv=tscv, n_jobs=-1, verbose=1, refit=True)
print("Running GridSearchCV on training portion (this may be slow)...")
gsearch.fit(X_train_for_cv, y_train_for_cv, eval_metric="auc")
print("Best params:", gsearch.best_params_, "Best CV ROC AUC:", gsearch.best_score_)
best_params = gsearch.best_params_

# --- Baseline model (trained on original training portion) ---
best_lgb_baseline = gsearch.best_estimator_
# ensure fitted on original training portion
if USE_SMOTE:
    # best_estimator_ is fitted on SMOTE data; re-fit on original training portion with same params
    best_lgb_baseline = LGBMClassifier(**{**lgb_params_base, **best_params})
    best_lgb_baseline.fit(X_train_raw, y_train)
else:
    # already refit=True in GridSearchCV and used X_train_for_cv (== X_train_raw if no SMOTE)
    best_lgb_baseline = gsearch.best_estimator_

# Evaluate baseline on holdout
proba_baseline = best_lgb_baseline.predict_proba(X_test_raw)[:, 1]
auc_baseline = roc_auc_score(y_test, proba_baseline)
pr_auc_baseline = average_precision_score(y_test, proba_baseline)
preds_baseline = (proba_baseline >= 0.5).astype(int)
print("=== Baseline model (original training) ===")
print(f"Holdout ROC AUC = {auc_baseline:.4f} | PR AUC = {pr_auc_baseline:.4f}")
print(classification_report(y_test, preds_baseline, digits=4))
print("Confusion matrix (test):")
print(confusion_matrix(y_test, preds_baseline))

# --- Create scaled training set using Moving Block Bootstrap (per-symbol) ---
if SCALE_UP:
    print(f"Creating scaled training set via Moving Block Bootstrap (factor={SCALE_FACTOR}, block_len={BLOCK_LENGTH})...")
    X_scaled, y_scaled = moving_block_bootstrap_panel(df_train_panel, FEATURES, target_col=TARGET,
                                                      symbol_col="Symbol", block_len=BLOCK_LENGTH,
                                                      scale_factor=SCALE_FACTOR, random_state=SEED)
    print("Scaled training shape:", X_scaled.shape, "positives:", int(y_scaled.sum()))
    # optionally standardize (not necessary for LightGBM)
else:
    X_scaled, y_scaled = X_train_raw, y_train

# Train a model on scaled training data using best hyperparams from CV
print("Training model on scaled dataset using best CV params...")
lgb_params_scaled = {**lgb_params_base, **best_params}
best_lgb_scaled = LGBMClassifier(**lgb_params_scaled)
best_lgb_scaled.fit(X_scaled, y_scaled)

# Evaluate scaled model on holdout
proba_scaled = best_lgb_scaled.predict_proba(X_test_raw)[:, 1]
auc_scaled = roc_auc_score(y_test, proba_scaled)
pr_auc_scaled = average_precision_score(y_test, proba_scaled)
preds_scaled = (proba_scaled >= 0.5).astype(int)

print("=== Scaled model (MBB-augmented training) ===")
print(f"Holdout ROC AUC = {auc_scaled:.4f} | PR AUC = {pr_auc_scaled:.4f}")
print(classification_report(y_test, preds_scaled, digits=4))
print("Confusion matrix (test):")
print(confusion_matrix(y_test, preds_scaled))

# Precision@k helper
def precision_at_k(y_true, y_score, k_fraction=0.01):
    n = len(y_true)
    k = max(1, int(np.floor(k_fraction * n)))
    idx = np.argsort(-y_score)[:k]
    return y_true[idx].sum() / k

print("Precision@k (baseline):")
for kf in (0.001, 0.005, 0.01, 0.02):
    print(f"Precision@{int(kf*100)}%: {precision_at_k(y_test, proba_baseline, kf):.4f}")
print("Precision@k (scaled):")
for kf in (0.001, 0.005, 0.01, 0.02):
    print(f"Precision@{int(kf*100)}%: {precision_at_k(y_test, proba_scaled, kf):.4f}")

# Train set diagnostics for scaled model
proba_train_scaled = best_lgb_scaled.predict_proba(X_scaled)[:, 1]
print("Scaled-model train ROC AUC:", roc_auc_score(y_scaled, proba_train_scaled))
print("Scaled-model train PR AUC:", average_precision_score(y_scaled, proba_train_scaled))

# Save models & summary
joblib.dump(best_lgb_baseline, MODELS / "lgb_best_baseline.joblib")
joblib.dump(best_lgb_scaled, MODELS / "lgb_best_scaled.joblib")
summary = {
    "model": "LightGBM",
    "best_params": best_params,
    "cv_best_score_roc_auc": float(gsearch.best_score_),
    "baseline_holdout_roc_auc": float(auc_baseline),
    "baseline_holdout_pr_auc": float(pr_auc_baseline),
    "scaled_holdout_roc_auc": float(auc_scaled),
    "scaled_holdout_pr_auc": float(pr_auc_scaled),
    "n_train_rows": int(len(X_train_raw)),
    "n_train_scaled_rows": int(len(X_scaled)),
    "n_test_rows": int(len(X_test_raw)),
    "features": FEATURES,
    "scale_pos_weight": float(scale_pos_weight),
    "use_smote": bool(USE_SMOTE),
    "scale_factor": SCALE_FACTOR,
    "block_length": BLOCK_LENGTH
}
with open(MODELS / "training_summary_scaled.json", "w") as fp:
    json.dump(summary, fp, indent=2)
print("Saved summary ->", MODELS / "training_summary_scaled.json")

# Save simple comparison plot ROC
from sklearn.metrics import roc_curve, precision_recall_curve
fpr_b, tpr_b, _ = roc_curve(y_test, proba_baseline)
fpr_s, tpr_s, _ = roc_curve(y_test, proba_scaled)
plt.figure(figsize=(6,4))
plt.plot(fpr_b, tpr_b, label=f'Baseline AUC={auc_baseline:.3f}')
plt.plot(fpr_s, tpr_s, label=f'Scaled AUC={auc_scaled:.3f}')
plt.plot([0,1],[0,1],'--', color='gray')
plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC: Baseline vs Scaled (holdout)")
plt.legend(); plt.tight_layout(); plt.savefig(PLOTS / "roc_baseline_vs_scaled.png"); plt.close()

# PR curve
prec_b, rec_b, _ = precision_recall_curve(y_test, proba_baseline)
prec_s, rec_s, _ = precision_recall_curve(y_test, proba_scaled)
plt.figure(figsize=(6,4))
plt.plot(rec_b, prec_b, label=f'Baseline PR AUC={pr_auc_baseline:.3f}')
plt.plot(rec_s, prec_s, label=f'Scaled PR AUC={pr_auc_scaled:.3f}')
plt.xlabel("Recall"); plt.ylabel("Precision"); plt.title("PR: Baseline vs Scaled (holdout)")
plt.legend(); plt.tight_layout(); plt.savefig(PLOTS / "pr_baseline_vs_scaled.png"); plt.close()

# SHAP (optional)
try:
    import shap
    print("Computing SHAP values for scaled model (may take a while)...")
    explainer = shap.TreeExplainer(best_lgb_scaled)
    shap_values = explainer.shap_values(X_test_raw)
    shap.summary_plot(shap_values, features=X_test_raw, feature_names=FEATURES, show=False)
    plt.tight_layout(); plt.savefig(PLOTS / "shap_summary_scaled.png"); plt.close()
    print("Saved SHAP ->", PLOTS / "shap_summary_scaled.png")
except Exception as e:
    print("SHAP unavailable or failed. Install shap if you want SHAP plots. Error:", e)

print("Done. Artifacts saved under:", PROC.absolute())
