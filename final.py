import os
import glob
import json
import gzip
import shutil
import math
import time
from pathlib import Path
import numpy as np
import pandas as pd
import subprocess

# Set the path to the kaggle.json file directly
os.environ['KAGGLE_CONFIG_DIR'] = os.path.join(os.getcwd(), 'kaggle.json')

# ---------------- CONFIG ----------------
RUN_FULL_PIPELINE = True   # set False if you already have data_proc/features_with_bubble_radf.csv.gz
RAW = Path("data_raw")
PROC = Path("data_proc")
PROC.mkdir(exist_ok=True)
PLOTS = PROC / "plots"
PLOTS.mkdir(exist_ok=True)
MODELS = PROC / "models"
MODELS.mkdir(exist_ok=True)

# Analysis windows (same as your original)
START, END = "2004-01-01", "2011-12-31"
RANK_START, RANK_END = "2006-01-01", "2008-12-31"
ATTRS = ["Open", "High", "Low", "Close", "Volume"]
MIN_TRADING_DAYS = 500
TARGET_CELLS = 3_000_000
STEP = 50

# RADF / model knobs (reduce B for speed)
TOP_N = 350
WINDOW = 80
B = 1500   # Monte Carlo reps; reduce to 500 for speed if needed
SEED = 123
TEST_SIZE = 0.33

# ---------------- HELPERS (from your original code) ----------------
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

# ---------------- PHASE 1: Scan & rank (liquidity) ----------------
rank_path = PROC / "liquidity_rank_2006_2008.csv"
if RUN_FULL_PIPELINE:
    print("=== PHASE 1: scanning files for trading_days & median DollarVol (may take time) ===")
    src = discover_files()
    paths = src["paths"]
    kind = src["kind"]
    trading_days = {}
    median_dv_lists = {}
    sym_to_paths = {}
    for i, p in enumerate(paths, 1):
        try:
            df = safe_read(p)
            df = standardize_cols(df, p)
        except Exception:
            continue
        if kind == "per":
            for s in df["Symbol"].dropna().unique():
                sym_to_paths.setdefault(s, []).append(p)
        m = (df["Date"] >= START) & (df["Date"] <= END)
        if m.any():
            g = df.loc[m].groupby("Symbol")["Date"].nunique()
            for s, c in g.items():
                trading_days[s] = trading_days.get(s, 0) + int(c)
        w = (df["Date"] >= RANK_START) & (df["Date"] <= RANK_END)
        if w.any():
            tmp = df.loc[w, ["Symbol", "Close", "Volume"]].copy()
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

# ---------------- PHASE 2: Build subset (>= TARGET_CELLS) ----------------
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

    # compress
    with open(subset_csv, "rb") as f_in, gzip.open(subset_gz, "wb") as f_out:
        shutil.copyfileobj(f_in, f_out)
    print(f"Saved subset -> {subset_gz}")
else:
    if not subset_gz.exists():
        raise FileNotFoundError(f"{subset_gz} missing; set RUN_FULL_PIPELINE=True")

# ---------------- PHASE 3: Feature extraction & split/back-adjust ----------------
feats_full = PROC / "panel_features.csv.gz"
feats_ready = PROC / "panel_features_ready.csv.gz"
if RUN_FULL_PIPELINE:
    print("=== PHASE 3: feature extraction and split/back-adjust ===")
    df = pd.read_csv(subset_gz, parse_dates=["Date"]).sort_values(["Symbol", "Date"]).drop_duplicates(["Symbol", "Date"])
    # detect splits & back-adjust (conservative method)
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
    # features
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

# ---------------- PHASE 4: RADF critical build (Monte Carlo) ----------------
# We'll implement the ADF t-stat (maxlag=0) and RADF as in your original code.
if RUN_FULL_PIPELINE:
    print("=== PHASE 4: compute RADF critical (Monte Carlo) and run RADF per symbol ===")
# minimal numba/jit safe-fallback definitions
try:
    from numba import njit, prange, set_num_threads
    import numba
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

def _mc_crit_radf(window, B=2000, seed=123, use_gpu=False):
    rng = np.random.default_rng(seed)
    sims = np.cumsum(rng.standard_normal((B, window)), axis=1).astype(np.float64)
    # batch eval via numba if available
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

# Build or load critical value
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

# Run RADF per-symbol for top-N ranked symbols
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

# ---------------- PHASE 5: Build bubble tags + join with features ----------------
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
    # produce datestamps for contiguous bubble intervals (optional)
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
    # join tags back into the 'ready' features panel (lag features will be created later)
    feat_ready = pd.read_csv(feats_ready, parse_dates=["Date"]).sort_values(["Symbol", "Date"])
    have_syms = set(bubble_tags["Symbol"].unique())
    feat_ready = feat_ready[feat_ready["Symbol"].isin(have_syms)].copy()
    panel = feat_ready.merge(bubble_tags[["Date", "Symbol", "is_bubble", "RADF"]], on=["Date", "Symbol"], how="inner")
    panel = panel.sort_values(["Symbol", "Date"]).reset_index(drop=True)
    # create lagged features for prediction (lag 1)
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

# ---------------- PHASE 6: ML training (Time-aware + CORESET, LightGBM only) ----------------
print("=== PHASE 6: ML training (TimeSeriesSplit CV + CORESET, LightGBM only) ===")

from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    roc_curve,
    classification_report,
    accuracy_score,     # <<< NEW: for explicit accuracy metrics
)
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import pairwise_distances_argmin_min
import joblib
import matplotlib.pyplot as plt

# ---------- CORESET CONFIG ----------
CORESET_FRAC = 0.10     # 10% of points per class (you can tune this)
CORESET_MIN_PER_CLASS = 50
CORESET_BATCH_SIZE = 1024

# Load joined panel and prepare dataset
panel = pd.read_csv(joined_path, parse_dates=["Date"]).sort_values(["Date", "Symbol"]).reset_index(drop=True)
FEATURES = ["volZ_l1", "mom60_l1", "vol60_l1", "ret_l1"]  # includes lagged return
TARGET = "is_bubble"

for f in FEATURES + [TARGET]:
    if f not in panel.columns:
        raise ValueError(f"Column {f} not found in joined panel. Available: {list(panel.columns)[:30]}")

df = panel.dropna(subset=FEATURES + [TARGET]).copy()
X_all = df[FEATURES].to_numpy(dtype=float)
y_all = df[TARGET].astype(int).to_numpy()

cut = int(math.floor((1 - TEST_SIZE) * len(X_all)))
X_train_raw, X_test_raw = X_all[:cut], X_all[cut:]
y_train, y_test = y_all[:cut], y_all[cut:]
print(f"Train rows: {len(X_train_raw):,} | Test rows: {len(X_test_raw):,} | Pos in train: {int(y_train.sum())}")
print(f"Train class counts: {np.bincount(y_train)} (0 = non-bubble, 1 = bubble)")
print(f"Test class counts:  {np.bincount(y_test)} (0 = non-bubble, 1 = bubble)")

# ---------- Helper: Precision@k ----------
def precision_at_k(y_true, y_score, k_fraction=0.01):
    n = len(y_true)
    k = max(1, int(np.floor(k_fraction * n)))
    idx = np.argsort(-y_score)[:k]
    return y_true[idx].sum() / k

# ---------- Helper: Build k-means CORESET ----------
def build_kmeans_coreset(X, y, frac=0.1, min_per_class=CORESET_MIN_PER_CLASS,
                         batch_size=CORESET_BATCH_SIZE, random_state=SEED):
    """
    Build a k-means based coreset:
    - For each class separately, run MiniBatchKMeans with k = frac * n_class.
    - Use the point closest to each centroid as representative.
    - Use cluster sizes as sample weights.
    Returns (indices_selected, weights_selected).
    """
    uniq_classes = np.unique(y)
    all_indices = []
    all_weights = []

    for c in uniq_classes:
        mask = (y == c)
        Xc = X[mask]
        idx_c_global = np.where(mask)[0]
        n_c = Xc.shape[0]

        if n_c == 0:
            continue

        # choose number of clusters (coreset size for this class)
        k = max(min_per_class, int(frac * n_c))
        k = min(k, n_c)  # cannot exceed class size

        if k == n_c:
            # take all points with unit weight (no compression)
            all_indices.append(idx_c_global)
            all_weights.append(np.ones(n_c, dtype=float))
            continue

        kmeans = MiniBatchKMeans(
            n_clusters=k,
            batch_size=batch_size,
            random_state=random_state
        )
        kmeans.fit(Xc)

        # get representative points (closest original points to each centroid)
        closest_idx_in_class, _ = pairwise_distances_argmin_min(
            kmeans.cluster_centers_, Xc, axis=1
        )
        rep_global_idx = idx_c_global[closest_idx_in_class]

        # cluster sizes -> weights
        labels, counts = np.unique(kmeans.labels_, return_counts=True)
        weights_c = np.zeros(k, dtype=float)
        weights_c[labels] = counts

        all_indices.append(rep_global_idx)
        all_weights.append(weights_c)

    if not all_indices:
        raise ValueError("Coreset construction failed: no points selected.")

    idx_sel = np.concatenate(all_indices)
    w_sel = np.concatenate(all_weights)
    return idx_sel, w_sel

# ---------- LightGBM (FULL DATA) ----------
try:
    import lightgbm as lgb
    from lightgbm import LGBMClassifier
except Exception:
    raise ImportError("Install lightgbm: pip install lightgbm")

tscv = TimeSeriesSplit(n_splits=4)
lgb_clf = LGBMClassifier(objective="binary", random_state=SEED, n_jobs=-1)

param_grid = {
    "n_estimators": [200, 500],
    "num_leaves": [31, 63],
    "learning_rate": [0.05, 0.02],
    "min_child_samples": [20, 50],
}

gsearch_full = GridSearchCV(
    lgb_clf,
    param_grid,
    scoring="roc_auc",
    cv=tscv,
    n_jobs=-1,
    verbose=1,
    refit=True,
)

print("Running GridSearchCV (LightGBM, FULL DATA)...")
t1 = time.time()
gsearch_full.fit(X_train_raw, y_train, eval_metric="auc")
full_lgb_cv_time = time.time() - t1

print("Best params (FULL):", gsearch_full.best_params_, "Best CV ROC AUC:", gsearch_full.best_score_)
best_lgb_full = gsearch_full.best_estimator_

t2 = time.time()
best_lgb_full.fit(X_train_raw, y_train)
full_lgb_train_time = time.time() - t2

# --- FULL: Train metrics (NEW) ---
proba_full_train = best_lgb_full.predict_proba(X_train_raw)[:, 1]
auc_full_train = roc_auc_score(y_train, proba_full_train)
pr_auc_full_train = average_precision_score(y_train, proba_full_train)
preds_full_train = (proba_full_train >= 0.5).astype(int)
acc_full_train = accuracy_score(y_train, preds_full_train)

print(f"[LightGBM (FULL)] TRAIN ROC AUC = {auc_full_train:.4f} | PR AUC = {pr_auc_full_train:.4f} | Accuracy = {acc_full_train:.4f}")
print("[LightGBM (FULL)] TRAIN classification report:")
print(classification_report(y_train, preds_full_train, digits=4))

# --- FULL: Test metrics (unchanged, but now clearly labelled) ---
proba_full = best_lgb_full.predict_proba(X_test_raw)[:, 1]
auc_full = roc_auc_score(y_test, proba_full)
pr_auc_full = average_precision_score(y_test, proba_full)
preds_full = (proba_full >= 0.5).astype(int)
acc_full_test = accuracy_score(y_test, preds_full)

print(f"[LightGBM (FULL)] TEST  ROC AUC = {auc_full:.4f} | PR AUC = {pr_auc_full:.4f} | Accuracy = {acc_full_test:.4f}")
print(f"  CV time (FULL): {full_lgb_cv_time:.2f}s | Train time (FULL): {full_lgb_train_time:.2f}s")
print("[LightGBM (FULL)] TEST classification report:")
print(classification_report(y_test, preds_full, digits=4))

for kf in (0.001, 0.005, 0.01, 0.02):
    print(f"[LightGBM (FULL)] Precision@{int(kf*100)}% (TEST): {precision_at_k(y_test, proba_full, kf):.4f}")

joblib.dump(best_lgb_full, MODELS / "lgb_best_timeseries_full.joblib")

# ---------- CORESET construction ----------
print("Building k-means coreset...")
t_cs0 = time.time()
coreset_idx, coreset_weights = build_kmeans_coreset(
    X_train_raw,
    y_train,
    frac=CORESET_FRAC,
)
coreset_build_time = time.time() - t_cs0

X_train_cs = X_train_raw[coreset_idx]
y_train_cs = y_train[coreset_idx]
print(f"Coreset size: {len(X_train_cs):,} (from {len(X_train_raw):,}) | Build time: {coreset_build_time:.2f}s")
print(f"Coreset class counts: {np.bincount(y_train_cs)} (0 = non-bubble, 1 = bubble)")

# ---------- LightGBM (CORESET) ----------
lgb_clf_cs = LGBMClassifier(objective="binary", random_state=SEED, n_jobs=-1)

gsearch_cs = GridSearchCV(
    lgb_clf_cs,
    param_grid,
    scoring="roc_auc",
    cv=tscv,
    n_jobs=-1,
    verbose=1,
    refit=True,
)

print("Running GridSearchCV (LightGBM, CORESET)...")
t4 = time.time()
gsearch_cs.fit(X_train_cs, y_train_cs, sample_weight=coreset_weights, eval_metric="auc")
coreset_lgb_cv_time = time.time() - t4

print("Best params (CORESET):", gsearch_cs.best_params_, "Best CV ROC AUC:", gsearch_cs.best_score_)
best_lgb_cs = gsearch_cs.best_estimator_

t5 = time.time()
best_lgb_cs.fit(X_train_cs, y_train_cs, sample_weight=coreset_weights)
coreset_lgb_train_time = time.time() - t5

# --- CORESET: Train metrics (evaluate on FULL train set for comparability) ---
proba_cs_train = best_lgb_cs.predict_proba(X_train_raw)[:, 1]
auc_cs_train = roc_auc_score(y_train, proba_cs_train)
pr_auc_cs_train = average_precision_score(y_train, proba_cs_train)
preds_cs_train = (proba_cs_train >= 0.5).astype(int)
acc_cs_train = accuracy_score(y_train, preds_cs_train)

print(f"[LightGBM (CORESET)] TRAIN ROC AUC = {auc_cs_train:.4f} | PR AUC = {pr_auc_cs_train:.4f} | Accuracy = {acc_cs_train:.4f}")
print("[LightGBM (CORESET)] TRAIN classification report:")
print(classification_report(y_train, preds_cs_train, digits=4))

# --- CORESET: Test metrics ---
proba_cs = best_lgb_cs.predict_proba(X_test_raw)[:, 1]
auc_cs = roc_auc_score(y_test, proba_cs)
pr_auc_cs = average_precision_score(y_test, proba_cs)
preds_cs = (proba_cs >= 0.5).astype(int)
acc_cs_test = accuracy_score(y_test, preds_cs)

print(f"[LightGBM (CORESET)] TEST  ROC AUC = {auc_cs:.4f} | PR AUC = {pr_auc_cs:.4f} | Accuracy = {acc_cs_test:.4f}")
print(f"  CV time (CORESET): {coreset_lgb_cv_time:.2f}s | Train time (CORESET): {coreset_lgb_train_time:.2f}s")
print("[LightGBM (CORESET)] TEST classification report:")
print(classification_report(y_test, preds_cs, digits=4))

for kf in (0.001, 0.005, 0.01, 0.02):
    print(f"[LightGBM (CORESET)] Precision@{int(kf*100)}% (TEST): {precision_at_k(y_test, proba_cs, kf):.4f}")

joblib.dump(best_lgb_cs, MODELS / "lgb_best_timeseries_coreset.joblib")

# ---------- Plots (FULL vs CORESET) ----------
from sklearn.metrics import roc_curve, precision_recall_curve

# FULL ROC / PR
fpr_full, tpr_full, _ = roc_curve(y_test, proba_full)
prec_full, rec_full, _ = precision_recall_curve(y_test, proba_full)

plt.figure(figsize=(6, 4))
plt.plot(fpr_full, tpr_full, label=f"FULL (AUC={auc_full:.3f})")
plt.plot([0, 1], [0, 1], "--")
plt.title("ROC (LightGBM FULL)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "roc_holdout_full.png")
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(rec_full, prec_full, label=f"FULL (PR AUC={pr_auc_full:.3f})")
plt.title("Precision-Recall (LightGBM FULL)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "pr_holdout_full.png")
plt.close()

# CORESET ROC / PR
fpr_cs, tpr_cs, _ = roc_curve(y_test, proba_cs)
prec_cs, rec_cs, _ = precision_recall_curve(y_test, proba_cs)

plt.figure(figsize=(6, 4))
plt.plot(fpr_cs, tpr_cs, label=f"CORESET (AUC={auc_cs:.3f})")
plt.plot([0, 1], [0, 1], "--")
plt.title("ROC (LightGBM CORESET)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "roc_holdout_coreset.png")
plt.close()

plt.figure(figsize=(6, 4))
plt.plot(rec_cs, prec_cs, label=f"CORESET (PR AUC={pr_auc_cs:.3f})")
plt.title("Precision-Recall (LightGBM CORESET)")
plt.legend()
plt.tight_layout()
plt.savefig(PLOTS / "pr_holdout_coreset.png")
plt.close()

# ---------- Save summary (metrics + runtimes) ----------
summary = {
    "model_full": "LightGBM",
    "best_params_full": gsearch_full.best_params_,
    "cv_best_score_roc_auc_full": float(gsearch_full.best_score_),

    "train_roc_auc_full": float(auc_full_train),
    "train_pr_auc_full": float(pr_auc_full_train),
    "train_accuracy_full": float(acc_full_train),

    "holdout_roc_auc_full": float(auc_full),
    "holdout_pr_auc_full": float(pr_auc_full),
    "holdout_accuracy_full": float(acc_full_test),

    "full_lgb_cv_time_sec": float(full_lgb_cv_time),
    "full_lgb_train_time_sec": float(full_lgb_train_time),

    "model_coreset": "LightGBM (coreset)",
    "best_params_coreset": gsearch_cs.best_params_,
    "cv_best_score_roc_auc_coreset": float(gsearch_cs.best_score_),

    "train_roc_auc_coreset": float(auc_cs_train),
    "train_pr_auc_coreset": float(pr_auc_cs_train),
    "train_accuracy_coreset": float(acc_cs_train),

    "holdout_roc_auc_coreset": float(auc_cs),
    "holdout_pr_auc_coreset": float(pr_auc_cs),
    "holdout_accuracy_coreset": float(acc_cs_test),

    "coreset_build_time_sec": float(coreset_build_time),
    "coreset_lgb_cv_time_sec": float(coreset_lgb_cv_time),
    "coreset_lgb_train_time_sec": float(coreset_lgb_train_time),

    "n_train_rows_full": int(len(X_train_raw)),
    "n_train_rows_coreset": int(len(X_train_cs)),
    "n_test_rows": int(len(X_test_raw)),
    "features": FEATURES,
    "coreset_frac": float(CORESET_FRAC),
}

with open(MODELS / "training_summary.json", "w") as fp:
    json.dump(summary, fp, indent=2)

print("Training complete. Artifacts (including coreset models) saved under:", PROC.absolute())
print("Summary:")
print(json.dumps(summary, indent=2))
