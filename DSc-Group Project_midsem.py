#!/usr/bin/env python
# coding: utf-8

# # **Environment Setup**

# In[2]:


import os, shutil, stat, json

target_dir = os.path.expanduser("~/.kaggle")
os.makedirs(target_dir, exist_ok=True)

src = "kaggle.json"  # must be in current folder after you upload
dst = os.path.join(target_dir, "kaggle.json")
shutil.copyfile(src, dst)

# proper permissions (especially important on Linux/Mac)
os.chmod(dst, stat.S_IRUSR | stat.S_IWUSR)

# quick sanity check: file is readable JSON
with open(dst) as f:
    creds = json.load(f)
assert "username" in creds and "key" in creds
print("Kaggle credentials installed at", dst)


# # **Data Installation**

# In[3]:


import os, sys, subprocess, glob, zipfile, pathlib

# make a raw-data folder
RAW = "data_raw"
os.makedirs(RAW, exist_ok=True)

# verify CLI is available
print(subprocess.run(["kaggle", "--version"], capture_output=True, text=True).stdout)

# download the dataset zip to data_raw/
cmd = ["kaggle", "datasets", "download",
       "-d", "borismarjanovic/price-volume-data-for-all-us-stocks-etfs",
       "-p", RAW]
print("Downloading… this can take a few minutes.")
res = subprocess.run(cmd, capture_output=True, text=True)
print(res.stdout or res.stderr)

# unzip any downloaded zip into data_raw/
for z in glob.glob(os.path.join(RAW, "*.zip")):
    print("Unzipping:", z)
    with zipfile.ZipFile(z) as zz:
        zz.extractall(RAW)
    pathlib.Path(z).unlink(missing_ok=True)

# show a peek at what we got
print("Some files:", sorted(glob.glob(os.path.join(RAW, "**/*.csv"), recursive=True))[:5])


# In[5]:


import os, glob, collections
files = sorted(glob.glob("data_raw/**/*.*", recursive=True))
print("Total files under data_raw:", len(files))
print("First 10:", files[:10])
exts = collections.Counter([os.path.splitext(f)[1].lower() for f in files])
print("Extension counts:", exts)


# # **Data Extraction**

# In[8]:


import os, glob, json, gzip, shutil
import numpy as np
import pandas as pd

# ------------------------------- CONFIG ---------------------------------
START, END         = "2004-01-01", "2011-12-31"      # analysis window (build, burst, aftermath)
RANK_START, RANK_END = "2006-01-01", "2008-12-31"    # liquidity ranking window
TARGET_CELLS       = 3_000_000                       # instances x attributes threshold

# Stooq files: no OpenInt; we count 5 numeric attributes
ATTRS              = ["Open","High","Low","Close","Volume"]

MIN_TRADING_DAYS   = 500                             # per-symbol quality filter
STEP               = 50                               # grow top-N by this amount if < TARGET_CELLS

RAW, PROC          = "data_raw", "data_proc"
os.makedirs(PROC, exist_ok=True)

# ------------------------------ HELPERS ---------------------------------
def derive_symbol_from_path(path: str) -> str:
    """
    Stooq filenames look like 'aapl.us.txt'. We take the token before the first dot.
    Example: 'aapl.us.txt' -> 'AAPL'
    """
    base = os.path.splitext(os.path.basename(path))[0]  # aapl.us
    sym  = base.split('.')[0].upper() if base else "UNKNOWN"
    return sym

def safe_read(path: str) -> pd.DataFrame:
    """Robust CSV reader that also handles .txt and odd delimiters."""
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.read_csv(path, engine="python", sep=None)

def standardize_cols(df: pd.DataFrame, src_path: str) -> pd.DataFrame:
    """
    Ensure consistent schema: Date, Symbol, Open, High, Low, Close, Volume.
    If Symbol is missing, derive from filename.
    """
    lower = {c.lower(): c for c in df.columns}

    # If Symbol/Name/Ticker missing, derive from filename
    if not {"symbol","name","ticker"} & set(lower.keys()):
        df["Symbol"] = derive_symbol_from_path(src_path)

    # Canonical rename
    ren = {
        "date":"Date","open":"Open","high":"High","low":"Low","close":"Close",
        "volume":"Volume","symbol":"Symbol","name":"Symbol","ticker":"Symbol"
    }
    out = {}
    for k, v in ren.items():
        if k in lower:
            out[lower[k]] = v
    df = df.rename(columns=out)

    # Keep needed columns and type-cast
    need = ["Date","Symbol","Open","High","Low","Close","Volume"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns from {src_path}: {missing}")

    df = df[need].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for c in ["Open","High","Low","Close","Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def discover_files() -> dict:
    """
    Find unique .txt/.csv files under data_raw/Data/{ETFs,Stocks}.
    Return {'kind': 'per', 'paths': [...]} for per-ticker layout.
    If not found, fallback to scanning all .txt/.csv under data_raw as aggregated.
    """
    exts = {".txt", ".csv"}
    pats = [
        os.path.join(RAW, "Data", "ETFs",   "**", "*.*"),
        os.path.join(RAW, "Data", "Stocks", "**", "*.*"),
    ]

    candidates = set()
    for pat in pats:
        for p in glob.glob(pat, recursive=True):
            if os.path.splitext(p)[1].lower() in exts:
                candidates.add(os.path.normpath(p))

    if candidates:
        per = sorted(candidates)
        print(f"Found {len(per)} unique files under Data/ETFs + Data/Stocks")
        return {"kind":"per", "paths": per}

    # Fallback: aggregated
    any_files = {
        os.path.normpath(p)
        for p in glob.glob(os.path.join(RAW, "**", "*.*"), recursive=True)
        if os.path.splitext(p)[1].lower() in exts
    }
    if not any_files:
        raise FileNotFoundError("No CSV/TXT files found under data_raw/.")
    print(f"Found {len(any_files)} unique files under data_raw/ (fallback agg mode)")
    return {"kind":"agg", "paths": sorted(any_files)}

# ------------------------- PHASE 1: SCAN & RANK --------------------------
src = discover_files()
paths = src["paths"]
kind  = src["kind"]

trading_days = {}          # Symbol -> trading days (2004–2011)
median_dv_lists = {}       # Symbol -> list of per-file medians of DollarVol (2006–2008)
sym_to_paths = {}          # For 'per' layout: Symbol -> [path, ...]

for i, p in enumerate(paths, 1):
    try:
        df = safe_read(p)
        df = standardize_cols(df, p)
    except Exception:
        continue

    # Map symbol -> path (useful for per-ticker builds)
    if kind == "per":
        # Typical Stooq file has a single symbol, but be safe and get uniques
        for s in df["Symbol"].dropna().unique():
            sym_to_paths.setdefault(s, []).append(p)

    # (A) Trading days in analysis window
    m = (df["Date"] >= START) & (df["Date"] <= END)
    if m.any():
        g = df.loc[m].groupby("Symbol")["Date"].nunique()
        for s, c in g.items():
            trading_days[s] = trading_days.get(s, 0) + int(c)

    # (B) Liquidity score: median DollarVol in rank window
    w = (df["Date"] >= RANK_START) & (df["Date"] <= RANK_END)
    if w.any():
        tmp = df.loc[w, ["Symbol","Close","Volume"]].copy()
        tmp["DollarVol"] = tmp["Close"] * tmp["Volume"]
        med = tmp.groupby("Symbol")["DollarVol"].median()
        for s, v in med.items():
            median_dv_lists.setdefault(s, []).append(float(v))

    if (i % 1000) == 0:
        print(f"...scanned {i}/{len(paths)} files")

# Consolidate medians and apply quality screen
tdays = pd.Series(trading_days, name="TradingDays_2004_2011")
eligible = tdays[tdays >= MIN_TRADING_DAYS].index
med_dv = {s: np.nanmedian(vals) for s, vals in median_dv_lists.items() if len(vals)}
rank = (pd.Series(med_dv, name="MedianDollarVol_2006_2008")
          .loc[lambda s: s.index.isin(eligible)]
          .sort_values(ascending=False))

rank_path = os.path.join(PROC, "liquidity_rank_2006_2008.csv")
rank.to_csv(rank_path)
print(f"Eligible symbols: {len(eligible)} | Ranked: {len(rank)}")
print(f"Saved liquidity rank -> {rank_path}")

# ---------------------- PHASE 2: BUILD SUBSET (≥3M) ----------------------
outfile_csv = os.path.join(PROC, "panel_subset_valid.csv")
outfile_gz  = outfile_csv + ".gz"
if os.path.exists(outfile_csv): os.remove(outfile_csv)
if os.path.exists(outfile_gz):  os.remove(outfile_gz)

def write_selected_symbols(selected_syms) -> int:
    """
    Stream rows for 'selected_syms' to outfile_csv.
    Return number of valid rows written (complete across ATTRS, within START..END).
    """
    wrote_header = False
    rows_valid   = 0

    # Helper: write a standardized frame chunk
    def append_df(df: pd.DataFrame):
        nonlocal wrote_header, rows_valid
        # filter to analysis window & complete rows
        df = df[(df["Date"] >= START) & (df["Date"] <= END)]
        df = df.dropna(subset=ATTRS)
        if df.empty: 
            return
        df = df.sort_values(["Symbol","Date"])
        df.to_csv(outfile_csv, index=False, header=not wrote_header, mode="a")
        wrote_header = True
        rows_valid  += len(df)

    if kind == "per":
        # Read only the paths associated with selected symbols
        seen_paths = set()
        for s in selected_syms:
            for p in sym_to_paths.get(s, []):
                if p in seen_paths: 
                    continue
                seen_paths.add(p)
                try:
                    df = safe_read(p)
                    df = standardize_cols(df, p)
                    # keep only this symbol (in case file had multiple)
                    df = df[df["Symbol"] == s]
                    append_df(df)
                except Exception:
                    continue
    else:
        # Aggregated fallback: scan all files and keep only selected symbols
        for i, p in enumerate(paths, 1):
            try:
                for chunk in pd.read_csv(p, chunksize=500_000):
                    chunk = standardize_cols(chunk, p)
                    df = chunk[chunk["Symbol"].isin(selected_syms)]
                    append_df(df)
            except Exception:
                continue
            if (i % 1000) == 0:
                print(f"...writing pass: processed {i}/{len(paths)} files")
    return rows_valid

# Grow top-N until we meet the 3M cell requirement
n = 250
while True:
    syms = rank.head(n).index.tolist()
    print(f"Selecting top {n} symbols…")
    if os.path.exists(outfile_csv): os.remove(outfile_csv)  # fresh build each iteration
    rows = write_selected_symbols(syms)
    cells = rows * len(ATTRS)
    print(f"Valid rows: {rows:,} | Attributes: {len(ATTRS)} | Cells: {cells:,}")
    if cells >= TARGET_CELLS or n >= len(rank):
        break
    n += STEP

# Compress the final CSV to .gz (streaming, no RAM blowup)
with open(outfile_csv, "rb") as f_in, gzip.open(outfile_gz, "wb") as f_out:
    shutil.copyfileobj(f_in, f_out)
print(f"Saved subset -> {outfile_gz}")

# ----------------------------- SUMMARY -----------------------------------
valid_light = pd.read_csv(outfile_csv, usecols=["Date","Symbol"])
summary = {
    "window_used": {"start": START, "end": END},
    "rank_window": {"start": RANK_START, "end": RANK_END},
    "symbols_selected": int(len(syms)),
    "unique_symbols_valid": int(valid_light["Symbol"].nunique()),
    "trading_days_in_window": int(valid_light["Date"].nunique()),
    "rows_valid": int(len(valid_light)),
    "attributes_counted": len(ATTRS),
    "cells_valid": int(cells),
    "target_cells": TARGET_CELLS,
    "min_trading_days_per_symbol": MIN_TRADING_DAYS,
    "subset_csv_gz": outfile_gz,
    "rank_csv": rank_path
}
with open(os.path.join(PROC, "subset_summary.json"), "w") as fp:
    json.dump(summary, fp, indent=2)

summary


# In[9]:


import os, numpy as np, pandas as pd

PROC = "data_proc"
INPATH = os.path.join(PROC, "panel_subset_valid.csv.gz")
OUT_FEATS_FULL = os.path.join(PROC, "panel_features.csv.gz")
OUT_FEATS_READY = os.path.join(PROC, "panel_features_ready.csv.gz")
SPLIT_LOG = os.path.join(PROC, "suspected_splits.csv")

df = pd.read_csv(INPATH, parse_dates=["Date"]).sort_values(["Symbol","Date"]).drop_duplicates(["Symbol","Date"])

# ---- Split detection & back-adjust (conservative)
COMMON_SPLITS = np.array([2.0, 3.0, 4.0, 1.5, 1.25])
RATIOS = np.concatenate([COMMON_SPLITS, 1.0/COMMON_SPLITS])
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
    for c in ["Open","High","Low","Close"]:
        g[c] = g[c] * adj

    g["split_flag"] = is_split.astype(int)
    g["split_ratio"] = np.where(is_split, nearest, np.nan)
    return g.drop(columns=["prev_close"])

df = df.groupby("Symbol", group_keys=False).apply(detect_backadjust)

splits = df.loc[df["split_flag"] == 1, ["Symbol","Date","split_ratio"]]
if not splits.empty:
    splits.to_csv(SPLIT_LOG, index=False)

# ---- Features
df["logP"] = np.log(df["Close"])
df["ret"]  = df.groupby("Symbol")["logP"].diff()
df["vol60"] = df.groupby("Symbol")["ret"].rolling(60, min_periods=60).std().reset_index(level=0, drop=True)
mv = df.groupby("Symbol")["Volume"].rolling(60, min_periods=60).mean().reset_index(level=0, drop=True)
sv = df.groupby("Symbol")["Volume"].rolling(60, min_periods=60).std().reset_index(level=0, drop=True)
df["volZ"] = (df["Volume"] - mv) / sv
df["mom60"] = df.groupby("Symbol")["logP"].diff(60)

cols = ["Date","Symbol","Open","High","Low","Close","Volume","split_flag","split_ratio","logP","ret","vol60","volZ","mom60"]
full = df[cols]
ready = full.dropna(subset=["ret","vol60","volZ","mom60"])

full.to_csv(OUT_FEATS_FULL, index=False)
ready.to_csv(OUT_FEATS_READY, index=False)

print("[OK] saved:", OUT_FEATS_FULL)
print("[OK] saved:", OUT_FEATS_READY)
print("Rows total:", len(full), "| Rows ready:", len(ready), "| Symbols:", ready["Symbol"].nunique())


# In[10]:


import json, os, pandas as pd
from datetime import datetime

PROC = "data_proc"
fp = os.path.join(PROC, "panel_features_ready.csv.gz")
feat = pd.read_csv(fp, parse_dates=["Date"])

summary = {
    "created_at": datetime.utcnow().isoformat()+"Z",
    "rows_ready": int(len(feat)),
    "symbols_ready": int(feat["Symbol"].nunique()),
    "dates_covered": {
        "min": str(feat["Date"].min().date()),
        "max": str(feat["Date"].max().date()),
        "unique_days": int(feat["Date"].nunique())
    },
    "ret_abs_quantiles": dict(feat["ret"].abs().quantile([0,.25,.5,.75,1])),
    "vol60_quantiles": dict(feat["vol60"].quantile([0,.25,.5,.75,1])),
    "volZ_quantiles": dict(feat["volZ"].clip(-5,5).quantile([0,.25,.5,.75,1])),
    "mom60_quantiles": dict(feat["mom60"].quantile([0,.25,.5,.75,1]))
}
with open(os.path.join(PROC, "panel_features_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
summary


# ====================== FAST RADF for top-N (GPU MC + Numba) ======================
import os, time, json, math, glob
import numpy as np
import pandas as pd
from tqdm.auto import tqdm
from joblib import Parallel, delayed

# ---- Threading knobs (set before heavy imports use BLAS) ----
os.environ.setdefault("NUMBA_NUM_THREADS", str(os.cpu_count() or 4))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# ---- Optional GPU for Monte Carlo (random-walk generation only) ----
USE_GPU_FOR_MC = True
try:
    import torch
    TORCH_GPU = USE_GPU_FOR_MC and torch.cuda.is_available()
except Exception:
    TORCH_GPU = False

# ---- Numba JIT ----
try:
    from numba import njit, prange, set_num_threads
    set_num_threads(int(os.environ.get("NUMBA_NUM_THREADS", "4")))
except Exception:
    def njit(*args, **kwargs):
        def wrap(f): return f
        return wrap
    def prange(*args, **kwargs):
        return range(*args)

# ---- Paths & data ----
PROC = "data_proc"
FEAT = os.path.join(PROC, "panel_features.csv.gz")
RANK = os.path.join(PROC, "liquidity_rank_2006_2008.csv")
assert os.path.exists(FEAT) and os.path.exists(RANK), "Missing features/rank under data_proc/."

# ---- Controls (speed/quality) ----
TOP_N   = 350     # 100–200 recommended
WINDOW  = 80      # fixed rolling window (trading days): 60–120 are sensible
B       = 1500    # Monte Carlo reps for critical; try 1000–3000 (more = slower/better)
SEED    = 123
N_JOBS  = max(1, (os.cpu_count() or 4) - 1)  # CPU workers across symbols
OVERWRITE = False

# ===================== ADF t-stat (no lag) and RADF series =====================

@njit(cache=True)
def _adf_tstat_no_lag(y):
    """
    Right-tailed ADF with maxlag = 0 on array y (length w):
      Δy_t = α + β * y_{t-1} + ε_t, t=2..w
    Return t-stat for β (large positive => explosive).
    """
    n = y.shape[0]
    if n < 12:
        return np.nan

    dy = np.empty(n-1, dtype=np.float64)
    z  = np.empty(n-1, dtype=np.float64)
    for t in range(n-1):
        dy[t] = y[t+1] - y[t]
        z[t]  = y[t]

    S00 = z.shape[0]   # sum(1)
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
    """
    Rolling right-tailed ADF with fixed window length w.
    Returns array S with NaN for indices < w-1; S[t] is ADF on x[t-w+1 : t+1].
    """
    n = x.shape[0]
    S = np.empty(n, dtype=np.float64)
    for i in range(n): S[i] = np.nan
    if n < w: 
        return S
    for t in range(w-1, n):
        S[t] = _adf_tstat_no_lag(x[t-w+1:t+1])
    return S

# ===================== Monte Carlo critical for fixed window =====================

def _mc_crit_radf(window, B=2000, seed=123, use_gpu=False):
    """
    95% critical value for RADF with fixed window 'window'.
    Simulate B random walks of length 'window' under the unit-root null.
    """
    # simulate random walks (B, window)
    if use_gpu and TORCH_GPU:
        torch.manual_seed(seed)
        eps = torch.randn((B, window), device="cuda")
        y = torch.cumsum(eps, dim=1)
        sims = y.cpu().numpy().astype(np.float64)
        del eps, y
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    else:
        rng = np.random.default_rng(seed)
        sims = np.cumsum(rng.standard_normal((B, window)), axis=1).astype(np.float64)

    # evaluate ADF t-stat for each path (parallel over B)
    @njit(cache=True, parallel=True)
    def _batch_adf(paths):
        B_, w_ = paths.shape
        out = np.empty(B_, dtype=np.float64)
        for b in prange(B_):
            out[b] = _adf_tstat_no_lag(paths[b])
        return out

    t0 = time.perf_counter()
    tstats = _batch_adf(sims)
    c95 = float(np.nanquantile(tstats, 0.95))
    return c95

# ===================== Load data, choose symbols, build critical =====================

feat = pd.read_csv(FEAT, parse_dates=["Date"]).sort_values(["Symbol","Date"])
rank = pd.read_csv(RANK, header=None, names=["Symbol","MedianDollarVol"])
SYMS = rank["Symbol"].head(TOP_N).tolist()

crit_cache = os.path.join(PROC, f"radf_crit95_w{WINDOW}_B{B}_phi1.npy")
if os.path.exists(crit_cache):
    CRIT95 = float(np.load(crit_cache))
    print(f"[cache] loaded RADF 95% critical: {CRIT95:.3f} (w={WINDOW}, B={B})")
else:
    print(f"[build] computing RADF 95% critical (w={WINDOW}, B={B}, GPU={TORCH_GPU}) …")
    CRIT95 = _mc_crit_radf(WINDOW, B=B, seed=SEED, use_gpu=TORCH_GPU)
    np.save(crit_cache, np.array([CRIT95], dtype=np.float64))
    print(f"[cache] saved RADF 95% critical: {CRIT95:.3f} → {crit_cache}")

# ===================== Run RADF per symbol (parallel) =====================

def run_symbol_radf(symbol):
    fp_out = os.path.join(PROC, f"radf_{symbol}.csv")
    if (not OVERWRITE) and os.path.exists(fp_out):
        return {"symbol": symbol, "ok": True, "skipped": True}

    g = feat[feat["Symbol"].eq(symbol)].dropna(subset=["logP"]).sort_values("Date")
    if g.empty: 
        return {"symbol": symbol, "ok": False, "skipped": False}
    x = g["logP"].to_numpy(np.float64)
    S = _radf_series(x, WINDOW)
    is_bubble = (S > CRIT95)

    out = pd.DataFrame({
        "Date": g["Date"].to_numpy(),
        "RADF": S,
        "Crit95": CRIT95,
        "is_bubble": is_bubble.astype(int)
    })
    out.to_csv(fp_out, index=False)
    return {"symbol": symbol, "ok": True, "skipped": False}

todo = [s for s in SYMS if OVERWRITE or (not os.path.exists(os.path.join(PROC, f"radf_{s}.csv")))]
print(f"[run] RADF for {len(todo)}/{len(SYMS)} symbols (CPU parallel: {N_JOBS} workers)…")
res = Parallel(n_jobs=N_JOBS, prefer="processes")(delayed(run_symbol_radf)(s) for s in tqdm(todo, desc="RADF symbols"))

# ===================== Collect tags & breadth summary =====================

rows = []
for fp in glob.glob(os.path.join(PROC, "radf_*.csv")):
    sym = os.path.splitext(os.path.basename(fp))[0].replace("radf_","").upper()
    if sym not in SYMS: 
        continue
    g = pd.read_csv(fp, parse_dates=["Date"])
    g["Symbol"] = sym
    rows.append(g[["Date","Symbol","is_bubble"]])
if not rows:
    raise RuntimeError("No RADF outputs found.")
tags = pd.concat(rows, ignore_index=True).sort_values(["Symbol","Date"])
bt_path = os.path.join(PROC, "bubble_tags_radf.csv.gz")
tags.to_csv(bt_path, index=False)
print(f"[OK] bubble tags (RADF) → {bt_path} | symbols={tags['Symbol'].nunique()}")

breadth = tags.groupby("Date")["is_bubble"].mean()
pre  = breadth.loc[(breadth.index >= "2004-01-01") & (breadth.index <= "2006-12-31")].mean()
gfc  = breadth.loc[(breadth.index >= "2007-01-01") & (breadth.index <= "2009-12-31")].mean()
post = breadth.loc[(breadth.index >= "2010-01-01") & (breadth.index <= "2011-12-31")].mean()
print(f"[breadth RADF] means — pre: {pre:.3f} | gfc: {gfc:.3f} | post: {post:.3f}  (N symbols={len(SYMS)})")

# ------------------ Mini report ------------------
report = {
    "method": "RADF (fixed window, right-tailed ADF)",
    "top_n": TOP_N, "window": WINDOW, "B": B,
    "used_gpu_for_mc": bool(TORCH_GPU),
    "n_jobs_cpu": N_JOBS,
    "crit95": float(CRIT95),
    "breadth_means": {"pre": float(pre) if not math.isnan(pre) else None,
                      "gfc": float(gfc) if not math.isnan(gfc) else None,
                      "post": float(post) if not math.isnan(post) else None},
    "crit_cache": crit_cache,
}
with open(os.path.join(PROC, "radf_batch_report.json"), "w") as f:
    json.dump(report, f, indent=2)
print("[OK] saved →", os.path.join(PROC, "radf_batch_report.json"))
# ======================================================================


# In[20]:


# =========================================
# Tag bubbles (RADF) + inside-vs-outside tests
# =========================================
import os, glob, json, warnings, numpy as np, pandas as pd
from datetime import datetime

# Try to import scipy/sklearn; install if missing (safe in notebooks/VS Code)
def _ensure(pkgs):
    import importlib, subprocess, sys
    for p in pkgs:
        try: importlib.import_module(p)
        except Exception:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", p])

_ensure(["scipy", "scikit-learn"])

from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore", category=FutureWarning)

PROC = "data_proc"
PLOTS = os.path.join(PROC, "plots")
os.makedirs(PROC, exist_ok=True)
os.makedirs(PLOTS, exist_ok=True)

FEAT_READY = os.path.join(PROC, "panel_features_ready.csv.gz")   # already created
FEAT_ALL   = os.path.join(PROC, "panel_features.csv.gz")         # has warm-up rows if needed

# -----------------------------
# 1) Load all RADF outputs and build bubble tags
# -----------------------------
radf_files = sorted(glob.glob(os.path.join(PROC, "radf_*.csv")))
if not radf_files:
    raise FileNotFoundError("No radf_*.csv files found in data_proc/. Run your RADF batch step first.")

tags = []
for fp in radf_files:
    sym = os.path.splitext(os.path.basename(fp))[0].replace("radf_", "").upper()
    g = pd.read_csv(fp, parse_dates=["Date"])
    if not {"RADF","Crit95"}.issubset(g.columns):
        raise ValueError(f"{fp} does not have RADF and Crit95 columns.")
    g["Symbol"] = sym
    g["is_bubble"] = (g["RADF"] > g["Crit95"]).astype(int)
    tags.append(g[["Date","Symbol","is_bubble","RADF","Crit95"]])

bubble_tags = pd.concat(tags, ignore_index=True).sort_values(["Symbol","Date"])
bubble_tags_path = os.path.join(PROC, "bubble_tags_radf.csv.gz")
bubble_tags.to_csv(bubble_tags_path, index=False)
print(f"[OK] Bubble tags (RADF) saved → {bubble_tags_path} | rows={len(bubble_tags):,} | symbols={bubble_tags['Symbol'].nunique()}")

# Also produce neat date-stamps per symbol (start_date, end_date)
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
datestamps = pd.DataFrame(rows)
datestamps_path = os.path.join(PROC, "bubble_datestamps_radf.csv")
datestamps.to_csv(datestamps_path, index=False)
print(f"[OK] Date-stamps (RADF) saved → {datestamps_path}")

# -----------------------------
# 2) Join bubble tags back into your features panel
#    (use the 'ready' panel so there are no NaNs in features)
# -----------------------------
feat = pd.read_csv(FEAT_READY, parse_dates=["Date"]).sort_values(["Symbol","Date"])
# keep only symbols we have bubbles for
have_syms = set(bubble_tags["Symbol"].unique())
feat = feat[feat["Symbol"].isin(have_syms)].copy()

# Join the 'bubble_tags' DataFrame with the 'feat' DataFrame on ['Date', 'Symbol']
panel = feat.merge(bubble_tags[["Date", "Symbol", "is_bubble", "RADF"]], on=["Date", "Symbol"], how="inner")

# Sort by ['Symbol', 'Date'] to maintain time order
panel = panel.sort_values(["Symbol", "Date"]).reset_index(drop=True)

# lag features by 1 day to reflect "pre-bubble" signal
for col in ["volZ","mom60","vol60","ret"]:
    panel[f"{col}_l1"] = panel.groupby("Symbol")[col].shift(1)

# drop rows where lags are missing
use_cols = ["volZ_l1","mom60_l1","vol60_l1"]
panel = panel.dropna(subset=use_cols + ["is_bubble"]).reset_index(drop=True)

joined_path = os.path.join(PROC, "features_with_bubble_radf.csv.gz")
panel.to_csv(joined_path, index=False)
print(f"[OK] Joined panel with lags (RADF) saved → {joined_path} | rows={len(panel):,} | symbols={panel['Symbol'].nunique()}")

# -----------------------------
# 3) Inside-vs-outside tests per symbol
#    (Welch t-test, Mann–Whitney U, Kolmogorov–Smirnov) on volZ_l1 and mom60_l1
# -----------------------------
def safe_tests(x_in, x_out):
    # drop inf/nan
    x_in = np.asarray(pd.Series(x_in).replace([np.inf,-np.inf], np.nan).dropna())
    x_out = np.asarray(pd.Series(x_out).replace([np.inf,-np.inf], np.nan).dropna())
    res = {}
    if len(x_in) >= 5 and len(x_out) >= 5:
        # Welch t
        t, p_t = stats.ttest_ind(x_in, x_out, equal_var=False)
        # Mann–Whitney U (two-sided)
        u, p_u = stats.mannwhitneyu(x_in, x_out, alternative="two-sided")
        # KS
        ks, p_ks = stats.ks_2samp(x_in, x_out, alternative="two-sided", method="auto")
        # Effect size (Cohen's d using pooled SD)
        m1, m0 = x_in.mean(), x_out.mean()
        s1, s0 = x_in.std(ddof=1), x_out.std(ddof=1)
        n1, n0 = len(x_in), len(x_out)
        sp = np.sqrt(((n1-1)*s1**2 + (n0-1)*s0**2) / (n1+n0-2)) if (n1+n0-2) > 0 else np.nan
        d = (m1 - m0) / sp if sp > 0 else np.nan
        res.update(dict(t=t, p_t=p_t, u=u, p_u=p_u, ks=ks, p_ks=p_ks, cohen_d=d,
                        mean_in=m1, mean_out=m0, med_in=np.median(x_in), med_out=np.median(x_out),
                        n_in=n1, n_out=n0))
    else:
        res.update(dict(t=np.nan, p_t=np.nan, u=np.nan, p_u=np.nan, ks=np.nan, p_ks=np.nan,
                        cohen_d=np.nan, mean_in=np.nan, mean_out=np.nan, med_in=np.nan, med_out=np.nan,
                        n_in=len(x_in), n_out=len(x_out)))
    return res

rows = []
for s, g in panel.groupby("Symbol"):
    mask = g["is_bubble"].astype(bool).values
    for var in ["volZ_l1","mom60_l1"]:
        r = safe_tests(g.loc[mask, var], g.loc[~mask, var])
        r.update({"Symbol": s, "variable": var})
        rows.append(r)

per_symbol_tests = pd.DataFrame(rows)
tests_sym_path = os.path.join(PROC, "tests_per_symbol_radf.csv")
per_symbol_tests.to_csv(tests_sym_path, index=False)
print(f"[OK] Per-symbol tests (RADF) saved → {tests_sym_path}")

# -----------------------------
# 4) Pooled tests across all symbols (bigger sample, quick “global” statement)
# -----------------------------
pooled = []
for var in ["volZ_l1","mom60_l1"]:
    m = panel["is_bubble"] == 1
    pooled_res = safe_tests(panel.loc[m, var], panel.loc[~m, var])
    pooled_res.update({"Symbol": "ALL", "variable": var})
    pooled.append(pooled_res)
pooled_tests = pd.DataFrame(pooled)
tests_pooled_path = os.path.join(PROC, "tests_pooled_radf.csv")
pooled_tests.to_csv(tests_pooled_path, index=False)
print(f"[OK] Pooled tests (RADF) saved → {tests_pooled_path}")
print(pooled_tests[["variable","mean_in","mean_out","cohen_d","p_t","p_u","p_ks"]])

# -----------------------------
# 5) (Optional) Simple pooled predictive check (1-day-ahead bubble flag)
# -----------------------------
DO_LOGIT = True
if DO_LOGIT:
    # Features: yesterday's volZ, mom60, vol60 (standardize for stability)
    X = panel[["volZ_l1","mom60_l1","vol60_l1"]].values
    y = panel["is_bubble"].values.astype(int)

    # drop any rows with inf/NaN (should already be clean)
    mask_good = np.isfinite(X).all(axis=1)
    X, y = X[mask_good], y[mask_good]

    # Standardize
    Xmean, Xstd = X.mean(axis=0), X.std(axis=0)
    Xstd[Xstd==0] = 1.0
    Xz = (X - Xmean) / Xstd

    X_tr, X_te, y_tr, y_te = train_test_split(Xz, y, test_size=0.33, shuffle=False)  # time-respecting split
    clf = LogisticRegression(max_iter=1000, n_jobs=-1)
    clf.fit(X_tr, y_tr)
    proba = clf.predict_proba(X_te)[:,1]
    auc = roc_auc_score(y_te, proba)
    print(f"[LOGIT/RADF] AUC on holdout: {auc:.3f}")
    # quick report with 0.5 threshold (just to print something sensible)
    preds = (proba >= 0.5).astype(int)
    print("[LOGIT/RADF] Classification report (threshold=0.5):")
    print(classification_report(y_te, preds, digits=3))

    # Save model metadata
    meta = {
        "created_at": datetime.utcnow().isoformat()+"Z",
        "features": ["volZ_l1","mom60_l1","vol60_l1"],
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
        "auc_holdout": float(auc),
        "X_mean": Xmean.tolist(),
        "X_std": Xstd.tolist(),
        "train_size": int(len(y_tr)),
        "test_size": int(len(y_te))
    }
    with open(os.path.join(PROC, "logit_summary_radf.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[OK] Saved → {os.path.join(PROC, 'logit_summary_radf.json')}")

# -----------------------------
# 6) Tiny, human-readable executive summary (print)
# -----------------------------
summary = {
    "created_at": datetime.utcnow().isoformat()+"Z",
    "symbols_tagged": int(bubble_tags["Symbol"].nunique()),
    "rows_tagged": int(len(bubble_tags)),
    "rows_joined_for_tests": int(len(panel)),
    "tests_per_symbol_csv": os.path.abspath(tests_sym_path),
    "tests_pooled_csv": os.path.abspath(tests_pooled_path),
    "datestamps_csv": os.path.abspath(datestamps_path),
    "panel_with_bubble_csv_gz": os.path.abspath(joined_path)
}
print("\n=== SUMMARY (RADF) ===")
print(json.dumps(summary, indent=2, default=str))


# ============================= FULL EDA PACK (RADF) =============================
import os, glob, json, math, numpy as np, pandas as pd
import matplotlib.pyplot as plt

PROC = "data_proc"
EDA  = os.path.join(PROC, "eda")
os.makedirs(EDA, exist_ok=True)

FEAT_FULL  = os.path.join(PROC, "panel_features.csv.gz")
FEAT_READY = os.path.join(PROC, "panel_features_ready.csv.gz")

assert os.path.exists(FEAT_FULL),  "Missing panel_features.csv.gz"
assert os.path.exists(FEAT_READY), "Missing panel_features_ready.csv.gz"

# --------------------- 0) Load panels ---------------------
full  = pd.read_csv(FEAT_FULL,  parse_dates=["Date"]).sort_values(["Symbol","Date"])
ready = pd.read_csv(FEAT_READY, parse_dates=["Date"]).sort_values(["Symbol","Date"])

# Quick shape info
info = {
    "rows_full": int(len(full)),
    "rows_ready": int(len(ready)),
    "symbols_full": int(full["Symbol"].nunique()),
    "symbols_ready": int(ready["Symbol"].nunique()),
    "dates_full": int(full["Date"].nunique()),
    "dates_ready": int(ready["Date"].nunique()),
    "date_min": str(ready["Date"].min().date()),
    "date_max": str(ready["Date"].max().date())
}

# --------------------- 1) Missingness & per-symbol coverage ---------------------
def missing_report(df, name):
    miss = df.isna().mean().sort_values(ascending=False)
    cov  = (df.groupby("Symbol")["Date"].nunique()
              .rename("days_per_symbol")
              .reset_index()
              .sort_values("days_per_symbol", ascending=False))
    miss.to_csv(os.path.join(EDA, f"missing_{name}.csv"))
    cov.to_csv(os.path.join(EDA, f"coverage_{name}.csv"), index=False)
    return miss, cov

miss_full, cov_full   = missing_report(full,  "full")
miss_ready, cov_ready = missing_report(ready, "ready")

# Plot coverage histogram (days per symbol) — FULL and READY
def plot_days_hist(cov, title, fn):
    fig, ax = plt.subplots(figsize=(8,4))
    ax.hist(cov["days_per_symbol"], bins=50)
    ax.set_title(title)
    ax.set_xlabel("Trading days per symbol")
    ax.set_ylabel("Count of symbols")
    fig.tight_layout()
    fig.savefig(os.path.join(EDA, fn), dpi=150); plt.close(fig)

plot_days_hist(cov_full,  "Days per symbol (FULL)",  "days_per_symbol_full.png")
plot_days_hist(cov_ready, "Days per symbol (READY)", "days_per_symbol_ready.png")

# --------------------- 2) Core distributions (EDA) ---------------------
def plot_hist(df, col, bins, title, fn, clip=None, logx=False):
    x = df[col].dropna().values
    if clip is not None:
        lo, hi = clip
        x = x[(x >= lo) & (x <= hi)]
    fig, ax = plt.subplots(figsize=(7,4))
    ax.hist(x, bins=bins)
    if logx:
        ax.set_xscale("log")
    ax.set_title(title)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
    fig.tight_layout()
    fig.savefig(os.path.join(EDA, fn), dpi=150); plt.close(fig)

plot_hist(ready, "ret",   200, "Distribution of daily log returns", "hist_ret.png")
plot_hist(ready, "vol60", 100, "Distribution of 60-day volatility", "hist_vol60.png")
v = ready["volZ"].clip(-5, 5).rename("volZ_clip5").to_frame()
plot_hist(v, "volZ_clip5", 100, "Distribution of Volume Z-score (clipped to ±5)", "hist_volZ.png")
plot_hist(ready, "mom60", 100, "Distribution of 60-day momentum", "hist_mom60.png")

# QQ-plot helper (SciPy norm.ppf)
try:
    from scipy.stats import norm
except Exception:
    import sys, subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "scipy"])
    from scipy.stats import norm

def plot_qq_normal(x, title, fn):
    x = pd.Series(x).replace([np.inf, -np.inf], np.nan).dropna().values
    x = np.sort(x)
    n = len(x)
    if n < 200:
        print(f"[skip] QQ needs enough points; got n={n}")
        return
    mu, sd = float(np.mean(x)), float(np.std(x))
    if not np.isfinite(sd) or sd == 0.0:
        sd = 1.0
    probs = (np.arange(1, n + 1) - 0.5) / n
    qn = norm.ppf(probs, loc=mu, scale=sd)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(qn, x, s=3)
    lo, hi = min(qn.min(), x.min()), max(qn.max(), x.max())
    ax.plot([lo, hi], [lo, hi])
    ax.set_title(title)
    ax.set_xlabel("Theoretical normal quantiles")
    ax.set_ylabel("Empirical quantiles (returns)")
    fig.tight_layout()
    fig.savefig(os.path.join(EDA, fn), dpi=150)
    plt.close(fig)

# actually create the QQ plot image
plot_qq_normal(ready["ret"], "QQ plot: returns vs normal", "qq_ret.png")

# --------------------- 3) Equal-weighted market index (from returns) ---------------------
ew = (ready.groupby("Date")["ret"].mean()
            .rename("ew_ret")
            .to_frame())
ew["ew_log_index"] = ew["ew_ret"].cumsum()
ew_csv = os.path.join(EDA, "equal_weight_index.csv")
ew.to_csv(ew_csv)

fig, ax = plt.subplots(figsize=(10,4))
ax.plot(ew.index, ew["ew_log_index"])
ax.set_title("Equal-weighted log index (cross-sectional mean return, cumulated)")
ax.set_xlabel("Date"); ax.set_ylabel("log index (arb. start)")
fig.tight_layout(); fig.savefig(os.path.join(EDA, "ew_index.png"), dpi=150); plt.close(fig)

# --------------------- 4) Bubble tags & breadth over time (RADF) ---------------------
tags_path_gz = os.path.join(PROC, "bubble_tags_radf.csv.gz")
tags_path    = os.path.join(PROC, "bubble_tags_radf.csv")

def build_tags_from_radf():
    rows = []
    for fp in glob.glob(os.path.join(PROC, "radf_*.csv")):
        sym = os.path.splitext(os.path.basename(fp))[0].replace("radf_", "").upper()
        g = pd.read_csv(fp, parse_dates=["Date"])
        if {"RADF","Crit95"}.issubset(g.columns):
            g["Symbol"] = sym
            g["is_bubble"] = (g["RADF"] > g["Crit95"]).astype(int)
            rows.append(g[["Date","Symbol","is_bubble"]])
    if not rows:
        raise FileNotFoundError("No radf_*.csv found to derive bubble tags.")
    bt = pd.concat(rows, ignore_index=True).sort_values(["Symbol","Date"])
    return bt

if os.path.exists(tags_path_gz):
    bubble_tags_radf = pd.read_csv(tags_path_gz, parse_dates=["Date"])
elif os.path.exists(tags_path):
    bubble_tags_radf = pd.read_csv(tags_path, parse_dates=["Date"])
else:
    bubble_tags_radf = build_tags_from_radf()
    bubble_tags_radf.to_csv(tags_path_gz, index=False)

breadth = (bubble_tags_radf.groupby("Date")["is_bubble"].mean()
                      .rename("bubble_breadth")
                      .to_frame())
breadth_csv = os.path.join(EDA, "bubble_breadth_radf.csv")
breadth.to_csv(breadth_csv)

fig, ax = plt.subplots(figsize=(10,3))
ax.plot(breadth.index, breadth["bubble_breadth"])
ax.set_title("Bubble breadth: share of symbols flagged by RADF (daily)")
ax.set_xlabel("Date"); ax.set_ylabel("share of symbols")
fig.tight_layout(); fig.savefig(os.path.join(EDA, "bubble_breadth_radf.png"), dpi=150); plt.close(fig)

# --------------------- 5) SPY/XLF/QQQ price with shaded RADF bubble bands ---------------------
def plot_symbol_price_bands_radf(symbol):
    fpr = os.path.join(PROC, f"radf_{symbol}.csv")
    if not os.path.exists(fpr):
        print(f"[skip] {symbol}: {fpr} not found.")
        return
    g_radf = pd.read_csv(fpr, parse_dates=["Date"])
    g_feat  = full[(full["Symbol"]==symbol)][["Date","logP"]]
    g = g_radf.merge(g_feat, on="Date", how="left").sort_values("Date")
    g["is_bubble"] = (g["RADF"] > g["Crit95"]).astype(int)

    # build intervals
    stamps, on, st = [], False, None
    for i, flag in enumerate(g["is_bubble"].values):
        if flag and not on: on=True; st=i
        if on and not flag: stamps.append((st, i-1)); on=False; st=None
    if on: stamps.append((st, len(g)-1))

    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(g["Date"], g["logP"], label="log price")
    for st, en in stamps:
        ax.axvspan(g["Date"].iloc[st], g["Date"].iloc[en], alpha=0.2)
    ax.set_title(f"{symbol} — log price with RADF bubble bands")
    ax.set_xlabel("Date"); ax.set_ylabel("log price")
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(os.path.join(EDA, f"{symbol}_price_bands_radf.png"), dpi=150); plt.close(fig)

for sym in ["SPY","XLF","QQQ"]:
    plot_symbol_price_bands_radf(sym)

# --------------------- 6) Inside vs outside bubble: boxplots (RADF) ---------------------
feat2 = ready.copy()
feat2 = feat2.merge(bubble_tags_radf[["Date","Symbol","is_bubble"]], on=["Date","Symbol"], how="inner")
feat2 = feat2.sort_values(["Symbol","Date"])
for col in ["volZ","mom60","vol60","ret"]:
    feat2[f"{col}_l1"] = feat2.groupby("Symbol")[col].shift(1)
feat2 = feat2.dropna(subset=["volZ_l1","mom60_l1","vol60_l1","ret_l1","is_bubble"])

def boxplot_inside_out(var, title, fn):
    fig, ax = plt.subplots(figsize=(6,4))
    data_in  = feat2.loc[feat2["is_bubble"]==1, var].values
    data_out = feat2.loc[feat2["is_bubble"]==0, var].values
    ax.boxplot([data_out, data_in], labels=["outside","inside"], showfliers=False)
    ax.set_title(title)
    ax.set_ylabel(var)
    fig.tight_layout(); fig.savefig(os.path.join(EDA, fn), dpi=150); plt.close(fig)

boxplot_inside_out("volZ_l1", "Volume Z-score (lag 1) — inside vs outside bubbles (RADF)", "box_volZ_l1_radf.png")
boxplot_inside_out("mom60_l1","Momentum 60d (lag 1) — inside vs outside bubbles (RADF)", "box_mom60_l1_radf.png")
boxplot_inside_out("vol60_l1","Volatility 60d (lag 1) — inside vs outside bubbles (RADF)", "box_vol60_l1_radf.png")
boxplot_inside_out("ret_l1",  "Return (lag 1) — inside vs outside bubbles (RADF)", "box_ret_l1_radf.png")

# --------------------- 7) Feature ↔ bubble correlation (heatmap) ---------------------
corr_df = feat2[["is_bubble","volZ_l1","mom60_l1","vol60_l1","ret_l1"]].copy()
corr = corr_df.corr().values
labels = corr_df.columns.tolist()

fig, ax = plt.subplots(figsize=(5,4))
im = ax.imshow(corr, aspect="auto")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
fig.colorbar(im, ax=ax)
ax.set_title("Correlation matrix (pooled, RADF)")
fig.tight_layout(); fig.savefig(os.path.join(EDA, "corr_heatmap_radf.png"), dpi=150); plt.close(fig)

# --------------------- 8) Reliability curves: bubble rate by feature quantile (RADF) ---------------------
def reliability_curve(var, q=20, fn="rel.png"):
    df = feat2[[var,"is_bubble"]].dropna()
    # quantile bins
    qs = np.linspace(0, 1, q+1)
    edges = df[var].quantile(qs).values
    edges = np.unique(edges)  # collapse duplicates
    # assign bins
    b = np.minimum(np.searchsorted(edges, df[var].values, side="right")-1, len(edges)-2)
    rate = pd.DataFrame({"bin": b, "y": df["is_bubble"].values}).groupby("bin")["y"].mean()
    centers = []
    for i in range(len(edges)-1):
        centers.append(0.5*(edges[i]+edges[i+1]))
    centers = np.array(centers[:len(rate)])
    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(centers, rate.values, marker="o")
    ax.set_title(f"Bubble rate vs {var} (quantile bins, RADF)")
    ax.set_xlabel(var); ax.set_ylabel("share of bubble days")
    fig.tight_layout(); fig.savefig(os.path.join(EDA, fn), dpi=150); plt.close(fig)

reliability_curve("volZ_l1", fn="rel_volZ_l1_radf.png")
reliability_curve("mom60_l1", fn="rel_mom60_l1_radf.png")
reliability_curve("vol60_l1", fn="rel_vol60_l1_radf.png")

# --------------------- 9) Save a compact EDA summary JSON (RADF) ---------------------
eda_summary = {
    "dataset_info": info,
    "paths": {
        "days_per_symbol_full": os.path.join(EDA,"days_per_symbol_full.png"),
        "days_per_symbol_ready": os.path.join(EDA,"days_per_symbol_ready.png"),
        "hist_ret": os.path.join(EDA,"hist_ret.png"),
        "hist_vol60": os.path.join(EDA,"hist_vol60.png"),
        "hist_volZ": os.path.join(EDA,"hist_volZ.png"),
        "hist_mom60": os.path.join(EDA,"hist_mom60.png"),
        "qq_ret": os.path.join(EDA,"qq_ret.png"),
        "ew_index": os.path.join(EDA,"ew_index.png"),
        "breadth_radf": os.path.join(EDA,"bubble_breadth_radf.png"),
        "spy_bands_radf": os.path.join(EDA,"SPY_price_bands_radf.png"),
        "xlf_bands_radf": os.path.join(EDA,"XLF_price_bands_radf.png"),
        "qqq_bands_radf": os.path.join(EDA,"QQQ_price_bands_radf.png"),
        "box_volZ_l1_radf": os.path.join(EDA,"box_volZ_l1_radf.png"),
        "box_mom60_l1_radf": os.path.join(EDA,"box_mom60_l1_radf.png"),
        "box_vol60_l1_radf": os.path.join(EDA,"box_vol60_l1_radf.png"),
        "box_ret_l1_radf": os.path.join(EDA,"box_ret_l1_radf.png"),
        "corr_heatmap_radf": os.path.join(EDA,"corr_heatmap_radf.png"),
        "rel_volZ_l1_radf": os.path.join(EDA,"rel_volZ_l1_radf.png"),
        "rel_mom60_l1_radf": os.path.join(EDA,"rel_mom60_l1_radf.png"),
        "rel_vol60_l1_radf": os.path.join(EDA,"rel_vol60_l1_radf.png")
    }
}
with open(os.path.join(EDA, "eda_summary_radf.json"), "w") as f:
    json.dump(eda_summary, f, indent=2)

print("\n[EDA DONE (RADF)]")
print(json.dumps(eda_summary["dataset_info"], indent=2))
print("\nArtifacts saved in:", os.path.abspath(EDA))

# --------------------- Quick view of pooled results & logit ---------------------
pooled = pd.read_csv(os.path.join(PROC, "tests_pooled_radf.csv"))
print("\nPOOLED (RADF):")
print(pooled[["variable","mean_in","mean_out","cohen_d","p_t","p_u","p_ks"]])

logit_path = os.path.join(PROC, "logit_summary_radf.json")
if os.path.exists(logit_path):
    with open(logit_path) as f:
        logit = json.load(f)
    print("\nLOGIT (RADF) AUC:", logit["auc_holdout"])
    print("Coefficients (std):", dict(zip(logit["features"], [round(c,3) for c in logit["coef"][0]])))
else:
    print("\n[NOTE] logit_summary_radf.json not found (did you set DO_LOGIT=True above?).")
# =========================== END FULL EDA PACK (RADF) ===========================

import pandas as pd
from scipy import stats

# Load your dataset
df = pd.read_csv(".\data_proc\consolidated_bubble_data_with_symbols_and_no_empty_rads.csv")

# Clean data: remove rows with NaN in RADF or Crit95
df = df.dropna(subset=['RADF', 'Crit95'])

# Split the data into inside and outside bubble groups
inside_bubble = df[df['is_bubble'] == 1]
outside_bubble = df[df['is_bubble'] == 0]

# ===========================
# 1) T-test (Welch)
# ===========================
t_stat, p_t = stats.ttest_ind(inside_bubble['RADF'], outside_bubble['RADF'], equal_var=False)
print(f"T-test (Welch): t-statistic={t_stat}, p-value={p_t}")

# ===========================
# 2) ANOVA
# ===========================
f_stat, p_value_anova = stats.f_oneway(inside_bubble['RADF'], outside_bubble['RADF'])
print(f"ANOVA: F-statistic={f_stat}, p-value={p_value_anova}")

# ===========================
# 3) Pearson Correlation
# ===========================
pearson_corr, p_value_pearson = stats.pearsonr(df['RADF'], df['Crit95'])
print(f"Pearson correlation: {pearson_corr}, p-value={p_value_pearson}")

# ===========================
# 4) Chi-Square Test (for categorical variables)
# ===========================
# Create a contingency table for is_bubble vs symbol
contingency_table = pd.crosstab(df['is_bubble'], df['symbol'])

# Perform Chi-Square test
chi2_stat, p_value_chi2, dof, expected = stats.chi2_contingency(contingency_table)
print(f"Chi-Square: chi2_stat={chi2_stat}, p-value={p_value_chi2}, degrees of freedom={dof}")

# ===========================
# 5) Mann-Whitney U Test (non-parametric)
# ===========================
u_stat, p_u = stats.mannwhitneyu(inside_bubble['RADF'], outside_bubble['RADF'], alternative="two-sided")
print(f"Mann-Whitney U test: U-statistic={u_stat}, p-value={p_u}")

# ===========================
# 6) Check for standard deviations (to ensure variability)
# ===========================
print(f"Inside bubble RADF std: {inside_bubble['RADF'].std()}")
print(f"Outside bubble RADF std: {outside_bubble['RADF'].std()}")

# ===========================
# Final Conclusion
# ===========================
if p_t < 0.05:
    print("T-test: Significant difference between bubble and non-bubble RADF.")
else:
    print("T-test: No significant difference between bubble and non-bubble RADF.")

if p_value_anova < 0.05:
    print("ANOVA: Significant difference between bubble and non-bubble RADF.")
else:
    print("ANOVA: No significant difference between bubble and non-bubble RADF.")

if p_value_pearson < 0.05:
    print("Pearson correlation: Significant relationship between RADF and Crit95.")
else:
    print("Pearson correlation: No significant relationship between RADF and Crit95.")

if p_value_chi2 < 0.05:
    print("Chi-Square: There is a significant relationship between bubble status and symbols.")
else:
    print("Chi-Square: No significant relationship between bubble status and symbols.")

if p_u < 0.05:
    print("Mann-Whitney U: Significant difference between bubble and non-bubble RADF.")
else:
    print("Mann-Whitney U: No significant difference between bubble and non-bubble RADF.")

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.metrics import roc_curve, auc
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

# Load dataset
df = pd.read_csv("/home/jaskaran22227/consolidated_bubble_data_with_symbols_and_no_empty_rads.csv")

# Clean data: remove rows with NaN in RADF or Crit95
df = df.dropna(subset=['RADF', 'Crit95'])

# Split the data into inside and outside bubble groups
inside_bubble = df[df['is_bubble'] == 1]
outside_bubble = df[df['is_bubble'] == 0]

# Directory to save plots
PLOTS_DIR = "/home/jaskaran22227/data_proc/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# ===========================
# 1) T-test (Welch)
# ===========================
t_stat, p_t = stats.ttest_ind(inside_bubble['RADF'], outside_bubble['RADF'], equal_var=False)

# Boxplot for RADF inside vs outside bubble
plt.figure(figsize=(8, 6))
sns.boxplot(x="is_bubble", y="RADF", data=df)
plt.title(f"T-test (Welch) - t-statistic={t_stat:.2f}, p-value={p_t:.2e}")
plt.savefig(os.path.join(PLOTS_DIR, "t_test_welch.png"))
plt.close()

# ===========================
# 2) ANOVA
# ===========================
f_stat, p_value_anova = stats.f_oneway(inside_bubble['RADF'], outside_bubble['RADF'])

# Boxplot for ANOVA
plt.figure(figsize=(8, 6))
sns.boxplot(x="is_bubble", y="RADF", data=df)
plt.title(f"ANOVA - F-statistic={f_stat:.2f}, p-value={p_value_anova:.2e}")
plt.savefig(os.path.join(PLOTS_DIR, "anova.png"))
plt.close()

# ===========================
# 3) Pearson Correlation
# ===========================
pearson_corr, p_value_pearson = stats.pearsonr(df['RADF'], df['Crit95'])

# Scatter plot for Pearson correlation
plt.figure(figsize=(8, 6))
sns.scatterplot(x='RADF', y='Crit95', data=df)
plt.title(f"Pearson Correlation: {pearson_corr:.2f}, p-value={p_value_pearson:.2e}")
plt.savefig(os.path.join(PLOTS_DIR, "pearson_correlation.png"))
plt.close()

# ===========================
# 4) Chi-Square Test
# ===========================
contingency_table = pd.crosstab(df['is_bubble'], df['symbol'])
chi2_stat, p_value_chi2, dof, expected = stats.chi2_contingency(contingency_table)

# Heatmap for Chi-Square test
plt.figure(figsize=(12, 8))
sns.heatmap(contingency_table, annot=True, cmap="Blues", fmt="d")
plt.title(f"Chi-Square Test: chi2_stat={chi2_stat:.2f}, p-value={p_value_chi2:.2e}, df={dof}")
plt.savefig(os.path.join(PLOTS_DIR, "chi_square.png"))
plt.close()

# ===========================
# 5) Mann-Whitney U Test
# ===========================
u_stat, p_u = stats.mannwhitneyu(inside_bubble['RADF'], outside_bubble['RADF'], alternative="two-sided")

# Violin plot for Mann-Whitney U Test
plt.figure(figsize=(8, 6))
sns.violinplot(x="is_bubble", y="RADF", data=df)
plt.title(f"Mann-Whitney U Test: U-statistic={u_stat:.2f}, p-value={p_u:.2e}")
plt.savefig(os.path.join(PLOTS_DIR, "mann_whitney_u.png"))
plt.close()

# ===========================
# 6) Effect Size (Cohen's d)
# ===========================
m1, m0 = inside_bubble['RADF'].mean(), outside_bubble['RADF'].mean()
s1, s0 = inside_bubble['RADF'].std(ddof=1), outside_bubble['RADF'].std(ddof=1)
n1, n0 = len(inside_bubble), len(outside_bubble)
sp = np.sqrt(((n1-1)*s1**2 + (n0-1)*s0**2) / (n1 + n0 - 2))
cohen_d = (m1 - m0) / sp

# Bar plot for Effect Size
effect_size_data = pd.DataFrame({
    'Variable': ['RADF'],
    'Effect Size': [cohen_d]
})
plt.figure(figsize=(8, 6))
sns.barplot(x='Variable', y='Effect Size', data=effect_size_data)
plt.title(f"Cohen's d Effect Size: {cohen_d:.2f}")
plt.savefig(os.path.join(PLOTS_DIR, "cohen_d.png"))
plt.close()

# ===========================
# 7) Standard Deviations
# ===========================
std_data = pd.DataFrame({
    'Group': ['Inside Bubble', 'Outside Bubble'],
    'Standard Deviation': [inside_bubble['RADF'].std(), outside_bubble['RADF'].std()]
})

# Bar plot for standard deviations
plt.figure(figsize=(8, 6))
sns.barplot(x='Group', y='Standard Deviation', data=std_data)
plt.title('Standard Deviation of RADF (Inside vs Outside Bubble)')
plt.savefig(os.path.join(PLOTS_DIR, "std_dev.png"))
plt.close()

# ===========================
# 8) Logistic Regression (AUC)
# ===========================
X = df[["volZ_l1", "mom60_l1", "vol60_l1"]].values
y = df["is_bubble"].values.astype(int)

# drop any rows with inf/NaN
mask_good = np.isfinite(X).all(axis=1)
X, y = X[mask_good], y[mask_good]

# Standardize
Xmean, Xstd = X.mean(axis=0), X.std(axis=0)
Xstd[Xstd == 0] = 1.0
Xz = (X - Xmean) / Xstd

X_tr, X_te, y_tr, y_te = train_test_split(Xz, y, test_size=0.33, shuffle=False)
clf = LogisticRegression(max_iter=1000, n_jobs=-1)
clf.fit(X_tr, y_tr)
proba = clf.predict_proba(X_te)[:, 1]
fpr, tpr, thresholds = roc_curve(y_te, proba)
roc_auc = auc(fpr, tpr)

# ROC curve for Logistic Regression
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig(os.path.join(PLOTS_DIR, "roc_curve.png"))
plt.close()

# ===========================
# 9) Conclusion and Summary
# ===========================
summary = {
    "T-test p-value": p_t,
    "ANOVA p-value": p_value_anova,
    "Pearson p-value": p_value_pearson,
    "Chi-Square p-value": p_value_chi2,
    "Mann-Whitney p-value": p_u,
    "Cohen's d": cohen_d,
    "AUC": roc_auc
}
with open(os.path.join(PLOTS_DIR, "summary_report.json"), "w") as f:
    json.dump(summary, f, indent=2)

print("Plots and summary report saved!")

# %%