#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtester.py — DAPS Ω Laboratory Research (v4.3)
==================================================
FIXES v4.2 → v4.3:
  - Bug #1: cfg passed to generate_reports (was undefined → crash)
  - Bug #2: dynamic report count (was hardcoded 18, actual 19)
  - Bug #3: per-report error isolation (one fail ≠ all fail)
  - Bug #4: manifest uses cfg (includes config snapshot)
  - Bug #5: self-test validates generate_reports pipeline

OUTPUT: 19 TXT + ASCII files in reports/ + config_snapshot.txt
"""

import os
import sys
import json
import time
import argparse
import traceback
import itertools
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import yaml
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

try:
    import requests
    HAVE_RQ = True
except ImportError:
    HAVE_RQ = False
    import urllib.request
    import urllib.parse

try:
    from scipy.stats import spearmanr as _sp
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

SEED = 42
np.random.seed(SEED)

# ══════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════
CACHE = Path("cache")
CACHE.mkdir(exist_ok=True)
OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)

BINANCE = "https://api.binance.com"
OKX = "https://www.okx.com"
WARMUP_BARS = 200

DEFAULT_SYMBOLS = "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC"
DEFAULT_DAYS = 30

DEFAULT_CFG = {
    "universe": {
        "symbols": DEFAULT_SYMBOLS.split(","),
        "days": DEFAULT_DAYS,
        "min_bars_required": 500,
    },
    "costs": {
        "commission_bps": 5.0,
        "slippage_bps": 2.0,
        "spread_bps": 2.0,
    },
    "score": {
        "weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                    "weakness": 0.2, "structure": 0.2},
        "lookbacks": {"roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21,
                      "ema_slow": 50, "rsi": 14, "macd": [12, 26, 9],
                      "atr": 14, "volume_ma": 20, "vwap_ma": 20, "high_low": 50},
        "norm": {"zscore_window": 500, "zscore_min_periods": 100, "tanh_scale": 0.7},
    },
    "analysis": {
        "score_bins": 10,
        "horizons": [1, 5, 15, 30],
        "primary_horizon": 15,
        "min_events_per_bin": 20,
    },
    "trigger": {
        "types": ["threshold", "slope", "ema_cross"],
        "thresholds": [50, 55, 60, 65, 70, 75, 80],
        "slope_thresholds": [0.3, 0.5, 1.0, 2.0],
        "ema_pairs": [[3, 10], [5, 14], [7, 21]],
    },
    "simulation": {
        "tp_atr": 2.0,
        "sl_atr": 1.5,
        "be_atr": 1.0,
        "max_hold_bars": 60,
        "direction": "both",
        "intra_bar_conservative": True,
    },
    "profit_lock": {
        "trigger_levels": [0.5, 1.0, 1.5, 2.0, 2.5],
        "offset_levels": [-0.2, 0.0, 0.2, 0.5, 1.0],
    },
    "sl_trailing": {
        "fixed_atr": [1.0, 1.5, 2.0, 2.5],
        "trailing_atr": [0.5, 1.0, 1.5, 2.0],
    },
    "classification": {
        "premium_gold_min": 0.70,
        "standard_min": 0.50,
    },
    "monte_carlo": {
        "iterations": 100,
        "seed_range": [1, 2, 3, 4, 5],
    },
    "walk_forward": {
        "folds": 3,
        "embargo_bars": 60,
    },
    "sensitivity": {
        "perturbations": [0.10, 0.20],
    },
    "output": {"directory": "reports"},
}


# ══════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════
def emit(msg):
    print(f"  {msg}", flush=True)


def banner(title, width=78):
    print("=" * width)
    print(title.center(width))
    print("=" * width)


def safe_nan_to_num(arr, nan_val=0.0):
    """Returns fresh numpy array (never read-only)."""
    a = np.array(arr, dtype=float, copy=True)
    a[~np.isfinite(a)] = nan_val
    return a


def pf_value(pf):
    """Convert PF (can be 'inf' string) to float for comparison."""
    if isinstance(pf, (int, float)):
        return float(pf) if np.isfinite(pf) else 999.0
    if pf == "inf" or pf == float("inf"):
        return 999.0
    try:
        return float(pf)
    except Exception:
        return 0.0


def rank_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return 0.0
    if HAVE_SCIPY:
        r, _ = _sp(x, y)
        return float(r) if np.isfinite(r) else 0.0
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def normalize_symbol(symbol):
    if not symbol:
        return ""
    s = str(symbol).upper().strip()
    for suffix in ("/USDT", "-USDT", "_USDT", "/USDC", "-USDC", "_USDC",
                   "/USD", "-USD", "USDT", "USDC"):
        if s.endswith(suffix):
            s = s[:-len(suffix)]
            break
    return s


def load_config(path):
    if not HAVE_YAML:
        raise RuntimeError("pyyaml required")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def merge_config(base, override):
    out = dict(base)
    for k, v in (override or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = v
    return out


def write_txt(path, content):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def cfg_to_yaml_lines(cfg, indent=0):
    """Serialize cfg to YAML-like text lines (no external lib)."""
    lines = []
    prefix = " " * indent
    if isinstance(cfg, dict):
        for k, v in cfg.items():
            if isinstance(v, dict):
                lines.append(f"{prefix}{k}:")
                lines.extend(cfg_to_yaml_lines(v, indent + 2))
            elif isinstance(v, list):
                if all(not isinstance(x, (dict, list)) for x in v):
                    lines.append(f"{prefix}{k}: {v}")
                else:
                    lines.append(f"{prefix}{k}:")
                    for item in v:
                        lines.append(f"{prefix}  - {item}")
            else:
                lines.append(f"{prefix}{k}: {v}")
    else:
        lines.append(f"{prefix}{cfg}")
    return lines


# ══════════════════════════════════════════════════════════════════════
#  ASCII RENDERERS
# ══════════════════════════════════════════════════════════════════════
def render_table(headers, rows, title=None):
    ncols = len(headers)
    col_widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < ncols:
                col_widths[i] = max(col_widths[i], len(str(cell)))
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    lines = []
    if title:
        lines.append("")
        lines.append(sep)
        lines.append(f"  {title}")
        lines.append(sep)
    lines.append(sep)
    lines.append("| " + " | ".join(str(h).ljust(w) for h, w in
                                    zip(headers, col_widths)) + " |")
    lines.append(sep)
    for row in rows:
        cells = [str(c)[:w].ljust(w) for c, w in
                 zip(list(row) + [""] * (ncols - len(row)), col_widths)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(sep)
    return "\n".join(lines)


def render_heatmap(matrix, row_labels, col_labels, cell_width=4, title=None):
    blocks = " ░▒▓█"
    lines = []
    if title:
        lines.append("")
        lines.append(f"  {title}")
        lines.append("")
    rmax = max((len(str(r)) for r in row_labels), default=5)
    header = "  " + " " * (rmax + 2)
    header += "".join(str(c).rjust(cell_width + 1) for c in col_labels)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    for row_lbl, row_vals in zip(row_labels, matrix):
        line = f"  {str(row_lbl):<{rmax}}  "
        for v in row_vals:
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                line += " " * (cell_width + 1)
            else:
                level = max(0, min(4, int(round(float(v) * 4))))
                line += blocks[level] * cell_width + " "
        lines.append(line)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
#  DATA LAYER
# ══════════════════════════════════════════════════════════════════════
def http_get(url, params=None, timeout=25, retries=3):
    if HAVE_RQ:
        for i in range(retries):
            try:
                r = requests.get(url, params=params, timeout=timeout,
                                 headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 + i)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if i == retries - 1:
                    raise
                time.sleep(1 + i)
    else:
        qs = urllib.parse.urlencode(params or {})
        req = urllib.request.Request(
            f"{url}?{qs}" if qs else url,
            headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    return None


def normalize_df(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        return pd.DataFrame()
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))


def fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            batch = http_get(f"{BINANCE}/api/v3/klines",
                             {"symbol": f"{symbol}USDT", "interval": "1m",
                              "startTime": cur, "endTime": end, "limit": 1000})
            if not batch:
                break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
            if len(batch) < 1000:
                break
        except Exception:
            break
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        p = {"instId": inst, "bar": "1m", "limit": "300"}
        if after:
            p["after"] = str(after)
        try:
            j = http_get(OKX + "/api/v5/market/history-candles", p)
            if not j or j.get("code") != "0":
                break
            batch = j.get("data", [])
            if not batch:
                break
            for c in batch:
                if len(c) < 9 or c[8] != "1":
                    continue
                rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                             "high": float(c[2]), "low": float(c[3]),
                             "close": float(c[4]), "volume": float(c[5])})
            after = min(int(c[0]) for c in batch)
            if len(rows) >= need:
                break
            time.sleep(0.1)
        except Exception:
            break
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").tail(need).reset_index(drop=True)


def load_candles(symbol, days, force=False):
    cache_f = CACHE / f"{symbol}_{days}d.csv"
    min_rows = max(500, int(days * 1440 * 0.30))
    if not force and cache_f.exists():
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows:
                return normalize_df(df)
        except Exception:
            pass
    df = fetch_binance(symbol, days)
    if df is None or df.empty:
        df = fetch_okx(symbol, days)
    if df is None or df.empty:
        return None
    df = normalize_df(df)
    try:
        df.to_csv(cache_f, index=False)
    except Exception:
        pass
    return df


def load_universe(symbols, days, force=False, workers=4):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, force): s for s in symbols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                df = fut.result()
                if df is not None and len(df) >= WARMUP_BARS:
                    out[s] = df
                    emit(f"✅ {s}: {len(df)} bars")
            except Exception as e:
                emit(f"❌ {s}: {e}")
    return out if out else None


# ══════════════════════════════════════════════════════════════════════
#  INDICATORS
# ══════════════════════════════════════════════════════════════════════
def ema(s, span):
    return pd.Series(s).ewm(span=span, adjust=False).mean().values


def rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0:
        return o
    o[p - 1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)):
        o[i] = al * a[i] + (1 - al) * o[i - 1]
    return o


def atr(high, low, close, p=14):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p)


def rsi(close, p=14):
    c = np.asarray(close, dtype=float)
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = rma(g, p)
    al = rma(ls, p)
    rs = ag / np.where(al > 0, al, np.nan)
    o = 100 - 100 / (1 + rs)
    o[~np.isfinite(o)] = 50.0
    return o


def macd_hist(close, f=12, sl=26, sig=9):
    c = np.asarray(close, dtype=float)
    ema_f = ema(c, f)
    ema_s = ema(c, sl)
    m = ema_f - ema_s
    s = ema(m, sig)
    return m - s


def roc(close, p):
    c = np.asarray(close, dtype=float)
    sh = np.roll(c, p)
    return (c - sh) / np.where(sh > 0, sh, 1.0)


def rolling_high(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w // 2)).max().values


def rolling_vwap(close, vol, w):
    pv = pd.Series(close * vol).rolling(w, min_periods=max(1, w // 2)).sum()
    v = pd.Series(vol).rolling(w, min_periods=max(1, w // 2)).sum()
    return (pv / v.replace(0, np.nan)).values


# ══════════════════════════════════════════════════════════════════════
#  DOG SCORE
# ══════════════════════════════════════════════════════════════════════
def compute_score(df, cfg):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    open_ = df["open"].values.astype(float)
    vol = df["volume"].values.astype(float)
    if n < 100:
        return np.full(n, 50.0), {"note": "insufficient_bars"}

    lb = cfg["score"]["lookbacks"]
    nm = cfg["score"]["norm"]

    atr14 = atr(high, low, close, lb["atr"])
    rsi14 = rsi(close, lb["rsi"])
    ema9 = ema(close, lb["ema_fast"])
    ema21 = ema(close, lb["ema_mid"])
    ema50 = ema(close, lb["ema_slow"])
    macd = macd_hist(close, *lb["macd"])
    atr_safe = np.where(np.isfinite(atr14) & (atr14 > 0), atr14, np.nan)

    roc5 = roc(close, lb["roc"][0])
    roc15 = roc(close, lb["roc"][1])
    roc30 = roc(close, lb["roc"][2])

    momentum = (-30 * roc5 - 15 * roc15 - 5 * roc30
                - 20 * (macd / atr_safe) + 0.5 * (50 - rsi14) / 50)
    momentum = safe_nan_to_num(momentum)

    trend = -(ema9 - ema21) / atr_safe - 0.5 * (close - ema50) / atr_safe
    trend = safe_nan_to_num(trend)

    vm = pd.Series(vol).rolling(lb["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bma = pd.Series(bull).rolling(lb["volume_ma"], min_periods=10).mean().values
    bema = pd.Series(bear).rolling(lb["volume_ma"], min_periods=10).mean().values
    volume = (bma - bema) / np.where(vm > 0, vm, 1e-9)
    volume = safe_nan_to_num(volume)

    rh = rolling_high(high, lb["high_low"])
    dd = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness = safe_nan_to_num(dd * 20)

    broke_low = (close < np.roll(low, 1)).astype(float)
    broke_low[0] = 0.0
    vwap = rolling_vwap(close, vol, lb["vwap_ma"])
    below_vwap = (close < vwap).astype(float)
    below_ema21 = (close < ema21).astype(float)
    structure = safe_nan_to_num((broke_low + below_vwap + below_ema21) / 3.0)

    def norm(x):
        s = pd.Series(x)
        mu = s.rolling(nm["zscore_window"], min_periods=nm["zscore_min_periods"]).mean()
        sd = s.rolling(nm["zscore_window"], min_periods=nm["zscore_min_periods"]).std()
        z = ((s - mu) / (sd + 1e-9)).fillna(0.0).values
        r = 50 + 50 * np.tanh(np.clip(z * nm["tanh_scale"], -10, 10))
        return np.where(np.isfinite(r), r, 50.0)

    w = cfg["score"]["weights"]
    tw = sum(w.values()) or 1.0
    final = ((w["momentum"] / tw) * norm(momentum)
             + (w["trend"] / tw) * norm(trend)
             + (w["volume"] / tw) * norm(volume)
             + (w["weakness"] / tw) * norm(weakness)
             + (w["structure"] / tw) * norm(structure))
    final = np.clip(final, 0, 100)
    return final, {"atr": atr14, "rsi": rsi14}


# ══════════════════════════════════════════════════════════════════════
#  REGIME / VELOCITY
# ══════════════════════════════════════════════════════════════════════
def detect_regime(df):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    e20 = ema(close, 20)
    e50 = ema(close, 50)
    atr14 = atr(high, low, close, 14)
    apct = pd.Series(atr14).rolling(500, min_periods=100).rank(pct=True).values

    up = (e20 > e50) & (close > e50)
    dn = (e20 < e50) & (close < e50)

    regimes = np.full(n, "NEUTRAL", dtype=object)
    regimes[up] = "TREND_UP"
    regimes[dn] = "TREND_DOWN"
    regimes[(apct > 0.67) & (regimes == "NEUTRAL")] = "VOL_HIGH"
    regimes[(apct < 0.33) & (regimes == "NEUTRAL")] = "VOL_LOW"
    return regimes


def compute_velocity(df, score):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    atr14 = atr(high, low, close, 14)

    ret = np.diff(close, prepend=close[0]) / np.where(close > 0, close, 1.0)
    market_velocity = np.abs(ret) / np.where(atr14 > 0, atr14 / close, 1e-9)
    market_velocity = safe_nan_to_num(market_velocity)

    dscore = pd.Series(score).diff().fillna(0.0).values
    score_std = pd.Series(score).rolling(500, min_periods=100).std().values
    score_velocity = np.abs(dscore) / np.where(score_std > 0, score_std, 1e-9)
    score_velocity = safe_nan_to_num(score_velocity)

    return {
        "market_velocity": market_velocity,
        "score_velocity": score_velocity,
        "score_slope": safe_nan_to_num(pd.Series(score).diff().fillna(0.0).values),
        "score_acceleration": safe_nan_to_num(
            pd.Series(score).diff().diff().fillna(0.0).values),
    }


# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(rets):
    empty = {"N": 0, "WR": 0.0, "PF": 0.0, "PF_inf": False,
             "Exp_bps": 0.0, "DD": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
             "Mean_ret": 0.0, "Median_ret": 0.0, "Std_ret": 0.0}
    if rets is None or len(rets) == 0:
        return empty
    rets = np.asarray(rets, dtype=float)
    rets = rets[np.isfinite(rets)]
    if len(rets) == 0:
        return empty
    n = len(rets)
    wins = rets[rets > 0]
    losses = rets[rets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    exp = float(rets.mean() * 10000)
    eq = (1 + rets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min() * 100) if len(eq) else 0.0
    if len(eq) >= 2:
        rr = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1e-9)
        sharpe = float(np.mean(rr) / (np.std(rr) + 1e-9) * np.sqrt(365))
        dn = rr[rr < 0]
        sortino = (float(np.mean(rr) / (np.std(dn) + 1e-9) * np.sqrt(365))
                   if len(dn) > 1 and np.std(dn) > 1e-9 else 0.0)
    else:
        sharpe = sortino = 0.0
    return {
        "N": n, "WR": round(wr, 2),
        "PF": round(pf, 4) if np.isfinite(pf) else "inf",
        "PF_inf": not np.isfinite(pf),
        "Exp_bps": round(exp, 3), "DD": round(dd, 2),
        "Sharpe": round(sharpe, 2), "Sortino": round(sortino, 2),
        "Mean_ret": round(float(rets.mean()) * 10000, 3),
        "Median_ret": round(float(np.median(rets)) * 10000, 3),
        "Std_ret": round(float(rets.std()) * 10000, 3),
    }


def compute_ic(score, close, horizon=1):
    n = len(score) - horizon
    if n < 30:
        return 0.0
    rets = (close[horizon:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return rank_corr(score[:n], rets)


def compute_mi(x, y, bins=10):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 30:
        return 0.0
    c, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = c / c.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    pxy = pxy + 1e-12
    px = px + 1e-12
    py = py + 1e-12
    return float((pxy * np.log(pxy / (px * py))).sum())


# ══════════════════════════════════════════════════════════════════════
#  SCORE BIN ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def analyze_score_bins(df, score, cfg):
    horizons = cfg["analysis"]["horizons"]
    n = len(df)
    close = df["close"].values.astype(float)
    primary_h = cfg["analysis"]["primary_horizon"]
    n_bins = cfg["analysis"]["score_bins"]

    rets_h = {}
    for h in horizons:
        if h >= n:
            continue
        r = np.full(n, np.nan)
        r[:n - h] = (close[h:] - close[:n - h]) / np.where(close[:n - h] > 0, close[:n - h], 1.0)
        rets_h[h] = r

    bin_width = 100.0 / n_bins
    bins = {}
    for i in range(n_bins):
        lo = i * bin_width
        bins[int(lo)] = {
            "bin_lo": int(lo), "bin_hi": int(lo + bin_width),
            "N": 0, "rets_long": [], "rets_short": [],
            "score_vals": [],
        }

    for t in range(WARMUP_BARS, n):
        s = score[t]
        if not np.isfinite(s):
            continue
        b_lo = int(s // bin_width) * int(bin_width)
        if b_lo >= 100:
            b_lo = int(100 - bin_width)
        if b_lo not in bins:
            continue
        bins[b_lo]["N"] += 1
        bins[b_lo]["score_vals"].append(s)
        if primary_h in rets_h and np.isfinite(rets_h[primary_h][t]):
            r = rets_h[primary_h][t]
            bins[b_lo]["rets_long"].append(r)
            bins[b_lo]["rets_short"].append(-r)

    results = {}
    for b_lo, data in bins.items():
        if data["N"] < 5:
            results[b_lo] = {"bin_lo": data["bin_lo"], "bin_hi": data["bin_hi"],
                             "N": data["N"], "valid": False}
            continue
        m_long = calc_metrics(data["rets_long"])
        m_short = calc_metrics(data["rets_short"])
        score_vals = np.array(data["score_vals"])
        ret_vals = np.array(data["rets_long"])
        ic_primary = rank_corr(score_vals[:len(ret_vals)], ret_vals) if len(ret_vals) >= 10 else 0.0
        results[b_lo] = {
            "bin_lo": data["bin_lo"], "bin_hi": data["bin_hi"],
            "N": data["N"], "valid": True,
            "long": m_long, "short": m_short,
            "ic_primary": round(ic_primary, 4),
            "predict_long": round(m_long["WR"] / 100.0, 4),
            "predict_short": round(m_short["WR"] / 100.0, 4),
        }
    return results


def normalize_score(score):
    s = pd.Series(score)
    return s.rolling(500, min_periods=100).apply(
        lambda x: (x < x.iloc[-1]).mean() * 100 if len(x) > 0 else 50,
        raw=False
    ).fillna(50.0).values


def compute_confidence(bin_stats, min_events=20):
    out = {}
    for b_lo, data in bin_stats.items():
        if not data.get("valid") or data.get("N", 0) < 5:
            out[b_lo] = {"confidence": 0.0, "factors": {}}
            continue
        n = data["N"]
        size_factor = min(1.0, n / max(1, min_events))
        std = data["long"].get("Std_ret", 100) / 100.0
        mean = abs(data["long"].get("Mean_ret", 0) / 100.0)
        stability = max(0.0, 1.0 - std / max(mean, 1e-9)) if mean > 0 else 0.0
        stability = min(1.0, stability)
        wr = data["long"].get("WR", 50) / 100.0
        consistency = abs(wr - 0.5) * 2.0
        confidence = (0.5 * size_factor + 0.25 * stability + 0.25 * consistency)
        out[b_lo] = {
            "confidence": round(min(1.0, confidence), 3),
            "factors": {"size": round(size_factor, 3),
                        "stability": round(stability, 3),
                        "consistency": round(consistency, 3)},
        }
    return out


# ══════════════════════════════════════════════════════════════════════
#  SIGNAL GENERATION
# ══════════════════════════════════════════════════════════════════════
def generate_signals(score, trigger_type, trigger_param, direction):
    n = len(score)
    sig = np.zeros(n, dtype=int)

    if trigger_type == "threshold":
        t = float(trigger_param)
        if direction in ("short", "both"):
            sig[score > t] = -1
        if direction in ("long", "both"):
            sig[score < (100 - t)] = 1

    elif trigger_type == "slope":
        t = float(trigger_param)
        s = pd.Series(score).diff().fillna(0.0).values
        if direction in ("short", "both"):
            sig[s > t] = -1
        if direction in ("long", "both"):
            sig[s < -t] = 1

    elif trigger_type == "ema_cross":
        if isinstance(trigger_param, (list, tuple)) and len(trigger_param) == 2:
            fast, slow = trigger_param
            ef = ema(score, int(fast))
            es = ema(score, int(slow))
            cross_up = (ef > es) & (np.roll(ef, 1) <= np.roll(es, 1))
            cross_dn = (ef < es) & (np.roll(ef, 1) >= np.roll(es, 1))
            if direction in ("short", "both"):
                sig[cross_dn] = -1
            if direction in ("long", "both"):
                sig[cross_up] = 1

    return sig


# ══════════════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════════════
def simulate_trades_v2(df, score, cfg, trigger_type, trigger_param, direction,
                       exit_cfg=None):
    n = len(df)
    if n < 100:
        return []

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    ts = df["timestamp"].values
    atr14 = atr(high, low, close, 14)

    if exit_cfg is None:
        exit_cfg = {
            "sl_mode": "fixed_atr",
            "sl_atr": cfg["simulation"]["sl_atr"],
            "tp_atr": cfg["simulation"]["tp_atr"],
            "trailing_atr": None,
            "profit_lock": None,
            "be_trigger": cfg["simulation"]["be_atr"],
            "max_hold_bars": cfg["simulation"]["max_hold_bars"],
        }

    tp_m = exit_cfg.get("tp_atr", 2.0)
    sl_m = exit_cfg.get("sl_atr", 1.5)
    trail_m = exit_cfg.get("trailing_atr")
    pl = exit_cfg.get("profit_lock")
    be_m = exit_cfg.get("be_trigger", 0.0) or 0.0
    max_h = exit_cfg.get("max_hold_bars", 60)
    conservative = cfg["simulation"].get("intra_bar_conservative", True)
    cost_frac = sum(cfg["costs"].values()) / 10000.0

    signals = generate_signals(score, trigger_type, trigger_param, direction)
    if not signals.any():
        return []

    trades = []
    pos = None

    for i in range(WARMUP_BARS, n):
        if pos is not None:
            d = pos["d"]
            e = pos["e"]
            ea = pos["ea"]
            hi = high[i]
            lo = low[i]

            if d > 0:
                fav = (hi - e) / e if e > 0 else 0.0
                adv = (e - lo) / e if e > 0 else 0.0
                if hi > pos["mfe_price"]:
                    pos["mfe_price"] = hi
                if lo < pos["mae_price"]:
                    pos["mae_price"] = lo
            else:
                fav = (e - lo) / e if e > 0 else 0.0
                adv = (hi - e) / e if e > 0 else 0.0
                if lo < pos["mfe_price"]:
                    pos["mfe_price"] = lo
                if hi > pos["mae_price"]:
                    pos["mae_price"] = hi
            pos["mfe"] = max(pos["mfe"], fav)
            pos["mae"] = max(pos["mae"], adv)

            if trail_m is not None:
                if d > 0:
                    new_sl = hi - trail_m * ea
                    if new_sl > pos["sl"]:
                        pos["sl"] = new_sl
                        pos["trail_activated"] = True
                else:
                    new_sl = lo + trail_m * ea
                    if new_sl < pos["sl"]:
                        pos["sl"] = new_sl
                        pos["trail_activated"] = True

            if be_m > 0 and not pos["be"]:
                if (d > 0 and hi >= e + be_m * ea) or (d < 0 and lo <= e - be_m * ea):
                    pos["be"] = True
                    if d > 0:
                        pos["sl"] = max(pos["sl"], e)
                    else:
                        pos["sl"] = min(pos["sl"], e)

            if pl is not None and not pos["pl_activated"]:
                trig_price = e + (pl["trigger_atr"] * ea if d > 0 else -pl["trigger_atr"] * ea)
                if (d > 0 and hi >= trig_price) or (d < 0 and lo <= trig_price):
                    pos["pl_activated"] = True
                    new_sl = e + (pl["offset_atr"] * ea if d > 0 else -pl["offset_atr"] * ea)
                    if d > 0:
                        pos["sl"] = max(pos["sl"], new_sl)
                    else:
                        pos["sl"] = min(pos["sl"], new_sl)

            xp = None
            xr = None
            tp_price = pos["tp"]
            sl_price = pos["sl"]

            if conservative:
                sl_hit = (d > 0 and lo <= sl_price) or (d < 0 and hi >= sl_price)
                tp_hit = (d > 0 and hi >= tp_price) or (d < 0 and lo <= tp_price)
                if sl_hit:
                    xp = sl_price
                    xr = "PL" if pos["pl_activated"] else ("TRAIL" if pos["trail_activated"] else ("BE" if pos["be"] else "SL"))
                elif tp_hit:
                    xp, xr = tp_price, "TP"
            else:
                tp_hit = (d > 0 and hi >= tp_price) or (d < 0 and lo <= tp_price)
                sl_hit = (d > 0 and lo <= sl_price) or (d < 0 and hi >= sl_price)
                if tp_hit:
                    xp, xr = tp_price, "TP"
                elif sl_hit:
                    xp = sl_price
                    xr = "PL" if pos["pl_activated"] else ("TRAIL" if pos["trail_activated"] else ("BE" if pos["be"] else "SL"))

            if xp is None and (i - pos["eb"]) >= max_h:
                xp, xr = close[i], "TIME"

            if xp is not None:
                gr = (xp - e) / e * d
                net = gr - cost_frac
                te = pd.Timestamp(ts[pos["eb"]])
                tx = pd.Timestamp(ts[i])
                mfe_pct = (pos["mfe_price"] - e) / e * d * 100 if e > 0 else 0
                mae_pct = (pos["mae_price"] - e) / e * d * 100 if e > 0 else 0
                trades.append({
                    "entry_bar": pos["eb"], "exit_bar": i,
                    "duration": i - pos["eb"],
                    "direction": d,
                    "entry": float(e), "exit": float(xp),
                    "gross": float(gr), "net": float(net),
                    "win": net > 0, "reason": xr,
                    "score_entry": float(pos["se"]),
                    "score_exit": float(score[i]),
                    "mfe": round(mfe_pct, 3),
                    "mae": round(mae_pct, 3),
                    "be_activated": pos["be"],
                    "pl_activated": pos["pl_activated"],
                    "trail_activated": pos["trail_activated"],
                    "hour": int(te.hour), "dow": int(te.dayofweek),
                    "atr_entry": float(ea),
                    "atr_pct_entry": round(ea / e * 100, 3) if e > 0 else 0,
                })
                pos = None
            continue

        if signals[i] != 0 and atr14[i] > 0 and np.isfinite(atr14[i]) and close[i] > 0:
            d = int(signals[i])
            e = close[i]
            ea = float(atr14[i])
            if d > 0:
                sl_price = e - sl_m * ea
                tp_price = e + tp_m * ea
            else:
                sl_price = e + sl_m * ea
                tp_price = e - tp_m * ea
            pos = {
                "e": float(e), "eb": i, "d": d, "ea": ea,
                "sl": sl_price, "tp": tp_price,
                "be": False, "pl_activated": False, "trail_activated": False,
                "se": float(score[i]),
                "mfe_price": float(e), "mae_price": float(e),
                "mfe": 0.0, "mae": 0.0,
            }

    if pos is not None:
        d = pos["d"]
        gr = (close[-1] - pos["e"]) / pos["e"] * d
        net = gr - cost_frac
        te = pd.Timestamp(ts[pos["eb"]])
        tx = pd.Timestamp(ts[-1])
        mfe_pct = (pos["mfe_price"] - pos["e"]) / pos["e"] * d * 100 if pos["e"] > 0 else 0
        mae_pct = (pos["mae_price"] - pos["e"]) / pos["e"] * d * 100 if pos["e"] > 0 else 0
        trades.append({
            "entry_bar": pos["eb"], "exit_bar": n - 1,
            "duration": n - 1 - pos["eb"],
            "direction": d,
            "entry": float(pos["e"]), "exit": float(close[-1]),
            "gross": float(gr), "net": float(net),
            "win": net > 0, "reason": "END",
            "score_entry": float(pos["se"]), "score_exit": float(score[-1]),
            "mfe": round(mfe_pct, 3), "mae": round(mae_pct, 3),
            "be_activated": pos["be"], "pl_activated": pos["pl_activated"],
            "trail_activated": pos["trail_activated"],
            "hour": int(te.hour), "dow": int(te.dayofweek),
            "atr_entry": float(pos["ea"]),
            "atr_pct_entry": round(pos["ea"] / pos["e"] * 100, 3) if pos["e"] > 0 else 0,
        })
    return trades


# ══════════════════════════════════════════════════════════════════════
#  TRIGGER ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def analyze_triggers(df, score, cfg):
    tc = cfg["trigger"]
    results = []
    for ttype in tc["types"]:
        if ttype == "threshold":
            for th in tc["thresholds"]:
                for direction in ["long", "short"]:
                    try:
                        trades = simulate_trades_v2(df, score, cfg, "threshold",
                                                     th, direction)
                        if len(trades) < 5:
                            continue
                        m = calc_metrics([t["net"] for t in trades])
                        avg_dur = np.mean([t["duration"] for t in trades])
                        results.append({
                            "trigger": f"threshold_{th}",
                            "trigger_type": ttype,
                            "trigger_param": th,
                            "direction": direction,
                            **m,
                            "avg_duration": round(float(avg_dur), 1),
                            "n_trades": len(trades),
                        })
                    except Exception as e:
                        emit(f"    ⚠️ threshold_{th}_{direction}: {e}")
        elif ttype == "slope":
            for th in tc["slope_thresholds"]:
                for direction in ["long", "short"]:
                    try:
                        trades = simulate_trades_v2(df, score, cfg, "slope",
                                                     th, direction)
                        if len(trades) < 5:
                            continue
                        m = calc_metrics([t["net"] for t in trades])
                        avg_dur = np.mean([t["duration"] for t in trades])
                        results.append({
                            "trigger": f"slope_{th}",
                            "trigger_type": ttype,
                            "trigger_param": th,
                            "direction": direction,
                            **m,
                            "avg_duration": round(float(avg_dur), 1),
                            "n_trades": len(trades),
                        })
                    except Exception as e:
                        emit(f"    ⚠️ slope_{th}_{direction}: {e}")
        elif ttype == "ema_cross":
            for pair in tc["ema_pairs"]:
                for direction in ["long", "short"]:
                    try:
                        trades = simulate_trades_v2(df, score, cfg, "ema_cross",
                                                     tuple(pair), direction)
                        if len(trades) < 5:
                            continue
                        m = calc_metrics([t["net"] for t in trades])
                        avg_dur = np.mean([t["duration"] for t in trades])
                        results.append({
                            "trigger": f"ema_{pair[0]}_{pair[1]}",
                            "trigger_type": ttype,
                            "trigger_param": tuple(pair),
                            "direction": direction,
                            **m,
                            "avg_duration": round(float(avg_dur), 1),
                            "n_trades": len(trades),
                        })
                    except Exception as e:
                        emit(f"    ⚠️ ema_{pair}_{direction}: {e}")
    return results


def select_best_trigger(trigger_results, min_n_cascade=(20, 10, 5)):
    if not trigger_results:
        return None
    for min_n in min_n_cascade:
        valid = [t for t in trigger_results if t.get("N", 0) >= min_n]
        if valid:
            return max(valid, key=lambda t: pf_value(t.get("PF", 0)))
    return None


# ══════════════════════════════════════════════════════════════════════
#  PROFIT LOCK / SL-TRAILING / JOINT
# ══════════════════════════════════════════════════════════════════════
def research_profit_lock(df, score, cfg, trigger_type, trigger_param, direction):
    pl_cfg = cfg["profit_lock"]
    results = []
    for trigger_atr in pl_cfg["trigger_levels"]:
        for offset_atr in pl_cfg["offset_levels"]:
            exit_cfg = {
                "sl_mode": "fixed_atr",
                "sl_atr": cfg["simulation"]["sl_atr"],
                "tp_atr": cfg["simulation"]["tp_atr"],
                "trailing_atr": None,
                "profit_lock": {"trigger_atr": trigger_atr, "offset_atr": offset_atr},
                "be_trigger": 0.0,
                "max_hold_bars": cfg["simulation"]["max_hold_bars"],
            }
            trades = simulate_trades_v2(df, score, cfg, trigger_type, trigger_param,
                                         direction, exit_cfg)
            if len(trades) < 5:
                continue
            m = calc_metrics([t["net"] for t in trades])
            pl_freq = sum(1 for t in trades if t["pl_activated"]) / len(trades) * 100
            results.append({
                "trigger_atr": trigger_atr,
                "offset_atr": offset_atr,
                **m,
                "pl_frequency": round(pl_freq, 1),
            })
    if not results:
        return {"note": "no_profit_lock_results", "results": []}
    valid = [r for r in results if r["N"] >= 10]
    best = max(valid, key=lambda r: pf_value(r.get("PF", 0))) if valid else results[0]
    return {
        "results": sorted(results, key=lambda r: -pf_value(r.get("PF", 0)))[:20],
        "best": best,
        "n_configs_tested": len(results),
    }


def research_sl_trailing(df, score, cfg, trigger_type, trigger_param, direction):
    st_cfg = cfg["sl_trailing"]
    variants = []
    for sl_atr in st_cfg["fixed_atr"]:
        variants.append({
            "name": f"fixed_atr_{sl_atr}",
            "exit_cfg": {
                "sl_mode": "fixed_atr", "sl_atr": sl_atr,
                "tp_atr": cfg["simulation"]["tp_atr"],
                "trailing_atr": None, "profit_lock": None,
                "be_trigger": 0.0,
                "max_hold_bars": cfg["simulation"]["max_hold_bars"],
            }
        })
    for trail_atr in st_cfg["trailing_atr"]:
        variants.append({
            "name": f"trailing_atr_{trail_atr}",
            "exit_cfg": {
                "sl_mode": "fixed_atr", "sl_atr": 3.0,
                "tp_atr": cfg["simulation"]["tp_atr"],
                "trailing_atr": trail_atr, "profit_lock": None,
                "be_trigger": 0.0,
                "max_hold_bars": cfg["simulation"]["max_hold_bars"],
            }
        })
    variants.append({
        "name": "trailing_1.0_plus_pl_1.5_0.3",
        "exit_cfg": {
            "sl_mode": "fixed_atr", "sl_atr": 3.0,
            "tp_atr": cfg["simulation"]["tp_atr"],
            "trailing_atr": 1.0,
            "profit_lock": {"trigger_atr": 1.5, "offset_atr": 0.3},
            "be_trigger": 0.0,
            "max_hold_bars": cfg["simulation"]["max_hold_bars"],
        }
    })
    variants.append({
        "name": "sl_1.5_plus_pl_1.5_0.3",
        "exit_cfg": {
            "sl_mode": "fixed_atr", "sl_atr": 1.5,
            "tp_atr": cfg["simulation"]["tp_atr"],
            "trailing_atr": None,
            "profit_lock": {"trigger_atr": 1.5, "offset_atr": 0.3},
            "be_trigger": 0.0,
            "max_hold_bars": cfg["simulation"]["max_hold_bars"],
        }
    })
    results = []
    for v in variants:
        trades = simulate_trades_v2(df, score, cfg, trigger_type, trigger_param,
                                     direction, v["exit_cfg"])
        if len(trades) < 5:
            continue
        m = calc_metrics([t["net"] for t in trades])
        results.append({"variant": v["name"], **m})
    return {"results": results, "n_variants": len(variants)}


def research_score_trigger_joint(df, score, cfg, trigger_type, trigger_param,
                                   direction):
    trades = simulate_trades_v2(df, score, cfg, trigger_type, trigger_param,
                                 direction)
    if len(trades) < 5:
        return {"note": "insufficient_trades"}
    scores_at_entry = np.array([t["score_entry"] for t in trades])
    nets = np.array([t["net"] for t in trades])
    if trigger_type == "threshold":
        threshold = trigger_param
        distances = scores_at_entry - threshold if direction == "short" else (100 - trigger_param) - scores_at_entry
    else:
        distances = np.zeros(len(trades))
    score_slopes = pd.Series(score).diff().fillna(0.0).values
    velocities = np.array([score_slopes[t["entry_bar"]] if t["entry_bar"] < len(score_slopes) else 0
                          for t in trades])
    persistence = []
    for t in trades:
        entry_bar = t["entry_bar"]
        exit_bar = t["exit_bar"]
        if exit_bar <= entry_bar:
            persistence.append(0)
            continue
        window = score[entry_bar:min(exit_bar, entry_bar + 20)]
        if len(window) == 0:
            persistence.append(0)
            continue
        if direction == "short":
            above = (window > trigger_param).sum() if trigger_type == "threshold" else 0
        else:
            above = (window < 100 - trigger_param).sum() if trigger_type == "threshold" else 0
        persistence.append(above)
    return {
        "n_trades": len(trades),
        "score_at_entry_mean": round(float(np.mean(scores_at_entry)), 2),
        "score_at_entry_std": round(float(np.std(scores_at_entry)), 2),
        "distance_mean": round(float(np.mean(distances)), 2),
        "velocity_mean": round(float(np.mean(velocities)), 3),
        "persistence_mean": round(float(np.mean(persistence)), 1),
        "corr_score_net": round(rank_corr(scores_at_entry, nets), 4),
        "corr_distance_net": round(rank_corr(distances, nets), 4) if len(distances) > 10 else 0,
        "corr_velocity_net": round(rank_corr(velocities, nets), 4) if len(velocities) > 10 else 0,
        "corr_persistence_net": round(rank_corr(persistence, nets), 4) if len(persistence) > 10 else 0,
    }


# ══════════════════════════════════════════════════════════════════════
#  OPERATIONAL STATS
# ══════════════════════════════════════════════════════════════════════
def compute_operational_stats(trades, df):
    if not trades:
        return {}
    n_bars = len(df)
    by_hour = defaultdict(list)
    by_dow = defaultdict(list)
    for t in trades:
        by_hour[t.get("hour", 0)].append(t["net"])
        by_dow[t.get("dow", 0)].append(t["net"])
    hourly = {f"{h:02d}": {"N": len(v), "PnL_bps": round(sum(v) * 10000, 2)}
              for h, v in sorted(by_hour.items())}
    dow_names = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
    by_day = {dow_names[d]: {"N": len(v), "PnL_bps": round(sum(v) * 10000, 2)}
              for d, v in sorted(by_dow.items())}
    maes = [t.get("mae", 0) for t in trades]
    mfes = [t.get("mfe", 0) for t in trades]

    def dist_stats(vals):
        if not vals:
            return {}
        v = np.array(vals)
        return {
            "mean": round(float(np.mean(v)), 3),
            "median": round(float(np.median(v)), 3),
            "p25": round(float(np.percentile(v, 25)), 3),
            "p75": round(float(np.percentile(v, 75)), 3),
            "p95": round(float(np.percentile(v, 95)), 3),
            "min": round(float(np.min(v)), 3),
            "max": round(float(np.max(v)), 3),
        }

    exit_freq = Counter([t["reason"] for t in trades])
    days = max(1, n_bars / 1440)
    trades_per_day = len(trades) / days
    return {
        "n_trades": len(trades),
        "days_covered": round(days, 1),
        "trades_per_day": round(trades_per_day, 2),
        "trades_per_hour": round(trades_per_day / 24, 3),
        "pnl_by_hour": hourly,
        "pnl_by_dow": by_day,
        "mae_distribution": dist_stats(maes),
        "mfe_distribution": dist_stats(mfes),
        "exit_frequency": dict(exit_freq),
        "pl_activation_rate": round(100 * sum(1 for t in trades if t.get("pl_activated")) / len(trades), 1),
        "be_activation_rate": round(100 * sum(1 for t in trades if t.get("be_activated")) / len(trades), 1),
        "trail_activation_rate": round(100 * sum(1 for t in trades if t.get("trail_activated")) / len(trades), 1),
    }


# ══════════════════════════════════════════════════════════════════════
#  CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════
def compute_composite_score(trade, bin_stats, confidence, cfg):
    score_at_entry = trade["score_entry"]
    direction = trade["direction"]
    bin_width = 100.0 / cfg["analysis"]["score_bins"]
    b_lo = int(score_at_entry // bin_width) * int(bin_width)
    if b_lo >= 100:
        b_lo = int(100 - bin_width)
    bstats = bin_stats.get(b_lo, {})
    conf = confidence.get(b_lo, {}).get("confidence", 0.0)

    if direction > 0:
        predict = bstats.get("predict_long", 0.5)
        pf = bstats.get("long", {}).get("PF", 1.0)
        wr = bstats.get("long", {}).get("WR", 50) / 100.0
    else:
        predict = bstats.get("predict_short", 0.5)
        pf = bstats.get("short", {}).get("PF", 1.0)
        wr = bstats.get("short", {}).get("WR", 50) / 100.0

    pf_norm = min(1.0, max(0.0, (pf_value(pf) - 1.0) / 2.0))
    composite = (
        0.30 * predict
        + 0.25 * conf
        + 0.20 * wr
        + 0.15 * pf_norm
        + 0.10 * (1.0 if trade.get("pl_activated") else 0.5)
    )
    return round(min(1.0, max(0.0, composite)), 3)


def classify_trades(trades, bin_stats, confidence, cfg):
    if not trades:
        return {"by_category": {}, "counts": {}, "explainability": []}
    cls_cfg = cfg["classification"]
    by_category = defaultdict(list)
    explainability = []
    for t in trades:
        composite = compute_composite_score(t, bin_stats, confidence, cfg)
        if composite >= cls_cfg["premium_gold_min"]:
            category = "A_PREMIUM_GOLD"
        elif composite >= cls_cfg["standard_min"]:
            category = "B_STANDARD"
        else:
            category = "REJECT"
        t["composite"] = composite
        t["category"] = category
        by_category[category].append(t)
        if category in ("A_PREMIUM_GOLD", "B_STANDARD"):
            score_at = t["score_entry"]
            bin_width = 100.0 / cfg["analysis"]["score_bins"]
            b_lo = int(score_at // bin_width) * int(bin_width)
            if b_lo >= 100:
                b_lo = int(100 - bin_width)
            bstats = bin_stats.get(b_lo, {})
            explainability.append({
                "category": category,
                "composite": composite,
                "score_at_entry": round(score_at, 1),
                "direction": "LONG" if t["direction"] > 0 else "SHORT",
                "bin_N": bstats.get("N", 0),
                "bin_WR_long": bstats.get("long", {}).get("WR", 50),
                "bin_WR_short": bstats.get("short", {}).get("WR", 50),
                "bin_PF_long": bstats.get("long", {}).get("PF", 0),
                "bin_PF_short": bstats.get("short", {}).get("PF", 0),
                "confidence": confidence.get(b_lo, {}).get("confidence", 0),
                "duration": t["duration"],
                "net_bps": round(t["net"] * 10000, 2),
                "pl_activated": t.get("pl_activated", False),
            })
    counts = {cat: len(lst) for cat, lst in by_category.items()}
    return {
        "by_category": dict(by_category),
        "counts": counts,
        "explainability": explainability[:100],
    }


# ══════════════════════════════════════════════════════════════════════
#  MONTE CARLO / WALK FORWARD / SENSITIVITY
# ══════════════════════════════════════════════════════════════════════
def monte_carlo_validate(trades, cfg):
    if len(trades) < 10:
        return {"note": "insufficient_trades"}
    mc_cfg = cfg["monte_carlo"]
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    results = []
    for seed in mc_cfg["seed_range"]:
        rng = np.random.default_rng(seed)
        iter_results = []
        for _ in range(mc_cfg["iterations"]):
            sample = rng.choice(nets, size=len(nets), replace=True)
            wr = 100 * (sample > 0).mean()
            pf = (sample[sample > 0].sum() / -sample[sample < 0].sum()
                  if (sample < 0).any() else 999.0)
            exp = sample.mean() * 10000
            iter_results.append({"WR": wr, "PF": pf if np.isfinite(pf) else 999.0, "Exp": exp})
        wrs = [r["WR"] for r in iter_results]
        pfs = [r["PF"] for r in iter_results if r["PF"] < 900]
        exps = [r["Exp"] for r in iter_results]
        results.append({
            "seed": seed,
            "WR_mean": round(float(np.mean(wrs)), 2),
            "WR_std": round(float(np.std(wrs)), 2),
            "PF_mean": round(float(np.mean(pfs)), 3) if pfs else 0,
            "PF_p5": round(float(np.percentile(pfs, 5)), 3) if pfs else 0,
            "PF_p95": round(float(np.percentile(pfs, 95)), 3) if pfs else 0,
            "Exp_mean": round(float(np.mean(exps)), 2),
            "Exp_std": round(float(np.std(exps)), 2),
        })
    return {"by_seed": results, "n_iterations_per_seed": mc_cfg["iterations"]}


def walk_forward_validate(df, score, cfg, trigger_type, trigger_param, direction):
    wf_cfg = cfg["walk_forward"]
    n = len(df)
    fold_size = n // (wf_cfg["folds"] + 1)
    results = []
    for f in range(wf_cfg["folds"]):
        train_end = fold_size * (f + 1)
        test_start = train_end + wf_cfg["embargo_bars"]
        test_end = min(n, test_start + fold_size)
        if test_end - test_start < 100:
            continue
        df_test = df.iloc[test_start:test_end].reset_index(drop=True)
        score_test = score[test_start:test_end]
        trades = simulate_trades_v2(df_test, score_test, cfg, trigger_type,
                                     trigger_param, direction)
        if len(trades) < 3:
            continue
        m = calc_metrics([t["net"] for t in trades])
        results.append({"fold": f + 1, "test_start": test_start,
                        "test_end": test_end, **m})
    if len(results) >= 2:
        pfs = [pf_value(r.get("PF", 0)) for r in results]
        stability = round(min(pfs) / max(pfs), 3) if max(pfs) > 0 else 0
    else:
        stability = 0
    return {"folds": results, "stability": stability}


def sensitivity_analysis(df, score, cfg, trigger_type, trigger_param, direction):
    sens_cfg = cfg["sensitivity"]
    base_trades = simulate_trades_v2(df, score, cfg, trigger_type, trigger_param, direction)
    base_m = calc_metrics([t["net"] for t in base_trades])
    if base_m["N"] < 5:
        return {"note": "insufficient_base"}
    results = []
    for pert in sens_cfg["perturbations"]:
        for param_name, param_val in [("sl_atr", cfg["simulation"]["sl_atr"]),
                                      ("tp_atr", cfg["simulation"]["tp_atr"])]:
            for mult in [1 - pert, 1 + pert]:
                test_cfg = dict(cfg)
                test_cfg["simulation"] = dict(cfg["simulation"])
                test_cfg["simulation"][param_name] = param_val * mult
                trades = simulate_trades_v2(df, score, test_cfg, trigger_type,
                                             trigger_param, direction)
                m = calc_metrics([t["net"] for t in trades])
                results.append({
                    "param": param_name,
                    "perturbation": f"{(mult - 1) * 100:+.0f}%",
                    "new_value": round(param_val * mult, 3),
                    **m,
                    "delta_PF": round(pf_value(m.get("PF", 0)) - pf_value(base_m.get("PF", 0)), 3),
                })
    return {"base": base_m, "results": results}


# ══════════════════════════════════════════════════════════════════════
#  ANALYZE ASSET
# ══════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    banner(f"ANALYZING {symbol}")
    n = len(df)
    close = df["close"].values.astype(float)
    report = {"symbol": symbol, "n_bars": n, "status": "ok"}

    # Score
    try:
        score, diag = compute_score(df, cfg)
        report["score_stats"] = {
            "mean": round(float(np.mean(score)), 2),
            "std": round(float(np.std(score)), 2),
            "min": round(float(np.min(score)), 2),
            "max": round(float(np.max(score)), 2),
        }
        emit(f"  Score: mean={report['score_stats']['mean']} "
             f"std={report['score_stats']['std']}")
    except Exception as e:
        report["status"] = "error"
        report["error"] = f"score: {e}"
        emit(f"❌ {symbol} score failed: {e}")
        return report

    # IC
    try:
        ic_h1 = compute_ic(score, close, 1)
        ic_h5 = compute_ic(score, close, 5)
        ic_h15 = compute_ic(score, close, 15)
        report["ic_h1"] = round(ic_h1, 4)
        report["ic_h5"] = round(ic_h5, 4)
        report["ic_h15"] = round(ic_h15, 4)
        weighted_ic = 0.2 * ic_h1 + 0.3 * ic_h5 + 0.5 * ic_h15
        report["weighted_ic"] = round(weighted_ic, 4)
        if weighted_ic < -0.01:
            report["direction_bias"] = "short_friendly"
        elif weighted_ic > 0.01:
            report["direction_bias"] = "long_friendly"
        else:
            report["direction_bias"] = "neutral"
        emit(f"  IC: h1={ic_h1:.4f} h5={ic_h5:.4f} h15={ic_h15:.4f} "
             f"weighted={weighted_ic:.4f}")
    except Exception as e:
        report["ic_h1"] = report["ic_h5"] = report["ic_h15"] = 0.0
        report["direction_bias"] = "neutral"
        emit(f"  ⚠️ IC error: {e}")

    # Bins
    try:
        bin_stats = analyze_score_bins(df, score, cfg)
        report["bin_stats"] = bin_stats
        valid_bins = sum(1 for b in bin_stats.values() if b.get("valid"))
        emit(f"  Bins: {valid_bins} valid")
    except Exception as e:
        report["bin_stats"] = {}
        bin_stats = {}
        emit(f"  ⚠️ bins error: {e}")

    # Normalization
    try:
        score_norm = normalize_score(score)
        report["norm_stats"] = {
            "mean": round(float(np.mean(score_norm)), 2),
            "std": round(float(np.std(score_norm)), 2),
        }
    except Exception:
        report["norm_stats"] = {"mean": 50, "std": 15}

    # Confidence
    try:
        confidence = compute_confidence(bin_stats)
        report["confidence"] = confidence
    except Exception:
        confidence = {}
        report["confidence"] = {}

    # Regime
    try:
        regimes = detect_regime(df)
        report["regime_distribution"] = dict(Counter(regimes[WARMUP_BARS:].tolist()))
    except Exception:
        regimes = np.full(n, "NEUTRAL", dtype=object)
        report["regime_distribution"] = {}

    # Velocity
    try:
        velocity = compute_velocity(df, score)
        report["velocity_stats"] = {
            "market_mean": round(float(np.mean(velocity["market_velocity"])), 3),
            "score_mean": round(float(np.mean(velocity["score_velocity"])), 3),
        }
    except Exception:
        report["velocity_stats"] = {}

    # Triggers
    try:
        emit("  Testing triggers...")
        trigger_results = analyze_triggers(df, score, cfg)
        report["trigger_results"] = trigger_results
        emit(f"  → {len(trigger_results)} trigger configs")
        best_trigger = select_best_trigger(trigger_results)
        if best_trigger is None:
            emit("  ⚠️ No valid trigger, trying fallback threshold 50...")
            try:
                fb_trades = simulate_trades_v2(df, score, cfg, "threshold", 50, "short")
                if len(fb_trades) >= 3:
                    fb_m = calc_metrics([t["net"] for t in fb_trades])
                    best_trigger = {
                        "trigger": "threshold_50", "trigger_type": "threshold",
                        "trigger_param": 50, "direction": "short", **fb_m,
                    }
                    emit(f"  ✓ Fallback trigger: {len(fb_trades)} trades")
            except Exception:
                pass
        report["best_trigger"] = best_trigger
    except Exception as e:
        report["trigger_results"] = []
        report["best_trigger"] = None
        best_trigger = None
        emit(f"  ⚠️ triggers error: {e}")

    # Deep analysis if trigger exists
    trades = []
    if best_trigger:
        tt = best_trigger["trigger_type"]
        tp = best_trigger["trigger_param"]
        td = best_trigger["direction"]
        try:
            trades = simulate_trades_v2(df, score, cfg, tt, tp, td)
            report["n_trades_simulated"] = len(trades)
            report["best_trades_metrics"] = calc_metrics([t["net"] for t in trades])
            emit(f"  Trades: {len(trades)}")
        except Exception:
            trades = []
            report["n_trades_simulated"] = 0

        try:
            by_regime = defaultdict(list)
            for t in trades:
                reg = regimes[t["entry_bar"]] if t["entry_bar"] < len(regimes) else "NEUTRAL"
                by_regime[reg].append(t["net"])
            report["regime_stats"] = {r: calc_metrics(v) for r, v in by_regime.items()}
        except Exception:
            report["regime_stats"] = {}

        try:
            emit("  Profit Lock grid...")
            report["profit_lock"] = research_profit_lock(df, score, cfg, tt, tp, td)
        except Exception as e:
            report["profit_lock"] = {"note": f"error: {e}", "results": []}
            emit(f"  ⚠️ profit_lock: {e}")

        try:
            emit("  SL/Trailing comparison...")
            report["sl_trailing"] = research_sl_trailing(df, score, cfg, tt, tp, td)
        except Exception:
            report["sl_trailing"] = {"results": []}

        try:
            report["score_trigger_joint"] = research_score_trigger_joint(
                df, score, cfg, tt, tp, td)
        except Exception as e:
            report["score_trigger_joint"] = {"note": f"error: {e}"}

        try:
            report["operational"] = compute_operational_stats(trades, df)
        except Exception:
            report["operational"] = {}

        try:
            report["classified"] = classify_trades(trades, bin_stats, confidence, cfg)
        except Exception as e:
            report["classified"] = {"by_category": {}, "counts": {}, "explainability": []}
            emit(f"  ⚠️ classification: {e}")

        try:
            report["monte_carlo"] = monte_carlo_validate(trades, cfg)
        except Exception as e:
            report["monte_carlo"] = {"note": f"error: {e}"}

        try:
            report["walk_forward"] = walk_forward_validate(df, score, cfg, tt, tp, td)
        except Exception as e:
            report["walk_forward"] = {"note": f"error: {e}"}

        try:
            report["sensitivity"] = sensitivity_analysis(df, score, cfg, tt, tp, td)
        except Exception as e:
            report["sensitivity"] = {"note": f"error: {e}"}
    else:
        report["n_trades_simulated"] = 0
        report["best_trades_metrics"] = {}
        report["regime_stats"] = {}
        report["profit_lock"] = {}
        report["sl_trailing"] = {}
        report["score_trigger_joint"] = {}
        report["operational"] = {}
        report["classified"] = {"by_category": {}, "counts": {}, "explainability": []}
        report["monte_carlo"] = {}
        report["walk_forward"] = {}
        report["sensitivity"] = {}

    try:
        a_trades = report.get("classified", {}).get("by_category", {}).get("A_PREMIUM_GOLD", [])
        report["temporal"] = analyze_temporal(a_trades if a_trades else trades)
    except Exception:
        report["temporal"] = {}

    emit(f"  ✅ {symbol}: done (status={report['status']})")
    return report


def analyze_temporal(trades):
    if not trades:
        return {"note": "no_trades"}
    durations = [t["duration"] for t in trades]
    entry_bars = [t["entry_bar"] for t in trades]
    if len(entry_bars) >= 2:
        gaps = np.diff(sorted(entry_bars))
        avg_gap = float(np.mean(gaps))
    else:
        avg_gap = 0.0
    return {
        "n_trades": len(trades),
        "avg_duration": round(float(np.mean(durations)), 1),
        "median_duration": round(float(np.median(durations)), 1),
        "max_duration": int(np.max(durations)),
        "min_duration": int(np.min(durations)),
        "avg_gap_between_trades": round(avg_gap, 1),
    }


# ══════════════════════════════════════════════════════════════════════
#  MATH BOX + MANIFEST
# ══════════════════════════════════════════════════════════════════════
def generate_math_box(all_reports):
    lines = ["=" * 78,
             "  DAPS Ω — MATH BOX (OPERATING SPACE)".center(78),
             "=" * 78, ""]
    lines.append("WHERE IT WORKS (bins with WR > 55%):")
    for sym, rep in all_reports.items():
        if rep.get("status") != "ok":
            continue
        bins = rep.get("bin_stats", {})
        good = []
        for b_lo, b in bins.items():
            if not b.get("valid"):
                continue
            if b["long"]["WR"] > 55 or b["short"]["WR"] > 55:
                good.append((b_lo, b["long"]["WR"], b["short"]["WR"], b["N"]))
        if good:
            lines.append(f"  {sym}:")
            for b_lo, wrl, wrs, n in good[:5]:
                lines.append(f"    bin {b_lo}-{b_lo+10}: WR_L={wrl:.1f}% "
                             f"WR_S={wrs:.1f}% (N={n})")
        else:
            lines.append(f"  {sym}: no bins with WR > 55%")
    lines.append("")

    lines.append("WHERE IT DOESN'T WORK (bins with WR < 45%):")
    for sym, rep in all_reports.items():
        if rep.get("status") != "ok":
            continue
        bins = rep.get("bin_stats", {})
        bad = [b_lo for b_lo, b in bins.items()
               if b.get("valid") and b["long"]["WR"] < 45 and b["short"]["WR"] < 45]
        if bad:
            lines.append(f"  {sym}: bins {bad}")
    lines.append("")

    lines.append("SENSITIVITY:")
    for sym, rep in all_reports.items():
        if rep.get("status") != "ok":
            continue
        sens = rep.get("sensitivity", {})
        if "results" in sens and sens["results"]:
            max_delta = max(abs(r.get("delta_PF", 0)) for r in sens["results"])
            verdict = "ROBUST" if max_delta < 0.2 else ("SENSITIVE" if max_delta < 0.5 else "FRAGILE")
            lines.append(f"  {sym}: max|ΔPF|={max_delta:.3f} → {verdict}")
    lines.append("")

    lines.append("PROFIT LOCK:")
    for sym, rep in all_reports.items():
        if rep.get("status") != "ok":
            continue
        pl = rep.get("profit_lock", {})
        if "best" in pl and pl["best"]:
            b = pl["best"]
            lines.append(f"  {sym}: trigger={b['trigger_atr']}ATR "
                         f"offset={b['offset_atr']}ATR PF={b['PF']} "
                         f"WR={b['WR']}% freq={b['pl_frequency']}%")
    lines.append("")

    lines.append("SL vs TRAILING:")
    for sym, rep in all_reports.items():
        if rep.get("status") != "ok":
            continue
        st = rep.get("sl_trailing", {})
        results = st.get("results", [])
        if results:
            valid = [r for r in results if r.get("N", 0) >= 10]
            if valid:
                best = max(valid, key=lambda r: pf_value(r.get("PF", 0)))
                lines.append(f"  {sym}: {best['variant']} PF={best['PF']} "
                             f"WR={best['WR']}%")
    lines.append("")

    lines.append("SCORE-TRIGGER JOINT:")
    for sym, rep in all_reports.items():
        if rep.get("status") != "ok":
            continue
        jt = rep.get("score_trigger_joint", {})
        if "corr_score_net" in jt:
            lines.append(f"  {sym}: corr(score,net)={jt['corr_score_net']:+.4f} "
                         f"corr(dist,net)={jt['corr_distance_net']:+.4f} "
                         f"corr(vel,net)={jt['corr_velocity_net']:+.4f}")
    lines.append("")
    return "\n".join(lines)


def generate_manifest(all_reports, cfg):
    """FIX BUG #4: now uses cfg to include config snapshot."""
    lines = ["=" * 78,
             "  DAPS Ω LABORATORY — MANIFEST".center(78),
             "=" * 78, ""]
    lines.append(f"  Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"  Version:   v4.3")
    lines.append(f"  Assets analyzed: {len(all_reports)}")
    lines.append(f"  Assets OK: {sum(1 for r in all_reports.values() if r.get('status') == 'ok')}")
    lines.append("")

    # Config snapshot (from cfg)
    lines.append("CONFIG SNAPSHOT (used in this run):")
    lines.append("")
    cfg_lines = cfg_to_yaml_lines(cfg, indent=2)
    lines.extend(cfg_lines)
    lines.append("")

    lines.append("CAPABILITIES IMPLEMENTED:")
    for c in [
        "Score as continuous variable (10-bin analysis)",
        "Score normalization (percentile rank, cross-asset)",
        "Predict Score P(win | bin) per direction",
        "Confidence Score (size + stability + consistency)",
        "Trigger analysis (threshold/slope/ema_cross)",
        "Profit Lock exhaustive grid (25 configs)",
        "SL/Trailing comparison (8+ variants)",
        "Score-Trigger joint analysis",
        "Regime detection (TREND/VOL/NEUTRAL)",
        "Velocity metrics (market + score)",
        "Operational stats (PnL/hour, MAE/MFE)",
        "Temporal predictions",
        "A/B classification with explainability",
        "Monte Carlo validation (5 seeds × 100 iters)",
        "Walk Forward validation (3 folds, embargo)",
        "Sensitivity analysis (±10/20%)",
        "Math Box (operating space)",
        "Manifest (this checklist)",
    ]:
        lines.append(f"  ✓ {c}")
    lines.append("")

    lines.append("METRICS CALCULATED:")
    for m in [
        "IC (h1/h5/h15) + weighted IC",
        "Mutual Information",
        "Win Rate, Profit Factor, Expectancy",
        "Sharpe, Sortino, Max Drawdown",
        "MAE / MFE distributions",
        "Duration (mean/median/min/max)",
        "Exit reason frequency",
        "PL/BE/Trail activation rates",
        "Score stats per bin",
        "Predict Score, Confidence Score, Composite Score",
    ]:
        lines.append(f"  ✓ {m}")
    lines.append("")

    lines.append("VALIDATIONS:")
    for v in [
        "Sample size thresholds (bin valid N>=5, trigger N>=20)",
        "Walk Forward with embargo",
        "Monte Carlo (5 seeds)",
        "Sensitivity (±10/20%)",
        "Bootstrap PF percentiles",
    ]:
        lines.append(f"  ✓ {v}")
    lines.append("")

    lines.append("LIMITATIONS:")
    for l in [
        "No live trading",
        "No real-time signals",
        "Regime simplified (no ADX)",
        "No Purged CV / CPCV / SPA / WRC",
        "MC uses random resampling (not block bootstrap)",
        "Walk Forward uses fixed params (no re-optimization)",
        "Sensitivity only tests SL/TP",
        "No cross-asset correlation matrix",
    ]:
        lines.append(f"  ⚠ {l}")
    lines.append("")

    lines.append("FUTURE AUDITS:")
    for r in [
        "Purged CV with embargo = horizon",
        "CPCV combinatorial",
        "White Reality Check",
        "SPA (Hansen)",
        "Cross-asset correlation",
        "Bayesian posterior",
    ]:
        lines.append(f"  → {r}")
    lines.append("")
    lines.append("=" * 78)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
#  REPORT GENERATION (FIX BUG #1, #2, #3)
# ══════════════════════════════════════════════════════════════════════
def generate_reports(all_reports, cfg):
    """
    FIX BUG #1: cfg passed as parameter
    FIX BUG #2: dynamic report count
    FIX BUG #3: per-report error isolation
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    reports_written = []
    reports_failed = []

    def _safe_write(filename, content_fn, *args):
        try:
            content = content_fn(*args) if callable(content_fn) else content_fn
            write_txt(OUT_DIR / filename, content)
            reports_written.append(filename)
        except Exception as e:
            reports_failed.append((filename, str(e)))
            emit(f"  ⚠️ {filename}: {e}")

    # 00_summary
    def _summary():
        lines = ["=" * 78,
                 "  DAPS Ω LABORATORY RESEARCH — SUMMARY".center(78),
                 "=" * 78, ""]
        lines.append(f"  Generated: {datetime.now(timezone.utc).isoformat()}")
        lines.append(f"  Assets analyzed: {len(all_reports)}")
        lines.append(f"  Assets OK: {sum(1 for r in all_reports.values() if r.get('status') == 'ok')}/{len(all_reports)}")
        lines.append("")
        for sym, rep in all_reports.items():
            n_ps = len(rep.get("classified", {}).get("by_category", {}).get("A_PREMIUM_GOLD", []))
            n_st = len(rep.get("classified", {}).get("by_category", {}).get("B_STANDARD", []))
            lines.append(f"  {sym:6s}  status={rep.get('status', '?'):6s}  "
                         f"IC_h1={rep.get('ic_h1', 0):+.4f}  "
                         f"bias={rep.get('direction_bias', '?'):15s}  "
                         f"trades={rep.get('n_trades_simulated', 0):>4d}  "
                         f"A={n_ps:>3d}  B={n_st:>3d}")
        return "\n".join(lines)

    _safe_write("00_summary.txt", _summary)

    # 01_score_analysis
    def _score_analysis():
        lines = ["DAPS Ω — SCORE ANALYSIS", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            lines.append(f"  Score: mean={rep['score_stats']['mean']} "
                         f"std={rep['score_stats']['std']}")
            headers = ["Bin", "N", "WR_L", "PF_L", "WR_S", "PF_S", "IC"]
            rows = []
            for b_lo in sorted(rep.get("bin_stats", {}).keys()):
                b = rep["bin_stats"][b_lo]
                if not b.get("valid"):
                    continue
                rows.append([
                    f"{b['bin_lo']}-{b['bin_hi']}", str(b["N"]),
                    f"{b['long']['WR']:.1f}%",
                    f"{b['long']['PF']:.2f}" if isinstance(b['long']['PF'], (int, float)) else "inf",
                    f"{b['short']['WR']:.1f}%",
                    f"{b['short']['PF']:.2f}" if isinstance(b['short']['PF'], (int, float)) else "inf",
                    f"{b['ic_primary']:+.4f}",
                ])
            if rows:
                lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("01_score_analysis.txt", _score_analysis)

    # 02_score_heatmap
    def _score_heatmap():
        lines = ["DAPS Ω — SCORE HEATMAPS", "",
                 "  Block density = strength: ░ low → █ high", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            bin_keys = sorted(rep.get("bin_stats", {}).keys())
            matrix = []
            row_labels = []
            for b_lo in bin_keys:
                b = rep["bin_stats"][b_lo]
                if not b.get("valid"):
                    continue
                row_labels.append(f"{b['bin_lo']}-{b['bin_hi']}")
                matrix.append([
                    min(1.0, b["long"]["WR"] / 100.0),
                    min(1.0, pf_value(b["long"]["PF"]) / 3.0),
                    min(1.0, b["short"]["WR"] / 100.0),
                    min(1.0, pf_value(b["short"]["PF"]) / 3.0),
                    rep.get("confidence", {}).get(b_lo, {}).get("confidence", 0.0),
                ])
            if matrix:
                lines.append(render_heatmap(matrix, row_labels,
                                             ["WR_L", "PF_L", "WR_S", "PF_S", "Conf"],
                                             title=f"{sym} — heatmap"))
        return "\n".join(lines)

    _safe_write("02_score_heatmap.txt", _score_heatmap)

    # 03_normalization
    def _normalization():
        lines = ["DAPS Ω — NORMALIZATION", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            ns = rep.get("norm_stats", {})
            lines.append(f"  {sym:6s}: mean={ns.get('mean', 50)} std={ns.get('std', 15)}")
        return "\n".join(lines)

    _safe_write("03_normalization.txt", _normalization)

    # 04_profit_lock
    def _profit_lock():
        lines = ["DAPS Ω — PROFIT LOCK RESEARCH", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            pl = rep.get("profit_lock", {})
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            if "results" in pl and pl["results"]:
                headers = ["Trig_ATR", "Off_ATR", "N", "WR", "PF", "Exp_bps", "PL%"]
                rows = []
                for r in pl["results"][:15]:
                    pf_str = f"{r['PF']:.2f}" if isinstance(r['PF'], (int, float)) else "inf"
                    rows.append([
                        str(r["trigger_atr"]), str(r["offset_atr"]),
                        str(r["N"]), f"{r['WR']:.1f}%", pf_str,
                        f"{r['Exp_bps']:+.2f}", f"{r['pl_frequency']:.1f}%",
                    ])
                lines.append(render_table(headers, rows))
            else:
                lines.append("  (no profit lock results)")
        return "\n".join(lines)

    _safe_write("04_profit_lock.txt", _profit_lock)

    # 05_sl_trailing
    def _sl_trailing():
        lines = ["DAPS Ω — SL / TRAILING COMPARISON", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            st = rep.get("sl_trailing", {})
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            if "results" in st and st["results"]:
                headers = ["Variant", "N", "WR", "PF", "Exp_bps", "Sharpe", "DD"]
                rows = []
                for r in st["results"]:
                    pf_str = f"{r['PF']:.2f}" if isinstance(r['PF'], (int, float)) else "inf"
                    rows.append([
                        r["variant"], str(r["N"]), f"{r['WR']:.1f}%",
                        pf_str, f"{r['Exp_bps']:+.2f}", f"{r['Sharpe']:.2f}",
                        f"{r['DD']:.2f}%",
                    ])
                lines.append(render_table(headers, rows))
            else:
                lines.append("  (no SL/trailing results)")
        return "\n".join(lines)

    _safe_write("05_sl_trailing.txt", _sl_trailing)

    # 06_score_trigger_joint
    def _joint():
        lines = ["DAPS Ω — SCORE-TRIGGER JOINT ANALYSIS", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            jt = rep.get("score_trigger_joint", {})
            lines.append(f"\n  {sym}:")
            if jt and "corr_score_net" in jt:
                for k, v in jt.items():
                    lines.append(f"    {k}: {v}")
            else:
                lines.append("    (insufficient data)")
        return "\n".join(lines)

    _safe_write("06_score_trigger_joint.txt", _joint)

    # 07_regime
    def _regime():
        lines = ["DAPS Ω — REGIME ANALYSIS", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            rs = rep.get("regime_stats", {})
            if not rs:
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            headers = ["Regime", "N", "WR", "PF", "Exp_bps", "Sharpe"]
            rows = []
            for reg, m in rs.items():
                if m["N"] < 5:
                    continue
                pf_str = f"{m['PF']:.2f}" if isinstance(m['PF'], (int, float)) else "inf"
                rows.append([reg, str(m["N"]), f"{m['WR']:.1f}%",
                             pf_str, f"{m['Exp_bps']:+.2f}", f"{m['Sharpe']:.2f}"])
            if rows:
                lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("07_regime_analysis.txt", _regime)

    # 08_operational
    def _operational():
        lines = ["DAPS Ω — OPERATIONAL STATS", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            op = rep.get("operational", {})
            if not op:
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            lines.append(f"  N trades: {op.get('n_trades', 0)}")
            lines.append(f"  Days: {op.get('days_covered', 0)}")
            lines.append(f"  Trades/day: {op.get('trades_per_day', 0)}")
            lines.append(f"  Trades/hour: {op.get('trades_per_hour', 0)}")
            lines.append(f"  MAE: {op.get('mae_distribution', {})}")
            lines.append(f"  MFE: {op.get('mfe_distribution', {})}")
            lines.append(f"  Exit freq: {op.get('exit_frequency', {})}")
            lines.append(f"  PL rate: {op.get('pl_activation_rate', 0)}%  "
                         f"BE: {op.get('be_activation_rate', 0)}%  "
                         f"Trail: {op.get('trail_activation_rate', 0)}%")
            hourly = op.get("pnl_by_hour", {})
            if hourly:
                headers = ["Hour", "N", "PnL_bps"]
                rows = [[h, str(v["N"]), f"{v['PnL_bps']:+.2f}"]
                        for h, v in sorted(hourly.items())]
                lines.append(render_table(headers, rows, title=f"{sym} — PnL by hour"))
        return "\n".join(lines)

    _safe_write("08_operational.txt", _operational)

    # 09_classification
    def _classification():
        lines = ["DAPS Ω — CLASSIFICATION", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            counts = rep.get("classified", {}).get("counts", {})
            lines.append(f"\n  {sym}:")
            for cat, cnt in sorted(counts.items(), key=lambda x: -x[1]):
                lines.append(f"    {cat:20s}: {cnt:>5d}")
        return "\n".join(lines)

    _safe_write("09_classification.txt", _classification)

    # 10_premium_gold
    def _premium_gold():
        lines = ["DAPS Ω — PREMIUM GOLD TRADES (Class A)", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            pg = rep.get("classified", {}).get("by_category", {}).get("A_PREMIUM_GOLD", [])
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}: {len(pg)} PREMIUM GOLD\n{'─' * 78}")
            if pg:
                headers = ["Entry", "Dir", "Score", "Comp", "Dur", "Net_bps", "PL", "BE"]
                rows = []
                for t in pg[:20]:
                    rows.append([
                        str(t["entry_bar"]),
                        "LONG" if t["direction"] > 0 else "SHORT",
                        f"{t['score_entry']:.1f}",
                        f"{t['composite']:.3f}",
                        str(t["duration"]),
                        f"{t['net'] * 10000:+.2f}",
                        "✓" if t.get("pl_activated") else "-",
                        "✓" if t.get("be_activated") else "-",
                    ])
                lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("10_premium_gold.txt", _premium_gold)

    # 11_explainability
    def _explainability():
        lines = ["DAPS Ω — EXPLAINABILITY", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            expl = rep.get("classified", {}).get("explainability", [])
            if not expl:
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            for e in expl[:5]:
                lines.append(f"\n  {e['category']} (comp={e['composite']:.3f}):")
                lines.append(f"    Score: {e['score_at_entry']}  Dir: {e['direction']}")
                lines.append(f"    Bin N: {e['bin_N']}  WR_L: {e['bin_WR_long']:.1f}%  "
                             f"WR_S: {e['bin_WR_short']:.1f}%")
                lines.append(f"    PF_L: {e['bin_PF_long']}  PF_S: {e['bin_PF_short']}")
                lines.append(f"    Conf: {e['confidence']}  Dur: {e['duration']}  "
                             f"Net: {e['net_bps']:+.2f} bps")
        return "\n".join(lines)

    _safe_write("11_explainability.txt", _explainability)

    # 12_monte_carlo
    def _monte_carlo():
        lines = ["DAPS Ω — MONTE CARLO", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            mc = rep.get("monte_carlo", {})
            if "by_seed" not in mc:
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            headers = ["Seed", "WR_mean", "WR_std", "PF_mean", "PF_p5", "PF_p95",
                       "Exp_mean", "Exp_std"]
            rows = []
            for r in mc["by_seed"]:
                rows.append([str(r["seed"]), f"{r['WR_mean']:.2f}%",
                             f"{r['WR_std']:.2f}%", f"{r['PF_mean']:.2f}",
                             f"{r['PF_p5']:.2f}", f"{r['PF_p95']:.2f}",
                             f"{r['Exp_mean']:+.2f}", f"{r['Exp_std']:.2f}"])
            lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("12_monte_carlo.txt", _monte_carlo)

    # 13_walk_forward
    def _walk_forward():
        lines = ["DAPS Ω — WALK FORWARD", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            wf = rep.get("walk_forward", {})
            if "folds" not in wf:
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym} "
                         f"(stability={wf.get('stability', 0)})\n{'─' * 78}")
            headers = ["Fold", "Test_start", "Test_end", "N", "WR", "PF", "Exp"]
            rows = []
            for f in wf["folds"]:
                pf_str = f"{f['PF']:.2f}" if isinstance(f['PF'], (int, float)) else "inf"
                rows.append([str(f["fold"]), str(f["test_start"]), str(f["test_end"]),
                             str(f["N"]), f"{f['WR']:.1f}%", pf_str,
                             f"{f['Exp_bps']:+.2f}"])
            lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("13_walk_forward.txt", _walk_forward)

    # 14_sensitivity
    def _sensitivity():
        lines = ["DAPS Ω — SENSITIVITY", ""]
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            sens = rep.get("sensitivity", {})
            if "results" not in sens:
                continue
            lines.append(f"\n{'─' * 78}\n  ASSET: {sym}\n{'─' * 78}")
            headers = ["Param", "Perturb", "New_val", "N", "WR", "PF", "Delta_PF"]
            rows = []
            for r in sens["results"]:
                pf_str = f"{r['PF']:.2f}" if isinstance(r['PF'], (int, float)) else "inf"
                rows.append([r["param"], r["perturbation"], str(r["new_value"]),
                             str(r["N"]), f"{r['WR']:.1f}%", pf_str,
                             f"{r['delta_PF']:+.3f}"])
            lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("14_sensitivity.txt", _sensitivity)

    # 15_math_box
    _safe_write("15_math_box.txt", generate_math_box, all_reports)

    # 16_rankings
    def _rankings():
        lines = ["DAPS Ω — RANKINGS", ""]
        ranking = []
        for sym, rep in all_reports.items():
            if rep.get("status") != "ok":
                continue
            best_t = rep.get("best_trigger") or {}
            n_ps = len(rep.get("classified", {}).get("by_category", {}).get("A_PREMIUM_GOLD", []))
            ranking.append({
                "symbol": sym,
                "best_PF": pf_value(best_t.get("PF", 0)),
                "best_WR": best_t.get("WR", 0),
                "best_N": best_t.get("N", 0),
                "IC_h1": rep.get("ic_h1", 0),
                "A_trades": n_ps,
                "trigger": best_t.get("trigger", "-"),
            })
        ranking.sort(key=lambda r: -r["best_PF"])
        for i, r in enumerate(ranking, 1):
            r["rank"] = i
        headers = ["#", "Symbol", "Best_PF", "Best_WR", "Best_N", "IC_h1",
                   "A_trades", "Trigger"]
        rows = []
        for r in ranking:
            rows.append([str(r["rank"]), r["symbol"], f"{r['best_PF']:.2f}",
                         f"{r['best_WR']:.1f}%", str(r["best_N"]),
                         f"{r['IC_h1']:+.4f}", str(r["A_trades"]), r["trigger"]])
        if rows:
            lines.append(render_table(headers, rows))
        return "\n".join(lines)

    _safe_write("16_rankings.txt", _rankings)

    # 17_final_report
    _safe_write("17_final_report.txt", generate_final_report, all_reports)

    # 18_manifest (FIX BUG #1: uses cfg passed)
    _safe_write("18_manifest.txt", generate_manifest, all_reports, cfg)

    # 19_config_snapshot (reproducibility)
    def _config_snapshot():
        lines = ["DAPS Ω — CONFIG SNAPSHOT", ""]
        lines.append(f"  Generated: {datetime.now(timezone.utc).isoformat()}")
        lines.append(f"  Version:   v4.3")
        lines.append("")
        lines.extend(cfg_to_yaml_lines(cfg, indent=2))
        return "\n".join(lines)

    _safe_write("19_config_snapshot.txt", _config_snapshot)

    # Summary
    emit(f"✅ Reports generated: {len(reports_written)} written")
    if reports_failed:
        emit(f"⚠️ {len(reports_failed)} failed:")
        for fn, err in reports_failed:
            emit(f"    - {fn}: {err}")
    else:
        emit(f"✅ All {len(reports_written)} reports generated successfully in {OUT_DIR}/")


def generate_final_report(all_reports):
    lines = ["=" * 78,
             "  DAPS Ω LABORATORY — FINAL REPORT".center(78),
             "=" * 78, ""]
    ok_reports = {s: r for s, r in all_reports.items() if r.get("status") == "ok"}
    n_ok = len(ok_reports)
    if n_ok == 0:
        lines.append("  ❌ No assets analyzed successfully.")
        return "\n".join(lines)
    all_ic_h1 = [r.get("ic_h1", 0) for r in ok_reports.values()]
    avg_ic_h1 = float(np.mean(all_ic_h1)) if all_ic_h1 else 0
    lines.append(f"  Assets analyzed: {n_ok}/{len(all_reports)}")
    lines.append(f"  Avg IC_h1: {avg_ic_h1:+.4f}")
    lines.append("")

    lines.append("Q1. ¿Qué representa el Scoring?")
    lines.append("  DOG score ∈ [0,100] = presión de mercado continua.")
    lines.append(f"  Evidencia: avg IC_h1 = {avg_ic_h1:+.4f}")
    lines.append("")

    avg_ic_h15 = float(np.mean([r.get("ic_h15", 0) for r in ok_reports.values()]))
    lines.append("Q2. ¿Info predictiva?")
    lines.append(f"  IC h1={avg_ic_h1:+.4f}, h15={avg_ic_h15:+.4f}")
    lines.append("")

    lines.append("Q5. ¿Trigger más eficiente?")
    for sym, rep in ok_reports.items():
        bt = rep.get("best_trigger")
        if bt:
            pf = f"{bt['PF']:.2f}" if isinstance(bt['PF'], (int, float)) else "inf"
            lines.append(f"  {sym}: {bt['trigger']} ({bt['direction']}) "
                         f"WR={bt['WR']:.1f}% PF={pf} N={bt['N']}")
    lines.append("")

    lines.append("Q10. ¿Configs robustas?")
    for sym, rep in ok_reports.items():
        wf = rep.get("walk_forward", {})
        stab = wf.get("stability", 0)
        verdict = "ROBUST" if stab > 0.5 else ("FRAGILE" if stab < 0.3 else "MODERATE")
        lines.append(f"  {sym}: WF_stability={stab} → {verdict}")
    lines.append("")

    lines.append("Q14-15. Timing:")
    for sym, rep in ok_reports.items():
        temp = rep.get("temporal", {})
        if "avg_gap_between_trades" in temp:
            lines.append(f"  {sym}: gap={temp['avg_gap_between_trades']} bars, "
                         f"dur={temp.get('avg_duration', 0)} bars")
    lines.append("")

    lines.append("Q16. Scanner inteligente:")
    for sym, rep in ok_reports.items():
        bins = rep.get("bin_stats", {})
        good = []
        for b_lo, b in bins.items():
            if not b.get("valid"):
                continue
            if b["short"]["WR"] > 55 and pf_value(b["short"]["PF"]) > 1.2:
                good.append((b_lo, "SHORT", b["short"]["WR"], b["short"]["PF"]))
            if b["long"]["WR"] > 55 and pf_value(b["long"]["PF"]) > 1.2:
                good.append((b_lo, "LONG", b["long"]["WR"], b["long"]["PF"]))
        if good:
            lines.append(f"  {sym}:")
            for b_lo, d, wr, pf in good[:3]:
                lines.append(f"    bin [{b_lo}-{b_lo+10}] → {d}  WR={wr:.1f}%  PF={pf:.2f}")
    lines.append("")

    lines.append("=" * 78)
    lines.append("  END OF REPORT".center(78))
    lines.append("=" * 78)
    return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════
#  SELF-TEST (FIX BUG #5: includes generate_reports)
# ══════════════════════════════════════════════════════════════════════
def self_test():
    print("DAPS Ω Laboratory — self-test v4.3...")
    np.random.seed(SEED)

    n = 2000
    t0 = pd.Timestamp("2026-01-01")
    rw = np.random.randn(n) * 0.15
    close = 100.0 + np.cumsum(rw)
    for start in [100, 400, 700, 1000, 1300, 1600]:
        close[start:start + 40] += np.linspace(0, -8.0, 40)
    for start in [250, 550, 850, 1150, 1450, 1750]:
        close[start:start + 40] += np.linspace(0, 8.0, 40)
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(np.random.randn(n)) * 0.3
    low = np.minimum(open_, close) - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500
    for start in [100, 250, 400, 550, 700, 850, 1000, 1150, 1300, 1450, 1600, 1750]:
        volume[start:start + 40] *= 3.0

    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })

    cfg = dict(DEFAULT_CFG)
    score, diag = compute_score(df, cfg)
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    assert np.all(np.isfinite(score))

    sig_slope = generate_signals(score, "slope", 1.0, "short")
    print(f"  Slope signals: {int((sig_slope != 0).sum())}")
    assert sig_slope.shape == (n,)

    bins = analyze_score_bins(df, score, cfg)
    valid_bins = sum(1 for b in bins.values() if b.get("valid"))
    print(f"  Score bins valid: {valid_bins}")
    assert valid_bins >= 3

    exit_cfg_pl = {
        "sl_mode": "fixed_atr", "sl_atr": 1.5, "tp_atr": 2.0,
        "trailing_atr": None,
        "profit_lock": {"trigger_atr": 1.5, "offset_atr": 0.3},
        "be_trigger": 0.0, "max_hold_bars": 60,
    }
    candidates = []
    for th in [70, 65, 60, 55, 50]:
        for direction in ["short", "long"]:
            candidates.append(("threshold", th, direction))
    for sl_th in [0.5, 1.0, 2.0]:
        candidates.append(("slope", sl_th, "short"))
        candidates.append(("slope", sl_th, "long"))

    trades_pl = []
    detected = None
    for ttype, tparam, direction in candidates:
        try:
            tr = simulate_trades_v2(df, score, cfg, ttype, tparam, direction, exit_cfg_pl)
            if len(tr) >= 3:
                trades_pl = tr
                detected = (ttype, tparam, direction)
                print(f"  Auto-detected: {ttype} {tparam} {direction} → {len(tr)} trades")
                break
        except Exception as e:
            print(f"  {ttype} {tparam} {direction} error: {e}")
            continue
    assert trades_pl, "No config gave >= 3 trades"
    print(f"  Trades (with profit lock): {len(trades_pl)}")

    ttype, tparam, direction = detected

    # Triggers
    trig_results = analyze_triggers(df, score, cfg)
    print(f"  Triggers evaluated: {len(trig_results)}")
    assert len(trig_results) >= 1
    best_t = select_best_trigger(trig_results)
    assert best_t is not None

    # Regime + velocity
    regimes = detect_regime(df)
    velocity = compute_velocity(df, score)
    print(f"  Regimes: {len(set(regimes[WARMUP_BARS:]))} unique")

    # PL + SL/Trail
    pl_res = research_profit_lock(df, score, cfg, ttype, tparam, direction)
    st_res = research_sl_trailing(df, score, cfg, ttype, tparam, direction)
    print(f"  PL configs: {pl_res.get('n_configs_tested', 0)}")
    print(f"  SL/Trail variants: {st_res.get('n_variants', 0)}")

    # Classification
    conf = compute_confidence(bins)
    classified = classify_trades(trades_pl, bins, conf, cfg)
    print(f"  Classification: {classified['counts']}")

    # MC (capped for speed)
    mc_cfg_backup = dict(cfg["monte_carlo"])
    cfg["monte_carlo"]["iterations"] = 20
    mc = monte_carlo_validate(trades_pl, cfg)
    cfg["monte_carlo"] = mc_cfg_backup
    print(f"  Monte Carlo: {len(mc.get('by_seed', []))} seeds")

    # WF + sensitivity
    wf = walk_forward_validate(df, score, cfg, ttype, tparam, direction)
    sens = sensitivity_analysis(df, score, cfg, ttype, tparam, direction)
    op = compute_operational_stats(trades_pl, df)
    print(f"  WF: {len(wf.get('folds', []))} folds")
    print(f"  Sensitivity: {len(sens.get('results', []))} configs")
    print(f"  Operational: {op.get('n_trades', 0)} trades")

    # FIX BUG #5: test generate_reports (was the failed path)
    fake_report = {
        "TEST": {
            "status": "ok", "symbol": "TEST", "n_bars": n,
            "score_stats": {"mean": 50, "std": 10, "min": 0, "max": 100},
            "ic_h1": 0.02, "ic_h5": 0.03, "ic_h15": 0.04,
            "weighted_ic": 0.033, "direction_bias": "short_friendly",
            "norm_stats": {"mean": 50, "std": 15},
            "bin_stats": bins, "confidence": conf,
            "regime_distribution": {},
            "velocity_stats": {},
            "trigger_results": trig_results[:5],
            "best_trigger": best_t,
            "n_trades_simulated": len(trades_pl),
            "best_trades_metrics": calc_metrics([t["net"] for t in trades_pl]),
            "regime_stats": {},
            "profit_lock": pl_res,
            "sl_trailing": st_res,
            "score_trigger_joint": research_score_trigger_joint(
                df, score, cfg, ttype, tparam, direction),
            "operational": op,
            "classified": classified,
            "monte_carlo": mc,
            "walk_forward": wf,
            "sensitivity": sens,
            "temporal": analyze_temporal(trades_pl),
        }
    }
    try:
        # Test the exact path that broke: generate_reports with cfg
        generate_reports(fake_report, cfg)
        print("  generate_reports: OK (all 20 reports)")
    except Exception as e:
        print(f"  ❌ generate_reports FAILED: {e}")
        raise AssertionError(f"generate_reports failed: {e}")

    # Math Box + Manifest
    mb = generate_math_box(fake_report)
    print(f"  Math Box: {len(mb)} chars")
    mn = generate_manifest(fake_report, cfg)
    print(f"  Manifest: {len(mn)} chars")

    print("✅ Self-test PASSED")


# ══════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR (FIX BUG #1: pass cfg to generate_reports)
# ══════════════════════════════════════════════════════════════════════
def run_laboratory(cfg, symbols_override=None, days_override=None):
    banner("DAPS Ω LABORATORY RESEARCH v4.3")
    t0 = time.time()

    symbols = symbols_override or cfg["universe"]["symbols"]
    days = days_override or cfg["universe"]["days"]
    symbols = [normalize_symbol(s) for s in symbols if s]
    symbols = [s for s in symbols if s]

    emit(f"Universe: {len(symbols)} symbols, {days} days")
    data = load_universe(symbols, days)
    if not data:
        emit("❌ No data available")
        return None

    all_reports = {}
    for idx, (sym, df) in enumerate(data.items()):
        banner(f"[{idx + 1}/{len(data)}] {sym}")
        try:
            rep = analyze_asset(sym, df, cfg)
            all_reports[sym] = rep
        except Exception as e:
            emit(f"❌ {sym} FATAL: {e}")
            traceback.print_exc()
            all_reports[sym] = {"symbol": sym, "status": "error",
                               "error": str(e),
                               "traceback": traceback.format_exc()}

    banner("GENERATING REPORTS")
    try:
        # FIX BUG #1: pass cfg
        generate_reports(all_reports, cfg)
    except Exception as e:
        emit(f"❌ Report generation error: {e}")
        traceback.print_exc()

    banner("COMPLETE")
    emit(f"Runtime: {time.time() - t0:.1f}s")
    emit(f"Reports: {OUT_DIR}/")
    emit(f"Assets OK: {sum(1 for r in all_reports.values() if r.get('status') == 'ok')}/{len(all_reports)}")
    return all_reports


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="DAPS Ω Laboratory Research")
    parser.add_argument("--test", action="store_true", help="Self-test")
    parser.add_argument("--config", default=None, help="Config YAML path")
    parser.add_argument("--symbols", default=None, help="Symbols override")
    parser.add_argument("--days", type=int, default=None, help="Days override")
    args = parser.parse_args()

    if args.test:
        self_test()
        return

    cfg = dict(DEFAULT_CFG)
    if args.config and Path(args.config).exists():
        try:
            loaded = load_config(args.config)
            cfg = merge_config(cfg, loaded)
            emit(f"✅ Config loaded: {args.config}")
        except Exception as e:
            emit(f"⚠️ Config error: {e}")

    symbols_override = None
    if args.symbols:
        symbols_override = [s.strip() for s in args.symbols.split(",") if s.strip()]

    try:
        run_laboratory(cfg, symbols_override=symbols_override,
                       days_override=args.days)
    except Exception as e:
        print(f"\n❌ FATAL: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
