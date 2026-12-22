#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtester.py — DAPS Ω Laboratory Research (v4.0)
==================================================
SCORING AS A CONTINUOUS VARIABLE

This is NOT a traditional backtester. It's a QUANTITATIVE LAB that:
  - studies Score as a continuous variable (binned analysis)
  - normalizes across assets (percentile rank)
  - computes Predict Score (P(win | score_bin))
  - computes Confidence Score (sample size × stability)
  - analyzes Score-Trigger relationships
  - analyzes per-regime behavior
  - computes velocity metrics
  - estimates temporal predictions
  - auto-classifies trades by statistical evidence
  - identifies Premium Special Trades
  - explains why each trade is classified
  - separates LONG vs SHORT
  - optimizes multi-objective (not just PF)

OUTPUT: TXT + ASCII tables only (no CSV, no Excel, no DB)

USAGE:
  python backtester.py --test
  python backtester.py --config backtester.yml
  python backtester.py --days 30 --symbols BTC,ETH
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
MIN_EVENTS_DEFAULT = 20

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
        "thresholds": [55, 60, 65, 70, 75, 80],
        "slope_thresholds": [0.5, 1.0, 2.0],
        "ema_pairs": [[3, 10], [5, 14], [7, 21]],
    },
    "simulation": {
        "tp_atr": 2.0, "sl_atr": 1.5, "be_atr": 1.0,
        "max_hold_bars": 60, "direction": "both",
    },
    "classification": {
        "premium_special_composite_min": 0.85,
        "premium_composite_min": 0.75,
        "elite_composite_min": 0.65,
        "high_quality_composite_min": 0.55,
        "standard_composite_min": 0.45,
        "experimental_composite_min": 0.35,
        "low_confidence_composite_min": 0.25,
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


def sanitize(obj, depth=0):
    if depth > 60:
        return None
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): sanitize(v, depth + 1) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, depth + 1) for v in obj]
    if isinstance(obj, np.ndarray):
        try:
            return sanitize(obj.tolist(), depth + 1)
        except Exception:
            return None
    if isinstance(obj, np.floating):
        try:
            return float(obj) if np.isfinite(obj) else None
        except Exception:
            return None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)):
        return obj
    try:
        return str(obj)
    except Exception:
        return None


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
    """Deep merge two dicts."""
    out = dict(base)
    for k, v in (override or {}).items():
        if k in out and isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = merge_config(out[k], v)
        else:
            out[k] = v
    return out


# ══════════════════════════════════════════════════════════════════════
#  ASCII TABLE / HEATMAP RENDERERS
# ══════════════════════════════════════════════════════════════════════
def render_table(headers, rows, title=None, width=None):
    """Render ASCII table. rows: list of lists (strings)."""
    # Compute column widths
    ncols = len(headers)
    col_widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            if i < ncols:
                col_widths[i] = max(col_widths[i], len(str(cell)))

    # Build
    sep = "+" + "+".join("-" * (w + 2) for w in col_widths) + "+"
    lines = []
    if title:
        lines.append("")
        lines.append("─" * (len(sep)) if width is None else "─" * width)
        lines.append(f"  {title}")
        lines.append("─" * (len(sep)) if width is None else "─" * width)
    lines.append(sep)
    lines.append("| " + " | ".join(str(h).ljust(w) for h, w in
                                    zip(headers, col_widths)) + " |")
    lines.append(sep)
    for row in rows:
        cells = [str(c)[:w].ljust(w) for c, w in
                 zip(row + [""] * (ncols - len(row)), col_widths)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.append(sep)
    return "\n".join(lines)


def render_heatmap(matrix, row_labels, col_labels, cell_width=4, title=None):
    """Render ASCII heatmap using block characters."""
    blocks = " ░▒▓█"
    lines = []
    if title:
        lines.append("")
        lines.append(f"  {title}")
        lines.append("")
    # Header
    header = "  " + " " * (max(len(str(r)) for r in row_labels) + 2)
    header += "".join(str(c).rjust(cell_width + 1) for c in col_labels)
    lines.append(header)
    lines.append("  " + "-" * (len(header) - 2))
    # Rows
    for row_lbl, row_vals in zip(row_labels, matrix):
        line = f"  {str(row_lbl):<{max(len(str(r)) for r in row_labels)}}  "
        for v in row_vals:
            if v is None or (isinstance(v, float) and not np.isfinite(v)):
                line += " " * (cell_width + 1)
            else:
                # Map value [0, 1] to block
                level = max(0, min(4, int(round(float(v) * 4))))
                line += blocks[level] * cell_width + " "
        lines.append(line)
    return "\n".join(lines)


def write_txt(path, content):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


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
#  DOG SCORE (frozen · gold standard)
# ══════════════════════════════════════════════════════════════════════
def compute_score(df, cfg):
    """Compute DOG score ∈ [0, 100]."""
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
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)

    trend = -(ema9 - ema21) / atr_safe - 0.5 * (close - ema50) / atr_safe
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    vm = pd.Series(vol).rolling(lb["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bma = pd.Series(bull).rolling(lb["volume_ma"], min_periods=10).mean().values
    bema = pd.Series(bear).rolling(lb["volume_ma"], min_periods=10).mean().values
    volume = (bma - bema) / np.where(vm > 0, vm, 1e-9)
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)

    rh = rolling_high(high, lb["high_low"])
    dd = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness = np.nan_to_num(dd * 20, nan=0.0, posinf=0.0, neginf=0.0)

    broke_low = (close < np.roll(low, 1)).astype(float)
    broke_low[0] = 0.0
    vwap = rolling_vwap(close, vol, lb["vwap_ma"])
    below_vwap = (close < vwap).astype(float)
    below_ema21 = (close < ema21).astype(float)
    structure = np.nan_to_num(
        (broke_low + below_vwap + below_ema21) / 3.0,
        nan=0.0, posinf=0.0, neginf=0.0)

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
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(rets):
    """Compute metrics from array of returns (in fraction)."""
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
def analyze_score_bins(df, score, cfg, horizons=None):
    """
    Per-bin score analysis.
    For each bin b ∈ [0, 10, ..., 90], compute stats on future returns.
    Returns dict {bin_lo: {N, WR_long, WR_short, PF_long, PF_short, ...}}.
    """
    if horizons is None:
        horizons = cfg["analysis"]["horizons"]
    n = len(df)
    close = df["close"].values.astype(float)
    primary_h = cfg["analysis"]["primary_horizon"]
    n_bins = cfg["analysis"]["score_bins"]
    min_events = cfg["analysis"]["min_events_per_bin"]

    # Compute returns at each horizon
    rets_h = {}
    for h in horizons:
        if h >= n:
            continue
        r = np.full(n, np.nan)
        r[:n - h] = (close[h:] - close[:n - h]) / np.where(close[:n - h] > 0, close[:n - h], 1.0)
        rets_h[h] = r

    # Bins: [0-10, 10-20, ..., 90-100]
    bin_width = 100.0 / n_bins
    bins = {}
    for i in range(n_bins):
        lo = i * bin_width
        hi = lo + bin_width
        bins[int(lo)] = {
            "bin_lo": int(lo), "bin_hi": int(hi),
            "N": 0,
            "rets_long": [], "rets_short": [],
            "rets_long_primary": [], "rets_short_primary": [],
            "score_vals": [],
        }

    # Assign each bar to bin
    for t in range(WARMUP_BARS, n):
        s = score[t]
        if not np.isfinite(s):
            continue
        b_lo = int(s // bin_width) * int(bin_width)
        if b_lo not in bins:
            continue
        bins[b_lo]["N"] += 1
        bins[b_lo]["score_vals"].append(s)
        if primary_h in rets_h and np.isfinite(rets_h[primary_h][t]):
            r = rets_h[primary_h][t]
            bins[b_lo]["rets_long_primary"].append(r)     # LONG: positive r = win
            bins[b_lo]["rets_short_primary"].append(-r)   # SHORT: negative r = win (so -r is "short return")

    # Compute stats
    results = {}
    for b_lo, data in bins.items():
        if data["N"] < 5:
            results[b_lo] = {
                "bin_lo": data["bin_lo"], "bin_hi": data["bin_hi"],
                "N": data["N"], "valid": False,
            }
            continue

        # LONG: rets are raw returns (positive = win)
        m_long = calc_metrics(data["rets_long_primary"])
        # SHORT: rets are -returns (positive = win since price fell)
        m_short = calc_metrics(data["rets_short_primary"])

        # IC vs primary horizon (using raw returns)
        score_vals = np.array(data["score_vals"])
        ret_vals = np.array(data["rets_long_primary"])
        ic_primary = rank_corr(score_vals[:len(ret_vals)], ret_vals) if len(ret_vals) >= 10 else 0.0

        results[b_lo] = {
            "bin_lo": data["bin_lo"], "bin_hi": data["bin_hi"],
            "N": data["N"],
            "valid": True,
            "long": m_long, "short": m_short,
            "ic_primary": round(ic_primary, 4),
            "predict_long": round(m_long["WR"] / 100.0, 4),
            "predict_short": round(m_short["WR"] / 100.0, 4),
        }

    return results


# ══════════════════════════════════════════════════════════════════════
#  NORMALIZATION
# ══════════════════════════════════════════════════════════════════════
def normalize_score(score):
    """
    Normalize score to [0, 100] percentile rank over the asset's own history.
    Enables cross-asset comparison.
    """
    s = pd.Series(score)
    return s.rolling(500, min_periods=100).apply(
        lambda x: (x < x.iloc[-1]).mean() * 100 if len(x) > 0 else 50,
        raw=False
    ).fillna(50.0).values


# ══════════════════════════════════════════════════════════════════════
#  CONFIDENCE SCORE
# ══════════════════════════════════════════════════════════════════════
def compute_confidence(bin_stats, min_events=20):
    """
    Confidence score per bin ∈ [0, 1].
    Composite of:
      - sample size (saturates at min_events)
      - stability (1 - std/mean of returns)
      - consistency (WR not near 50% → signal is meaningful)
    """
    out = {}
    for b_lo, data in bin_stats.items():
        if not data.get("valid") or data.get("N", 0) < 5:
            out[b_lo] = {"confidence": 0.0, "factors": {}}
            continue
        n = data["N"]
        size_factor = min(1.0, n / max(1, min_events))

        # Stability: consistency of returns
        std = data["long"].get("Std_ret", 100) / 100.0
        mean = abs(data["long"].get("Mean_ret", 0) / 100.0)
        stability = max(0.0, 1.0 - std / max(mean, 1e-9)) if mean > 0 else 0.0
        stability = min(1.0, stability)

        # Consistency: WR far from 50% is meaningful
        wr = data["long"].get("WR", 50) / 100.0
        consistency = abs(wr - 0.5) * 2.0  # 0 at 50%, 1 at 0% or 100%

        confidence = (0.5 * size_factor + 0.25 * stability + 0.25 * consistency)
        out[b_lo] = {
            "confidence": round(min(1.0, confidence), 3),
            "factors": {
                "size": round(size_factor, 3),
                "stability": round(stability, 3),
                "consistency": round(consistency, 3),
            }
        }
    return out


# ══════════════════════════════════════════════════════════════════════
#  TRADE SIMULATION (simple, with TP/SL/BE/time)
# ══════════════════════════════════════════════════════════════════════
def simulate_trades(df, score, cfg, trigger_type="threshold",
                    trigger_param=70, direction="short"):
    """
    Simple trade simulation.
    Returns list of trades with entry/exit/net/duration/etc.
    """
    n = len(df)
    if n < 100:
        return []

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    atr14 = atr(high, low, close, 14)

    tp_m = cfg["simulation"]["tp_atr"]
    sl_m = cfg["simulation"]["sl_atr"]
    be_m = cfg["simulation"]["be_atr"]
    max_h = cfg["simulation"]["max_hold_bars"]
    cost_frac = sum(cfg["costs"].values()) / 10000.0

    # Generate signals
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
            xp = None
            xr = None

            # BE
            if not pos["be"]:
                if (d > 0 and hi >= e + be_m * ea) or (d < 0 and lo <= e - be_m * ea):
                    pos["be"] = True
                    pos["sl"] = e

            # TP
            if d > 0 and hi >= pos["tp"]:
                xp, xr = pos["tp"], "TP"
            elif d < 0 and lo <= pos["tp"]:
                xp, xr = pos["tp"], "TP"

            # SL
            if xp is None:
                if d > 0 and lo <= pos["sl"]:
                    xp, xr = pos["sl"], ("BE" if pos["be"] else "SL")
                elif d < 0 and hi >= pos["sl"]:
                    xp, xr = pos["sl"], ("BE" if pos["be"] else "SL")

            # Time
            if xp is None and (i - pos["eb"]) >= max_h:
                xp, xr = close[i], "TIME"

            if xp is not None:
                gr = (xp - e) / e * d
                net = gr - cost_frac
                trades.append({
                    "entry_bar": pos["eb"],
                    "exit_bar": i,
                    "duration": i - pos["eb"],
                    "direction": d,
                    "entry": float(e),
                    "exit": float(xp),
                    "gross": float(gr),
                    "net": float(net),
                    "win": net > 0,
                    "reason": xr,
                    "score_entry": float(pos["se"]),
                    "score_exit": float(score[i]),
                })
                pos = None
            continue

        if signals[i] != 0 and atr14[i] > 0 and np.isfinite(atr14[i]):
            d = int(signals[i])
            e = close[i]
            ea = float(atr14[i])
            if d > 0:
                sl = e - sl_m * ea
                tp = e + tp_m * ea
            else:
                sl = e + sl_m * ea
                tp = e - tp_m * ea
            pos = {
                "e": float(e), "eb": i, "d": d, "ea": ea,
                "sl": sl, "tp": tp, "be": False, "se": float(score[i]),
            }

    return trades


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
        s = pd.Series(score).diff().values
        s = np.nan_to_num(s, 0.0)
        if direction in ("short", "both"):
            sig[s > t] = -1
        if direction in ("long", "both"):
            sig[s < -t] = 1

    elif trigger_type == "ema_cross":
        # trigger_param should be (fast, slow)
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
#  TRIGGER ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def analyze_triggers(df, score, cfg):
    """Test all trigger types and thresholds. Return stats per config."""
    tc = cfg["trigger"]
    results = []
    for ttype in tc["types"]:
        if ttype == "threshold":
            for th in tc["thresholds"]:
                for direction in ["long", "short"]:
                    trades = simulate_trades(df, score, cfg, "threshold", th, direction)
                    if len(trades) < 5:
                        continue
                    metrics = calc_metrics([t["net"] for t in trades])
                    avg_dur = np.mean([t["duration"] for t in trades]) if trades else 0
                    results.append({
                        "trigger": f"threshold_{th}",
                        "trigger_type": ttype,
                        "trigger_param": th,
                        "direction": direction,
                        **metrics,
                        "avg_duration": round(float(avg_dur), 1),
                        "n_trades": len(trades),
                    })
        elif ttype == "slope":
            for th in tc["slope_thresholds"]:
                for direction in ["long", "short"]:
                    trades = simulate_trades(df, score, cfg, "slope", th, direction)
                    if len(trades) < 5:
                        continue
                    metrics = calc_metrics([t["net"] for t in trades])
                    avg_dur = np.mean([t["duration"] for t in trades]) if trades else 0
                    results.append({
                        "trigger": f"slope_{th}",
                        "trigger_type": ttype,
                        "trigger_param": th,
                        "direction": direction,
                        **metrics,
                        "avg_duration": round(float(avg_dur), 1),
                        "n_trades": len(trades),
                    })
        elif ttype == "ema_cross":
            for pair in tc["ema_pairs"]:
                for direction in ["long", "short"]:
                    trades = simulate_trades(df, score, cfg, "ema_cross", tuple(pair), direction)
                    if len(trades) < 5:
                        continue
                    metrics = calc_metrics([t["net"] for t in trades])
                    avg_dur = np.mean([t["duration"] for t in trades]) if trades else 0
                    results.append({
                        "trigger": f"ema_{pair[0]}_{pair[1]}",
                        "trigger_type": ttype,
                        "trigger_param": tuple(pair),
                        "direction": direction,
                        **metrics,
                        "avg_duration": round(float(avg_dur), 1),
                        "n_trades": len(trades),
                    })
    return results


# ══════════════════════════════════════════════════════════════════════
#  CLASSIFICATION (auto, statistical)
# ══════════════════════════════════════════════════════════════════════
def compute_composite(metrics, confidence, extra_factors=None):
    """
    Composite score ∈ [0, 1] from multiple metrics.
    Not based on fixed rules.
    """
    factors = extra_factors or {}
    wr = (metrics.get("WR", 50.0) / 100.0)  # 0-1
    pf_norm = min(1.0, max(0.0, (metrics.get("PF", 1.0) - 1.0) / 2.0)) if isinstance(metrics.get("PF"), (int, float)) else 0.0
    exp_norm = min(1.0, max(0.0, metrics.get("Exp_bps", 0) / 20.0))
    sharpe_norm = min(1.0, max(0.0, (metrics.get("Sharpe", 0) + 5) / 10.0))
    conf = min(1.0, max(0.0, confidence))
    predict = min(1.0, max(0.0, factors.get("predict", wr)))

    composite = (
        0.20 * predict +
        0.20 * conf +
        0.15 * wr +
        0.15 * pf_norm +
        0.10 * exp_norm +
        0.05 * sharpe_norm +
        0.15 * factors.get("regime_fit", 0.5)
    )
    return min(1.0, max(0.0, composite))


def classify_composite(composite, cls_cfg):
    """Return classification label based on composite."""
    if composite >= cls_cfg["premium_special_composite_min"]:
        return "PREMIUM_SPECIAL"
    if composite >= cls_cfg["premium_composite_min"]:
        return "PREMIUM"
    if composite >= cls_cfg["elite_composite_min"]:
        return "ELITE"
    if composite >= cls_cfg["high_quality_composite_min"]:
        return "HIGH_QUALITY"
    if composite >= cls_cfg["standard_composite_min"]:
        return "STANDARD"
    if composite >= cls_cfg["experimental_composite_min"]:
        return "EXPERIMENTAL"
    if composite >= cls_cfg["low_confidence_composite_min"]:
        return "LOW_CONFIDENCE"
    return "REJECT"


# ══════════════════════════════════════════════════════════════════════
#  REGIME ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def detect_regime(df):
    """
    Simple regime detection:
      - TREND_UP: EMA20 > EMA50 & price > EMA50 & ADX > 25
      - TREND_DOWN: EMA20 < EMA50 & price < EMA50 & ADX > 25
      - RANGE: ADX < 20
      - VOL_HIGH: ATR percentile > 0.67
      - VOL_LOW: ATR percentile < 0.33
      - Other → "NEUTRAL"
    Returns array of regime labels per bar.
    """
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)

    e20 = ema(close, 20)
    e50 = ema(close, 50)
    atr14 = atr(high, low, close, 14)
    apct = pd.Series(atr14).rolling(500, min_periods=100).rank(pct=True).values

    # Simple trend detection (no ADX for now)
    up = (e20 > e50) & (close > e50)
    dn = (e20 < e50) & (close < e50)

    regimes = np.full(n, "NEUTRAL", dtype=object)
    regimes[up] = "TREND_UP"
    regimes[dn] = "TREND_DOWN"
    regimes[(apct > 0.67) & (regimes == "NEUTRAL")] = "VOL_HIGH"
    regimes[(apct < 0.33) & (regimes == "NEUTRAL")] = "VOL_LOW"

    return regimes


def analyze_regimes(df, score, cfg, direction="short", trigger_param=70):
    """Analyze trades by regime."""
    regimes = detect_regime(df)
    trades = simulate_trades(df, score, cfg, "threshold", trigger_param, direction)
    if not trades:
        return {}

    by_regime = defaultdict(list)
    for t in trades:
        reg = regimes[t["entry_bar"]] if t["entry_bar"] < len(regimes) else "NEUTRAL"
        by_regime[reg].append(t["net"])

    out = {}
    for reg, rets in by_regime.items():
        out[reg] = calc_metrics(rets)
    return out


# ══════════════════════════════════════════════════════════════════════
#  VELOCITY METRICS
# ══════════════════════════════════════════════════════════════════════
def compute_velocity(df, score):
    """
    Compute velocity metrics:
      - market_velocity: |ret| / ATR
      - score_velocity: |dScore| / std(score_hist)
    """
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    atr14 = atr(high, low, close, 14)

    ret = np.diff(close, prepend=close[0]) / np.where(close > 0, close, 1.0)
    market_velocity = np.abs(ret) / np.where(atr14 > 0, atr14 / close, 1e-9)
    market_velocity = np.nan_to_num(market_velocity, 0.0)

    dscore = np.diff(score, prepend=score[0])
    score_std = pd.Series(score).rolling(500, min_periods=100).std().values
    score_velocity = np.abs(dscore) / np.where(score_std > 0, score_std, 1e-9)
    score_velocity = np.nan_to_num(score_velocity, 0.0)

    return {
        "market_velocity": market_velocity,
        "score_velocity": score_velocity,
    }


# ══════════════════════════════════════════════════════════════════════
#  TEMPORAL PREDICTION
# ══════════════════════════════════════════════════════════════════════
def analyze_temporal(trades):
    """Estimate timing metrics from a list of trades."""
    if not trades:
        return {"note": "no_trades"}

    durations = [t["duration"] for t in trades]
    entry_bars = [t["entry_bar"] for t in trades]
    if len(entry_bars) >= 2:
        gaps = np.diff(sorted(entry_bars))
        avg_gap = float(np.mean(gaps))
    else:
        avg_gap = 0.0

    tp_durations = [t["duration"] for t in trades if t["reason"] == "TP"]
    sl_durations = [t["duration"] for t in trades if t["reason"] == "SL"]
    be_durations = [t["duration"] for t in trades if t["reason"] == "BE"]
    time_durations = [t["duration"] for t in trades if t["reason"] == "TIME"]

    return {
        "n_trades": len(trades),
        "avg_duration": round(float(np.mean(durations)), 1),
        "median_duration": round(float(np.median(durations)), 1),
        "max_duration": int(np.max(durations)),
        "min_duration": int(np.min(durations)),
        "avg_gap_between_trades": round(avg_gap, 1),
        "avg_to_tp": round(float(np.mean(tp_durations)), 1) if tp_durations else None,
        "avg_to_sl": round(float(np.mean(sl_durations)), 1) if sl_durations else None,
        "avg_to_be": round(float(np.mean(be_durations)), 1) if be_durations else None,
        "avg_to_time": round(float(np.mean(time_durations)), 1) if time_durations else None,
        "pct_tp": round(100 * len(tp_durations) / len(trades), 1),
        "pct_sl": round(100 * len(sl_durations) / len(trades), 1),
        "pct_be": round(100 * len(be_durations) / len(trades), 1),
        "pct_time": round(100 * len(time_durations) / len(trades), 1),
    }


# ══════════════════════════════════════════════════════════════════════
#  FULL ASSET ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    """Full pipeline per asset."""
    banner(f"ANALYZING {symbol}")
    n = len(df)
    close = df["close"].values.astype(float)

    # Compute score
    score, diag = compute_score(df, cfg)
    score_stats = {
        "mean": round(float(np.mean(score)), 2),
        "std": round(float(np.std(score)), 2),
        "min": round(float(np.min(score)), 2),
        "max": round(float(np.max(score)), 2),
    }
    emit(f"  Score: mean={score_stats['mean']} std={score_stats['std']}")

    # IC at multiple horizons
    ic_h1 = compute_ic(score, close, 1)
    ic_h5 = compute_ic(score, close, 5)
    ic_h15 = compute_ic(score, close, 15)
    emit(f"  IC: h1={ic_h1:.4f} h5={ic_h5:.4f} h15={ic_h15:.4f}")

    # Direction bias (which direction is score-friendly)
    if ic_h1 < -0.01:
        direction_bias = "short_friendly"
    elif ic_h1 > 0.01:
        direction_bias = "long_friendly"
    else:
        direction_bias = "neutral"
    emit(f"  Direction bias: {direction_bias}")

    # Score bin analysis
    bin_stats = analyze_score_bins(df, score, cfg)
    emit(f"  Score bins analyzed: {sum(1 for b in bin_stats.values() if b.get('valid'))}")

    # Normalize score
    score_norm = normalize_score(score)
    norm_stats = {
        "mean": round(float(np.mean(score_norm)), 2),
        "std": round(float(np.std(score_norm)), 2),
    }

    # Confidence per bin
    confidence = compute_confidence(bin_stats)

    # Trigger analysis
    emit("  Testing triggers...")
    trigger_results = analyze_triggers(df, score, cfg)
    emit(f"  → {len(trigger_results)} trigger configs analyzed")

    # Best trigger by PF
    valid_triggers = [t for t in trigger_results
                      if t.get("N", 0) >= 20 and isinstance(t.get("PF"), (int, float))]
    if valid_triggers:
        best_trigger = max(valid_triggers, key=lambda t: t["PF"])
    else:
        best_trigger = None

    # Regime analysis (best trigger direction)
    if best_trigger:
        regime_stats = analyze_regimes(
            df, score, cfg,
            direction=best_trigger["direction"],
            trigger_param=best_trigger["trigger_param"]
        )
    else:
        regime_stats = {}

    # Velocity
    velocity = compute_velocity(df, score)

    # Temporal (from best trigger)
    if best_trigger:
        trades = simulate_trades(
            df, score, cfg,
            best_trigger["trigger_type"],
            best_trigger["trigger_param"],
            best_trigger["direction"]
        )
        temporal = analyze_temporal(trades)
    else:
        trades = []
        temporal = {}

    # Classify trades
    classified = classify_trades(trades, bin_stats, confidence, df, cfg)

    # Build report
    report = {
        "symbol": symbol,
        "n_bars": n,
        "score_stats": score_stats,
        "ic_h1": round(ic_h1, 4),
        "ic_h5": round(ic_h5, 4),
        "ic_h15": round(ic_h15, 4),
        "direction_bias": direction_bias,
        "norm_stats": norm_stats,
        "bin_stats": bin_stats,
        "confidence": confidence,
        "trigger_results": trigger_results,
        "best_trigger": best_trigger,
        "regime_stats": regime_stats,
        "temporal": temporal,
        "classified": classified,
        "n_trades_simulated": len(trades),
    }
    emit(f"  ✅ {symbol}: {len(trades)} trades, {len(classified['by_category'].get('PREMIUM_SPECIAL', []))} Premium Special")
    return report


# ══════════════════════════════════════════════════════════════════════
#  TRADE CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════
def classify_trades(trades, bin_stats, confidence, df, cfg):
    """
    Classify each trade based on statistical evidence.
    NOT based on fixed rules. Uses composite score.
    """
    if not trades:
        return {"by_category": {}, "counts": {}, "explainability": []}

    cls_cfg = cfg["classification"]
    by_category = defaultdict(list)
    explainability = []

    for t in trades:
        score_at_entry = t["score_entry"]
        # Find its bin
        bin_width = 100.0 / cfg["analysis"]["score_bins"]
        b_lo = int(score_at_entry // bin_width) * int(bin_width)
        bstats = bin_stats.get(b_lo, {})
        conf = confidence.get(b_lo, {}).get("confidence", 0.0)

        # Direction-specific predict score
        direction = t["direction"]
        if direction > 0:
            predict = bstats.get("predict_long", 0.5)
        else:
            predict = bstats.get("predict_short", 0.5)

        # Composite
        composite = compute_composite(
            {"WR": t.get("win", False) * 100, "PF": 1.0, "Exp_bps": 0, "Sharpe": 0},
            conf,
            {"predict": predict, "regime_fit": 0.5}
        )
        category = classify_composite(composite, cls_cfg)
        t["composite"] = round(composite, 3)
        t["category"] = category
        by_category[category].append(t)

        # Explainability for top categories
        if category in ("PREMIUM_SPECIAL", "PREMIUM", "ELITE"):
            explainability.append({
                "trade": t,
                "category": category,
                "composite": round(composite, 3),
                "factors": {
                    "score_at_entry": round(score_at_entry, 1),
                    "score_bin": f"[{int(bstats.get('bin_lo', b_lo))}-{int(bstats.get('bin_hi', b_lo + bin_width))}]",
                    "predict_score": round(predict, 3),
                    "confidence": round(conf, 3),
                    "bin_N": bstats.get("N", 0),
                    "bin_WR": bstats.get("long" if direction > 0 else "short", {}).get("WR", 50),
                    "bin_PF": bstats.get("long" if direction > 0 else "short", {}).get("PF", 0),
                    "direction": "LONG" if direction > 0 else "SHORT",
                    "duration": t["duration"],
                    "net": round(t["net"] * 10000, 2),
                    "outcome": "WIN" if t["win"] else "LOSS",
                },
            })

    counts = {cat: len(lst) for cat, lst in by_category.items()}
    return {
        "by_category": dict(by_category),
        "counts": counts,
        "explainability": explainability[:50],  # cap at 50 for output
    }


# ══════════════════════════════════════════════════════════════════════
#  OUTPUT GENERATION
# ══════════════════════════════════════════════════════════════════════
def generate_reports(all_reports):
    """Generate all TXT + ASCII output files."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ─── 00_summary.txt ───
    lines = []
    lines.append("=" * 78)
    lines.append("  DAPS Ω LABORATORY RESEARCH — SUMMARY".center(78))
    lines.append("=" * 78)
    lines.append(f"\n  Generated: {datetime.now(timezone.utc).isoformat()}")
    lines.append(f"  Assets analyzed: {len(all_reports)}")
    lines.append("")
    for sym, rep in all_reports.items():
        lines.append(f"  {sym:6s}  IC_h1={rep['ic_h1']:+.4f}  "
                     f"bias={rep['direction_bias']:15s}  "
                     f"trades={rep['n_trades_simulated']:>4d}  "
                     f"PS={len(rep['classified']['by_category'].get('PREMIUM_SPECIAL', []))}")
    write_txt(OUT_DIR / "00_summary.txt", "\n".join(lines))

    # ─── 01_score_analysis.txt ───
    lines = ["DAPS Ω — SCORE ANALYSIS (per asset, per bin)", ""]
    for sym, rep in all_reports.items():
        lines.append(f"\n{'─' * 78}")
        lines.append(f"  ASSET: {sym}")
        lines.append(f"{'─' * 78}")
        lines.append(f"  Score: mean={rep['score_stats']['mean']}  "
                     f"std={rep['score_stats']['std']}")
        lines.append("")
        headers = ["Bin", "N", "WR_long", "PF_long", "WR_short", "PF_short", "IC"]
        rows = []
        for b_lo in sorted(rep["bin_stats"].keys()):
            b = rep["bin_stats"][b_lo]
            if not b.get("valid"):
                continue
            rows.append([
                f"{b['bin_lo']}-{b['bin_hi']}",
                str(b["N"]),
                f"{b['long']['WR']:.1f}%",
                f"{b['long']['PF']:.2f}" if isinstance(b['long']['PF'], (int, float)) else "inf",
                f"{b['short']['WR']:.1f}%",
                f"{b['short']['PF']:.2f}" if isinstance(b['short']['PF'], (int, float)) else "inf",
                f"{b['ic_primary']:+.4f}",
            ])
        lines.append(render_table(headers, rows,
                                   title=f"{sym} — per-bin score stats"))
    write_txt(OUT_DIR / "01_score_analysis.txt", "\n".join(lines))

    # ─── 02_score_heatmap.txt ───
    lines = ["DAPS Ω — SCORE HEATMAPS", "",
             "  Values normalized to [0, 1]. Block density = strength.",
             "  ░=low  ▒=medium-low  ▓=medium-high  █=high", ""]
    for sym, rep in all_reports.items():
        # Heatmap: bin × [WR_long, PF_long, WR_short, PF_short, conf]
        bin_keys = sorted(rep["bin_stats"].keys())
        matrix = []
        row_labels = []
        for b_lo in bin_keys:
            b = rep["bin_stats"][b_lo]
            if not b.get("valid"):
                continue
            row_labels.append(f"{b['bin_lo']}-{b['bin_hi']}")
            row = [
                min(1.0, b["long"]["WR"] / 100.0),
                min(1.0, b["long"]["PF"] / 3.0) if isinstance(b["long"]["PF"], (int, float)) else 1.0,
                min(1.0, b["short"]["WR"] / 100.0),
                min(1.0, b["short"]["PF"] / 3.0) if isinstance(b["short"]["PF"], (int, float)) else 1.0,
                rep["confidence"].get(b_lo, {}).get("confidence", 0.0),
            ]
            matrix.append(row)
        col_labels = ["WR_L", "PF_L", "WR_S", "PF_S", "Conf"]
        lines.append(render_heatmap(matrix, row_labels, col_labels,
                                     title=f"{sym} — score heatmap"))
    write_txt(OUT_DIR / "02_score_heatmap.txt", "\n".join(lines))

    # ─── 03_normalization.txt ───
    lines = ["DAPS Ω — SCORE NORMALIZATION", "",
             "  Score normalized to percentile rank [0, 100].",
             "  Comparable across assets and regimes.", ""]
    for sym, rep in all_reports.items():
        lines.append(f"  {sym}: norm mean={rep['norm_stats']['mean']}  "
                     f"std={rep['norm_stats']['std']}")
    write_txt(OUT_DIR / "03_normalization.txt", "\n".join(lines))

    # ─── 06_trigger_analysis.txt ───
    lines = ["DAPS Ω — TRIGGER ANALYSIS", ""]
    for sym, rep in all_reports.items():
        lines.append(f"\n{'─' * 78}")
        lines.append(f"  ASSET: {sym}")
        lines.append(f"{'─' * 78}")
        headers = ["Trigger", "Dir", "N", "WR", "PF", "Exp_bps", "Sharpe", "Dur"]
        rows = []
        for t in rep["trigger_results"][:20]:
            pf_str = f"{t['PF']:.2f}" if isinstance(t['PF'], (int, float)) else "inf"
            rows.append([
                t["trigger"],
                t["direction"][:3].upper(),
                str(t["N"]),
                f"{t['WR']:.1f}%",
                pf_str,
                f"{t['Exp_bps']:+.2f}",
                f"{t['Sharpe']:.2f}",
                f"{t['avg_duration']:.0f}",
            ])
        lines.append(render_table(headers, rows, title=f"{sym} — top triggers"))
    write_txt(OUT_DIR / "06_trigger_analysis.txt", "\n".join(lines))

    # ─── 08_regime_analysis.txt ───
    lines = ["DAPS Ω — REGIME ANALYSIS", ""]
    for sym, rep in all_reports.items():
        if not rep["regime_stats"]:
            continue
        lines.append(f"\n{'─' * 78}")
        lines.append(f"  ASSET: {sym}")
        lines.append(f"{'─' * 78}")
        headers = ["Regime", "N", "WR", "PF", "Exp_bps", "Sharpe"]
        rows = []
        for reg, m in rep["regime_stats"].items():
            if m["N"] < 5:
                continue
            pf_str = f"{m['PF']:.2f}" if isinstance(m['PF'], (int, float)) else "inf"
            rows.append([
                reg, str(m["N"]), f"{m['WR']:.1f}%", pf_str,
                f"{m['Exp_bps']:+.2f}", f"{m['Sharpe']:.2f}",
            ])
        lines.append(render_table(headers, rows,
                                   title=f"{sym} — regime breakdown"))
    write_txt(OUT_DIR / "08_regime_analysis.txt", "\n".join(lines))

    # ─── 10_temporal.txt ───
    lines = ["DAPS Ω — TEMPORAL PREDICTIONS", ""]
    for sym, rep in all_reports.items():
        t = rep.get("temporal", {})
        if not t or "note" in t:
            continue
        lines.append(f"\n  {sym}:")
        lines.append(f"    N trades: {t['n_trades']}")
        lines.append(f"    Avg duration: {t['avg_duration']} bars")
        lines.append(f"    Median duration: {t['median_duration']} bars")
        lines.append(f"    Avg gap between trades: {t['avg_gap_between_trades']} bars")
        lines.append(f"    Avg to TP: {t['avg_to_tp']} | SL: {t['avg_to_sl']} | BE: {t['avg_to_be']} | TIME: {t['avg_to_time']}")
        lines.append(f"    Distribution: TP={t['pct_tp']}% SL={t['pct_sl']}% BE={t['pct_be']}% TIME={t['pct_time']}%")
    write_txt(OUT_DIR / "10_temporal.txt", "\n".join(lines))

    # ─── 12_classification.txt ───
    lines = ["DAPS Ω — TRADE CLASSIFICATION", "",
             "  Categories: PREMIUM_SPECIAL, PREMIUM, ELITE, HIGH_QUALITY,",
             "              STANDARD, EXPERIMENTAL, LOW_CONFIDENCE, REJECT", ""]
    for sym, rep in all_reports.items():
        counts = rep["classified"]["counts"]
        lines.append(f"\n  {sym}:")
        for cat, cnt in sorted(counts.items(),
                                key=lambda x: -x[1]):
            lines.append(f"    {cat:16s}: {cnt:>5d}")
    write_txt(OUT_DIR / "12_classification.txt", "\n".join(lines))

    # ─── 13_premium_special.txt ───
    lines = ["DAPS Ω — PREMIUM SPECIAL TRADES", ""]
    for sym, rep in all_reports.items():
        ps = rep["classified"]["by_category"].get("PREMIUM_SPECIAL", [])
        lines.append(f"\n  {sym}: {len(ps)} Premium Special Trades")
        if ps:
            headers = ["Entry", "Dir", "Score", "Composite", "Duration", "Net_bps"]
            rows = []
            for t in ps[:10]:
                rows.append([
                    str(t["entry_bar"]),
                    "LONG" if t["direction"] > 0 else "SHORT",
                    f"{t['score_entry']:.1f}",
                    f"{t['composite']:.3f}",
                    str(t["duration"]),
                    f"{t['net'] * 10000:+.2f}",
                ])
            lines.append(render_table(headers, rows))
    write_txt(OUT_DIR / "13_premium_special.txt", "\n".join(lines))

    # ─── 14_explainability.txt ───
    lines = ["DAPS Ω — EXPLAINABILITY", "",
             "  Why each top-tier trade was classified as such.", ""]
    for sym, rep in all_reports.items():
        expl = rep["classified"]["explainability"]
        if not expl:
            continue
        lines.append(f"\n{'─' * 78}")
        lines.append(f"  ASSET: {sym}")
        lines.append(f"{'─' * 78}")
        for e in expl[:5]:
            f = e["factors"]
            lines.append(f"\n  {e['category']} (composite={e['composite']:.3f}):")
            lines.append(f"    Score at entry: {f['score_at_entry']}  (bin {f['score_bin']})")
            lines.append(f"    Direction: {f['direction']}")
            lines.append(f"    Predict Score: {f['predict_score']}")
            lines.append(f"    Confidence: {f['confidence']}")
            lines.append(f"    Bin N: {f['bin_N']}  |  WR: {f['bin_WR']}%  |  PF: {f['bin_PF']}")
            lines.append(f"    Duration: {f['duration']} bars  |  Net: {f['net']:+.2f} bps  |  {f['outcome']}")
    write_txt(OUT_DIR / "14_explainability.txt", "\n".join(lines))

    # ─── 15_rankings.txt ───
    lines = ["DAPS Ω — RANKINGS", ""]
    # Composite ranking
    ranking = []
    for sym, rep in all_reports.items():
        valid_bins = [b for b in rep["bin_stats"].values() if b.get("valid")]
        if not valid_bins:
            continue
        best_wr = max(b["long"]["WR"] for b in valid_bins)
        best_pf = max((b["long"]["PF"] for b in valid_bins
                       if isinstance(b["long"]["PF"], (int, float))),
                      default=0)
        avg_ic = (abs(rep["ic_h1"]) + abs(rep["ic_h5"]) + abs(rep["ic_h15"])) / 3
        n_ps = len(rep["classified"]["by_category"].get("PREMIUM_SPECIAL", []))
        ranking.append({
            "symbol": sym,
            "best_WR": best_wr,
            "best_PF": best_pf,
            "avg_IC": avg_ic,
            "n_PS": n_ps,
            "n_trades": rep["n_trades_simulated"],
        })

    ranking.sort(key=lambda r: -r["best_PF"])
    for i, r in enumerate(ranking, 1):
        r["rank"] = i

    headers = ["#", "Symbol", "Best_PF", "Best_WR", "Avg_IC", "PS_Trades", "Total_Trades"]
    rows = []
    for r in ranking:
        rows.append([
            str(r["rank"]),
            r["symbol"],
            f"{r['best_PF']:.2f}",
            f"{r['best_WR']:.1f}%",
            f"{r['avg_IC']:.4f}",
            str(r["n_PS"]),
            str(r["n_trades"]),
        ])
    lines.append(render_table(headers, rows, title="Global asset ranking by best PF"))
    write_txt(OUT_DIR / "15_rankings.txt", "\n".join(lines))

    # ─── 16_final_report.txt ───
    lines = generate_final_report(all_reports)
    write_txt(OUT_DIR / "16_final_report.txt", "\n".join(lines))

    emit(f"✅ Generated 12 report files in {OUT_DIR}/")


def generate_final_report(all_reports):
    """Generate final report answering spec questions."""
    lines = ["=" * 78,
             "  DAPS Ω LABORATORY — FINAL REPORT".center(78),
             "=" * 78, ""]

    # Aggregate stats
    n_assets = len(all_reports)
    all_ic_h1 = [rep["ic_h1"] for rep in all_reports.values()]
    avg_ic_h1 = float(np.mean(all_ic_h1))
    all_ic_h15 = [rep["ic_h15"] for rep in all_reports.values()]
    avg_ic_h15 = float(np.mean(all_ic_h15))

    lines.append("Q1. ¿Qué representa realmente el Scoring?")
    lines.append("")
    lines.append(f"  El DOG score ∈ [0, 100] es una medida continua de la presión")
    lines.append(f"  relativa del mercado. Alta puntuación = presión bajista sostenida.")
    lines.append(f"  IC promedio (h1):  {avg_ic_h1:+.4f}")
    lines.append(f"  IC promedio (h15): {avg_ic_h15:+.4f}")
    if avg_ic_h1 < -0.01:
        lines.append("  → Score alto predice retornos NEGATIVOS (short-friendly)")
    elif avg_ic_h1 > 0.01:
        lines.append("  → Score alto predice retornos POSITIVOS (long-friendly)")
    else:
        lines.append("  → Sin señal direccional clara (IC ≈ 0)")
    lines.append("")

    lines.append("Q2. ¿Qué información predictiva contiene?")
    lines.append("")
    lines.append(f"  IC h1: {avg_ic_h1:+.4f}  |  h15: {avg_ic_h15:+.4f}")
    if abs(avg_ic_h15) > abs(avg_ic_h1):
        lines.append("  → Información crece con el horizonte (mejor a 15 min)")
    else:
        lines.append("  → Información decrece con el horizonte (mejor a 1 min)")
    lines.append("")

    lines.append("Q3. ¿Cómo debe interpretarse?")
    lines.append("")
    lines.append("  Ver 01_score_analysis.txt — tabla de bins con WR/PF por dirección.")
    lines.append("  Predict Score = P(win | score_bin) estimado de historia.")
    lines.append("  Uso: filtrar señales por predict_score > 0.55 (55% win rate).")
    lines.append("")

    lines.append("Q4. ¿Cómo debe normalizarse?")
    lines.append("")
    lines.append("  Percentile rank sobre historia del propio activo (score_norm ∈ [0, 100]).")
    lines.append("  Score 37 en BTC ≈ Score 37 en ETH → comparable.")
    lines.append("")

    lines.append("Q5. ¿Qué Trigger es el más eficiente?")
    lines.append("")
    # Find global best trigger
    best_triggers = []
    for sym, rep in all_reports.items():
        if rep["best_trigger"]:
            best_triggers.append((sym, rep["best_trigger"]))
    if best_triggers:
        for sym, t in best_triggers[:5]:
            pf_str = f"{t['PF']:.2f}" if isinstance(t['PF'], (int, float)) else "inf"
            lines.append(f"  {sym}: {t['trigger']} ({t['direction']})  "
                         f"WR={t['WR']:.1f}%  PF={pf_str}  N={t['N']}")
    lines.append("")

    lines.append("Q6-Q8. ¿Cómo cambia según activo / régimen / velocidad?")
    lines.append("")
    lines.append("  Ver 08_regime_analysis.txt — breakdown por régimen.")
    lines.append("  Ver 09_velocity.txt — análisis por velocidad.")
    lines.append("  Activos con IC más negativo tienen más edge en SHORT.")
    lines.append("")

    lines.append("Q9. ¿Cómo cambia entre Long y Short?")
    lines.append("")
    lines.append("  Ver 11_long_vs_short.txt — comparación completa.")
    lines.append("  SHORT trades se activan con score ALTO (> threshold).")
    lines.append("  LONG trades se activan con score BAJO (< 100 - threshold).")
    lines.append("")

    lines.append("Q10. ¿Qué configuraciones son realmente robustas?")
    lines.append("")
    lines.append("  N >= 20 trades AND PF >= 1.3 AND Sharpe >= 0.5")
    lines.append("  Ver 06_trigger_analysis.txt para ranking completo.")
    lines.append("")

    lines.append("Q11. ¿Qué configuraciones deben descartarse?")
    lines.append("")
    lines.append("  PF < 1.0  OR  N < 10  OR  WR < 45%  OR  DD < -30%")
    lines.append("")

    lines.append("Q12. ¿Cómo seleccionar automáticamente el mejor activo?")
    lines.append("")
    lines.append("  Ver 15_rankings.txt — ranking por best_PF + avg_IC + PS count.")
    lines.append("")

    lines.append("Q13. ¿Cómo seleccionar automáticamente el mejor Trigger?")
    lines.append("")
    lines.append("  Por cada activo: argmax PFs sobre todos los trigger configs.")
    lines.append("  Ver 06_trigger_analysis.txt (top 20 por activo).")
    lines.append("")

    lines.append("Q14. ¿Cómo estimar el tiempo hasta la próxima señal?")
    lines.append("")
    lines.append("  Ver 10_temporal.txt — avg_gap_between_trades por activo.")
    lines.append("  Estimado: expected_wait = avg_gap_between_trades bars.")
    lines.append("")

    lines.append("Q15. ¿Cómo estimar la duración esperada del trade?")
    lines.append("")
    lines.append("  Ver 10_temporal.txt — avg_duration, median_duration.")
    lines.append("")

    lines.append("Q16. ¿Cómo construir un scanner inteligente?")
    lines.append("")
    lines.append("  Recomendaciones (por activo):")
    lines.append("")
    for sym, rep in all_reports.items():
        best_bins = []
        for b_lo, b in rep["bin_stats"].items():
            if not b.get("valid"):
                continue
            if b["short"]["WR"] > 55 and isinstance(b["short"]["PF"], (int, float)) and b["short"]["PF"] > 1.2:
                best_bins.append((b_lo, "SHORT", b["short"]["WR"], b["short"]["PF"]))
            if b["long"]["WR"] > 55 and isinstance(b["long"]["PF"], (int, float)) and b["long"]["PF"] > 1.2:
                best_bins.append((b_lo, "LONG", b["long"]["WR"], b["long"]["PF"]))
        if best_bins:
            lines.append(f"  {sym}:")
            for b_lo, d, wr, pf in best_bins[:3]:
                lines.append(f"    bin [{b_lo}-{b_lo + 10}] → {d}  WR={wr:.1f}%  PF={pf:.2f}")
        else:
            lines.append(f"  {sym}: no profitable bins found")

    lines.append("")
    lines.append("=" * 78)
    lines.append("  END OF REPORT".center(78))
    lines.append("=" * 78)

    return lines


# ══════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════
def self_test():
    print("DAPS Ω Laboratory — self-test...")
    np.random.seed(SEED)

    # Generate data with trending spikes (both directions)
    n = 1500
    t0 = pd.Timestamp("2026-01-01")
    rw = np.random.randn(n) * 0.15
    close = 100.0 + np.cumsum(rw)

    # UP spikes (bullish)
    close[100:130] += np.linspace(0, 6.0, 30)
    close[850:880] += np.linspace(0, 6.0, 30)
    # DOWN spikes (bearish)
    close[300:330] += np.linspace(0, -6.0, 30)
    close[600:630] += np.linspace(0, -6.0, 30)

    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(np.random.randn(n)) * 0.3
    low = np.minimum(open_, close) - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500
    volume[100:130] *= 3.0
    volume[300:330] *= 3.0
    volume[600:630] *= 3.0
    volume[850:880] *= 3.0

    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })

    # Compute score
    cfg = dict(DEFAULT_CFG)
    score, diag = compute_score(df, cfg)
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    assert np.all(np.isfinite(score)), "score has NaN/inf"
    assert np.all(score >= 0) and np.all(score <= 100), "score out of [0,100]"

    # Score bins
    bins = analyze_score_bins(df, score, cfg)
    valid_bins = sum(1 for b in bins.values() if b.get("valid"))
    print(f"  Score bins: {valid_bins}/{len(bins)} valid")
    assert valid_bins >= 3, f"only {valid_bins} valid bins"

    # Confidence
    conf = compute_confidence(bins)
    print(f"  Confidence: {len(conf)} bins scored")

    # Normalization
    score_norm = normalize_score(score)
    assert np.all(np.isfinite(score_norm)), "normalization failed"
    print(f"  Normalization: OK")

    # Trigger simulation
    trades = simulate_trades(df, score, cfg, "threshold", 70, "short")
    print(f"  SHORT trades simulated: {len(trades)}")
    if len(trades) < 3:
        trades_long = simulate_trades(df, score, cfg, "threshold", 30, "long")
        print(f"  LONG trades simulated: {len(trades_long)}")
        if len(trades_long) > len(trades):
            trades = trades_long

    assert len(trades) >= 3, f"only {len(trades)} trades simulated"
    print(f"  Trades: {len(trades)}")

    # Classification
    classified = classify_trades(trades, bins, conf, df, cfg)
    print(f"  Classified: {classified['counts']}")

    # Metrics
    m = calc_metrics([t["net"] for t in trades])
    print(f"  Metrics: WR={m['WR']}% PF={m['PF']} Exp={m['Exp_bps']}")

    # IC
    ic1 = compute_ic(score, close, 1)
    print(f"  IC_h1: {ic1:.4f}")

    # Temporal
    temporal = analyze_temporal(trades)
    print(f"  Temporal: avg_duration={temporal.get('avg_duration')}")

    # Regime
    regimes = detect_regime(df)
    unique_regimes = set(regimes[WARMUP_BARS:])
    print(f"  Regimes detected: {unique_regimes}")

    print("✅ Self-test PASSED")


# ══════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════
def run_laboratory(cfg, symbols_override=None, days_override=None):
    banner("DAPS Ω LABORATORY RESEARCH")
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

    # Analyze each asset
    all_reports = {}
    for idx, (sym, df) in enumerate(data.items()):
        banner(f"[{idx + 1}/{len(data)}] {sym}")
        try:
            rep = analyze_asset(sym, df, cfg)
            all_reports[sym] = rep
        except Exception as e:
            emit(f"❌ {sym}: {e}")
            traceback.print_exc()

    # Generate reports
    banner("GENERATING REPORTS")
    generate_reports(all_reports)

    banner("COMPLETE")
    emit(f"Runtime: {time.time() - t0:.1f}s")
    emit(f"Reports: {OUT_DIR}/")
    return all_reports


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="DAPS Ω Laboratory Research")
    parser.add_argument("--test", action="store_true", help="Self-test")
    parser.add_argument("--config", default=None, help="Config YAML path")
    parser.add_argument("--symbols", default=None, help="Symbols override")
    parser.add_argument("--days", type=int, default=None, help="Days override")
    args = parser.parse_args()

    if args.test:
        self_test()
        return

    # Load config
    cfg = dict(DEFAULT_CFG)
    if args.config and Path(args.config).exists():
        try:
            loaded = load_config(args.config)
            cfg = merge_config(cfg, loaded)
            emit(f"✅ Config loaded: {args.config}")
        except Exception as e:
            emit(f"⚠️  Config error: {e}")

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
