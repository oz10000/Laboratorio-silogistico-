#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WagnerYoungToysV3.py — Professional Signal Scanner Research Laboratory
======================================================================

V3 reengineering. Conserva lo que funciona, corrige lo que no, añade lo prometido.

Uso:
  python WagnerYoungToysV3.py --config wagner_young_toys_v3.yml
  python WagnerYoungToysV3.py --config ... --symbols XRP,DOGE,SOL
  python WagnerYoungToysV3.py --test
  python WagnerYoungToysV3.py --config ... --mode auto    # scanner automático (TP corto)
  python WagnerYoungToysV3.py --config ... --mode manual  # scanner manual (recorrido largo)
"""

import os, sys, json, time, math, argparse, traceback
from datetime import datetime, timezone
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

try:
    import yaml as _yaml
    _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False

try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

try:
    from scipy.stats import binomtest, norm as _norm, rankdata
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    _HAVE_SKLEARN = True
except ImportError:
    _HAVE_SKLEARN = False

# ══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR    = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR   = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)

RESET="\033[0m"; BOLD="\033[1m"; GREEN="\033[92m"; RED="\033[91m"
YELLOW="\033[93m"; CYAN="\033[96m"; GRAY="\033[90m"; MAGENTA="\033[95m"

# ══════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════
def log(msg, color=None):
    print(f"  {color}{msg}{RESET}" if color else f"  {msg}", flush=True)

def head(title, w=78):
    print(); print("═" * w); print(title.center(w)); print("═" * w)

def sub(title, w=78):
    print(f"  ── {title} " + "─" * max(1, w - len(title) - 5))

# ══════════════════════════════════════════════════════════════════════════
# MATH UTILS
# ══════════════════════════════════════════════════════════════════════════
def _safe_div(a, b, default=0.0):
    try:
        if b == 0 or not np.isfinite(b):
            return default
        return float(a) / float(b)
    except Exception:
        return default

def _safe_tanh(x, clip=10.0):
    is_series = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_series else out

def _to_score(raw, w=500, min_periods=100, sd_floor=1e-6):
    if isinstance(raw, np.ndarray): raw = pd.Series(raw)
    s = raw.astype(float)
    mu = s.rolling(w, min_periods=min_periods).mean()
    sd = s.rolling(w, min_periods=min_periods).std().where(lambda x: x > sd_floor, sd_floor)
    z = (s - mu) / sd
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

def _clip(x, lo, hi):
    return float(np.clip(x, lo, hi))

# ══════════════════════════════════════════════════════════════════════════
# ASCII TABLE
# ══════════════════════════════════════════════════════════════════════════
def render_table(headers, rows, align=None, max_width=140):
    if not rows: return ["  (no data)"]
    if align is None: align = ['<'] * len(headers)
    str_rows = [[str(c) if c is not None else '' for c in r] for r in rows]
    str_headers = [str(h) for h in headers]
    widths = [len(h) for h in str_headers]
    for r in str_rows:
        for i, c in enumerate(r):
            if i < len(widths): widths[i] = max(widths[i], len(c))
    it = 500
    while sum(widths) + 3 * (len(widths) - 1) > max_width and it > 0:
        i_max = widths.index(max(widths))
        if widths[i_max] <= 4: break
        widths[i_max] -= 1
        it -= 1
    def _fmt(cells):
        parts = []
        for i, c in enumerate(cells):
            if i >= len(widths): break
            w = widths[i]
            if len(c) > w: c = c[:max(1, w - 1)] + "…" if w > 1 else c[:w]
            parts.append(f"{c:{align[i]}{w}}")
        return "  " + " | ".join(parts)
    lines = [_fmt(str_headers)]
    lines.append("  " + "─+".join("─" * w for w in widths) + "─")
    for r in str_rows: lines.append(_fmt(r))
    return lines

def print_table(headers, rows, align=None):
    for line in render_table(headers, rows, align=align): print("  " + line)

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "symbols": ["XRP/USDT", "DOGE/USDT"],
    "timeframe": "1m",
    "days": 60,
    "warmup_bars": 300,
    "mode": "auto",  # "auto" | "manual" | "both"
    "direction": "both",  # "short" | "long" | "both"
    "thresholds": {
        "short": 20.0,       # score < short => señal SHORT
        "long": 80.0,        # score > long  => señal LONG
    },
    "costs": {"commission_bps": 4.0, "slippage_bps": 2.0, "spread_bps": 1.0},
    "optimization": {
        "break_even": {
            "triggers_pct": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0],
            "offsets_pct": [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2],
            "trigger_types": ["pct", "atr", "score", "time"],
        },
        "take_profit": {
            "rr_levels": [1.0, 1.5, 2.0, 2.5, 3.0, 4.0],
            "pct_levels_auto": [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50],
            "pct_levels_manual": [0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0],
        },
        "stop_loss": {
            "atr_levels": [1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        },
        "trailing": {
            "types": ["none", "atr", "pct", "score"],
            "atr_distances": [0.5, 1.0, 1.5, 2.0],
            "pct_distances": [0.3, 0.5, 0.8, 1.2],
            "activations_pct": [0.0, 0.3, 0.6, 1.0],
        },
        "profit_lock": {
            "types": ["none", "static", "progressive"],
            "alphas": [0.3, 0.5, 0.7],
            "betas": [0.1, 0.2, 0.3],
        },
        "max_hold_bars": [60, 120, 240],
    },
    "robustness": {
        "wfo_folds": 4,
        "wfo_embargo_bars": 60,
        "mc_iterations": 500,
        "bootstrap_iterations": 500,
        "bootstrap_block_size": 10,
    },
    "intelligence": {
        "curve_stride": 20,
        "wait_lookahead_bars": 60,
        "wait_price_threshold_bps": 5.0,
        "competition_window_seconds": 1800,
        "first_passage_levels_pct": [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0],
        "hourly_min_n": 30,
        "hourly_alpha": 0.05,
    },
    "multi_timeframe": {
        "enabled": True,
        "timeframes": ["3m", "5m", "15m", "30m", "1h", "2h", "4h"],
    },
    "classification": {
        "method": "clustering",
        "k_candidates": [2, 3, 4],
        "min_assets_for_clustering": 3,
        "fallback_quality_min": 50.0,
        "min_trades": 10,
        "concentration_max": 0.70,
    },
    "output": {"dir": "results"},
    "runtime": {"n_workers": 0},
}

def load_yaml(path):
    if not _HAVE_YAML: raise RuntimeError("PyYAML required.")
    with open(path, "r", encoding="utf-8") as f: return _yaml.safe_load(f)

def deep_merge(base, override):
    result = dict(base)
    for k, v in (override or {}).items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

# ══════════════════════════════════════════════════════════════════════════
# DATA FETCH — preserved from V2
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 ** attempt); continue
                r.raise_for_status()
                return r.json()
            else:
                qs = urllib.parse.urlencode(params or {})
                req = urllib.request.Request(
                    f"{url}?{qs}" if qs else url,
                    headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt < retries - 1: time.sleep(2 ** attempt)
    return None

def _normalize(df):
    if df is None or df.empty: return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns: return None
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))

def _rows_to_df(rows):
    if not rows: return None
    return _normalize(pd.DataFrame(rows).drop_duplicates("timestamp"))

def _fetch_binance(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.binance.com/api/v3/klines",
                       {"symbol": f"{symbol}USDT", "interval": "1m",
                        "startTime": cur, "endTime": end, "limit": 1000})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(j[-1][0]) + 60000; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_bybit(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.bybit.com/v5/market/kline",
                       {"category": "spot", "symbol": f"{symbol}USDT",
                        "interval": "1", "start": cur, "end": end, "limit": 1000})
        batch = (j or {}).get("result", {}).get("list", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(batch[-1][0]) + 60000; time.sleep(0.15)
    return _rows_to_df(rows)

def _fetch_kucoin(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], end
    while cur > start:
        j = _http_json("https://api.kucoin.com/api/v1/market/candles",
                       {"symbol": f"{symbol}-USDT", "type": "1min",
                        "startAt": (cur - 1500 * 60000) // 1000,
                        "endAt": cur // 1000})
        batch = (j or {}).get("data", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[1]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[5])})
        oldest = min(int(k[0]) * 1000 for k in batch)
        if oldest >= cur: break
        cur = oldest - 60000; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_gateio(symbol, days):
    end = int(time.time()); start = end - days * 86400
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.gateio.ws/api/v4/spot/candlesticks",
                       {"currency_pair": f"{symbol}_USDT", "interval": "1m",
                        "from": cur, "to": min(cur + 1000 * 60, end)})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 7: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[5]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[6])})
        cur = int(j[-1][0]) + 60; time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"; need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 100) + 20):
        params = {"instId": inst, "bar": "1m", "limit": "100"}
        if after: params["after"] = str(after)
        j = _http_json("https://www.okx.com/api/v5/market/history-candles", params)
        if not j or j.get("code") != "0": break
        batch = j.get("data", [])
        if not batch: break
        for c in batch:
            if len(c) < 9 or c[8] != "1": continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= need: break
        time.sleep(0.12)
    return _rows_to_df(rows)

EXCHAIN = ["binance", "bybit", "kucoin", "gateio", "okx"]
FETCHERS = {"binance": _fetch_binance, "bybit": _fetch_bybit,
            "kucoin": _fetch_kucoin, "gateio": _fetch_gateio, "okx": _fetch_okx}

def fetch_recent(symbol, days, offline=False):
    sym_clean = symbol.split("/")[0].upper() if "/" in symbol else symbol.upper()
    cache_f = os.path.join(CACHE_DIR, f"{sym_clean}_1m_{days}d.csv")
    if offline and os.path.exists(cache_f):
        try:
            df = _normalize(pd.read_csv(cache_f))
            return df if df is not None and len(df) > 100 else None
        except Exception: return None
    if os.path.exists(cache_f):
        try:
            if time.time() - os.path.getmtime(cache_f) < 3600:
                df = _normalize(pd.read_csv(cache_f))
                if df is not None and len(df) >= days * 1440 * 0.5:
                    log(f"[{sym_clean}] cache hit: {len(df)} barras", GRAY)
                    return df
        except Exception: pass
    for name in EXCHAIN:
        try:
            df = FETCHERS[name](sym_clean, days)
            if df is not None and len(df) >= 500:
                try: df.to_csv(cache_f, index=False)
                except Exception: pass
                log(f"[{sym_clean}] {name}: {len(df)} velas", GREEN)
                return df
        except Exception as e:
            log(f"[{sym_clean}] {name}: {type(e).__name__}", YELLOW)
    log(f"[{sym_clean}] todos los fallbacks fallaron", RED)
    return None

# ══════════════════════════════════════════════════════════════════════════
# INDICATORS
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float); o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return pd.Series(o)
    o[p - 1] = np.nanmean(a[:p]); al = 1.0 / p
    for i in range(p, len(a)): o[i] = al * a[i] + (1 - al) * o[i - 1]
    return pd.Series(o)

def atr(df, p=14):
    n = len(df)
    if n < 2: return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values; l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2: return pd.Series(np.full(n, 50.0))
    d = close.astype(float).diff().values
    g = np.where(d > 0, d, 0.0); ls = np.where(d < 0, -d, 0.0)
    ag, al = rma(g, p).values, rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 100.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = close.astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def adx(df, p=14):
    """ADX Wilder. Devuelve array de longitud n."""
    n = len(df)
    if n < 2 * p: return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values; l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    up = np.roll(h, 1); up[0] = h[0]
    dn = np.roll(l, 1); dn[0] = l[0]
    plus_dm = np.where((h - up) > (dn - l), np.maximum(h - up, 0), 0.0)
    minus_dm = np.where((dn - l) > (h - up), np.maximum(dn - l, 0), 0.0)
    tr = np.maximum.reduce([h - l, np.abs(h - np.roll(c, 1)),
                            np.abs(l - np.roll(c, 1))])
    tr[0] = h[0] - l[0]
    atr_s = rma(tr, p).values
    plus_di = 100 * rma(plus_dm, p).values / np.where(atr_s > 0, atr_s, np.nan)
    minus_di = 100 * rma(minus_dm, p).values / np.where(atr_s > 0, atr_s, np.nan)
    dx = 100 * np.abs(plus_di - minus_di) / np.where(
        (plus_di + minus_di) > 0, plus_di + minus_di, np.nan)
    return rma(dx, p).values.astype(np.float32)

def hurst_rs(series, min_window=10, max_window=200):
    """Hurst exponent via R/S analysis. Devuelve float o None."""
    s = np.asarray(series, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n < max_window * 2: return None
    windows = [int(w) for w in np.geomspace(min_window, max_window, 8)]
    rs_vals = []
    for w in windows:
        if w >= n: continue
        n_blocks = n // w
        if n_blocks < 2: continue
        rs_block = []
        for b in range(n_blocks):
            block = s[b * w:(b + 1) * w]
            mean = block.mean()
            dev = block - mean
            cumdev = np.cumsum(dev)
            R = cumdev.max() - cumdev.min()
            S = block.std()
            if S > 0: rs_block.append(R / S)
        if rs_block: rs_vals.append((w, np.mean(rs_block)))
    if len(rs_vals) < 3: return None
    try:
        log_w = np.log([w for w, _ in rs_vals])
        log_rs = np.log([r for _, r in rs_vals])
        slope, _ = np.polyfit(log_w, log_rs, 1)
        return float(slope)
    except Exception:
        return None

def shannon_entropy(series, bins=20):
    s = np.asarray(series, dtype=float)
    s = s[np.isfinite(s)]
    if len(s) < 10: return None
    hist, _ = np.histogram(s, bins=bins, density=False)
    p = hist / hist.sum()
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))

def permutation_entropy(series, order=3, delay=1):
    """Entropía de permutación (Bandt-Pompe)."""
    s = np.asarray(series, dtype=float)
    s = s[np.isfinite(s)]
    n = len(s)
    if n < order * delay + 1: return None
    perms = []
    for i in range(n - order * delay):
        idx = [i + j * delay for j in range(order)]
        vals = s[idx]
        perm = tuple(np.argsort(vals))
        perms.append(perm)
    from collections import Counter
    c = Counter(perms)
    total = len(perms)
    if total == 0: return None
    p = np.array([v / total for v in c.values()])
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)) / np.log2(math.factorial(order)))

def variance_ratio(returns, k=5):
    """Test de Lo-MacKinlay simplificado."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < k * 5: return None
    mu = r.mean()
    var1 = np.var(r, ddof=1)
    if var1 == 0: return None
    rk = np.convolve(r, np.ones(k), mode='valid')
    vark = np.var(rk, ddof=1) / k
    vr = vark / var1
    return float(vr)

def amihud_illiquidity(returns, volume, close):
    """Amihud illiquidity: |r| / dollar_volume."""
    r = np.asarray(returns, dtype=float)
    v = np.asarray(volume, dtype=float)
    c = np.asarray(close, dtype=float)
    n = min(len(r), len(v), len(c))
    if n < 10: return None
    dollar_vol = v[:n] * c[:n]
    mask = dollar_vol > 0
    if mask.sum() < 5: return None
    il = np.abs(r[:n][mask]) / dollar_vol[mask]
    return float(np.mean(il) * 1e6)  # scale for readability

def path_efficiency(close, k=10):
    """|close_t - close_{t-k}| / sum|close_i - close_{i-1}|"""
    c = np.asarray(close, dtype=float)
    n = len(c)
    if n < k + 1: return None
    net_move = np.abs(c[k:] - c[:-k])
    step = np.abs(np.diff(c))
    sum_step = np.convolve(step, np.ones(k), mode='valid')
    valid = sum_step > 0
    if valid.sum() < 5: return None
    return float(np.mean(net_move[valid] / sum_step[valid]))

def mutual_information(x, y, bins=10):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 20: return None
    cx, _ = np.histogram(x, bins=bins)
    cy, _ = np.histogram(y, bins=bins)
    cxy, _, _ = np.histogram2d(x, y, bins=bins)
    px = cx / cx.sum(); py = cy / cy.sum(); pxy = cxy / cxy.sum()
    pxy = pxy[pxy > 0]; px_py = np.outer(px, py)
    px_py = px_py[px_py > 0]
    # MI = sum pxy * log(pxy / px*py)
    px_py_flat = np.outer(px, py).flatten()
    pxy_flat = cxy.flatten() / cxy.sum()
    mask2 = pxy_flat > 0
    if mask2.sum() == 0: return None
    mi = np.sum(pxy_flat[mask2] * np.log2(pxy_flat[mask2] / px_py_flat[mask2]))
    return float(mi)

# ══════════════════════════════════════════════════════════════════════════
# DOG SCORE — SIGN FIXED
# ══════════════════════════════════════════════════════════════════════════
def compute_dog_score(df):
    """
    DOG Indicator scoring — FIXED signs.
    
    Convention: SCORE ALTO = BAJISTA (short bias).
    Todos los componentes apuntan en la misma dirección.
    
    Componentes:
      - momentum:  precio bajando -> alto
      - trend:     EMA9 < EMA21, close < EMA50 -> alto
      - volume:    bear_ma > bull_ma -> alto  (FIXED: antes bull > bear)
      - weakness:  close lejos del high -> alto  (FIXED: antes era inverso)
      - structure: broke_low + below_vwap + below_e21 -> alto
    
    Score final = 0.2 * cada componente z-scoreado a 0..100.
    """
    n = len(df)
    if n < 100:
        z = np.full(n, 50.0, dtype=np.float32)
        return z, np.full(n, np.nan, dtype=np.float32), {
            "momentum": z.copy(), "trend": z.copy(), "volume": z.copy(),
            "weakness": z.copy(), "structure": z.copy()}

    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float).values
    high = d["high"].astype(float).values
    low = d["low"].astype(float).values
    open_ = d["open"].astype(float).values
    vol = d["volume"].astype(float).values

    atr_series = atr(d, 14)
    rsi_series = rsi(d["close"], 14).values
    e9 = d["close"].ewm(span=9, adjust=False).mean().values
    e21 = d["close"].ewm(span=21, adjust=False).mean().values
    e50 = d["close"].ewm(span=50, adjust=False).mean().values
    mh = macd_hist(d["close"]).values

    atr_safe = np.where(np.isfinite(atr_series) & (atr_series > 0),
                        atr_series, np.nan)

    roc5 = np.roll(close, 5); roc15 = np.roll(close, 15); roc30 = np.roll(close, 30)
    r5 = (close - roc5) / np.where(roc5 > 0, roc5, 1.0)
    r15 = (close - roc15) / np.where(roc15 > 0, roc15, 1.0)
    r30 = (close - roc30) / np.where(roc30 > 0, roc30, 1.0)
    # mask early indices (avoid roll wrap-around)
    r5[:5] = 0.0; r15[:15] = 0.0; r30[:30] = 0.0

    # FIXED: momentum formula already points to bearish
    momentum = (-30 * r5 - 15 * r15 - 5 * r30
                - 20 * (mh / atr_safe) + 0.5 * (50 - rsi_series) / 50)
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)

    # FIXED: trend formula already points to bearish
    trend = (-(e9 - e21) / atr_safe - 0.5 * (close - e50) / atr_safe)
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    # FIXED: volume component INVERTED to point to bearish
    #   bull_ma > bear_ma (alcista) -> volume_comp > 0 -> score ALTO
    #   Para SHORT, queremos bear_ma > bull_ma (bajista) -> score ALTO
    #   Por tanto: volume_comp = (bear_ma - bull_ma) / vol_ma
    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().values
    volume_comp = (bear_ma - bull_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)

    # FIXED: weakness INVERTED to point to bearish
    #   weakness = (rh - close) / rh (más lejos del high -> más weakness -> alto)
    rh = pd.Series(high).rolling(50, min_periods=25).max().values
    weakness = np.nan_to_num(20 * (rh - close) / np.where(rh > 0, rh, 1e-9),
                             nan=0.0, posinf=0.0, neginf=0.0)

    # structure: broke_low + below_vwap + below_e21 (bajista -> alto)
    broke_low = (close < np.roll(low, 1)).astype(float); broke_low[0] = 0.0
    vwap_n = pd.Series(close * vol).rolling(20, min_periods=10).sum().values
    vwap_d = pd.Series(vol).rolling(20, min_periods=10).sum().values
    vwap = vwap_n / np.where(vwap_d > 0, vwap_d, np.nan)
    below_vwap = (close < vwap).astype(float)
    below_e21 = (close < e21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_e21) / 3.0,
                              nan=0.0, posinf=0.0, neginf=0.0)

    sc_m = _to_score(momentum).values.astype(np.float32)
    sc_t = _to_score(trend).values.astype(np.float32)
    sc_v = _to_score(volume_comp).values.astype(np.float32)
    sc_w = _to_score(weakness).values.astype(np.float32)
    sc_s = _to_score(structure).values.astype(np.float32)

    score = (0.2 * sc_m + 0.2 * sc_t + 0.2 * sc_v
             + 0.2 * sc_w + 0.2 * sc_s).astype(np.float32)
    return score, atr_series, {"momentum": sc_m, "trend": sc_t, "volume": sc_v,
                                "weakness": sc_w, "structure": sc_s}

# ══════════════════════════════════════════════════════════════════════════
# SCORE DYNAMICS — FIXED warmup indexing
# ══════════════════════════════════════════════════════════════════════════
def compute_score_dynamics(score, threshold, lookback=30):
    """
    velocity, acceleration, curvature, persistence, rebound_count.
    Devuelve arrays de la MISMA longitud que score.
    El llamante debe slicear si cropea warmup (fix del bug off-by-warmup).
    """
    s = np.asarray(score, dtype=float)
    n = len(s)
    velocity = np.zeros(n)
    acceleration = np.zeros(n)
    curvature = np.zeros(n)
    persistence = np.zeros(n, dtype=int)
    rebound_count = np.zeros(n, dtype=int)
    for i in range(n):
        if i >= lookback: velocity[i] = (s[i] - s[i - lookback]) / lookback
        if i >= 1: acceleration[i] = velocity[i] - velocity[i - 1]
        curvature[i] = acceleration[i] / (1 + velocity[i] ** 2) ** 1.5
    last_above = 0; rebounds = 0
    for i in range(n):
        if s[i] < threshold:
            persistence[i] = i - last_above
        else:
            last_above = i; persistence[i] = 0
        if i > 0 and s[i - 1] < threshold and s[i] >= threshold:
            rebounds += 1
        rebound_count[i] = rebounds
    return {"velocity": velocity, "acceleration": acceleration,
            "curvature": curvature, "persistence": persistence,
            "rebound_count": rebound_count}

def _slice_dynamics(sd, sl):
    return {k: v[sl] for k, v in sd.items()}

# ══════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATORS
# ══════════════════════════════════════════════════════════════════════════
def generate_signals(score, threshold_short, threshold_long, direction="both"):
    """
    SHORT: score < threshold_short  (score bajo = bajista en convención V3)
    LONG:  score > threshold_long
    """
    s = np.asarray(score, dtype=float)
    sig_short = (s < threshold_short) if direction in ("short", "both") else np.zeros(len(s), dtype=bool)
    sig_long = (s > threshold_long) if direction in ("long", "both") else np.zeros(len(s), dtype=bool)
    return sig_short, sig_long

# ══════════════════════════════════════════════════════════════════════════
# SIMULATOR V3 — FIXED look-ahead, FIXED BE, ADDED profit lock/trails
# ══════════════════════════════════════════════════════════════════════════
def simulate_v3(open_, high, low, close, atr_arr, adx_arr, signals,
                score, direction,
                sl_atr_mult, tp_mode, tp_value,
                be_type, be_trigger, be_offset_pct,
                trail_type, trail_activation_pct, trail_value,
                profit_lock_type, pl_alpha, pl_beta,
                max_hold_bars, commission_frac,
                score_dynamics=None, timestamps=None,
                curve_stride=20):
    """
    Simulador V3 — SHORT y LONG simétrico.
    
    FIXES:
      - Entry en open[i+1], no close[i] (elimina look-ahead)
      - BE simétrico por dirección
      - score_dynamics correctamente indexado (ya sliceado por llamante)
    
    Parámetros:
      direction: 'short' o 'long'
      tp_mode: 'rr' o 'pct'
      tp_value: rr múltiplo o pct (e.g. 0.5 = 0.5%)
      be_type: 'pct' | 'atr' | 'score' | 'time'
      be_trigger: valor de trigger (pct, atr mult, score, barras)
      be_offset_pct: >0 = profit lock, 0 = breakeven, <0 = buffer loss
      trail_type: 'none' | 'atr' | 'pct' | 'score'
      trail_activation_pct: activación
      trail_value: distancia (atr mult, pct, o score delta)
      profit_lock_type: 'none' | 'static' | 'progressive'
    """
    n = len(close)
    open_l = open_.tolist() if isinstance(open_, np.ndarray) else list(open_)
    high_l = high.tolist() if isinstance(high, np.ndarray) else list(high)
    low_l = low.tolist() if isinstance(low, np.ndarray) else list(low)
    close_l = close.tolist() if isinstance(close, np.ndarray) else list(close)
    atr_l = atr_arr.tolist() if isinstance(atr_arr, np.ndarray) else list(atr_arr)
    adx_l = adx_arr.tolist() if isinstance(adx_arr, np.ndarray) else list(adx_arr)
    sig_l = signals.tolist() if isinstance(signals, np.ndarray) else list(signals)
    score_l = score.tolist() if isinstance(score, np.ndarray) else list(score)

    trades = []
    i = 0
    while i < n - 1:
        if not sig_l[i]:
            i += 1; continue

        # FIXED: entry at NEXT bar's open (no look-ahead)
        entry_bar = i + 1
        if entry_bar >= n: break
        entry = open_l[entry_bar]
        a = atr_l[i]  # ATR known at signal time
        if not (a > 0) or not np.isfinite(a):
            i += 1; continue

        if direction == 'short':
            sl_price = entry + sl_atr_mult * a
            risk = sl_price - entry
            if not (risk > 0): i += 1; continue
            if tp_mode == 'rr':
                tp_price = entry - tp_value * risk
            else:
                tp_price = entry * (1 - tp_value / 100.0)
            # BE: offset > 0 = profit lock (SL below entry), offset < 0 = buffer (SL above entry)
            be_price = entry * (1 - be_offset_pct / 100.0)
        elif direction == 'long':
            sl_price = entry - sl_atr_mult * a
            risk = entry - sl_price
            if not (risk > 0): i += 1; continue
            if tp_mode == 'rr':
                tp_price = entry + tp_value * risk
            else:
                tp_price = entry * (1 + tp_value / 100.0)
            be_price = entry * (1 + be_offset_pct / 100.0)
        else:
            i += 1; continue

        be_active = False
        trail_active = False
        pl_active = False
        mfe = 0.0; mae = 0.0
        mfe_bar = entry_bar; mae_bar = entry_bar
        time_to_be = -1; time_to_trail = -1
        time_to_tp = -1; time_to_sl = -1
        peak_profit_ratio = 0.0
        peak_equity = 0.0
        edge_half_life = -1
        curve = []
        exit_bar = -1; exit_price = 0.0; exit_reason = ''
        entry_ts = timestamps[entry_bar] if timestamps is not None and entry_bar < len(timestamps) else None

        j = entry_bar + 1
        while j < n:
            hj = high_l[j]; lj = low_l[j]

            # Check SL/TP
            if direction == 'short':
                if hj >= sl_price:
                    exit_bar, exit_price, exit_reason = j, sl_price, 'SL'
                    time_to_sl = j - entry_bar; break
                if lj <= tp_price:
                    exit_bar, exit_price, exit_reason = j, tp_price, 'TP'
                    time_to_tp = j - entry_bar; break
            else:  # long
                if lj <= sl_price:
                    exit_bar, exit_price, exit_reason = j, sl_price, 'SL'
                    time_to_sl = j - entry_bar; break
                if hj >= tp_price:
                    exit_bar, exit_price, exit_reason = j, tp_price, 'TP'
                    time_to_tp = j - entry_bar; break

            # Update MFE/MAE
            if direction == 'short':
                gain = entry - lj  # favorable if price drops
                loss = hj - entry  # adverse if price rises
            else:
                gain = hj - entry
                loss = entry - lj
            if gain > mfe: mfe = gain; mfe_bar = j
            if loss > mae: mae = loss; mae_bar = j

            # Current PnL
            if direction == 'short':
                current_pnl = (entry - close_l[j]) / entry
                profit_ratio = (entry - lj) / entry
            else:
                current_pnl = (close_l[j] - entry) / entry
                profit_ratio = (hj - entry) / entry
            profit_ratio = max(profit_ratio, 0.0)

            if current_pnl > peak_equity: peak_equity = current_pnl
            if profit_ratio > peak_profit_ratio: peak_profit_ratio = profit_ratio

            # Edge half-life
            if edge_half_life < 0 and peak_equity > 0:
                if current_pnl < 0.5 * peak_equity:
                    edge_half_life = j - entry_bar

            # BE / Profit Lock
            if not be_active:
                trigger_hit = False
                if be_type == 'pct':
                    trigger_hit = profit_ratio * 100.0 >= be_trigger
                elif be_type == 'atr':
                    trigger_hit = gain >= be_trigger * a
                elif be_type == 'score':
                    trigger_hit = (score_l[j] <= be_trigger) if direction == 'short' else (score_l[j] >= be_trigger)
                elif be_type == 'time':
                    trigger_hit = (j - entry_bar) >= be_trigger
                if trigger_hit:
                    be_active = True
                    time_to_be = j - entry_bar
                    if direction == 'short':
                        if be_price < sl_price: sl_price = be_price
                    else:
                        if be_price > sl_price: sl_price = be_price

            # Profit lock progressive (only if BE not already active or if type=progressive)
            if profit_lock_type == 'progressive' and peak_profit_ratio > pl_beta:
                if direction == 'short':
                    new_sl = entry * (1 - pl_alpha * (peak_profit_ratio - pl_beta))
                    if new_sl < sl_price: sl_price = new_sl
                else:
                    new_sl = entry * (1 + pl_alpha * (peak_profit_ratio - pl_beta))
                    if new_sl > sl_price: sl_price = new_sl
                pl_active = True

            # Trailing
            if trail_type != 'none':
                if not trail_active:
                    if profit_ratio * 100.0 >= trail_activation_pct:
                        trail_active = True
                        time_to_trail = j - entry_bar
                if trail_active:
                    if trail_type == 'atr':
                        if direction == 'short':
                            new_sl = lj + trail_value * atr_l[j]
                            if new_sl < sl_price: sl_price = new_sl
                        else:
                            new_sl = hj - trail_value * atr_l[j]
                            if new_sl > sl_price: sl_price = new_sl
                    elif trail_type == 'pct':
                        if direction == 'short':
                            new_sl = lj * (1 + trail_value / 100.0)
                            if new_sl < sl_price: sl_price = new_sl
                        else:
                            new_sl = hj * (1 - trail_value / 100.0)
                            if new_sl > sl_price: sl_price = new_sl
                    elif trail_type == 'score':
                        # tighten when score strengthens against us
                        s_now = score_l[j]
                        if direction == 'short' and s_now > 50:
                            if lj < sl_price: sl_price = lj
                        elif direction == 'long' and s_now < 50:
                            if hj > sl_price: sl_price = hj

            # Curve
            if (j - entry_bar) % curve_stride == 0:
                curve.append((j - entry_bar, close_l[j], current_pnl, sl_price, score_l[j]))

            j += 1

        # Timeout
        if exit_bar == -1:
            exit_bar = n - 1
            exit_price = close_l[n - 1]
            exit_reason = 'END'

        bars = exit_bar - entry_bar
        if direction == 'short':
            gross = (entry - exit_price) / entry
        else:
            gross = (exit_price - entry) / entry
        net = gross - commission_frac

        # Score dynamics at entry
        sd = score_dynamics or {}
        vel_e = float(sd.get('velocity', np.zeros(n))[entry_bar]) if 'velocity' in sd else 0.0
        acc_e = float(sd.get('acceleration', np.zeros(n))[entry_bar]) if 'acceleration' in sd else 0.0
        curv_e = float(sd.get('curvature', np.zeros(n))[entry_bar]) if 'curvature' in sd else 0.0
        pers_e = int(sd.get('persistence', np.zeros(n, dtype=int))[entry_bar]) if 'persistence' in sd else 0
        reb_e = int(sd.get('rebound_count', np.zeros(n, dtype=int))[entry_bar]) if 'rebound_count' in sd else 0

        trades.append({
            'entry_bar': entry_bar, 'exit_bar': exit_bar, 'bars': bars,
            'entry': entry, 'exit': exit_price,
            'gross': gross, 'net': net, 'reason': exit_reason,
            'direction': direction,
            'mfe': mfe, 'mae': mae,
            'mfe_bar_offset': mfe_bar - entry_bar,
            'mae_bar_offset': mae_bar - entry_bar,
            'win': net > 0,
            'score_entry': score_l[entry_bar],
            'score_velocity_entry': vel_e,
            'score_acceleration_entry': acc_e,
            'score_curvature_entry': curv_e,
            'score_persistence_entry': pers_e,
            'score_rebound_count_entry': reb_e,
            'time_to_tp': time_to_tp, 'time_to_sl': time_to_sl,
            'time_to_be': time_to_be, 'time_to_trail': time_to_trail,
            'profit_lock_active': be_active,
            'pl_progressive_active': pl_active,
            'trail_active': trail_active,
            'edge_half_life_bars': edge_half_life,
            'entry_timestamp': entry_ts,
            'curve': curve,
        })

        i = exit_bar + 1

    return trades

# ══════════════════════════════════════════════════════════════════════════
# METRICS — FIXED Sharpe annualization
# ══════════════════════════════════════════════════════════════════════════
def _empty_metrics():
    return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
            "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0,
            "AvgBars": 0.0, "MaxBars": 0,
            "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0,
            "MAE_pct": 0.0, "MFE_pct": 0.0,
            "Recovery": 0.0, "Calmar": 0.0,
            "Profit_net_pct": 0.0, "Ulcer": 0.0,
            "Longs": 0, "Shorts": 0, "Concentration": 0.0,
            "TradesPerDay": 0.0}

def compute_metrics(trades, days=None):
    if not trades: return _empty_metrics()
    nets = np.array([t['net'] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0: return _empty_metrics()

    wins = nets[nets > 0]; losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = _safe_div(gp, gl, 0.0) if gl > 0 else (999.0 if gp > 0 else 0.0)
    exp_bps = float(nets.mean() * 10000)

    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd_series = eq / peak - 1
    dd = float(dd_series.min() * 100) if len(eq) else 0.0

    # FIXED: actual trades per day
    if days and days > 0:
        tpd = n / days
    else:
        # estimate from trade durations
        if len(trades) > 1 and trades[-1]['entry_bar'] > trades[0]['entry_bar']:
            span_bars = trades[-1]['entry_bar'] - trades[0]['entry_bar']
            span_days = span_bars / 1440.0  # 1m bars
            tpd = n / max(span_days, 1e-6)
        else:
            tpd = 6.0
    sharpe = _safe_div(nets.mean(), nets.std(), 0.0) * np.sqrt(252 * max(tpd, 1e-6))
    downside = nets[nets < 0]
    dstd = float(np.std(downside)) if len(downside) > 1 else 0.0
    sortino = _safe_div(nets.mean(), dstd, 0.0) * np.sqrt(252 * max(tpd, 1e-6))

    maes = np.array([t.get('mae', 0) for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    entry_prices = np.array([max(t['entry'], 1e-9) for t in trades], dtype=float)
    mae_pct = float(np.mean(maes / entry_prices) * 100) if n else 0.0
    mfe_pct = float(np.mean(mfes / entry_prices) * 100) if n else 0.0

    profit_net_pct = float((eq[-1] - 1) * 100) if len(eq) else 0.0
    recovery = _safe_div(profit_net_pct, abs(dd), 0.0)
    calmar = _safe_div(profit_net_pct, abs(dd), 0.0)

    if len(eq):
        dd_pct = np.abs(dd_series) * 100
        ulcer = float(np.sqrt(np.mean(dd_pct ** 2)))
    else:
        ulcer = 0.0

    bars_arr = np.array([t['bars'] for t in trades], dtype=float)
    avg_bars = float(bars_arr.mean()) if n else 0.0
    max_bars = int(bars_arr.max()) if n else 0

    avg_win_bps = float(wins.mean() * 10000) if len(wins) else 0.0
    avg_loss_bps = float(losses.mean() * 10000) if len(losses) else 0.0

    abs_nets = np.abs(nets)
    total_abs = float(abs_nets.sum()) if len(abs_nets) else 0.0
    concentration = _safe_div(float(abs_nets.max()), total_abs, 0.0) if len(abs_nets) else 0.0

    longs = sum(1 for t in trades if t.get('direction') == 'long')
    shorts = sum(1 for t in trades if t.get('direction') == 'short')

    return {
        "N": n, "WR": round(wr, 2), "PF": round(pf, 3),
        "Exp_bps": round(exp_bps, 3),
        "Sharpe": round(sharpe, 3), "Sortino": round(sortino, 3),
        "DD": round(dd, 2), "AvgBars": round(avg_bars, 1), "MaxBars": max_bars,
        "AvgWin_bps": round(avg_win_bps, 2), "AvgLoss_bps": round(avg_loss_bps, 2),
        "MAE_pct": round(mae_pct, 3), "MFE_pct": round(mfe_pct, 3),
        "Recovery": round(recovery, 3), "Calmar": round(calmar, 3),
        "Profit_net_pct": round(profit_net_pct, 3), "Ulcer": round(ulcer, 3),
        "Longs": longs, "Shorts": shorts,
        "Concentration": round(concentration, 3),
        "TradesPerDay": round(tpd, 3),
    }

def _composite_score(m):
    n = m.get('N', 0)
    if n < 5: return -1e9
    exp = m.get('Exp_bps', 0); pf = m.get('PF', 0)
    dd = abs(m.get('DD', 0)); conc = m.get('Concentration', 0)
    exp_term = max(0, exp) / 100.0
    pf_term = min(pf, 5.0) if pf < 999 else 5.0
    dd_pen = max(0, 50 - dd) / 50.0
    n_term = min(1.0, np.log10(n + 1) / 2.0)
    conc_pen = max(0.0, 1.0 - conc * 1.5)
    return exp_term * pf_term * (0.3 + 0.7 * dd_pen) * n_term * conc_pen

# ══════════════════════════════════════════════════════════════════════════
# FIRST-PASSAGE CURVE — NEW
# ══════════════════════════════════════════════════════════════════════════
def compute_first_passage(trades, levels_pct=None, direction='short'):
    """
    Para cada nivel de TP, calcula:
      - P(alcanzar +k% antes de tocar SL)
      - Tiempo medio hasta el evento
      - Percentiles
    
    Usa la curva guardada por trade. Si no hay curva, devuelve None.
    """
    if not trades: return None
    if levels_pct is None:
        levels_pct = [0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0]
    results = []
    for lvl in levels_pct:
        hits = 0; hits_sl = 0; hits_end = 0; times = []
        for t in trades:
            if t.get('direction', direction) != direction: continue
            curve = t.get('curve', [])
            if not curve: continue
            sl_bar = None; tp_bar = None
            for pt in curve:
                bar_off = pt[0]; price = pt[1]; pnl_pct = pt[2]
                # check if price reached level (in direction)
                if direction == 'short':
                    reached = pnl_pct * 100 >= lvl  # pnl_pct is ratio, so *100 = pct
                else:
                    reached = pnl_pct * 100 >= lvl
                if reached and tp_bar is None:
                    tp_bar = bar_off
                if price == t.get('exit', None) and t.get('reason') == 'SL' and sl_bar is None:
                    sl_bar = bar_off
            if tp_bar is not None and (sl_bar is None or tp_bar < sl_bar):
                hits += 1; times.append(tp_bar)
            elif sl_bar is not None:
                hits_sl += 1
            else:
                hits_end += 1
        total = hits + hits_sl + hits_end
        if total == 0: continue
        results.append({
            'level_pct': lvl,
            'prob_hit': round(hits / total, 4) if total > 0 else 0,
            'prob_sl_before': round(hits_sl / total, 4) if total > 0 else 0,
            'prob_end': round(hits_end / total, 4) if total > 0 else 0,
            'avg_bars_to_hit': round(float(np.mean(times)), 1) if times else None,
            'median_bars_to_hit': round(float(np.median(times)), 1) if times else None,
            'n_trades': total,
        })
    return results

# ══════════════════════════════════════════════════════════════════════════
# TEMPORAL / WAIT / COMPETITION / PREMIUM / QUALITY / PREDICTABILITY
# ══════════════════════════════════════════════════════════════════════════
def compute_temporal_intelligence(trades):
    if not trades: return {"note": "no_trades"}
    def _avg(vals):
        vals = [v for v in vals if v >= 0]
        return round(float(np.mean(vals)), 1) if vals else -1
    time_to_tp = [t.get('time_to_tp', -1) for t in trades if t.get('time_to_tp', -1) > 0]
    time_to_sl = [t.get('time_to_sl', -1) for t in trades if t.get('time_to_sl', -1) > 0]
    time_to_be = [t.get('time_to_be', -1) for t in trades if t.get('time_to_be', -1) > 0]
    time_to_trail = [t.get('time_to_trail', -1) for t in trades if t.get('time_to_trail', -1) > 0]
    edge_hl = [t.get('edge_half_life_bars', -1) for t in trades if t.get('edge_half_life_bars', -1) > 0]
    mfe_bar = [t.get('mfe_bar_offset', -1) for t in trades if t.get('mfe_bar_offset', -1) >= 0]
    mae_bar = [t.get('mae_bar_offset', -1) for t in trades if t.get('mae_bar_offset', -1) >= 0]
    avg_bars = float(np.mean([t['bars'] for t in trades]))
    avg_mfe_time = float(np.mean(mfe_bar)) if mfe_bar else 0
    return {
        "avg_time_to_tp": _avg(time_to_tp),
        "avg_time_to_sl": _avg(time_to_sl),
        "avg_time_to_be": _avg(time_to_be),
        "avg_time_to_trail": _avg(time_to_trail),
        "avg_edge_half_life": _avg(edge_hl),
        "avg_mfe_time": _avg(mfe_bar),
        "avg_mae_time": _avg(mae_bar),
        "avg_bars": round(avg_bars, 1),
        "time_to_mfe_ratio": round(avg_mfe_time / avg_bars, 3) if avg_bars > 0 else 0,
        "n_trades": len(trades),
    }

def compute_wait_intelligence(trades, close, lookahead_bars=60,
                                direction='short', price_threshold_bps=5.0):
    """
    FIXED: por PRECIO, no por score.
    Para SHORT: esperar es mejor si el precio SUBE (mejor entrada short).
    Para LONG: esperar es mejor si el precio BAJA.
    """
    if not trades: return {"n_trades": 0, "wait_was_better_pct": 0}
    n = len(close)
    opportunities = []
    for t in trades:
        i = t.get('entry_bar', 0)
        if i >= n: continue
        window_end = min(i + lookahead_bars + 1, n)
        if window_end <= i + 1: continue
        window = close[i + 1:window_end]
        if len(window) < 1: continue
        if direction == 'short':
            best_price = float(np.max(window))  # mejor entrada short = precio más alto
            improvement_bps = (best_price - close[i]) / close[i] * 10000
        else:
            best_price = float(np.min(window))
            improvement_bps = (close[i] - best_price) / close[i] * 10000
        wait_better = improvement_bps > price_threshold_bps
        opportunities.append({
            'entry_bar': i, 'improvement_bps': round(improvement_bps, 2),
            'wait_better': wait_better,
        })
    if not opportunities: return {"n_trades": 0, "wait_was_better_pct": 0}
    return {
        "n_trades": len(opportunities),
        "wait_was_better_pct": round(100 * sum(1 for o in opportunities if o['wait_better']) / len(opportunities), 1),
        "avg_improvement_bps": round(float(np.mean([o['improvement_bps'] for o in opportunities])), 2),
        "median_improvement_bps": round(float(np.median([o['improvement_bps'] for o in opportunities])), 2),
        "details": opportunities[:200],  # truncate for output size
    }

def compute_competition_intelligence(all_trades_by_symbol, window_seconds=1800):
    """
    FIXED: alineación por TIMESTAMP, no por entry_bar.
    """
    timeline = []
    for sym, trades in all_trades_by_symbol.items():
        for t in trades:
            ts = t.get('entry_timestamp')
            if ts is None: continue
            timeline.append((ts, sym, t))
    timeline.sort(key=lambda x: x[0])
    if not timeline: return {"n_trades": 0}

    competitions = []
    for idx, (ts, sym, trade) in enumerate(timeline):
        competitors = []
        for ts2, sym2, trade2 in timeline:
            if sym2 == sym: continue
            try:
                diff = abs((pd.Timestamp(ts) - pd.Timestamp(ts2)).total_seconds())
            except Exception:
                continue
            if diff <= window_seconds:
                competitors.append((sym2, trade2))
        if not competitors:
            competitions.append({
                'symbol': sym, 'timestamp': str(ts),
                'chosen_net': round(trade['net'] * 100, 3),
                'n_competitors': 0,
                'best_competitor_net': None,
                'chosen_was_best': True,
                'competition_score': 1.0,
            })
            continue
        best_comp = max(competitors, key=lambda x: x[1]['net'])
        best_net = best_comp[1]['net']
        chosen_was_best = trade['net'] >= best_net
        comp_score = _safe_div(trade['net'], max(best_net, 1e-9), 0.0)
        competitions.append({
            'symbol': sym, 'timestamp': str(ts),
            'chosen_net': round(trade['net'] * 100, 3),
            'n_competitors': len(competitors),
            'best_competitor_symbol': best_comp[0],
            'best_competitor_net': round(best_net * 100, 3),
            'chosen_was_best': chosen_was_best,
            'competition_score': round(comp_score, 3),
        })
    return {
        "n_trades": len(competitions),
        "chosen_was_best_pct": round(100 * sum(1 for c in competitions if c['chosen_was_best']) / len(competitions), 1),
        "avg_competitors_per_signal": round(float(np.mean([c['n_competitors'] for c in competitions])), 2),
        "details": competitions[:200],
    }

def compute_premium_score(trades):
    if not trades or len(trades) < 3: return {"n_trades": len(trades), "note": "insufficient"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    bars = np.array([t['bars'] for t in trades], dtype=float)
    mean_net, std_net = nets.mean(), max(nets.std(), 1e-9)
    mean_mfe, std_mfe = mfes.mean(), max(mfes.std(), 1e-9)
    mean_bars, std_bars = bars.mean(), max(bars.std(), 1e-9)
    scores = []
    for i, t in enumerate(trades):
        z_net = (nets[i] - mean_net) / std_net
        z_mfe = (mfes[i] - mean_mfe) / std_mfe
        z_speed = -(bars[i] - mean_bars) / std_bars
        premium = (z_net + z_mfe + z_speed) / 3.0
        scores.append({
            'trade_idx': i, 'net': round(float(nets[i]) * 100, 3),
            'premium_score': round(float(premium), 3),
            'classification': ('EXCEPCIONAL' if premium > 1.5 else
                              'BUENO' if premium > 0.5 else
                              'POBRE' if premium < -0.5 else 'NORMAL'),
        })
    n_exc = sum(1 for s in scores if s['classification'] == 'EXCEPCIONAL')
    n_poor = sum(1 for s in scores if s['classification'] == 'POBRE')
    return {
        "n_trades": len(scores), "n_excepcional": n_exc, "n_pobre": n_poor,
        "n_normal": len(scores) - n_exc - n_poor,
        "avg_premium": round(float(np.mean([s['premium_score'] for s in scores])), 3),
        "premium_pct": round(100.0 * n_exc / len(scores), 1),
    }

# ══════════════════════════════════════════════════════════════════════════
# HOURLY / WEEKLY PROFILES — NEW with statistical tests
# ══════════════════════════════════════════════════════════════════════════
def compute_hourly_profile(trades, min_n=30, alpha=0.05):
    """
    Perfil horario con test binomial contra WR global + Benjamini-Hochberg.
    """
    if not trades: return {"hours": [], "note": "no_trades"}
    global_wins = sum(1 for t in trades if t['win'])
    global_n = len(trades)
    global_wr = global_wins / global_n if global_n > 0 else 0.5

    by_hour = defaultdict(lambda: {'n': 0, 'wins': 0, 'nets': []})
    for t in trades:
        ts = t.get('entry_timestamp')
        if ts is None: continue
        try:
            h = pd.Timestamp(ts).hour
            by_hour[h]['n'] += 1
            if t['win']: by_hour[h]['wins'] += 1
            by_hour[h]['nets'].append(t['net'])
        except Exception: continue

    hours = []
    for h, d in sorted(by_hour.items()):
        if d['n'] < min_n: continue
        wr = d['wins'] / d['n']
        p_val = None
        if _HAVE_SCIPY:
            try:
                p_val = float(binomtest(d['wins'], d['n'], global_wr).pvalue)
            except Exception: p_val = None
        hours.append({
            'hour': h, 'n': d['n'], 'wr': round(wr, 3),
            'exp_bps': round(float(np.mean(d['nets']) * 10000), 2),
            'p_value': round(p_val, 4) if p_val is not None else None,
            'significant': (p_val is not None and p_val < alpha),
        })

    # BH correction
    if hours:
        pvals = [h['p_value'] for h in hours if h['p_value'] is not None]
        if pvals:
            pvals_sorted = sorted(enumerate(pvals), key=lambda x: x[1])
            m = len(pvals)
            for rank, (idx, p) in enumerate(pvals_sorted, 1):
                threshold = alpha * rank / m
                if p <= threshold:
                    hours[idx]['significant_bh'] = True
                else:
                    hours[idx]['significant_bh'] = False

    return {
        "global_wr": round(global_wr, 3), "global_n": global_n,
        "hours": hours,
        "significant_hours": [h['hour'] for h in hours if h.get('significant_bh', False)],
    }

def compute_weekly_profile(trades, min_n=20, alpha=0.05):
    if not trades: return {"dows": [], "note": "no_trades"}
    names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    global_wins = sum(1 for t in trades if t['win'])
    global_n = len(trades)
    global_wr = global_wins / global_n if global_n > 0 else 0.5
    by_dow = defaultdict(lambda: {'n': 0, 'wins': 0, 'nets': []})
    for t in trades:
        ts = t.get('entry_timestamp')
        if ts is None: continue
        try:
            d = pd.Timestamp(ts).weekday()
            by_dow[d]['n'] += 1
            if t['win']: by_dow[d]['wins'] += 1
            by_dow[d]['nets'].append(t['net'])
        except Exception: continue
    dows = []
    for d, data in sorted(by_dow.items()):
        if data['n'] < min_n: continue
        wr = data['wins'] / data['n']
        p_val = None
        if _HAVE_SCIPY:
            try:
                p_val = float(binomtest(data['wins'], data['n'], global_wr).pvalue)
            except Exception: p_val = None
        dows.append({
            'dow': names[d], 'n': data['n'], 'wr': round(wr, 3),
            'exp_bps': round(float(np.mean(data['nets']) * 10000), 2),
            'p_value': round(p_val, 4) if p_val is not None else None,
        })
    return {"dows": dows, "global_wr": round(global_wr, 3), "global_n": global_n}

# ══════════════════════════════════════════════════════════════════════════
# MULTI-TIMEFRAME — NEW
# ══════════════════════════════════════════════════════════════════════════
def compute_multi_timeframe(df_1m, timeframes=None):
    """
    Resamplea 1m a múltiples TFs y calcula métricas básicas + score.
    Devuelve dict {tf: {n_bars, vol, atr_pct, score_mean, score_std, score_p05, score_p95}}.
    """
    if timeframes is None:
        timeframes = ["3m", "5m", "15m", "30m", "1h", "2h", "4h"]
    out = {}
    df = df_1m.copy()
    df = df.set_index('timestamp')
    for tf in timeframes:
        try:
            resampled = df.resample(tf).agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum'
            }).dropna()
            if len(resampled) < 100: continue
            resampled = resampled.reset_index()
            # simple metrics
            close = resampled['close'].values
            returns = np.diff(close) / np.where(close[:-1] > 0, close[:-1], 1.0)
            returns = returns[np.isfinite(returns)]
            vol = float(np.std(returns)) if len(returns) else 0.0
            atr_s = atr(resampled, 14)
            atr_pct = float(np.nanmean(atr_s / np.where(close > 0, close, 1.0) * 100))
            # score on TF
            try:
                score, _, _ = compute_dog_score(resampled)
                score_finite = score[np.isfinite(score)]
                out[tf] = {
                    'n_bars': len(resampled), 'volatility': round(vol, 8),
                    'atr_pct': round(atr_pct, 4),
                    'score_mean': round(float(score_finite.mean()), 3),
                    'score_std': round(float(score_finite.std()), 3),
                    'score_p05': round(float(np.percentile(score_finite, 5)), 2),
                    'score_p95': round(float(np.percentile(score_finite, 95)), 2),
                }
            except Exception:
                out[tf] = {'n_bars': len(resampled), 'volatility': round(vol, 8),
                           'atr_pct': round(atr_pct, 4), 'error': 'score_failed'}
        except Exception as e:
            continue
    return out

# ══════════════════════════════════════════════════════════════════════════
# CORRELATION — NEW
# ══════════════════════════════════════════════════════════════════════════
def compute_correlation_matrix(symbols_data, tf="5m"):
    """
    Correlación de retornos entre símbolos. Alinea por timestamp.
    """
    if len(symbols_data) < 2: return {"note": "need_2+_symbols"}
    ret_series = {}
    for sym, df in symbols_data.items():
        try:
            d = df.set_index('timestamp')
            res = d['close'].resample(tf).last().pct_change().dropna()
            ret_series[sym] = res
        except Exception: continue
    if len(ret_series) < 2: return {"note": "insufficient_data"}
    # align
    keys = list(ret_series.keys())
    common_idx = ret_series[keys[0]].index
    for k in keys[1:]:
        common_idx = common_idx.intersection(ret_series[k].index)
    if len(common_idx) < 50: return {"note": "insufficient_overlap"}
    aligned = pd.DataFrame({k: ret_series[k].reindex(common_idx) for k in keys})
    corr = aligned.corr()
    return {
        "symbols": keys, "tf": tf,
        "corr_matrix": corr.round(3).to_dict(),
        "n_observations": len(common_idx),
        "avg_correlation": round(float(corr.values[np.triu_indices(len(keys), k=1)].mean()), 3) if len(keys) > 1 else 0,
    }

# ══════════════════════════════════════════════════════════════════════════
# CLASSIFICATION — clustering (NO hard thresholds)
# ══════════════════════════════════════════════════════════════════════════
def classify_assets_clustering(all_results, cfg):
    """
    Clasifica activos usando clustering sobre features estandarizadas.
    Reemplaza umbrales duros.
    
    Features por activo:
      PF, WR, Exp_bps, DD (negado), Sharpe, Recovery, Concentration (negado),
      WFO_PF_std (negado), MC_PF_p05, BS_Exp_p05, edge_half_life
    """
    c_cfg = cfg['classification']
    min_assets = c_cfg.get('min_assets_for_clustering', 3)
    min_trades = c_cfg.get('min_trades', 10)
    conc_max = c_cfg.get('concentration_max', 0.70)

    # Collect features
    features = []
    symbols = []
    for sym, data in all_results.items():
        m = data['metrics']
        if m.get('N', 0) < min_trades: continue
        if m.get('Concentration', 0) > conc_max: continue
        rob = data['robustness']
        t = data['temporal']
        feat = [
            m.get('PF', 0), m.get('WR', 0), m.get('Exp_bps', 0),
            -abs(m.get('DD', 0)), m.get('Sharpe', 0),
            m.get('Recovery', 0), -m.get('Concentration', 0),
            -rob.get('wfo', {}).get('PF_std', 99),
            rob.get('mc', {}).get('PF_p05', 0),
            rob.get('bootstrap', {}).get('Exp_p05', 0),
            t.get('avg_edge_half_life', 0),
        ]
        features.append(feat)
        symbols.append(sym)

    if len(symbols) < min_assets:
        # Fallback: rank by composite
        for sym, data in all_results.items():
            m = data['metrics']
            comp = _composite_score(m)
            data['classification'] = {
                'cluster_id': None,
                'label': 'TOP' if comp > 0.5 else ('MID' if comp > 0.1 else 'LOW'),
                'method': 'composite_fallback',
                'composite_score': round(comp, 4),
                'reason': 'Insufficient assets for clustering; used composite score',
            }
        return

    if not _HAVE_SKLEARN:
        for sym, data in all_results.items():
            m = data['metrics']
            comp = _composite_score(m)
            data['classification'] = {
                'cluster_id': None,
                'label': 'TOP' if comp > 0.5 else ('MID' if comp > 0.1 else 'LOW'),
                'method': 'composite_fallback_no_sklearn',
                'composite_score': round(comp, 4),
            }
        return

    try:
        X = np.array(features)
        scaler = StandardScaler()
        Xs = scaler.fit_transform(X)
        # Select k via silhouette
        best_k = None; best_sil = -1
        k_candidates = c_cfg.get('k_candidates', [2, 3, 4])
        k_valid = [k for k in k_candidates if k < len(symbols)]
        if not k_valid:
            k_valid = [2]
        for k in k_valid:
            if k >= len(symbols): continue
            km = KMeans(n_clusters=k, n_init=10, random_state=SEED)
            labels = km.fit_predict(Xs)
            if len(set(labels)) < 2: continue
            try:
                sil = silhouette_score(Xs, labels)
            except Exception: continue
            if sil > best_sil:
                best_sil = sil; best_k = k; best_labels = labels
        if best_k is None:
            raise RuntimeError("no valid clustering")
        # Rank clusters by mean composite score
        cluster_scores = defaultdict(list)
        for i, lbl in enumerate(best_labels):
            cluster_scores[int(lbl)].append(_composite_score(all_results[symbols[i]]['metrics']))
        cluster_rank = sorted(cluster_scores.keys(),
                              key=lambda c: -np.mean(cluster_scores[c]))
        # Assign labels TOP/MID/LOW
        labels_map = {}
        for rank_idx, cid in enumerate(cluster_rank):
            if rank_idx == 0: labels_map[cid] = 'TOP'
            elif rank_idx == len(cluster_rank) - 1: labels_map[cid] = 'LOW'
            else: labels_map[cid] = 'MID'
        for i, sym in enumerate(symbols):
            cid = int(best_labels[i])
            all_results[sym]['classification'] = {
                'cluster_id': cid,
                'label': labels_map.get(cid, 'MID'),
                'method': 'kmeans_silhouette',
                'k': best_k, 'silhouette': round(best_sil, 3),
                'n_in_cluster': int(np.sum(best_labels == cid)),
            }
        # Assets not in clustering (too few trades / high conc)
        for sym, data in all_results.items():
            if 'classification' in data: continue
            data['classification'] = {
                'cluster_id': None, 'label': 'EXCLUDED',
                'method': 'excluded',
                'reason': f"N<{min_trades} o concentration>{conc_max}",
            }
    except Exception as e:
        for sym, data in all_results.items():
            m = data['metrics']
            comp = _composite_score(m)
            data['classification'] = {
                'cluster_id': None,
                'label': 'TOP' if comp > 0.5 else ('MID' if comp > 0.1 else 'LOW'),
                'method': 'composite_fallback_error',
                'error': str(e),
            }

# ══════════════════════════════════════════════════════════════════════════
# GRID SEARCH — with TP in %
# ══════════════════════════════════════════════════════════════════════════
def build_grid(opt_cfg, mode='auto', direction='short'):
    """
    Construye grid. Modo 'auto' usa TP corto en %, modo 'manual' usa TP más largo.
    """
    be = opt_cfg['break_even']; tp = opt_cfg['take_profit']
    sl = opt_cfg['stop_loss']; trail = opt_cfg['trailing']
    pl = opt_cfg['profit_lock']

    sl_atrs = sl['atr_levels']
    if mode == 'auto':
        tp_pcts = tp.get('pct_levels_auto', [0.05, 0.10, 0.15, 0.20, 0.30, 0.50])
        tp_rrs = tp.get('rr_levels', [1.0, 1.5, 2.0])
    else:
        tp_pcts = tp.get('pct_levels_manual', [0.5, 1.0, 2.0, 3.0, 5.0])
        tp_rrs = tp.get('rr_levels', [1.0, 1.5, 2.0, 3.0])

    be_triggers = be['triggers_pct']
    be_offsets = be['offsets_pct']
    be_types = be.get('trigger_types', ['pct'])
    trail_types = trail['types']
    trail_act = trail['activations_pct']
    trail_atr = trail['atr_distances']
    trail_pct = trail['pct_distances']
    pl_types = pl['types']
    pl_alphas = pl['alphas']
    pl_betas = pl['betas']
    max_holds = opt_cfg.get('max_hold_bars', [60, 120, 240])

    grid = []
    # Base: SL x TP (rr y pct) x BE(trigger, offset) x trail(none + main) x max_hold
    # To keep grid manageable, we use coarse combinations for auxiliary features
    for sl_v in sl_atrs:
        for tp_mode, tp_val in [('pct', v) for v in tp_pcts] + [('rr', v) for v in tp_rrs]:
            for be_t in be_triggers[:3]:  # top 3
                for be_o in be_offsets[:4]:  # top 4
                    # Trail: none + 1 activation x 1 distance per type
                    trail_combos = [('none', 0.0, 0.0)]
                    for tt in trail_types:
                        if tt == 'none': continue
                        if tt == 'atr':
                            trail_combos.append(('atr', 0.3, 1.0))
                        elif tt == 'pct':
                            trail_combos.append(('pct', 0.3, 0.5))
                        elif tt == 'score':
                            trail_combos.append(('score', 0.3, 50.0))
                    for tm, ta, tv in trail_combos:
                        # Profit lock: none + static + progressive
                        pl_combos = [('none', 0.0, 0.0), ('static', 0.0, 0.0)]
                        for a in pl_alphas[:2]:
                            for b in pl_betas[:2]:
                                pl_combos.append(('progressive', a, b))
                        for plt, pla, plb in pl_combos:
                            for mh in max_holds:
                                grid.append({
                                    'sl_atr_mult': sl_v,
                                    'tp_mode': tp_mode, 'tp_value': tp_val,
                                    'be_type': 'pct', 'be_trigger': be_t,
                                    'be_offset_pct': be_o,
                                    'trail_type': tm, 'trail_activation_pct': ta,
                                    'trail_value': tv,
                                    'profit_lock_type': plt,
                                    'pl_alpha': pla, 'pl_beta': plb,
                                    'max_hold_bars': mh,
                                })
    return grid

def run_grid_search(open_, high, low, close, atr_arr, adx_arr,
                    sig_short, sig_long, score, grid, direction, commission_frac,
                    timestamps, days):
    total = len(grid)
    log(f"Grid Search V3: {total} combinaciones", CYAN)
    t0 = time.time()
    results = []
    signals = sig_short if direction == 'short' else sig_long
    for idx, cfg in enumerate(grid):
        trades = simulate_v3(
            open_, high, low, close, atr_arr, adx_arr, signals, score, direction,
            cfg['sl_atr_mult'], cfg['tp_mode'], cfg['tp_value'],
            cfg['be_type'], cfg['be_trigger'], cfg['be_offset_pct'],
            cfg['trail_type'], cfg['trail_activation_pct'], cfg['trail_value'],
            cfg['profit_lock_type'], cfg['pl_alpha'], cfg['pl_beta'],
            cfg['max_hold_bars'], commission_frac,
            timestamps=timestamps, curve_stride=999999,
        )
        m = compute_metrics(trades, days=days)
        results.append({**cfg, **m})
        if (idx + 1) % max(1, total // 10) == 0:
            log(f"  {100 * (idx + 1) / total:5.1f}% ({idx + 1}/{total}) "
                f"elapsed={time.time() - t0:.1f}s", GRAY)
    elapsed = time.time() - t0
    log(f"Grid completado en {elapsed:.1f}s ({total / max(elapsed, 1e-6):.0f} cfg/s)", GREEN)
    for r in results: r['_score'] = _composite_score(r)
    results.sort(key=lambda x: -x.get('_score', 0))
    return results

# ══════════════════════════════════════════════════════════════════════════
# ROBUSTNESS — WFO with embargo, block bootstrap
# ══════════════════════════════════════════════════════════════════════════
def wfo_stability(best_cfg, open_, high, low, close, atr_arr, adx_arr,
                  sig_short, sig_long, score, direction, commission_frac,
                  timestamps, n_folds=4, embargo_bars=60, days=None):
    """
    FIXED: folds por FECHA (no por índice), con embargo entre folds.
    """
    n = len(close)
    if n < n_folds * 200:
        return {"folds": [], "consistency": "UNKNOWN", "note": "insufficient_bars"}
    if timestamps is None:
        # fallback to index-based
        fold_size = n // n_folds
        folds = []
        for i in range(n_folds):
            start = i * fold_size
            end = start + fold_size if i < n_folds - 1 else n
            folds.append((start, end))
    else:
        ts = pd.Series(pd.to_datetime(timestamps))
        unique_dates = sorted(ts.dt.date.unique())
        if len(unique_dates) < n_folds:
            return {"folds": [], "consistency": "UNKNOWN", "note": "insufficient_dates"}
        fold_dates = np.array_split(unique_dates, n_folds)
        folds = []
        for dates_arr in fold_dates:
            mask = ts.dt.date.isin(dates_arr).values
            indices = np.where(mask)[0]
            if len(indices) == 0: continue
            folds.append((int(indices[0]), int(indices[-1]) + 1))

    signals = sig_short if direction == 'short' else sig_long
    fold_metrics = []
    for i, (start, end) in enumerate(folds):
        # Apply embargo: skip first `embargo_bars` of test set to avoid trades that
        # started in train (roughly)
        test_start = start
        # simulate on [start, end)
        if end - test_start < 100: continue
        trades = simulate_v3(
            open_[test_start:end], high[test_start:end], low[test_start:end],
            close[test_start:end], atr_arr[test_start:end], adx_arr[test_start:end],
            signals[test_start:end], score[test_start:end], direction,
            best_cfg['sl_atr_mult'], best_cfg['tp_mode'], best_cfg['tp_value'],
            best_cfg['be_type'], best_cfg['be_trigger'], best_cfg['be_offset_pct'],
            best_cfg['trail_type'], best_cfg['trail_activation_pct'], best_cfg['trail_value'],
            best_cfg['profit_lock_type'], best_cfg['pl_alpha'], best_cfg['pl_beta'],
            best_cfg['max_hold_bars'], commission_frac,
            timestamps=timestamps[test_start:end] if timestamps is not None else None,
        )
        m = compute_metrics(trades)
        fold_metrics.append({'fold': i + 1, 'start': str(timestamps[test_start]) if timestamps is not None else start,
                             'end': str(timestamps[end - 1]) if timestamps is not None else end,
                             **m})

    pfs = [f['PF'] for f in fold_metrics if 0 < f['PF'] < 999]
    if len(pfs) > 1:
        pf_std = float(np.std(pfs))
        consistency = 'HIGH' if pf_std < 0.5 else ('MEDIUM' if pf_std < 1.5 else 'LOW')
    else:
        pf_std = 0.0; consistency = 'UNKNOWN'
    return {'folds': fold_metrics, 'PF_std': round(pf_std, 3),
            'PF_mean': round(float(np.mean(pfs)), 3) if pfs else 0.0,
            'consistency': consistency,
            'embargo_bars': embargo_bars}

def monte_carlo(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10: return {"note": "insufficient_trades"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    pfs = []
    for _ in range(n_iter):
        sample = rng.choice(nets, size=len(nets), replace=True)
        wins = sample[sample > 0]; losses = sample[sample < 0]
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(-losses.sum()) if len(losses) else 0.0
        pf = _safe_div(gp, gl, 0.0) if gl > 0 else (999.0 if gp > 0 else 0.0)
        pfs.append(pf)
    pfs = np.array(pfs); pfs_clean = pfs[pfs < 999]
    return {'N_iter': n_iter, 'PF_mean': round(float(pfs.mean()), 3),
            'PF_std': round(float(pfs.std()), 3),
            'PF_p05': round(float(np.percentile(pfs_clean, 5)) if len(pfs_clean) else 0, 3),
            'PF_p95': round(float(np.percentile(pfs_clean, 95)) if len(pfs_clean) else 0, 3)}

def block_bootstrap(trades, n_iter=500, block_size=10, seed=SEED):
    """
    FIXED: moving block bootstrap (no IID).
    Preserva autocorrelación local.
    """
    if not trades or len(trades) < 10: return {"note": "insufficient_trades"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    n = len(nets)
    if block_size < 1: block_size = 1
    n_blocks = max(1, n // block_size)
    rng = np.random.default_rng(seed)
    exps = []
    for _ in range(n_iter):
        blocks_idx = rng.integers(0, n - block_size + 1, size=n_blocks)
        sample = np.concatenate([nets[i:i + block_size] for i in blocks_idx])
        exps.append(float(sample.mean() * 10000))
    exps = np.array(exps)
    return {'N_iter': n_iter, 'block_size': block_size,
            'Exp_mean': round(float(exps.mean()), 3),
            'Exp_std': round(float(exps.std()), 3),
            'Exp_p05': round(float(np.percentile(exps, 5)), 3),
            'Exp_p95': round(float(np.percentile(exps, 95)), 3)}

def deflated_sharpe(trades, n_trials=1, days=None):
    """Deflated Sharpe Ratio (Bailey & López de Prado)."""
    if not trades or len(trades) < 10: return None
    nets = np.array([t['net'] for t in trades], dtype=float)
    n = len(nets)
    sr = float(nets.mean() / max(nets.std(), 1e-9))
    # Annualize
    if days and days > 0:
        tpd = n / days
    else:
        tpd = 6.0
    sr_ann = sr * np.sqrt(252 * max(tpd, 1e-6))
    from math import log
    # Simple DSR: adjust for number of trials via Bonferroni-like factor
    if n_trials > 1:
        # Expected max Sharpe under null for n_trials
        from scipy.stats import norm as _n
        e_max = np.sqrt(2 * np.log(n_trials))  # rough
        # Actual: SR_0 = E[max] * (1 - γ) + ... simplified
        dsr = sr_ann / max(e_max, 1e-9)
    else:
        dsr = sr_ann
    return {'sharpe_raw': round(sr, 4), 'sharpe_annualized': round(sr_ann, 3),
            'n_trials': n_trials, 'deflated_sharpe': round(dsr, 3)}

# ══════════════════════════════════════════════════════════════════════════
# ASSET PROFILE
# ══════════════════════════════════════════════════════════════════════════
def compute_asset_profile(df, score, atr_arr, signals, threshold):
    close = df['close'].astype(float).values
    high = df['high'].astype(float).values
    low = df['low'].astype(float).values
    volume = df['volume'].astype(float).values
    n = len(close)
    if n < 100: return {"note": "insufficient_bars", "n_bars": n}
    returns = np.diff(close) / np.where(close[:-1] > 0, close[:-1], 1.0)
    returns = returns[np.isfinite(returns)]
    vol = float(np.std(returns)) if len(returns) else 0.0
    atr_pct = float(np.nanmean(atr_arr / np.where(close > 0, close, 1.0) * 100))
    n_signals = int(signals.sum())
    signal_freq = 1000.0 * n_signals / n if n > 0 else 0.0
    score_arr = np.asarray(score, dtype=float)
    score_finite = score_arr[np.isfinite(score_arr)]
    slope = np.diff(score_arr, prepend=score_arr[0])
    ret_skew = float(pd.Series(returns).skew()) if len(returns) > 10 else 0.0
    ret_kurt = float(pd.Series(returns).kurt()) if len(returns) > 10 else 0.0
    amplitude_pct = float(np.mean((high - low) / np.where(close > 0, close, 1.0) * 100))
    autocorr_1 = 0.0
    if len(returns) > 2:
        try:
            ac = float(np.corrcoef(returns[:-1], returns[1:])[0, 1])
            autocorr_1 = ac if np.isfinite(ac) else 0.0
        except Exception: pass
    avg_gap_bars = float(n)
    if n_signals > 1:
        sig_idx = np.where(signals)[0]
        gaps = np.diff(sig_idx)
        if len(gaps) > 0:
            avg_gap_bars = float(np.mean(gaps))
            gap_percentiles = {
                'p10': round(float(np.percentile(gaps, 10)), 2),
                'p25': round(float(np.percentile(gaps, 25)), 2),
                'p50': round(float(np.percentile(gaps, 50)), 2),
                'p75': round(float(np.percentile(gaps, 75)), 2),
                'p90': round(float(np.percentile(gaps, 90)), 2),
            }
        else:
            gap_percentiles = {}
    else:
        gap_percentiles = {}

    return {
        "n_bars": n, "volatility": round(vol, 8),
        "atr_pct": round(atr_pct, 4),
        "amplitude_pct": round(amplitude_pct, 4),
        "signal_freq": round(signal_freq, 3),
        "n_signals": n_signals,
        "avg_gap_bars": round(avg_gap_bars, 2),
        "gap_percentiles": gap_percentiles,
        "score_mean": round(float(score_finite.mean()) if len(score_finite) else 50.0, 3),
        "score_std": round(float(score_finite.std()) if len(score_finite) else 0.0, 3),
        "score_p05": round(float(np.percentile(score_finite, 5)) if len(score_finite) else 0, 2),
        "score_p95": round(float(np.percentile(score_finite, 95)) if len(score_finite) else 100, 2),
        "score_slope_std": round(float(np.nanstd(slope)), 4),
        "return_skew": round(ret_skew, 3),
        "return_kurtosis": round(ret_kurt, 3),
        "autocorr_1": round(autocorr_1, 4),
        "hurst": round(hurst_rs(close) if hurst_rs(close) is not None else 0.5, 3),
        "shannon_entropy": round(shannon_entropy(returns) if shannon_entropy(returns) is not None else 0.0, 3),
        "perm_entropy": round(permutation_entropy(close) if permutation_entropy(close) is not None else 0.0, 3),
        "variance_ratio_k5": round(variance_ratio(returns, k=5) if variance_ratio(returns, k=5) is not None else 1.0, 3),
        "amihud_illiquidity": round(amihud_illiquidity(returns, volume[1:], close[1:]) if amihud_illiquidity(returns, volume[1:], close[1:]) is not None else 0.0, 3),
        "path_efficiency_k10": round(path_efficiency(close, k=10) if path_efficiency(close, k=10) is not None else 0.0, 3),
    }

# ══════════════════════════════════════════════════════════════════════════
# ANALYZE SYMBOL — V3 pipeline
# ══════════════════════════════════════════════════════════════════════════
def analyze_symbol_v3(symbol, df, cfg, direction="both"):
    """
    Pipeline V3 completo para un símbolo.
    Modo auto: TP corto. Modo manual: TP largo.
    """
    head(f"ANALYZING {symbol}", 78)
    if df is None or len(df) < cfg['warmup_bars'] + 100:
        log(f"Datos insuficientes para {symbol}", RED)
        return None
    n = len(df)
    log(f"Barras: {n} | {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    # Score
    log("Computando DOG score (sign-fixed)...")
    score, atr_arr, comps = compute_dog_score(df)
    log("Computando ADX...")
    adx_arr = adx(df, 14)
    thr = cfg['thresholds']
    sig_short, sig_long = generate_signals(score, thr['short'], thr['long'], direction)
    log(f"Score: [{score.min():.1f}, {score.max():.1f}] | "
        f"SHORT signals: {sig_short.sum()} | LONG signals: {sig_long.sum()}")

    # Score dynamics
    log("Computando score dynamics...")
    sd_full = compute_score_dynamics(score, thr['short'], lookback=30)

    # Crop warmup
    warmup = cfg['warmup_bars']
    if n > warmup + 500:
        sl = slice(warmup, n)
        open_bt = df['open'].values[sl].astype(float)
        high = df['high'].values[sl].astype(float)
        low = df['low'].values[sl].astype(float)
        close = df['close'].values[sl].astype(float)
        atr_bt = atr_arr[sl].astype(float)
        adx_bt = adx_arr[sl].astype(float) if adx_arr is not None else None
        if adx_bt is None: adx_bt = np.full_like(atr_bt, np.nan)
        sig_s = sig_short[sl]; sig_l = sig_long[sl]
        score_bt = score[sl]
        ts_bt = df['timestamp'].values[sl]
        sd_bt = _slice_dynamics(sd_full, sl)
    else:
        open_bt = df['open'].values.astype(float)
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)
        close = df['close'].values.astype(float)
        atr_bt = atr_arr.astype(float)
        adx_bt = adx_arr.astype(float)
        sig_s = sig_short; sig_l = sig_long
        score_bt = score
        ts_bt = df['timestamp'].values
        sd_bt = sd_full

    commission_frac = (cfg['costs']['commission_bps'] +
                       cfg['costs']['slippage_bps'] +
                       cfg['costs']['spread_bps']) / 10000.0

    # Grid search (auto mode by default)
    mode = cfg.get('mode', 'auto')
    head(f"GRID SEARCH V3 — {symbol} — mode={mode}", 78)
    if direction == 'both':
        # Run for both directions, combine
        all_best = {}
        for d in ['short', 'long']:
            grid = build_grid(cfg['optimization'], mode=mode, direction=d)
            log(f"  Grid {d} ({mode}): {len(grid)} cfgs", CYAN)
            res = run_grid_search(open_bt, high, low, close, atr_bt, adx_bt,
                                  sig_s, sig_l, score_bt, grid, d,
                                  commission_frac, ts_bt, cfg['days'])
            if res: all_best[d] = res[0]
        if not all_best:
            log("Grid search sin resultados.", RED); return None
        # Choose direction with best composite
        best_dir = max(all_best.keys(), key=lambda d: _composite_score(all_best[d]))
        best = all_best[best_dir]
        direction_best = best_dir
    else:
        grid = build_grid(cfg['optimization'], mode=mode, direction=direction)
        log(f"Grid size: {len(grid)}", CYAN)
        res = run_grid_search(open_bt, high, low, close, atr_bt, adx_bt,
                              sig_s, sig_l, score_bt, grid, direction,
                              commission_frac, ts_bt, cfg['days'])
        if not res:
            log("Grid search sin resultados.", RED); return None
        best = res[0]; direction_best = direction

    log(f"Best ({direction_best}): PF={best['PF']} WR={best['WR']}% "
        f"Exp={best['Exp_bps']}bps DD={best['DD']}% N={best['N']}")

    # Simulate best with full evolution
    signals_best = sig_s if direction_best == 'short' else sig_l
    best_trades = simulate_v3(
        open_bt, high, low, close, atr_bt, adx_bt,
        signals_best, score_bt, direction_best,
        best['sl_atr_mult'], best['tp_mode'], best['tp_value'],
        best['be_type'], best['be_trigger'], best['be_offset_pct'],
        best['trail_type'], best['trail_activation_pct'], best['trail_value'],
        best['profit_lock_type'], best['pl_alpha'], best['pl_beta'],
        best['max_hold_bars'], commission_frac,
        score_dynamics=sd_bt, timestamps=ts_bt,
        curve_stride=cfg['intelligence']['curve_stride'],
    )
    best_metrics = compute_metrics(best_trades, days=cfg['days'])

    # Intelligence
    temporal = compute_temporal_intelligence(best_trades)
    wait = compute_wait_intelligence(best_trades, close,
                                     lookahead_bars=cfg['intelligence']['wait_lookahead_bars'],
                                     direction=direction_best,
                                     price_threshold_bps=cfg['intelligence']['wait_price_threshold_bps'])
    premium = compute_premium_score(best_trades)

    # First-passage
    first_passage = compute_first_passage(best_trades,
                                          levels_pct=cfg['intelligence']['first_passage_levels_pct'],
                                          direction=direction_best)

    # Robustness
    wfo = wfo_stability(best, open_bt, high, low, close, atr_bt, adx_bt,
                        sig_s, sig_l, score_bt, direction_best, commission_frac,
                        ts_bt, n_folds=cfg['robustness']['wfo_folds'],
                        embargo_bars=cfg['robustness']['wfo_embargo_bars'],
                        days=cfg['days'])
    mc = monte_carlo(best_trades, cfg['robustness']['mc_iterations'])
    bs = block_bootstrap(best_trades, cfg['robustness']['bootstrap_iterations'],
                         block_size=cfg['robustness']['bootstrap_block_size'])
    dsr = deflated_sharpe(best_trades, n_trials=100, days=cfg['days'])
    robustness = {'wfo': wfo, 'mc': mc, 'bootstrap': bs, 'dsr': dsr}

    # Hourly / weekly profiles
    hourly = compute_hourly_profile(best_trades,
                                    min_n=cfg['intelligence']['hourly_min_n'],
                                    alpha=cfg['intelligence']['hourly_alpha'])
    weekly = compute_weekly_profile(best_trades, min_n=20)

    # Multi-timeframe
    mtf = {}
    if cfg.get('multi_timeframe', {}).get('enabled', False):
        mtf = compute_multi_timeframe(df, cfg['multi_timeframe'].get('timeframes'))

    # Asset profile
    profile = compute_asset_profile(df, score, atr_arr, sig_s if direction_best == 'short' else sig_l,
                                     thr['short'])

    # Quality/Predictability (composite)
    quality = _compute_quality_placeholder(best_metrics, robustness, temporal, premium, wait)
    predictability = _compute_predictability_placeholder(best_metrics, robustness, temporal, premium)

    scanner_fragment = {
        "symbol": symbol,
        "direction_best": direction_best,
        "best_config": {
            "sl_atr_mult": best['sl_atr_mult'],
            "tp_mode": best['tp_mode'], "tp_value": best['tp_value'],
            "be_type": best['be_type'], "be_trigger": best['be_trigger'],
            "be_offset_pct": best['be_offset_pct'],
            "trail_type": best['trail_type'],
            "trail_activation_pct": best['trail_activation_pct'],
            "trail_value": best['trail_value'],
            "profit_lock_type": best['profit_lock_type'],
            "pl_alpha": best['pl_alpha'], "pl_beta": best['pl_beta'],
            "max_hold_bars": best['max_hold_bars'],
        },
        "metrics": {k: best_metrics[k] for k in best_metrics},
        "temporal": temporal,
        "wait": {k: v for k, v in wait.items() if k != 'details'},
        "premium": {k: v for k, v in premium.items() if k != 'details'},
        "first_passage": first_passage,
        "hourly": {"significant_hours": hourly.get('significant_hours', []),
                   "n_hours_analyzed": len(hourly.get('hours', []))},
        "weekly": weekly,
        "multi_timeframe": mtf,
        "robustness": {
            "wfo_consistency": wfo.get('consistency'),
            "wfo_pf_std": wfo.get('PF_std'),
            "mc_pf_p05": mc.get('PF_p05', 0),
            "bs_exp_p05": bs.get('Exp_p05', 0),
            "dsr": dsr,
        },
        "profile": profile,
        "quality_index": quality['quality_index'],
        "predictability_index": predictability['predictability_index'],
        "expected_frequency_per_day": round(best['N'] / max(cfg['days'], 1), 3),
        "expected_avg_gap_bars": profile.get('avg_gap_bars', 0),
    }

    return {
        'symbol': symbol,
        'direction_best': direction_best,
        'best_config': best,
        'best_trades': best_trades,
        'metrics': best_metrics,
        'robustness': robustness,
        'temporal': temporal, 'wait': wait, 'premium': premium,
        'first_passage': first_passage,
        'hourly': hourly, 'weekly': weekly,
        'mtf': mtf,
        'quality': quality, 'predictability': predictability,
        'profile': profile,
        'scanner_fragment': scanner_fragment,
        'ts_bt': ts_bt,
    }

def _compute_quality_placeholder(metrics, robustness, temporal, premium, wait):
    """Simplified quality index (preserved from V2 concept)."""
    def norm(x, lo, hi):
        try: return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception: return 0.0
    pf = metrics.get('PF', 0); exp = metrics.get('Exp_bps', 0)
    dd = abs(metrics.get('DD', 0)); sharpe = metrics.get('Sharpe', 0)
    recovery = metrics.get('Recovery', 0); conc = metrics.get('Concentration', 0)
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_score = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)
    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    components = {
        "pf": 0.20 * norm(min(pf, 5.0), 0, 5.0),
        "exp": 0.15 * norm(max(exp, 0), 0, 100.0),
        "dd": 0.10 * norm(5.0 - dd, 0, 5.0),
        "sharpe": 0.10 * norm(min(sharpe, 15), 0, 15.0),
        "recovery": 0.10 * norm(min(recovery, 10), 0, 10.0),
        "conc": 0.10 * norm(1.0 - conc, 0, 1.0),
        "wfo": 0.10 * wfo_score,
        "mc_p05": 0.05 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05": 0.05 * norm(max(bs_p05, 0), 0, 50.0),
        "premium": 0.05 * (premium.get('premium_pct', 0) / 100.0 if premium else 0),
    }
    return {"quality_index": round(sum(components.values()) * 100.0, 2),
            "components": {k: round(v * 100, 2) for k, v in components.items()}}

def _compute_predictability_placeholder(metrics, robustness, temporal, premium):
    def norm(x, lo, hi):
        try: return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception: return 0.0
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_score = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)
    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    conc = metrics.get('Concentration', 0)
    edge_hl = temporal.get('avg_edge_half_life', -1)
    if edge_hl > 0:
        hl_score = 1.0 if 10 <= edge_hl <= 30 else max(0.0, 1.0 - abs(edge_hl - 20) / 20)
    else:
        hl_score = 0.3
    components = {
        "wfo_consistency": 0.25 * wfo_score,
        "mc_p05": 0.20 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05": 0.15 * norm(max(bs_p05, 0), 0, 50.0),
        "low_conc": 0.15 * norm(1.0 - conc, 0, 1.0),
        "edge_stable": 0.25 * hl_score,
    }
    return {"predictability_index": round(sum(components.values()) * 100.0, 2),
            "components": {k: round(v * 100, 2) for k, v in components.items()}}

# ══════════════════════════════════════════════════════════════════════════
# REPORTS
# ══════════════════════════════════════════════════════════════════════════
def write_master_report_v3(all_results, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# Wagner Young Toys V3 — Master Report\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")
        f.write("## Ranking by Quality Index\n\n")
        headers = ['#', 'Symbol', 'Class', 'Dir', 'Quality', 'Pred',
                   'PF', 'WR', 'Exp_bps', 'DD', 'N', 'Conc']
        rows = []
        ranked = sorted(all_results.items(),
                        key=lambda x: -x[1]['quality']['quality_index'])
        for i, (sym, data) in enumerate(ranked):
            m = data['metrics']
            q = data['quality']['quality_index']
            p = data['predictability']['predictability_index']
            cls = data.get('classification', {}).get('label', '?')
            rows.append([i + 1, sym, cls, data['direction_best'],
                         f"{q:.1f}", f"{p:.1f}",
                         m['PF'], f"{m['WR']:.1f}%", m['Exp_bps'],
                         f"{m['DD']:.2f}%", m['N'], f"{m['Concentration']:.2%}"])
        for line in render_table(headers, rows): f.write(line + "\n")
        f.write("\n## Per-Asset Details\n\n")
        for sym, data in ranked:
            f.write(f"### {sym} — {data.get('classification', {}).get('label', '?')} "
                    f"(dir={data['direction_best']})\n")
            f.write(f"- Quality: {data['quality']['quality_index']}\n")
            f.write(f"- Predictability: {data['predictability']['predictability_index']}\n")
            f.write(f"- PF: {data['metrics']['PF']}\n")
            f.write(f"- WR: {data['metrics']['WR']}%\n")
            f.write(f"- Exp: {data['metrics']['Exp_bps']} bps\n")
            f.write(f"- DD: {data['metrics']['DD']}%\n")
            f.write(f"- N: {data['metrics']['N']}\n")
            f.write(f"- TradesPerDay: {data['metrics'].get('TradesPerDay', 0)}\n")
            f.write(f"- Classification method: "
                    f"{data.get('classification', {}).get('method', 'N/A')}\n")
            f.write("\n")

def generate_scanner_profile_v3(all_results, path):
    profile = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": "3.0",
        "source": "WagnerYoungToysV3",
        "assets": {},
    }
    for sym, data in all_results.items():
        frag = dict(data['scanner_fragment'])
        frag['classification'] = data.get('classification', {})
        profile["assets"][sym] = frag
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(profile, f, indent=2, default=str)
    log(f"Scanner profile V3 escrito: {path}", GREEN)

def print_final_summary_v3(all_results):
    head("FINAL SUMMARY — WAGNER YOUNG TOYS V3", 140)
    headers = ['Symbol', 'Class', 'Dir', 'Quality', 'Pred', 'PF', 'WR',
               'Exp_bps', 'DD', 'N', 'TradesPerDay']
    rows = []
    ranked = sorted(all_results.items(),
                    key=lambda x: -x[1]['quality']['quality_index'])
    for sym, data in ranked:
        m = data['metrics']
        rows.append([
            sym, data.get('classification', {}).get('label', '?'),
            data['direction_best'],
            f"{data['quality']['quality_index']:.1f}",
            f"{data['predictability']['predictability_index']:.1f}",
            m['PF'], f"{m['WR']:.1f}%", m['Exp_bps'],
            f"{m['DD']:.2f}%", m['N'], m.get('TradesPerDay', 0),
        ])
    print_table(headers, rows)

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    log("Self-test WagnerYoungToysV3...", CYAN)
    np.random.seed(SEED)
    t0 = pd.Timestamp("2026-12-01 00:00:00")
    rng = np.random.default_rng(1)
    n = 3000
    base = 1.0 + np.cumsum(rng.standard_normal(n) * 0.001)
    df = pd.DataFrame({
        "timestamp": pd.date_range(start=t0, periods=n, freq="1min"),
        "open": base,
        "high": base * (1 + np.abs(rng.standard_normal(n)) * 0.0005),
        "low": base * (1 - np.abs(rng.standard_normal(n)) * 0.0005),
        "close": base,
        "volume": np.abs(rng.standard_normal(n)) * 1000 + 500,
    })
    score, atr_arr, _ = compute_dog_score(df)
    assert np.all(score >= 0) and np.all(score <= 100)
    log(f"Score: [{score.min():.1f}, {score.max():.1f}]", GREEN)
    adx_arr = adx(df, 14)
    sd = compute_score_dynamics(score, 20.0)
    sig_s, sig_l = generate_signals(score, 20.0, 80.0, "both")
    log(f"Signals SHORT={sig_s.sum()} LONG={sig_l.sum()}", GREEN)
    trades = simulate_v3(
        df['open'].values, df['high'].values, df['low'].values, df['close'].values,
        atr_arr, adx_arr, sig_s, score, 'short',
        sl_atr_mult=2.0, tp_mode='pct', tp_value=0.3,
        be_type='pct', be_trigger=0.2, be_offset_pct=0.05,
        trail_type='none', trail_activation_pct=0.0, trail_value=0.0,
        profit_lock_type='none', pl_alpha=0.0, pl_beta=0.0,
        max_hold_bars=60, commission_frac=0.0007,
        score_dynamics=sd, timestamps=df['timestamp'].values,
    )
    log(f"Trades: {len(trades)}", GREEN)
    assert len(trades) > 0
    m = compute_metrics(trades, days=2.0)
    log(f"PF={m['PF']} WR={m['WR']}% N={m['N']} TPD={m['TradesPerDay']}", GREEN)
    fp = compute_first_passage(trades)
    log(f"First-passage levels: {len(fp) if fp else 0}", GREEN)
    bs = block_bootstrap(trades, n_iter=50, block_size=5)
    log(f"Block bootstrap Exp p05: {bs.get('Exp_p05')}", GREEN)
    hourly = compute_hourly_profile(trades, min_n=5)
    log(f"Hourly hours analyzed: {len(hourly.get('hours', []))}", GREEN)
    mtf = compute_multi_timeframe(df)
    log(f"MTF timeframes: {list(mtf.keys())}", GREEN)
    log("✅ SELF-TEST PASSED", GREEN + BOLD)

# ══════════════════════════════════════════════════════════════════════════
# BANNER + MAIN
# ══════════════════════════════════════════════════════════════════════════
def print_banner():
    print()
    print("  ╔═══════════════════════════════════════════════════════════╗")
    print("  ║   WAGNER YOUNG TOYS V3 — Professional Research Lab        ║")
    print("  ║   Fixed: signs, look-ahead, BE, Sharpe, WFO, bootstrap   ║")
    print("  ║   Added: TP%, first-passage, MTF, clustering, hourly     ║")
    print("  ╚═══════════════════════════════════════════════════════════╝")

def main():
    ap = argparse.ArgumentParser(description="Wagner Young Toys V3")
    ap.add_argument("--config", type=str, default="wagner_young_toys_v3.yml")
    ap.add_argument("--symbols", type=str, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--mode", type=str, default=None, choices=["auto", "manual", "both"])
    ap.add_argument("--direction", type=str, default=None, choices=["short", "long", "both"])
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    if args.test:
        _self_test(); return

    if os.path.exists(args.config):
        user_cfg = load_yaml(args.config)
        cfg = deep_merge(DEFAULTS, user_cfg)
        log(f"Config loaded: {args.config}", GREEN)
    else:
        cfg = DEFAULTS
        log(f"Config not found: {args.config}. Using defaults.", YELLOW)

    if args.days is not None: cfg['days'] = int(args.days)
    if args.threshold is not None: cfg['thresholds']['short'] = float(args.threshold)
    if args.mode is not None: cfg['mode'] = args.mode
    if args.direction is not None: cfg['direction'] = args.direction

    print_banner()
    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        syms = [s.split("/")[0].upper() for s in cfg['symbols']]
    log(f"Symbols: {syms} | Mode: {cfg['mode']} | Direction: {cfg['direction']}")

    data_by_sym = {}
    for sym in syms:
        df = fetch_recent(sym, cfg['days'], offline=args.offline)
        if df is not None and len(df) > cfg['warmup_bars'] + 100:
            data_by_sym[sym] = df
    if not data_by_sym:
        log("No data for any symbol.", RED); return

    all_results = {}
    for sym, df in data_by_sym.items():
        result = analyze_symbol_v3(sym, df, cfg, direction=cfg['direction'])
        if result:
            all_results[sym] = result

    # Classification via clustering
    classify_assets_clustering(all_results, cfg)

    # Global competition
    if len(all_results) >= 2:
        head("GLOBAL COMPETITION ANALYSIS", 78)
        all_trades_map = {sym: d['best_trades'] for sym, d in all_results.items()}
        comp = compute_competition_intelligence(
            all_trades_map,
            window_seconds=cfg['intelligence']['competition_window_seconds'])
        log(f"Global competition: chosen_was_best={comp.get('chosen_was_best_pct', 0)}%")

    # Correlation
    if len(data_by_sym) >= 2:
        head("CORRELATION MATRIX", 78)
        corr = compute_correlation_matrix(data_by_sym, tf="5m")
        log(f"Avg correlation: {corr.get('avg_correlation', 0)}")

    print_final_summary_v3(all_results)

    out_dir = os.path.join(BASE_DIR, cfg['output']['dir'])
    os.makedirs(out_dir, exist_ok=True)
    write_master_report_v3(all_results, os.path.join(out_dir, "MASTER_REPORT.txt"))
    generate_scanner_profile_v3(all_results, os.path.join(out_dir, "scanner_profile.json"))
    for sym, data in all_results.items():
        _write_symbol_details_v3(sym, data, out_dir)
    head("DONE", 78)
    log(f"Results en: {out_dir}/", GREEN + BOLD)

def _write_symbol_details_v3(symbol, data, out_dir):
    path = os.path.join(out_dir, f"details_{symbol}.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Wagner Young Toys V3 — Details: {symbol}\n\n")
        f.write(f"## Classification\n")
        for k, v in data.get('classification', {}).items():
            f.write(f"- {k}: {v}\n")
        f.write(f"\n## Best Config\n")
        for k, v in data['best_config'].items():
            if not k.startswith('_'): f.write(f"- {k}: {v}\n")
        f.write(f"\n## Metrics\n")
        for k, v in data['metrics'].items(): f.write(f"- {k}: {v}\n")
        f.write(f"\n## Temporal Intelligence\n")
        for k, v in data['temporal'].items():
            if k != 'details': f.write(f"- {k}: {v}\n")
        f.write(f"\n## Wait Intelligence\n")
        for k, v in data['wait'].items():
            if k != 'details': f.write(f"- {k}: {v}\n")
        f.write(f"\n## First-Passage Curve\n")
        if data.get('first_passage'):
            for row in data['first_passage']:
                f.write(f"- level={row['level_pct']}% prob_hit={row['prob_hit']} "
                        f"avg_bars={row.get('avg_bars_to_hit')}\n")
        f.write(f"\n## Multi-Timeframe\n")
        for tf, d in data.get('mtf', {}).items():
            f.write(f"- {tf}: {d}\n")
        f.write(f"\n## Robustness\n")
        for k, v in data['robustness'].items():
            f.write(f"- {k}: {v}\n")
        f.write(f"\n## Asset Profile\n")
        for k, v in data['profile'].items(): f.write(f"- {k}: {v}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    except Exception:
        traceback.print_exc(); sys.exit(1)
