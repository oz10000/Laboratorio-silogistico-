#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WagnerJunkToys2.py — Laboratorio de Inteligencia para Escáneres
================================================================

Versión 2: evoluciona de backtester a Laboratorio de Inteligencia.
Produce toda la información que el escáner necesita (no solo config).

8 BLOQUES DE INTELIGENCIA:
  1. Temporal      — evolución completa de cada trade
  2. Score         — velocidad/aceleración/curvatura/persistencia
  3. Predictibilidad — índice de confianza (no solo PF)
  4. Espera        — ¿era mejor esperar? (opportunity cost)
  5. Competencia   — competición multi-activo
  6. Portfolio     — señales simultáneas
  7. Cancelación   — cuándo NO entrar
  8. Escáner       — scanner_profile.json

REUTILIZA SIN CAMBIOS:
  · Descarga multi-exchange (Binance→Bybit→KuCoin→Gate→OKX)
  · DOG Indicator (coeficientes congelados)
  · Grid search core (compatible con WagnerShanktoys.py)

USO:
  python WagnerJunkToys2.py --config WagnerJunkToys2.yml
  python WagnerJunkToys2.py --config ... --symbols XRP,DOGE,SOL
  python WagnerJunkToys2.py --test
"""

import os, sys, json, time, math, argparse, traceback
from datetime import datetime, timezone
from pathlib import Path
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
    from multiprocessing import Pool, cpu_count as _cpu_count
    _HAVE_MP = True
except ImportError:
    _HAVE_MP = False
    def _cpu_count(): return 1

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
    if color:
        print(f"  {color}{msg}{RESET}", flush=True)
    else:
        print(f"  {msg}", flush=True)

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
    a = np.nan_to_num(np.asarray(x, dtype=np.float64),
                      nan=0.0, posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_series else out

def _to_score(raw, w=500, min_periods=100, sd_floor=1e-6):
    """DOG z-score → 0..100. EXACT from original."""
    if isinstance(raw, np.ndarray):
        raw = pd.Series(raw)
    s = raw.astype(float)
    mu = s.rolling(w, min_periods=min_periods).mean()
    sd = s.rolling(w, min_periods=min_periods).std().where(
        lambda x: x > sd_floor, sd_floor)
    z = (s - mu) / sd
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

# ══════════════════════════════════════════════════════════════════════════
# ASCII TABLE
# ══════════════════════════════════════════════════════════════════════════
def render_table(headers, rows, align=None, max_width=140):
    if not rows:
        return ["  (no data)"]
    if align is None:
        align = ['<'] * len(headers)
    str_rows = [[str(c) if c is not None else '' for c in r] for r in rows]
    str_headers = [str(h) for h in headers]

    widths = [len(h) for h in str_headers]
    for r in str_rows:
        for i, c in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(c))

    it = 500
    while sum(widths) + 3 * (len(widths) - 1) > max_width and it > 0:
        i_max = widths.index(max(widths))
        if widths[i_max] <= 4:
            break
        widths[i_max] -= 1
        it -= 1

    def _fmt(cells):
        parts = []
        for i, c in enumerate(cells):
            if i >= len(widths):
                break
            w = widths[i]
            if len(c) > w:
                c = c[:max(1, w - 1)] + "…" if w > 1 else c[:w]
            parts.append(f"{c:{align[i]}{w}}")
        return "  " + " | ".join(parts)

    lines = [_fmt(str_headers)]
    lines.append("  " + "─+".join("─" * w for w in widths) + "─")
    for r in str_rows:
        lines.append(_fmt(r))
    return lines

def print_table(headers, rows, align=None):
    for line in render_table(headers, rows, align=align):
        print("  " + line)

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
DEFAULTS = {
    "symbols": ["XRP/USDT", "DOGE/USDT"],
    "timeframe": "1m",
    "days": 60,
    "warmup_bars": 300,
    "score_threshold": 20.0,
    "session": "ALL",
    "costs": {"commission_bps": 4.0, "slippage_bps": 2.0, "spread_bps": 1.0},
    "optimization": {
        "break_even": {
            "trigger_min_pct": 0.0, "trigger_max_pct": 1.0, "trigger_step_pct": 0.1,
            "offset_min_pct": 0.0, "offset_max_pct": 0.2, "offset_step_pct": 0.1,
        },
        "take_profit": {"rr_min": 1.0, "rr_max": 3.0, "rr_step": 0.5},
        "stop_loss": {"methods": ["atr"], "atr_min": 1.5, "atr_max": 3.0, "atr_step": 0.5},
        "trailing": {
            "modes": ["none", "immediate", "activation"],
            "activation_pct_values": [0.3, 0.6],
            "distance_atr_values": [1.0],
        },
    },
    "robustness": {
        "wfo_folds": 4, "mc_iterations": 500,
        "bootstrap_iterations": 500, "sensitivity_range": 0.2,
    },
    "similarity": {
        "reference_symbols": ["XRP", "DOGE"],
        "weights": {
            "volatility": 0.20, "atr_pct": 0.20, "signal_freq": 0.20,
            "score_std": 0.15, "score_slope_std": 0.15, "return_kurtosis": 0.10,
        },
        "candidate_lookback_days": 7,
    },
    "intelligence": {
        "curve_stride": 20,
        "wait_lookahead_bars": 60,
        "competition_window_bars": 30,
        "edge_half_life_threshold": 0.5,
        "premium_zscore_threshold": 1.5,
    },
    "classification": {
        "A_quality_min": 75.0,
        "A_predictability_min": 70.0,
        "B_quality_min": 50.0,
        "B_predictability_min": 50.0,
        "concentration_max": 0.70,
        "min_trades": 10,
    },
    "output": {"dir": "results"},
    "runtime": {"n_workers": 0},
}

def load_yaml(path):
    if not _HAVE_YAML:
        raise RuntimeError("PyYAML required. pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return _yaml.safe_load(f)

def deep_merge(base, override):
    result = dict(base)
    for k, v in (override or {}).items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

# ══════════════════════════════════════════════════════════════════════════
# DATA FETCH — EXACT reuse from WagnerShanktoys.py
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
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None

def _normalize(df):
    if df is None or df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        return None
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
              .drop_duplicates("timestamp")
              .sort_values("timestamp")
              .reset_index(drop=True))

def _rows_to_df(rows):
    if not rows:
        return None
    return _normalize(pd.DataFrame(rows).drop_duplicates("timestamp"))

def _fetch_binance(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.binance.com/api/v3/klines",
                       {"symbol": f"{symbol}USDT", "interval": "1m",
                        "startTime": cur, "endTime": end, "limit": 1000})
        if not j or not isinstance(j, list):
            break
        for k in j:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(j[-1][0]) + 60000
        time.sleep(0.05)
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
        cur = int(batch[-1][0]) + 60000
        time.sleep(0.15)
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
        cur = oldest - 60000
        time.sleep(0.05)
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
        cur = int(j[-1][0]) + 60
        time.sleep(0.05)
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
        except Exception:
            return None

    if os.path.exists(cache_f):
        try:
            mtime = os.path.getmtime(cache_f)
            if time.time() - mtime < 3600:
                df = _normalize(pd.read_csv(cache_f))
                if df is not None and len(df) >= days * 1440 * 0.5:
                    log(f"[{sym_clean}] cache hit: {len(df)} barras", GRAY)
                    return df
        except Exception:
            pass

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
# DOG INDICATOR — EXACT reuse from WagnerShanktoys.py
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

def compute_dog_score(df):
    """DOG Indicator scoring — EXACT frozen coefficients."""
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

    momentum = (-30 * r5 - 15 * r15 - 5 * r30
                - 20 * (mh / atr_safe) + 0.5 * (50 - rsi_series) / 50)
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)

    trend = (-(e9 - e21) / atr_safe - 0.5 * (close - e50) / atr_safe)
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().values
    volume_comp = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)

    rh = pd.Series(high).rolling(50, min_periods=25).max().values
    weakness = np.nan_to_num(20 * (close - rh) / np.where(rh > 0, rh, 1e-9),
                             nan=0.0, posinf=0.0, neginf=0.0)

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
# INTELIGENCIA 1: SCORE DYNAMICS
# ══════════════════════════════════════════════════════════════════════════
def compute_score_dynamics(score, threshold, lookback=30):
    """
    Para cada barra, computa:
      · velocity:     d(score)/d(bar)   [pendiente local]
      · acceleration: d²(score)/d(bar)²
      · curvature:    acceleration / (1+velocity²)^1.5
      · persistence:  barras consecutivas con score < threshold
      · rebound_count: veces que score rebotó sobre threshold desde el último cruce
    
    FÓRMULAS:
      velocity[i] = (score[i] - score[i-lookback]) / lookback
      acceleration[i] = velocity[i] - velocity[i-1]
      curvature[i] = acceleration[i] / (1 + velocity[i]^2)^1.5
      persistence[i] = i - last_bar_above_threshold
      rebound_count[i] = count of threshold_up_crosses since last threshold_down_cross
    """
    s = np.asarray(score, dtype=float)
    n = len(s)
    velocity = np.zeros(n)
    acceleration = np.zeros(n)
    curvature = np.zeros(n)
    persistence = np.zeros(n, dtype=int)
    rebound_count = np.zeros(n, dtype=int)

    for i in range(n):
        if i >= lookback:
            velocity[i] = (s[i] - s[i - lookback]) / lookback
        if i >= 1:
            acceleration[i] = velocity[i] - velocity[i - 1]
        curvature[i] = acceleration[i] / (1 + velocity[i]**2)**1.5

    # persistence and rebound_count
    last_above = 0
    rebounds = 0
    for i in range(n):
        if s[i] < threshold:
            persistence[i] = i - last_above
        else:
            last_above = i
            persistence[i] = 0
        # rebound: transition from < threshold to >= threshold
        if i > 0 and s[i - 1] < threshold and s[i] >= threshold:
            rebounds += 1
        rebound_count[i] = rebounds

    return {
        "velocity": velocity,
        "acceleration": acceleration,
        "curvature": curvature,
        "persistence": persistence,
        "rebound_count": rebound_count,
    }

# ══════════════════════════════════════════════════════════════════════════
# SIMULATOR v2 — CON FULL TRADE EVOLUTION TRACKING
# ══════════════════════════════════════════════════════════════════════════
def simulate_short_v2(high, low, close, atr_arr, signals, score,
                      sl_atr_mult, tp_rr,
                      be_trigger_pct, be_offset_pct,
                      trail_mode, trail_activation_pct, trail_dist_atr,
                      commission_frac,
                      score_dynamics=None,
                      curve_stride=20):
    """
    Simulador SHORT v2. Registra evolución COMPLETA de cada trade.
    
    Output por trade (además de lo v1):
      · score_entry, score_velocity_entry, score_acceleration_entry
      · score_persistence_entry, score_rebound_count_entry
      · time_to_tp, time_to_sl, time_to_be, time_to_trail, time_to_mfe, time_to_mae
      · mfe_bar_offset, mae_bar_offset
      · curve: lista de (bar_offset, price, pnl_pct, sl_price, score_val)
               muestreada cada curve_stride
      · edge_half_life_bars: barras hasta que edge cae a 50% del pico
      · edge_decay_rate: tasa de decaimiento exponencial
      · profit_lock_active: bool (BE activado)
      · trail_active: bool (trailing activado)
    """
    n = len(close)
    high_l = high.tolist() if isinstance(high, np.ndarray) else list(high)
    low_l = low.tolist() if isinstance(low, np.ndarray) else list(low)
    close_l = close.tolist() if isinstance(close, np.ndarray) else list(close)
    atr_l = atr_arr.tolist() if isinstance(atr_arr, np.ndarray) else list(atr_arr)
    sig_l = signals.tolist() if isinstance(signals, np.ndarray) else list(signals)
    score_l = score.tolist() if isinstance(score, np.ndarray) else list(score)

    trades = []
    i = 0
    while i < n:
        if not sig_l[i]:
            i += 1
            continue

        entry = close_l[i]
        a = atr_l[i]
        if not (a > 0) or not np.isfinite(a):
            i += 1
            continue

        sl_price = entry + sl_atr_mult * a
        risk = sl_price - entry
        if not (risk > 0):
            i += 1
            continue
        tp_price = entry - tp_rr * risk

        be_active = False
        trail_active = False
        be_price = entry * (1.0 + be_offset_pct / 100.0)
        mfe = 0.0; mae = 0.0
        mfe_bar = i; mae_bar = i
        time_to_be = -1; time_to_trail = -1
        time_to_tp = -1; time_to_sl = -1

        curve = []
        peak_equity = 0.0
        edge_half_life = -1

        exit_bar = -1; exit_price = 0.0; exit_reason = ''

        j = i + 1
        while j < n:
            hj = high_l[j]; lj = low_l[j]

            # SL first (conservative)
            if hj >= sl_price:
                exit_bar, exit_price, exit_reason = j, sl_price, 'SL'
                time_to_sl = j - i
                curve.append((j - i, sl_price, (entry - sl_price) / entry,
                              sl_price, score_l[j]))
                break
            # TP
            if lj <= tp_price:
                exit_bar, exit_price, exit_reason = j, tp_price, 'TP'
                time_to_tp = j - i
                curve.append((j - i, tp_price, (entry - tp_price) / entry,
                              sl_price, score_l[j]))
                break

            gain = entry - lj
            loss = hj - entry
            if gain > mfe:
                mfe = gain; mfe_bar = j
            if loss > mae:
                mae = loss; mae_bar = j

            current_pnl = (entry - close_l[j]) / entry

            # track peak for edge half-life
            if current_pnl > peak_equity:
                peak_equity = current_pnl

            # edge half-life check
            if edge_half_life < 0 and peak_equity > 0:
                if current_pnl < 0.5 * peak_equity:
                    edge_half_life = j - i

            # BE update
            if not be_active and be_trigger_pct > 0:
                profit_pct = gain / entry * 100.0
                if profit_pct >= be_trigger_pct:
                    be_active = True
                    time_to_be = j - i
                    if be_price < sl_price:
                        sl_price = be_price

            # Trailing update
            if trail_mode == 'immediate':
                new_sl = lj + trail_dist_atr * atr_l[j]
                if new_sl < sl_price:
                    sl_price = new_sl
            elif trail_mode == 'activation':
                if not trail_active:
                    profit_pct = gain / entry * 100.0
                    if profit_pct >= trail_activation_pct:
                        trail_active = True
                        time_to_trail = j - i
                if trail_active:
                    new_sl = lj + trail_dist_atr * atr_l[j]
                    if new_sl < sl_price:
                        sl_price = new_sl

            # sample curve
            if (j - i) % curve_stride == 0:
                curve.append((j - i, close_l[j], current_pnl, sl_price, score_l[j]))

            j += 1

        if exit_bar == -1:
            exit_bar = n - 1
            exit_price = close_l[n - 1]
            exit_reason = 'END'

        bars = exit_bar - i
        gross = (entry - exit_price) / entry
        net = gross - commission_frac

        # score dynamics at entry
        sd = score_dynamics or {}
        vel_e = float(sd.get('velocity', np.zeros(n))[i])
        acc_e = float(sd.get('acceleration', np.zeros(n))[i])
        curv_e = float(sd.get('curvature', np.zeros(n))[i])
        pers_e = int(sd.get('persistence', np.zeros(n, dtype=int))[i])
        reb_e = int(sd.get('rebound_count', np.zeros(n, dtype=int))[i])

        trades.append({
            'entry_bar': i, 'exit_bar': exit_bar, 'bars': bars,
            'entry': entry, 'exit': exit_price,
            'gross': gross, 'net': net, 'reason': exit_reason,
            'mfe': mfe, 'mae': mae,
            'mfe_bar_offset': mfe_bar - i,
            'mae_bar_offset': mae_bar - i,
            'win': net > 0,
            'score_entry': score_l[i],
            'score_velocity_entry': vel_e,
            'score_acceleration_entry': acc_e,
            'score_curvature_entry': curv_e,
            'score_persistence_entry': pers_e,
            'score_rebound_count_entry': reb_e,
            'time_to_tp': time_to_tp,
            'time_to_sl': time_to_sl,
            'time_to_be': time_to_be,
            'time_to_trail': time_to_trail,
            'profit_lock_active': be_active,
            'trail_active': trail_active,
            'edge_half_life_bars': edge_half_life,
            'curve': curve,
        })

        i = exit_bar + 1

    return trades

# ══════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════
def _empty_metrics():
    return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
            "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0,
            "AvgBars": 0.0, "MaxBars": 0,
            "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0,
            "MAE_pct": 0.0, "MFE_pct": 0.0,
            "Recovery": 0.0, "Calmar": 0.0,
            "Profit_net_pct": 0.0, "Ulcer": 0.0,
            "Longs": 0, "Shorts": 0, "Concentration": 0.0}

def compute_metrics(trades):
    if not trades:
        return _empty_metrics()
    nets = np.array([t['net'] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0:
        return _empty_metrics()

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

    if n >= 2:
        sharpe = _safe_div(nets.mean(), nets.std(), 0.0) * np.sqrt(252 * 6)
        downside = nets[nets < 0]
        dstd = float(np.std(downside)) if len(downside) > 1 else 0.0
        sortino = _safe_div(nets.mean(), dstd, 0.0) * np.sqrt(252 * 6)
    else:
        sharpe = sortino = 0.0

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

    # NEW: concentration (max single trade / total abs)
    abs_nets = np.abs(nets)
    total_abs = float(abs_nets.sum()) if len(abs_nets) else 0.0
    concentration = _safe_div(float(abs_nets.max()), total_abs, 0.0) if len(abs_nets) else 0.0

    return {
        "N": n, "WR": round(wr, 2),
        "PF": round(pf, 3),
        "Exp_bps": round(exp_bps, 3),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "DD": round(dd, 2),
        "AvgBars": round(avg_bars, 1),
        "MaxBars": max_bars,
        "AvgWin_bps": round(avg_win_bps, 2),
        "AvgLoss_bps": round(avg_loss_bps, 2),
        "MAE_pct": round(mae_pct, 3),
        "MFE_pct": round(mfe_pct, 3),
        "Recovery": round(recovery, 3),
        "Calmar": round(calmar, 3),
        "Profit_net_pct": round(profit_net_pct, 3),
        "Ulcer": round(ulcer, 3),
        "Longs": 0, "Shorts": n,
        "Concentration": round(concentration, 3),
    }

def _composite_score(m):
    n = m.get('N', 0)
    if n < 5:
        return -1e9
    exp = m.get('Exp_bps', 0)
    pf = m.get('PF', 0)
    dd = abs(m.get('DD', 0))
    conc = m.get('Concentration', 0)

    exp_term = max(0, exp) / 100.0
    pf_term = min(pf, 5.0) if pf < 999 else 5.0
    dd_pen = max(0, 50 - dd) / 50.0
    n_term = min(1.0, np.log10(n + 1) / 2.0)
    conc_pen = max(0.0, 1.0 - conc * 1.5)  # penalize concentration > 66%

    return exp_term * pf_term * (0.3 + 0.7 * dd_pen) * n_term * conc_pen

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 2: TEMPORAL (time to events, edge decay)
# ══════════════════════════════════════════════════════════════════════════
def compute_temporal_intelligence(trades):
    """
    Agrega estadísticas temporales sobre una lista de trades.
    
    FÓRMULAS:
      avg_time_to_tp = mean(t.time_to_tp for t in trades if t.time_to_tp > 0)
      avg_time_to_sl = mean(t.time_to_sl for t in trades if t.time_to_sl > 0)
      avg_time_to_be = mean(t.time_to_be for t in trades if t.time_to_be > 0)
      avg_time_to_trail = mean(t.time_to_trail for t in trades if t.time_to_trail > 0)
      avg_edge_half_life = mean(t.edge_half_life_bars for t in trades if t.edge_half_life_bars > 0)
      avg_mfe_time = mean(t.mfe_bar_offset)
      avg_mae_time = mean(t.mae_bar_offset)
      time_to_mfe_ratio = avg_mfe_time / avg_bars
    """
    if not trades:
        return {"note": "no_trades"}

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

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 3: WAIT (opportunity cost)
# ══════════════════════════════════════════════════════════════════════════
def compute_wait_intelligence(trades, score, threshold, lookahead_bars=60):
    """
    Para cada trade con signal en bar i:
      · Look ahead i+1 .. i+lookahead_bars
      · Si score sigue bajando → mejor entry (wait fue mejor)
      · Si score rebota → entry actual fue mejor
    
    opportunity_cost = si_existe_mejor_signal_en_ventana
    wait_was_better = (mejor_signal.net > trade.net)
    
    FÓRMULAS:
      score_min_in_window = min(score[i+1 : i+lookahead])
      mejor_signal_score = score_min_in_window
      was_deeper = score_min_in_window < score[i]
      opportunity_cost_score = 0..100 (100 = esperar era mucho mejor)
    """
    if not trades:
        return {"n_trades": 0, "opportunity_cost_avg": 0}

    n = len(score)
    opportunities = []
    for t in trades:
        i = t['entry_bar']
        window_end = min(i + lookahead_bars + 1, n)
        if window_end <= i + 1:
            continue
        window_scores = score[i+1:window_end]
        min_score = float(np.min(window_scores)) if len(window_scores) else 999
        current_score = float(score[i])

        # was it deeper (lower score = better SHORT signal)?
        was_deeper = min_score < current_score
        depth_diff = current_score - min_score if was_deeper else 0.0

        # opportunity cost score (0-100)
        # normalized: depth_diff relative to threshold
        opp_cost = min(100.0, max(0.0, depth_diff / max(current_score, 1.0) * 100))

        opportunities.append({
            'entry_bar': i,
            'score_at_entry': current_score,
            'score_min_in_window': min_score,
            'depth_diff': round(depth_diff, 2),
            'opportunity_cost_score': round(opp_cost, 2),
            'wait_was_better': was_deeper and opp_cost > 20,
        })

    if not opportunities:
        return {"n_trades": 0, "opportunity_cost_avg": 0}

    return {
        "n_trades": len(opportunities),
        "opportunity_cost_avg": round(float(np.mean([o['opportunity_cost_score'] for o in opportunities])), 2),
        "wait_was_better_pct": round(100 * sum(1 for o in opportunities if o['wait_was_better']) / len(opportunities), 1),
        "avg_depth_diff": round(float(np.mean([o['depth_diff'] for o in opportunities])), 2),
        "details": opportunities,
    }

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 4: COMPETITION (multi-asset)
# ══════════════════════════════════════════════════════════════════════════
def compute_competition_intelligence(all_trades_by_symbol, window_bars=30):
    """
    Construye timeline global de señales. Para cada trade de cada activo:
      · Encuentra trades de otros activos dentro de ±window_bars
      · Compara calidad (net, mfe, etc.)
      · Determina si "chosen_was_best"
    
    FÓRMULAS:
      competitors = [trade_other for asset in others
                     for trade_other in trades_other
                     if abs(trade_other.entry_bar - trade.entry_bar) <= window]
      best_competitor_net = max(t.net for t in competitors) if any
      chosen_was_best = trade.net >= best_competitor_net
      competition_score = trade.net / max(best_competitor_net, eps)
    """
    # flatten timeline
    timeline = []
    for sym, trades in all_trades_by_symbol.items():
        for t in trades:
            timeline.append((t['entry_bar'], sym, t))
    timeline.sort(key=lambda x: x[0])

    competitions = []
    for idx, (bar, sym, trade) in enumerate(timeline):
        # find competitors within ±window_bars
        competitors = []
        for bar2, sym2, trade2 in timeline:
            if sym2 == sym:
                continue
            if abs(bar2 - bar) <= window_bars:
                competitors.append((sym2, trade2))

        if not competitors:
            competitions.append({
                'symbol': sym, 'bar': bar,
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
            'symbol': sym, 'bar': bar,
            'chosen_net': round(trade['net'] * 100, 3),
            'n_competitors': len(competitors),
            'best_competitor_symbol': best_comp[0],
            'best_competitor_net': round(best_net * 100, 3),
            'chosen_was_best': chosen_was_best,
            'competition_score': round(comp_score, 3),
        })

    if not competitions:
        return {"n_trades": 0}

    return {
        "n_trades": len(competitions),
        "chosen_was_best_pct": round(100 * sum(1 for c in competitions if c['chosen_was_best']) / len(competitions), 1),
        "avg_competitors_per_signal": round(float(np.mean([c['n_competitors'] for c in competitions])), 2),
        "avg_competition_score": round(float(np.mean([c['competition_score'] for c in competitions])), 3),
        "details": competitions,
    }

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 5: PREMIUM SCORE (excepcionalidad de cada trade)
# ══════════════════════════════════════════════════════════════════════════
def compute_premium_score(trades):
    """
    Para cada trade, computa z-scores de (net, mfe, speed) vs resto.
    Premium = combinación de z-scores.
    
    FÓRMULAS:
      z_net = (net - mean(nets)) / std(nets)
      z_mfe = (mfe - mean(mfes)) / std(mfes)
      z_speed = -(bars - mean(bars)) / std(bars)  [más rápido = mejor]
      premium_score = (z_net + z_mfe + z_speed) / 3
    
    Clasificación:
      premium_score > 1.5  → EXCEPCIONAL
      premium_score > 0.5  → BUENO
      premium_score < -0.5 → POBRE
    """
    if not trades or len(trades) < 3:
        return {"n_trades": len(trades), "note": "insufficient"}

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
            'trade_idx': i,
            'net': round(float(nets[i]) * 100, 3),
            'z_net': round(float(z_net), 3),
            'z_mfe': round(float(z_mfe), 3),
            'z_speed': round(float(z_speed), 3),
            'premium_score': round(float(premium), 3),
            'classification': ('EXCEPCIONAL' if premium > 1.5 else
                              'BUENO' if premium > 0.5 else
                              'POBRE' if premium < -0.5 else 'NORMAL'),
        })

    n_exc = sum(1 for s in scores if s['classification'] == 'EXCEPCIONAL')
    n_poor = sum(1 for s in scores if s['classification'] == 'POBRE')

    return {
        "n_trades": len(scores),
        "n_excepcional": n_exc,
        "n_pobre": n_poor,
        "n_normal": len(scores) - n_exc - n_poor,
        "avg_premium": round(float(np.mean([s['premium_score'] for s in scores])), 3),
        "premium_pct": round(100.0 * n_exc / len(scores), 1),
        "details": scores,
    }

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 6: QUALITY INDEX (compuesto)
# ══════════════════════════════════════════════════════════════════════════
def compute_quality_index(metrics, robustness, temporal, premium, wait):
    """
    Quality Index 0-100 combinando:
      · 0.20 PF (normalizado a [0,5])
      · 0.15 Exp_bps (normalizado a [0,100])
      · 0.10 DD (mejor = 0, peor = -5)
      · 0.10 Sharpe (normalizado a [0,15])
      · 0.10 Recovery (normalizado a [0,10])
      · 0.10 Concentration (mejor = 0, peor = 1)
      · 0.10 WFO consistency
      · 0.05 MC PF p05 (normalizado a [0,3])
      · 0.05 Bootstrap Exp p05 (normalizado a [0,50])
      · 0.05 Premium pct
    
    FÓRMULAS:
      norm(x, lo, hi) = clip((x - lo) / (hi - lo), 0, 1)
    
    Quality = 100 * sum(weight_i * norm_i)
    """
    def norm(x, lo, hi):
        try:
            return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception:
            return 0.0

    pf = metrics.get('PF', 0)
    exp = metrics.get('Exp_bps', 0)
    dd = abs(metrics.get('DD', 0))
    sharpe = metrics.get('Sharpe', 0)
    recovery = metrics.get('Recovery', 0)
    conc = metrics.get('Concentration', 0)

    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_score = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)

    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)

    premium_pct = premium.get('premium_pct', 0) / 100.0 if premium else 0

    components = {
        "pf":      0.20 * norm(min(pf, 5.0), 0, 5.0),
        "exp":     0.15 * norm(max(exp, 0), 0, 100.0),
        "dd":      0.10 * norm(5.0 - dd, 0, 5.0),
        "sharpe":  0.10 * norm(min(sharpe, 15), 0, 15.0),
        "recovery": 0.10 * norm(min(recovery, 10), 0, 10.0),
        "conc":    0.10 * norm(1.0 - conc, 0, 1.0),
        "wfo":     0.10 * wfo_score,
        "mc_p05":  0.05 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05":  0.05 * norm(max(bs_p05, 0), 0, 50.0),
        "premium": 0.05 * premium_pct,
    }

    quality = sum(components.values()) * 100.0

    return {
        "quality_index": round(quality, 2),
        "components": {k: round(v * 100, 2) for k, v in components.items()},
    }

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 7: PREDICTIBILITY INDEX
# ══════════════════════════════════════════════════════════════════════════
def compute_predictability_index(metrics, robustness, temporal, premium, competition):
    """
    Predictibilidad = consistencia del comportamiento.
    
    Componentes:
      · 0.25 WFO consistency (estabilidad entre folds)
      · 0.20 MC PF p05 (peor escenario estadístico)
      · 0.15 Bootstrap Exp p05
      · 0.15 Concentration (menor = más predecible)
      · 0.10 Competition chosen_was_best_pct
      · 0.15 Temporal regularity (edge half-life estable)
    """
    def norm(x, lo, hi):
        try:
            return float(np.clip((x - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
        except Exception:
            return 0.0

    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')
    wfo_score = {'HIGH': 1.0, 'MEDIUM': 0.5, 'LOW': 0.1, 'UNKNOWN': 0.3}.get(wfo_cons, 0.3)

    mc_p05 = robustness.get('mc', {}).get('PF_p05', 0)
    bs_p05 = robustness.get('bootstrap', {}).get('Exp_p05', 0)
    conc = metrics.get('Concentration', 0)
    chosen_best = competition.get('chosen_was_best_pct', 0) / 100.0 if competition else 0
    edge_hl = temporal.get('avg_edge_half_life', -1)

    # edge half-life stability: prefer moderate (10-30 bars)
    if edge_hl > 0:
        hl_score = 1.0 if 10 <= edge_hl <= 30 else max(0.0, 1.0 - abs(edge_hl - 20) / 20)
    else:
        hl_score = 0.3

    components = {
        "wfo_consistency": 0.25 * wfo_score,
        "mc_p05":          0.20 * norm(min(mc_p05, 3.0), 0, 3.0),
        "bs_p05":          0.15 * norm(max(bs_p05, 0), 0, 50.0),
        "low_conc":        0.15 * norm(1.0 - conc, 0, 1.0),
        "chosen_best":     0.10 * chosen_best,
        "edge_stable":     0.15 * hl_score,
    }

    predictability = sum(components.values()) * 100.0

    return {
        "predictability_index": round(predictability, 2),
        "components": {k: round(v * 100, 2) for k, v in components.items()},
    }

# ══════════════════════════════════════════════════════════════════════════
# INTELIGENCIA 8: CLASSIFICATION (A / B / No recomendado)
# ══════════════════════════════════════════════════════════════════════════
def classify_asset(metrics, quality, predictability, robustness, cfg):
    """
    Clasifica activo en A / B / C según:
      · Quality Index
      · Predictability Index
      · Red flags (concentración, N insuficiente, WFO LOW)
    
    Criterios:
      A (Premium):    Quality ≥ 75  AND  Pred ≥ 70  AND  no red flags
      B (Normal):     Quality ≥ 50  AND  Pred ≥ 50  AND  no red flags severos
      C (No recom.):  otherwise o red flag presente
    """
    c_cfg = cfg['classification']
    q_min_a = c_cfg['A_quality_min']
    p_min_a = c_cfg['A_predictability_min']
    q_min_b = c_cfg['B_quality_min']
    p_min_b = c_cfg['B_predictability_min']
    conc_max = c_cfg['concentration_max']
    min_trades = c_cfg['min_trades']

    n_trades = metrics.get('N', 0)
    conc = metrics.get('Concentration', 0)
    wfo_cons = robustness.get('wfo', {}).get('consistency', 'UNKNOWN')

    red_flags = []
    if conc > conc_max:
        red_flags.append(f"Concentración {conc:.2%} > {conc_max:.0%}")
    if n_trades < min_trades:
        red_flags.append(f"N={n_trades} < {min_trades}")
    if wfo_cons == 'LOW':
        red_flags.append("WFO consistency LOW")

    q_val = quality['quality_index']
    p_val = predictability['predictability_index']

    if red_flags:
        classification = "C"
        reason = "Red flags: " + "; ".join(red_flags)
    elif q_val >= q_min_a and p_val >= p_min_a:
        classification = "A"
        reason = f"Quality {q_val:.1f} ≥ {q_min_a}, Pred {p_val:.1f} ≥ {p_min_a}"
    elif q_val >= q_min_b and p_val >= p_min_b:
        classification = "B"
        reason = f"Quality {q_val:.1f} ≥ {q_min_b}, Pred {p_val:.1f} ≥ {p_min_b}"
    else:
        classification = "C"
        reason = f"Quality {q_val:.1f} o Pred {p_val:.1f} por debajo de umbral B"

    return {
        "classification": classification,
        "reason": reason,
        "red_flags": red_flags,
        "quality_index": q_val,
        "predictability_index": p_val,
    }

# ══════════════════════════════════════════════════════════════════════════
# GRID SEARCH — REUSO con extensión para score dynamics
# ══════════════════════════════════════════════════════════════════════════
def _arange_step(min_v, max_v, step):
    if step <= 0:
        return [min_v]
    vals = []
    v = min_v
    while v <= max_v + step * 0.001:
        vals.append(round(v, 8))
        v += step
    return vals

def _build_trail_configs(opt_cfg):
    tc = opt_cfg['trailing']
    out = []
    for mode in tc.get('modes', ['none']):
        if mode == 'none':
            out.append(('none', 0.0, 0.0))
        elif mode == 'immediate':
            for dist in tc.get('distance_atr_values', [1.0]):
                out.append(('immediate', 0.0, dist))
        elif mode == 'activation':
            for act in tc.get('activation_pct_values', [0.3]):
                for dist in tc.get('distance_atr_values', [1.0]):
                    out.append(('activation', act, dist))
    return out

def build_grid(opt_cfg, coarse=False):
    be = opt_cfg['break_even']; tp = opt_cfg['take_profit']; sl = opt_cfg['stop_loss']
    if coarse:
        be_triggers = _arange_step(be['trigger_min_pct'], be['trigger_max_pct'],
                                    max(be['trigger_step_pct'] * 5, 0.25))
        be_offsets = _arange_step(be['offset_min_pct'], be['offset_max_pct'],
                                   max(be['offset_step_pct'] * 5, 0.1))
        tp_rrs = _arange_step(tp['rr_min'], tp['rr_max'], max(tp['rr_step'] * 2, 0.5))
        sl_atrs = _arange_step(sl['atr_min'], sl['atr_max'], max(sl['atr_step'] * 2, 0.5))
    else:
        be_triggers = _arange_step(be['trigger_min_pct'], be['trigger_max_pct'],
                                    be['trigger_step_pct'])
        be_offsets = _arange_step(be['offset_min_pct'], be['offset_max_pct'],
                                   be['offset_step_pct'])
        tp_rrs = _arange_step(tp['rr_min'], tp['rr_max'], tp['rr_step'])
        sl_atrs = _arange_step(sl['atr_min'], sl['atr_max'], sl['atr_step'])

    trail_configs = _build_trail_configs(opt_cfg)
    grid = []
    for sl_v in sl_atrs:
        for tp_v in tp_rrs:
            for be_t in be_triggers:
                for be_o in be_offsets:
                    for tm, ta, td in trail_configs:
                        grid.append({
                            'sl_atr_mult': sl_v, 'tp_rr': tp_v,
                            'be_trigger_pct': be_t, 'be_offset_pct': be_o,
                            'trail_mode': tm, 'trail_activation_pct': ta,
                            'trail_dist_atr': td,
                        })
    return grid

def run_grid_search(high, low, close, atr_arr, signals, score, grid,
                    commission_frac, use_mp=True, n_workers=4):
    """
    Grid search con simulador v2. Cada config devuelve las métricas extendidas.
    """
    total = len(grid)
    log(f"Grid Search v2: {total} combinaciones", CYAN)
    t0 = time.time()
    results = []

    for idx, cfg in enumerate(grid):
        trades = simulate_short_v2(
            high, low, close, atr_arr, signals, score,
            cfg['sl_atr_mult'], cfg['tp_rr'],
            cfg['be_trigger_pct'], cfg['be_offset_pct'],
            cfg['trail_mode'], cfg['trail_activation_pct'],
            cfg['trail_dist_atr'],
            commission_frac,
            curve_stride=999999,  # no curve during grid (solo en best)
        )
        m = compute_metrics(trades)
        results.append({**cfg, **m})
        if (idx + 1) % max(1, total // 10) == 0:
            log(f"  {100*(idx+1)/total:5.1f}% ({idx+1}/{total}) "
                f"elapsed={time.time()-t0:.1f}s", GRAY)

    elapsed = time.time() - t0
    log(f"Grid completado en {elapsed:.1f}s "
        f"({total/max(elapsed,1e-6):.0f} cfg/s)", GREEN)

    for r in results:
        r['_score'] = _composite_score(r)
    results.sort(key=lambda x: -x.get('_score', 0))
    return results

# ══════════════════════════════════════════════════════════════════════════
# ROBUSTNESS — REUSO simplificado
# ══════════════════════════════════════════════════════════════════════════
def wfo_stability(best_cfg, high, low, close, atr_arr, signals, score,
                  commission_frac, n_folds=4):
    n = len(close)
    if n < n_folds * 100:
        return {"folds": [], "consistency": "UNKNOWN"}
    fold_size = n // n_folds
    folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else n
        trades = simulate_short_v2(
            high[start:end], low[start:end], close[start:end],
            atr_arr[start:end], signals[start:end], score[start:end],
            best_cfg['sl_atr_mult'], best_cfg['tp_rr'],
            best_cfg['be_trigger_pct'], best_cfg['be_offset_pct'],
            best_cfg['trail_mode'], best_cfg['trail_activation_pct'],
            best_cfg['trail_dist_atr'], commission_frac,
        )
        m = compute_metrics(trades)
        folds.append({'fold': i + 1, **m})

    pfs = [f['PF'] for f in folds if 0 < f['PF'] < 999]
    if len(pfs) > 1:
        pf_std = float(np.std(pfs))
        consistency = 'HIGH' if pf_std < 0.5 else ('MEDIUM' if pf_std < 1.5 else 'LOW')
    else:
        pf_std = 0.0; consistency = 'UNKNOWN'

    return {'folds': folds, 'PF_std': round(pf_std, 3),
            'PF_mean': round(float(np.mean(pfs)), 3) if pfs else 0.0,
            'consistency': consistency}

def monte_carlo(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10:
        return {"note": "insufficient_trades"}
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
    return {
        'N_iter': n_iter,
        'PF_mean': round(float(pfs.mean()), 3),
        'PF_std': round(float(pfs.std()), 3),
        'PF_p05': round(float(np.percentile(pfs_clean, 5)) if len(pfs_clean) else 0, 3),
        'PF_p95': round(float(np.percentile(pfs_clean, 95)) if len(pfs_clean) else 0, 3),
    }

def bootstrap(trades, n_iter=500, seed=SEED):
    if not trades or len(trades) < 10:
        return {"note": "insufficient_trades"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed)
    exps = []
    for _ in range(n_iter):
        sample = rng.choice(nets, size=len(nets), replace=True)
        exps.append(float(sample.mean() * 10000))
    exps = np.array(exps)
    return {
        'N_iter': n_iter,
        'Exp_mean': round(float(exps.mean()), 3),
        'Exp_std': round(float(exps.std()), 3),
        'Exp_p05': round(float(np.percentile(exps, 5)), 3),
        'Exp_p95': round(float(np.percentile(exps, 95)), 3),
    }

# ══════════════════════════════════════════════════════════════════════════
# ASSET PROFILE
# ══════════════════════════════════════════════════════════════════════════
def compute_asset_profile(df, score, atr_arr, signals, threshold):
    close = df['close'].astype(float).values
    high = df['high'].astype(float).values
    low = df['low'].astype(float).values
    n = len(close)
    if n < 100:
        return {"note": "insufficient_bars", "n_bars": n}

    returns = np.diff(close) / np.where(close[:-1] > 0, close[:-1], 1.0)
    returns = returns[np.isfinite(returns)]
    vol = float(np.std(returns)) if len(returns) else 0.0
    atr_pct = float(np.nanmean(atr_arr / np.where(close > 0, close, 1.0) * 100))
    n_signals = int(signals.sum())
    signal_freq = 1000.0 * n_signals / n if n > 0 else 0.0

    score_arr = np.asarray(score, dtype=float)
    score_finite = score_arr[np.isfinite(score_arr)]
    score_mean = float(score_finite.mean()) if len(score_finite) else 50.0
    score_std = float(score_finite.std()) if len(score_finite) else 0.0
    score_p05 = float(np.percentile(score_finite, 5)) if len(score_finite) else 0
    score_p95 = float(np.percentile(score_finite, 95)) if len(score_finite) else 100
    slope = np.diff(score_arr, prepend=score_arr[0])
    slope_std = float(np.nanstd(slope))

    ret_skew = float(pd.Series(returns).skew()) if len(returns) > 10 else 0.0
    ret_kurt = float(pd.Series(returns).kurt()) if len(returns) > 10 else 0.0
    amplitude_pct = float(np.mean((high - low) / np.where(close > 0, close, 1.0) * 100))

    if len(returns) > 2:
        autocorr_1 = float(np.corrcoef(returns[:-1], returns[1:])[0, 1])
        if not np.isfinite(autocorr_1): autocorr_1 = 0.0
    else:
        autocorr_1 = 0.0

    if n_signals > 1:
        sig_idx = np.where(signals)[0]
        gaps = np.diff(sig_idx)
        avg_gap_bars = float(np.mean(gaps))
    else:
        avg_gap_bars = float(n)

    return {
        "n_bars": n, "volatility": round(vol, 8),
        "atr_pct": round(atr_pct, 4),
        "amplitude_pct": round(amplitude_pct, 4),
        "signal_freq": round(signal_freq, 3),
        "n_signals": n_signals,
        "avg_gap_bars": round(avg_gap_bars, 2),
        "score_mean": round(score_mean, 3),
        "score_std": round(score_std, 3),
        "score_p05": round(score_p05, 2),
        "score_p95": round(score_p95, 2),
        "score_slope_std": round(slope_std, 4),
        "return_skew": round(ret_skew, 3),
        "return_kurtosis": round(ret_kurt, 3),
        "autocorr_1": round(autocorr_1, 4),
    }

# ══════════════════════════════════════════════════════════════════════════
# ANALYZE SYMBOL — v2 pipeline
# ══════════════════════════════════════════════════════════════════════════
def analyze_symbol_v2(symbol, df, cfg, all_trades_by_symbol=None):
    """
    Pipeline v2:
      1. Score + signals
      2. Score dynamics (velocity, acceleration, curvature, persistence)
      3. Grid search (v2 simulator)
      4. Best trades with full evolution
      5. Temporal intelligence
      6. Wait intelligence
      7. Premium scoring
      8. Robustness (WFO, MC, Bootstrap)
      9. Quality + Predictability
      10. Classification (A/B/C)
      11. Scanner profile fragment
    """
    head(f"ANALYZING {symbol}", 78)

    if df is None or len(df) < cfg['warmup_bars'] + 100:
        log(f"Datos insuficientes para {symbol}", RED)
        return None

    n = len(df)
    log(f"Barras: {n} | {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    # Score
    log("Computando DOG score...")
    score, atr_arr, comps = compute_dog_score(df)
    threshold = cfg['score_threshold']
    signals = np.asarray(score) < float(threshold)
    log(f"Score: [{score.min():.1f}, {score.max():.1f}] | "
        f"Señales (SHORT, thr={threshold}): {signals.sum()}")

    # Score dynamics
    log("Computando score dynamics...")
    score_dynamics = compute_score_dynamics(score, threshold, lookback=30)

    # Crop warmup
    warmup = cfg['warmup_bars']
    if n > warmup + 500:
        sl = slice(warmup, n)
        high = df['high'].values[sl].astype(float)
        low = df['low'].values[sl].astype(float)
        close = df['close'].values[sl].astype(float)
        atr_bt = atr_arr[sl].astype(float)
        sig_bt = signals[sl]
        score_bt = score[sl]
        ts_bt = df['timestamp'].values[sl]
    else:
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)
        close = df['close'].values.astype(float)
        atr_bt = atr_arr.astype(float)
        sig_bt = signals
        score_bt = score
        ts_bt = df['timestamp'].values

    commission_frac = (cfg['costs']['commission_bps'] +
                       cfg['costs']['slippage_bps'] +
                       cfg['costs']['spread_bps']) / 10000.0

    # Grid search
    head(f"GRID SEARCH v2 — {symbol}", 78)
    grid = build_grid(cfg['optimization'], coarse=False)
    log(f"Grid size: {len(grid)}", CYAN)
    results = run_grid_search(high, low, close, atr_bt, sig_bt, score_bt,
                              grid, commission_frac, use_mp=False)

    if not results:
        log("Grid search sin resultados.", RED)
        return None

    best = results[0]
    log(f"Best: PF={best['PF']} WR={best['WR']}% "
        f"Exp={best['Exp_bps']}bps DD={best['DD']}% "
        f"N={best['N']} Conc={best['Concentration']}")

    # Best trades with full evolution
    log("Simulando best con evolución completa...")
    best_trades = simulate_short_v2(
        high, low, close, atr_bt, sig_bt, score_bt,
        best['sl_atr_mult'], best['tp_rr'],
        best['be_trigger_pct'], best['be_offset_pct'],
        best['trail_mode'], best['trail_activation_pct'],
        best['trail_dist_atr'],
        commission_frac,
        score_dynamics=score_dynamics,
        curve_stride=cfg['intelligence']['curve_stride'],
    )
    best_metrics = compute_metrics(best_trades)

    # TEMPORAL INTELLIGENCE
    head(f"TEMPORAL INTELLIGENCE — {symbol}", 78)
    temporal = compute_temporal_intelligence(best_trades)
    print_table(['Feature', 'Value'],
                [[k, str(v)] for k, v in temporal.items() if k != 'details'])

    # WAIT INTELLIGENCE
    head(f"WAIT INTELLIGENCE — {symbol}", 78)
    wait = compute_wait_intelligence(
        best_trades, score_bt, threshold,
        lookahead_bars=cfg['intelligence']['wait_lookahead_bars'])
    log(f"Opportunity cost avg: {wait.get('opportunity_cost_avg', 0)}")
    log(f"Wait was better %: {wait.get('wait_was_better_pct', 0)}%")

    # PREMIUM SCORE
    head(f"PREMIUM SCORING — {symbol}", 78)
    premium = compute_premium_score(best_trades)
    log(f"Excepcional: {premium.get('n_excepcional', 0)} / "
        f"Normal: {premium.get('n_normal', 0)} / "
        f"Pobre: {premium.get('n_pobre', 0)}")
    log(f"Premium %: {premium.get('premium_pct', 0)}%")

    # ROBUSTNESS
    head(f"ROBUSTNESS — {symbol}", 78)
    wfo = wfo_stability(best, high, low, close, atr_bt, sig_bt, score_bt,
                        commission_frac, cfg['robustness']['wfo_folds'])
    mc = monte_carlo(best_trades, cfg['robustness']['mc_iterations'])
    bs = bootstrap(best_trades, cfg['robustness']['bootstrap_iterations'])
    log(f"WFO: {wfo['consistency']} (PF_std={wfo['PF_std']})")
    log(f"MC PF p05: {mc.get('PF_p05', 0)}")
    log(f"Bootstrap Exp p05: {bs.get('Exp_p05', 0)}")

    robustness = {'wfo': wfo, 'mc': mc, 'bootstrap': bs}

    # COMPETITION (placeholder - se completa si hay otros activos)
    competition = {"chosen_was_best_pct": 100, "n_trades": 0}
    if all_trades_by_symbol:
        comp_data = {**all_trades_by_symbol, symbol: best_trades}
        competition = compute_competition_intelligence(
            comp_data, window_bars=cfg['intelligence']['competition_window_bars'])
        log(f"Competition: chosen_was_best={competition.get('chosen_was_best_pct', 0)}%")

    # QUALITY + PREDICTABILITY
    head(f"QUALITY & PREDICTABILITY — {symbol}", 78)
    quality = compute_quality_index(best_metrics, robustness, temporal, premium, wait)
    predictability = compute_predictability_index(best_metrics, robustness,
                                                  temporal, premium, competition)
    log(f"Quality Index: {quality['quality_index']}")
    log(f"Predictability Index: {predictability['predictability_index']}")

    # CLASSIFICATION
    classification = classify_asset(best_metrics, quality, predictability,
                                    robustness, cfg)
    log(f"Classification: {classification['classification']} — {classification['reason']}")

    # ASSET PROFILE
    profile = compute_asset_profile(df, score, atr_arr, signals, threshold)

    # BUILD SCANNER PROFILE FRAGMENT
    scanner_fragment = {
        "symbol": symbol,
        "classification": classification['classification'],
        "classification_reason": classification['reason'],
        "red_flags": classification['red_flags'],
        "quality_index": quality['quality_index'],
        "quality_components": quality['components'],
        "predictability_index": predictability['predictability_index'],
        "predictability_components": predictability['components'],
        "best_config": {
            "sl_atr_mult": best['sl_atr_mult'],
            "tp_rr": best['tp_rr'],
            "be_trigger_pct": best['be_trigger_pct'],
            "be_offset_pct": best['be_offset_pct'],
            "trail_mode": best['trail_mode'],
            "trail_activation_pct": best['trail_activation_pct'],
            "trail_dist_atr": best['trail_dist_atr'],
        },
        "metrics": {
            "PF": best['PF'], "WR": best['WR'], "Exp_bps": best['Exp_bps'],
            "DD": best['DD'], "Sharpe": best['Sharpe'], "Sortino": best['Sortino'],
            "N": best['N'], "AvgBars": best['AvgBars'], "MaxBars": best['MaxBars'],
            "Concentration": best['Concentration'],
            "Profit_net_pct": best['Profit_net_pct'],
            "Recovery": best['Recovery'], "Ulcer": best['Ulcer'],
        },
        "temporal": temporal,
        "wait": {k: v for k, v in wait.items() if k != 'details'},
        "premium": {k: v for k, v in premium.items() if k != 'details'},
        "robustness": {
            "wfo_consistency": wfo['consistency'],
            "wfo_pf_std": wfo['PF_std'],
            "mc_pf_p05": mc.get('PF_p05', 0),
            "bs_exp_p05": bs.get('Exp_p05', 0),
        },
        "competition": {k: v for k, v in competition.items() if k != 'details'},
        "filters": {
            "best_hours_utc": _extract_best_hours(best_trades, ts_bt),
            "best_dows": _extract_best_dows(best_trades, ts_bt),
        },
        "profile": profile,
        "expected_frequency_per_day": round(best['N'] / max(cfg['days'], 1), 3),
        "expected_avg_gap_bars": profile.get('avg_gap_bars', 0),
    }

    return {
        'symbol': symbol,
        'best_config': best,
        'best_trades': best_trades,
        'metrics': best_metrics,
        'robustness': robustness,
        'temporal': temporal,
        'wait': wait,
        'premium': premium,
        'competition': competition,
        'quality': quality,
        'predictability': predictability,
        'classification': classification,
        'profile': profile,
        'scanner_fragment': scanner_fragment,
        'ts_bt': ts_bt,
    }

def _extract_best_hours(trades, timestamps, min_wr=60.0):
    """Extrae horas UTC con WR ≥ min_wr."""
    if not trades or len(timestamps) < 1:
        return []
    hourly = defaultdict(lambda: {'n': 0, 'wins': 0})
    for t in trades:
        idx = t['entry_bar']
        if idx < len(timestamps):
            try:
                h = pd.Timestamp(timestamps[idx]).hour
                hourly[h]['n'] += 1
                if t['win']: hourly[h]['wins'] += 1
            except Exception:
                pass
    return [h for h, d in hourly.items()
            if d['n'] >= 1 and 100 * d['wins'] / d['n'] >= min_wr]

def _extract_best_dows(trades, timestamps, min_wr=50.0):
    if not trades or len(timestamps) < 1:
        return []
    names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
    dow = defaultdict(lambda: {'n': 0, 'wins': 0})
    for t in trades:
        idx = t['entry_bar']
        if idx < len(timestamps):
            try:
                d = pd.Timestamp(timestamps[idx]).weekday()
                dow[d]['n'] += 1
                if t['win']: dow[d]['wins'] += 1
            except Exception:
                pass
    return [names[d] for d, v in dow.items()
            if v['n'] >= 1 and 100 * v['wins'] / v['n'] >= min_wr]

# ══════════════════════════════════════════════════════════════════════════
# MASTER REPORT
# ══════════════════════════════════════════════════════════════════════════
def write_master_report_v2(all_results, path):
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# Wagner Junk Toys 2 — Master Report\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")

        # Ranking by quality
        f.write("## Ranking by Quality Index\n\n")
        headers = ['#', 'Symbol', 'Class', 'Quality', 'Predictability',
                   'PF', 'WR', 'Exp_bps', 'DD', 'N', 'Conc']
        rows = []
        ranked = sorted(all_results.items(),
                        key=lambda x: -x[1]['quality']['quality_index'])
        for i, (sym, data) in enumerate(ranked):
            m = data['metrics']
            q = data['quality']['quality_index']
            p = data['predictability']['predictability_index']
            c = data['classification']['classification']
            rows.append([i + 1, sym, c, f"{q:.1f}", f"{p:.1f}",
                         m['PF'], f"{m['WR']:.1f}%", m['Exp_bps'],
                         f"{m['DD']:.2f}%", m['N'], f"{m['Concentration']:.2%}"])
        for line in render_table(headers, rows):
            f.write(line + "\n")

        f.write("\n## Per-Asset Details\n\n")
        for sym, data in ranked:
            f.write(f"### {sym} — Class {data['classification']['classification']}\n")
            f.write(f"- Quality: {data['quality']['quality_index']}\n")
            f.write(f"- Predictability: {data['predictability']['predictability_index']}\n")
            f.write(f"- Reason: {data['classification']['reason']}\n")
            f.write(f"- PF: {data['metrics']['PF']}\n")
            f.write(f"- WR: {data['metrics']['WR']}%\n")
            f.write(f"- Exp: {data['metrics']['Exp_bps']} bps\n")
            f.write(f"- DD: {data['metrics']['DD']}%\n")
            f.write(f"- N: {data['metrics']['N']}\n")
            f.write(f"- Concentration: {data['metrics']['Concentration']:.2%}\n")
            f.write(f"- Edge half-life: {data['temporal'].get('avg_edge_half_life', -1)} bars\n")
            f.write(f"- Wait was better: {data['wait'].get('wait_was_better_pct', 0)}%\n")
            f.write(f"- Premium pct: {data['premium'].get('premium_pct', 0)}%\n")
            f.write("\n")

# ══════════════════════════════════════════════════════════════════════════
# CONSOLE OUTPUT — Comprehensive
# ══════════════════════════════════════════════════════════════════════════
def print_final_summary(all_results):
    """Cuadro resumen final con toda la información por activo."""
    head("FINAL SUMMARY — WAGNER JUNK TOYS 2", 140)
    headers = ['Symbol', 'Class', 'Quality', 'Pred', 'PF', 'WR',
               'Exp_bps', 'DD', 'N', 'AvgBars', 'EdgeHL', 'Wait%', 'Premium%']
    rows = []
    ranked = sorted(all_results.items(),
                    key=lambda x: -x[1]['quality']['quality_index'])
    for sym, data in ranked:
        m = data['metrics']
        rows.append([
            sym,
            data['classification']['classification'],
            f"{data['quality']['quality_index']:.1f}",
            f"{data['predictability']['predictability_index']:.1f}",
            m['PF'], f"{m['WR']:.1f}%", m['Exp_bps'],
            f"{m['DD']:.2f}%", m['N'], m['AvgBars'],
            data['temporal'].get('avg_edge_half_life', -1),
            f"{data['wait'].get('wait_was_better_pct', 0):.0f}%",
            f"{data['premium'].get('premium_pct', 0):.0f}%",
        ])
    print_table(headers, rows)

    # Detailed per-asset
    for sym, data in ranked:
        head(f"DETAILS — {sym} — Class {data['classification']['classification']}", 78)
        log(f"Quality: {data['quality']['quality_index']} | "
            f"Pred: {data['predictability']['predictability_index']}", CYAN)
        log(f"Reason: {data['classification']['reason']}")
        if data['classification']['red_flags']:
            log(f"Red flags: {data['classification']['red_flags']}", RED)

        sub("Config óptima")
        bc = data['best_config']
        print_table(['Param', 'Value'], [
            ['SL ATR', bc['sl_atr_mult']],
            ['TP RR', bc['tp_rr']],
            ['BE trigger', f"{bc['be_trigger_pct']}%"],
            ['BE offset', f"{bc['be_offset_pct']}%"],
            ['Trail mode', bc['trail_mode']],
            ['Trail activation', f"{bc['trail_activation_pct']}%"],
            ['Trail dist ATR', bc['trail_dist_atr']],
        ])

        sub("Métricas clave")
        m = data['metrics']
        print_table(['Metric', 'Value'], [
            ['PF', m['PF']],
            ['WR', f"{m['WR']}%"],
            ['Exp', f"{m['Exp_bps']} bps"],
            ['DD', f"{m['DD']}%"],
            ['Sharpe', m['Sharpe']],
            ['Sortino', m['Sortino']],
            ['N trades', m['N']],
            ['Avg bars', m['AvgBars']],
            ['Max bars', m['MaxBars']],
            ['Concentration', f"{m['Concentration']:.2%}"],
            ['Profit net', f"{m['Profit_net_pct']}%"],
            ['Recovery', m['Recovery']],
            ['Ulcer', m['Ulcer']],
        ])

        sub("Inteligencia temporal")
        t = data['temporal']
        print_table(['Feature', 'Value'], [
            ['avg_time_to_tp', t.get('avg_time_to_tp', -1)],
            ['avg_time_to_sl', t.get('avg_time_to_sl', -1)],
            ['avg_time_to_be', t.get('avg_time_to_be', -1)],
            ['avg_edge_half_life', t.get('avg_edge_half_life', -1)],
            ['avg_mfe_time', t.get('avg_mfe_time', -1)],
            ['avg_mae_time', t.get('avg_mae_time', -1)],
            ['time_to_mfe_ratio', t.get('time_to_mfe_ratio', 0)],
        ])

        sub("Robustez")
        r = data['robustness']
        print_table(['Feature', 'Value'], [
            ['WFO consistency', r['wfo']['consistency']],
            ['WFO PF std', r['wfo']['PF_std']],
            ['MC PF p05', r['mc'].get('PF_p05', 0)],
            ['MC PF p95', r['mc'].get('PF_p95', 0)],
            ['Bootstrap Exp p05', r['bootstrap'].get('Exp_p05', 0)],
            ['Bootstrap Exp p95', r['bootstrap'].get('Exp_p95', 0)],
        ])

        sub("Filtros operativos")
        filt = data['scanner_fragment']['filters']
        log(f"Best hours UTC: {filt.get('best_hours_utc', [])}")
        log(f"Best DOWs: {filt.get('best_dows', [])}")

        sub("Esperanza de operación")
        log(f"Expected freq per day: "
            f"{data['scanner_fragment']['expected_frequency_per_day']}")
        log(f"Expected avg gap (bars): "
            f"{data['scanner_fragment']['expected_avg_gap_bars']}")

# ══════════════════════════════════════════════════════════════════════════
# SCANNER PROFILE JSON GENERATOR
# ══════════════════════════════════════════════════════════════════════════
def generate_scanner_profile(all_results, path):
    """
    Genera scanner_profile.json consumible por el escáner.
    
    Estructura:
      {
        "generated_at": ISO8601,
        "version": "2.0",
        "assets": {
          "SYMBOL": {
            "classification": "A" | "B" | "C",
            "quality_index": float,
            "predictability_index": float,
            "config": {...},
            "metrics": {...},
            "temporal": {...},
            "filters": {"best_hours": [...], "best_dows": [...]},
            "expected_frequency": float,
            "expected_avg_gap": float,
            "robustness": {...},
            "red_flags": [...]
          }
        }
      }
    """
    profile = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "version": "2.0",
        "source": "WagnerJunkToys2",
        "assets": {}
    }

    for sym, data in all_results.items():
        profile["assets"][sym] = data['scanner_fragment']

    with open(path, 'w', encoding='utf-8') as f:
        json.dump(profile, f, indent=2, default=str)
    log(f"Scanner profile escrito: {path}", GREEN)

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    log("Self-test WagnerJunkToys2...", CYAN)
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
    log(f"DOG score: [{score.min():.1f}, {score.max():.1f}]", GREEN)

    # Score dynamics
    sd = compute_score_dynamics(score, 20.0)
    log(f"Score dynamics: velocity range [{sd['velocity'].min():.2f}, "
        f"{sd['velocity'].max():.2f}]", GREEN)

    # Simulator v2
    signals = np.asarray(score) < 20.0
    trades = simulate_short_v2(
        df['high'].values, df['low'].values, df['close'].values,
        atr_arr, signals, score,
        sl_atr_mult=2.0, tp_rr=2.0,
        be_trigger_pct=0.5, be_offset_pct=0.1,
        trail_mode='none', trail_activation_pct=0.0, trail_dist_atr=0.0,
        commission_frac=0.0007,
        score_dynamics=sd,
    )
    log(f"Simulated trades: {len(trades)}", GREEN)
    assert len(trades) > 0

    # Verify curve exists
    has_curve = any(len(t.get('curve', [])) > 0 for t in trades)
    log(f"Curves present: {has_curve}", GREEN)

    # Temporal intelligence
    temporal = compute_temporal_intelligence(trades)
    log(f"Temporal: avg_bars={temporal.get('avg_bars')}, "
        f"avg_time_to_tp={temporal.get('avg_time_to_tp')}", GREEN)

    # Wait intelligence
    wait = compute_wait_intelligence(trades, score, 20.0)
    log(f"Wait: opp_cost={wait.get('opportunity_cost_avg')}, "
        f"wait_better%={wait.get('wait_was_better_pct')}%", GREEN)

    # Premium
    premium = compute_premium_score(trades)
    log(f"Premium: n_exc={premium.get('n_excepcional')}, "
        f"pct={premium.get('premium_pct')}%", GREEN)

    # Metrics
    m = compute_metrics(trades)
    log(f"Metrics: PF={m['PF']} WR={m['WR']}% Conc={m['Concentration']}", GREEN)

    # Quality with fake robustness
    fake_rob = {
        'wfo': {'consistency': 'MEDIUM', 'PF_std': 0.8},
        'mc': {'PF_p05': 1.5},
        'bootstrap': {'Exp_p05': 10.0},
    }
    q = compute_quality_index(m, fake_rob, temporal, premium, wait)
    p = compute_predictability_index(m, fake_rob, temporal, premium, {"chosen_was_best_pct": 75})
    log(f"Quality: {q['quality_index']}, Predictability: {p['predictability_index']}", GREEN)

    # Classification
    cls = classify_asset(m, q, p, fake_rob, DEFAULTS)
    log(f"Classification: {cls['classification']} — {cls['reason']}", GREEN)

    # Competition
    comp = compute_competition_intelligence({"XRP": trades[:5], "DOGE": trades[:5]})
    log(f"Competition: {comp.get('chosen_was_best_pct')}%", GREEN)

    log("✅ ALL SELF-TESTS PASSED", GREEN + BOLD)

# ══════════════════════════════════════════════════════════════════════════
# BANNER + MAIN
# ══════════════════════════════════════════════════════════════════════════
def print_banner():
    print()
    print("  ╔═══════════════════════════════════════════════════════════╗")
    print("  ║   WAGNER JUNK TOYS 2 — Intelligence Lab v2.0             ║")
    print("  ║   Temporal · Score · Wait · Competition · Premium        ║")
    print("  ║   Quality · Predictability · Classification · Scanner    ║")
    print("  ╚═══════════════════════════════════════════════════════════╝")

def main():
    ap = argparse.ArgumentParser(
        description="Wagner Junk Toys 2 — Intelligence Lab")
    ap.add_argument("--config", type=str, default="WagnerJunkToys2.yml")
    ap.add_argument("--symbols", type=str, default=None)
    ap.add_argument("--days", type=int, default=None)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--coarse", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    if args.test:
        _self_test()
        return

    # Config
    if os.path.exists(args.config):
        user_cfg = load_yaml(args.config)
        cfg = deep_merge(DEFAULTS, user_cfg)
        log(f"Config loaded: {args.config}", GREEN)
    else:
        cfg = DEFAULTS
        log(f"Config not found: {args.config}. Using defaults.", YELLOW)

    if args.days is not None:
        cfg['days'] = int(args.days)
    if args.threshold is not None:
        cfg['score_threshold'] = float(args.threshold)

    print_banner()

    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        syms = [s.split("/")[0].upper() for s in cfg['symbols']]
    log(f"Symbols: {syms}")

    # Fetch all data first
    data_by_sym = {}
    for sym in syms:
        df = fetch_recent(sym, cfg['days'], offline=args.offline)
        if df is not None and len(df) > cfg['warmup_bars'] + 100:
            data_by_sym[sym] = df

    if not data_by_sym:
        log("No data for any symbol.", RED)
        return

    # Analyze each
    all_results = {}
    for sym, df in data_by_sym.items():
        result = analyze_symbol_v2(sym, df, cfg, all_trades_by_symbol=None)
        if result:
            all_results[sym] = result

    # Global competition pass (after all trades collected)
    if len(all_results) >= 2:
        head("GLOBAL COMPETITION ANALYSIS", 78)
        all_trades_map = {sym: data['best_trades']
                          for sym, data in all_results.items()}
        comp = compute_competition_intelligence(
            all_trades_map,
            window_bars=cfg['intelligence']['competition_window_bars'])
        log(f"Global competition: chosen_was_best_pct={comp.get('chosen_was_best_pct', 0)}%")
        # Update each symbol's competition
        for sym in all_results:
            sym_comp = [c for c in comp.get('details', [])
                        if c.get('symbol') == sym]
            if sym_comp:
                all_results[sym]['competition'] = {
                    'chosen_was_best_pct': round(
                        100 * sum(1 for c in sym_comp if c['chosen_was_best']) / len(sym_comp), 1),
                    'n_trades': len(sym_comp),
                    'details': sym_comp,
                }

    # Print comprehensive summary
    print_final_summary(all_results)

    # Write outputs
    out_dir = os.path.join(BASE_DIR, cfg['output']['dir'])
    os.makedirs(out_dir, exist_ok=True)

    # Master report
    write_master_report_v2(all_results,
                            os.path.join(out_dir, "MASTER_REPORT.txt"))

    # Scanner profile JSON
    generate_scanner_profile(all_results,
                              os.path.join(out_dir, "scanner_profile.json"))

    # Per-symbol detailed txt
    for sym, data in all_results.items():
        _write_symbol_details_txt(sym, data, out_dir)

    head("DONE", 78)
    log(f"Results en: {out_dir}/", GREEN + BOLD)
    log(f"Symbols analyzed: {len(all_results)}")
    log(f"Scanner profile: {out_dir}/scanner_profile.json")

def _write_symbol_details_txt(symbol, data, out_dir):
    path = os.path.join(out_dir, f"details_{symbol}.txt")
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Wagner Junk Toys 2 — Details: {symbol}\n\n")
        f.write(f"## Classification\n")
        f.write(f"- class: {data['classification']['classification']}\n")
        f.write(f"- reason: {data['classification']['reason']}\n")
        f.write(f"- quality_index: {data['quality']['quality_index']}\n")
        f.write(f"- predictability_index: {data['predictability']['predictability_index']}\n")
        if data['classification']['red_flags']:
            f.write(f"- red_flags: {data['classification']['red_flags']}\n")

        f.write(f"\n## Best Config\n")
        for k, v in data['best_config'].items():
            if not k.startswith('_'):
                f.write(f"- {k}: {v}\n")

        f.write(f"\n## Metrics\n")
        for k, v in data['metrics'].items():
            f.write(f"- {k}: {v}\n")

        f.write(f"\n## Temporal Intelligence\n")
        for k, v in data['temporal'].items():
            if k != 'details':
                f.write(f"- {k}: {v}\n")

        f.write(f"\n## Wait Intelligence\n")
        for k, v in data['wait'].items():
            if k != 'details':
                f.write(f"- {k}: {v}\n")

        f.write(f"\n## Premium Scoring\n")
        for k, v in data['premium'].items():
            if k != 'details':
                f.write(f"- {k}: {v}\n")

        f.write(f"\n## Robustness\n")
        wfo = data['robustness']['wfo']
        f.write(f"- wfo_consistency: {wfo['consistency']}\n")
        f.write(f"- wfo_pf_std: {wfo['PF_std']}\n")
        f.write(f"- mc_pf_p05: {data['robustness']['mc'].get('PF_p05', 0)}\n")
        f.write(f"- bootstrap_exp_p05: {data['robustness']['bootstrap'].get('Exp_p05', 0)}\n")

        f.write(f"\n## Filters\n")
        filt = data['scanner_fragment']['filters']
        f.write(f"- best_hours_utc: {filt.get('best_hours_utc', [])}\n")
        f.write(f"- best_dows: {filt.get('best_dows', [])}\n")

        f.write(f"\n## Asset Profile\n")
        for k, v in data['profile'].items():
            f.write(f"- {k}: {v}\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
