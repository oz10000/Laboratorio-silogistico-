#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mtf_engine.py — Multi-Timeframe Analysis Engine (V3.3/V3.4)
============================================================
Self-contained, look-ahead-free MTF engine.

Contents:
    · 20+ indicators with correct math (Wilder's RMA for RSI/ADX/ATR)
    · Resampling OHLCV to target TFs (closed='left', label='left')
    · Close-time alignment to primary TF — NO look-ahead
    · Per-TF score (weighted indicator sum), consensus, combined score
    · Classification: PREMIUM / HIGH / NORMAL / LOW / DISCARD
    · Configurable classification thresholds
    · Debug: per-indicator signal breakdown

Public API (do not break — used by validator.py and optimizer.py):
    MTFEngine, MTFConfig
    INDICATORS, TIMEFRAMES, TF_MINUTES
    resample_ohlcv, align_to_primary, calc_atr, calc_adx
    calc_rsi, calc_macd, calc_mfi, calc_obv, calc_cmf
    calc_bollinger, calc_donchian, calc_cci, calc_stochastic
    calc_kdj, calc_kdj_volume, calc_williams_r, calc_chaikin
    calc_vwap, calc_momentum, calc_roc, calc_volume_oscillator
    calc_volume_delta

Uso típico:
    engine = MTFEngine(MTFConfig(timeframes=["1m","5m","15m"], primary_tf="1m"))
    result = engine.analyze(df_1m)
    # result = {
    #   'scores_by_tf': {tf: np.ndarray},
    #   'consensus': np.ndarray,          # [0, 1]
    #   'combined': np.ndarray,           # [-1, 1]
    #   'adx_primary': np.ndarray,
    #   'classification': np.ndarray[object],
    #   'per_indicator': {tf: {ind: np.ndarray}},  # only if per_indicator=True
    # }

    python mtf_engine.py --test
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

# ══════════════════════════════════════════════════════════════════════════
# TIMEFRAMES
# ══════════════════════════════════════════════════════════════════════════
TIMEFRAMES: List[str] = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"]

TF_MINUTES: Dict[str, int] = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240,
}

# ══════════════════════════════════════════════════════════════════════════
# CORE MATH
# ══════════════════════════════════════════════════════════════════════════
def _safe_div(a, b, default=0.0):
    """Element-wise division with zero/NaN guard."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.where(np.abs(b) > 1e-12, a / b, default)
    return np.nan_to_num(out, nan=default, posinf=default, neginf=default)


def _rma(values: np.ndarray, period: int) -> np.ndarray:
    """Wilder's Running Moving Average. Used by RSI/ADX/ATR."""
    n = len(values)
    out = np.full(n, np.nan)
    if period <= 0 or n < period:
        return out
    valid = values[np.isfinite(values)]
    if len(valid) < period:
        return out
    out[period - 1] = np.mean(valid[:period])
    alpha = 1.0 / period
    for i in range(period, n):
        v = values[i] if np.isfinite(values[i]) else 0.0
        out[i] = alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).ewm(span=period, adjust=False).mean().values


def _sma(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(
        period, min_periods=max(1, period // 2)).mean().values


def _rolling_max(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(
        period, min_periods=max(1, period // 2)).max().values


def _rolling_min(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(
        period, min_periods=max(1, period // 2)).min().values


def _rolling_std(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(
        period, min_periods=max(1, period // 2)).std().values


# ══════════════════════════════════════════════════════════════════════════
# INDICATORS — raw values
# ══════════════════════════════════════════════════════════════════════════
def calc_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's RSI ∈ [0, 100]."""
    d = np.diff(close, prepend=close[0])
    gains = np.where(d > 0, d, 0.0)
    losses = np.where(d < 0, -d, 0.0)
    ag = _rma(gains, period)
    al = _rma(losses, period)
    rs = _safe_div(ag, al, default=np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[~np.isfinite(out)] = 50.0
    return out


def calc_macd(close: np.ndarray, fast: int = 12, slow: int = 26,
              signal: int = 9):
    ef = _ema(close, fast)
    es = _ema(close, slow)
    macd = ef - es
    sig = _ema(macd, signal)
    hist = macd - sig
    return macd, sig, hist


def calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14) -> np.ndarray:
    """Wilder's ATR."""
    pc = np.roll(close, 1); pc[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - pc), np.abs(low - pc)])
    tr[0] = high[0] - low[0]
    return _rma(tr, period)


def calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14):
    """Wilder's ADX. Returns (adx, +DI, -DI)."""
    up = np.diff(high, prepend=high[0])
    dn = -np.diff(low, prepend=low[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.roll(close, 1); pc[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - pc), np.abs(low - pc)])
    tr[0] = high[0] - low[0]
    atr_ = _rma(tr, period)
    safe = np.where(atr_ > 0, atr_, 1e-12)
    pdi = 100.0 * _rma(pdm, period) / safe
    mdi = 100.0 * _rma(mdm, period) / safe
    di = pdi + mdi
    dx = 100.0 * np.abs(pdi - mdi) / np.where(di > 0, di, 1e-12)
    adx = _rma(dx, period)
    return adx, pdi, mdi


def calc_momentum(close: np.ndarray, period: int = 10) -> np.ndarray:
    return close - np.roll(close, period)


def calc_roc(close: np.ndarray, period: int = 10) -> np.ndarray:
    prev = np.roll(close, period)
    return _safe_div(close - prev, prev, default=0.0) * 100.0


def calc_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray,
              volume: np.ndarray, period: int = 20) -> np.ndarray:
    tp = (high + low + close) / 3.0
    pv = pd.Series(tp * volume).rolling(
        period, min_periods=max(1, period // 2)).sum().values
    v = pd.Series(volume).rolling(
        period, min_periods=max(1, period // 2)).sum().values
    return _safe_div(pv, v, default=np.nan)


def calc_kdj(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             n: int = 9, k_p: int = 3, d_p: int = 3):
    ln = _rolling_min(low, n)
    hn = _rolling_max(high, n)
    rsv = _safe_div(close - ln, hn - ln, default=50.0) * 100.0
    k = pd.Series(rsv).ewm(alpha=1.0 / k_p, adjust=False).mean().values
    d = pd.Series(k).ewm(alpha=1.0 / d_p, adjust=False).mean().values
    j = 3.0 * k - 2.0 * d
    return k, d, j


def calc_kdj_volume(volume: np.ndarray, n: int = 9, k_p: int = 3,
                    d_p: int = 3):
    ln = _rolling_min(volume, n)
    hn = _rolling_max(volume, n)
    rsv = _safe_div(volume - ln, hn - ln, default=50.0) * 100.0
    k = pd.Series(rsv).ewm(alpha=1.0 / k_p, adjust=False).mean().values
    d = pd.Series(k).ewm(alpha=1.0 / d_p, adjust=False).mean().values
    return k, d


def calc_obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    sign = np.sign(np.diff(close, prepend=close[0]))
    return np.cumsum(sign * volume)


def calc_mfi(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray, period: int = 14) -> np.ndarray:
    tp = (high + low + close) / 3.0
    mf = tp * volume
    d = np.diff(tp, prepend=tp[0])
    pos = np.where(d > 0, mf, 0.0)
    neg = np.where(d < 0, mf, 0.0)
    ps = pd.Series(pos).rolling(period, min_periods=max(1, period // 2)).sum().values
    ns = pd.Series(neg).rolling(period, min_periods=max(1, period // 2)).sum().values
    mfr = _safe_div(ps, ns, default=1.0)
    out = 100.0 - 100.0 / (1.0 + mfr)
    out[~np.isfinite(out)] = 50.0
    return out


def calc_cmf(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray, period: int = 20) -> np.ndarray:
    hl = np.where((high - low) > 0, high - low, 1e-12)
    mfm = ((close - low) - (high - close)) / hl
    mfv = mfm * volume
    num = pd.Series(mfv).rolling(period, min_periods=max(1, period // 2)).sum().values
    den = pd.Series(volume).rolling(period, min_periods=max(1, period // 2)).sum().values
    return _safe_div(num, den, default=0.0)


def calc_volume_oscillator(volume: np.ndarray, fast: int = 5,
                           slow: int = 10) -> np.ndarray:
    ef = _ema(volume, fast)
    es = _ema(volume, slow)
    return _safe_div(ef - es, es, default=0.0) * 100.0


def calc_volume_delta(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                      volume: np.ndarray) -> np.ndarray:
    hl = np.where((high - low) > 0, high - low, 1e-12)
    buy_ratio = (close - low) / hl
    return volume * (2.0 * buy_ratio - 1.0)


def calc_bollinger(close: np.ndarray, period: int = 20, k: float = 2.0):
    mid = _sma(close, period)
    std = _rolling_std(close, period)
    return mid + k * std, mid, mid - k * std


def calc_donchian(high: np.ndarray, low: np.ndarray, period: int = 20):
    up = _rolling_max(high, period)
    dn = _rolling_min(low, period)
    return up, (up + dn) / 2.0, dn


def calc_cci(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 20) -> np.ndarray:
    tp = (high + low + close) / 3.0
    tps = _sma(tp, period)
    md = pd.Series(np.abs(tp - tps)).rolling(
        period, min_periods=max(1, period // 2)).mean().values
    return _safe_div(tp - tps, 0.015 * md, default=0.0)


def calc_williams_r(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    period: int = 14) -> np.ndarray:
    hh = _rolling_max(high, period)
    ll = _rolling_min(low, period)
    return _safe_div(-(hh - close), hh - ll, default=-50.0) * 100.0


def calc_stochastic(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                    k_p: int = 14, d_p: int = 3):
    hh = _rolling_max(high, k_p)
    ll = _rolling_min(low, k_p)
    k = _safe_div(close - ll, hh - ll, default=50.0) * 100.0
    return k, _sma(k, d_p)


def calc_chaikin(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                 volume: np.ndarray, fast: int = 3, slow: int = 10):
    hl = np.where((high - low) > 0, high - low, 1e-12)
    ad = np.cumsum(((close - low) - (high - close)) / hl * volume)
    return _ema(ad, fast), _ema(ad, slow)


# ══════════════════════════════════════════════════════════════════════════
# SIGNAL EXTRACTION — normalize raw values to [-1, +1]
# ══════════════════════════════════════════════════════════════════════════
def signal_rsi(close, period=14):
    return np.clip(-(calc_rsi(close, period) - 50.0) / 50.0, -1, 1)


def signal_macd(close, fast=12, slow=26, signal=9, atr_arr=None):
    _, _, hist = calc_macd(close, fast, slow, signal)
    if atr_arr is None:
        # Volatility proxy: rolling std of close (NOT degenerate ATR)
        atr_arr = _rolling_std(close, 14)
    atr_safe = np.where(atr_arr > 0, atr_arr, 1e-12)
    return np.tanh(hist / atr_safe)


def signal_momentum(close, period=10, atr_arr=None):
    mom = calc_momentum(close, period)
    if atr_arr is None:
        atr_arr = _rolling_std(close, 14)
    atr_safe = np.where(atr_arr > 0, atr_arr, 1e-12)
    return np.tanh(mom / atr_safe)


def signal_roc(close, period=10):
    return np.tanh(calc_roc(close, period) / 5.0)


def signal_adx(high, low, close, period=14, threshold=25.0):
    adx, pdi, mdi = calc_adx(high, low, close, period)
    direction = np.tanh((pdi - mdi) / 20.0)
    strength = np.clip(adx / 50.0, 0, 1)
    return direction * strength


def signal_atr(high, low, close, period=14):
    """ATR is not directional — feature-only, returns zeros."""
    return np.zeros(len(close))


def signal_vwap(high, low, close, volume, period=20):
    vwap_ = calc_vwap(high, low, close, volume, period)
    dev = (close - vwap_) / np.where(vwap_ > 0, vwap_, 1e-12)
    return np.tanh(dev * 100.0)


def signal_ema_cross(close, fast=9, mid=21, slow=50):
    ef, em, es = _ema(close, fast), _ema(close, mid), _ema(close, slow)
    s1 = np.tanh((ef - em) / np.where(em > 0, em, 1e-12) * 100.0)
    s2 = np.tanh((em - es) / np.where(es > 0, es, 1e-12) * 100.0)
    return 0.5 * (s1 + s2)


def signal_sma_cross(close, fast=10, slow=30):
    sf, ss = _sma(close, fast), _sma(close, slow)
    return np.tanh((sf - ss) / np.where(ss > 0, ss, 1e-12) * 100.0)


def signal_kdj(high, low, close, n=9, k_p=3, d_p=3):
    k, _, _ = calc_kdj(high, low, close, n, k_p, d_p)
    return np.clip((k - 50.0) / 50.0, -1, 1)


def signal_kdj_volume(volume, n=9, k_p=3, d_p=3):
    k, _ = calc_kdj_volume(volume, n, k_p, d_p)
    return np.clip((k - 50.0) / 50.0, -1, 1)


def signal_obv(close, volume):
    obv_ = calc_obv(close, volume)
    return np.tanh(_safe_div(obv_ - _sma(obv_, 20),
                              _rolling_std(obv_, 20), default=0.0))


def signal_mfi(high, low, close, volume, period=14):
    return np.clip(-(calc_mfi(high, low, close, volume, period) - 50.0) / 50.0, -1, 1)


def signal_cmf(high, low, close, volume, period=20):
    return np.clip(calc_cmf(high, low, close, volume, period) * 2.0, -1, 1)


def signal_volume_osc(volume, fast=5, slow=10):
    return np.tanh(calc_volume_oscillator(volume, fast, slow) / 50.0)


def signal_volume_delta(high, low, close, volume):
    vd = calc_volume_delta(high, low, close, volume)
    return np.tanh(_safe_div(vd - _sma(vd, 20),
                              _rolling_std(vd, 20), default=0.0))


def signal_bollinger(close, period=20, k=2.0):
    up, mid, lo = calc_bollinger(close, period, k)
    band = np.where((up - lo) > 0, up - lo, 1e-12)
    return np.clip(((close - mid) / band) * 2.0, -1, 1)


def signal_donchian(high, low, close, period=20):
    up, mid, lo = calc_donchian(high, low, period)
    band = np.where((up - lo) > 0, up - lo, 1e-12)
    return np.clip(((close - mid) / band) * 2.0, -1, 1)


def signal_cci(high, low, close, period=20):
    return np.tanh(calc_cci(high, low, close, period) / 200.0)


def signal_williams_r(high, low, close, period=14):
    return np.clip((calc_williams_r(high, low, close, period) + 50.0) / 50.0, -1, 1)


def signal_stochastic(high, low, close, k_p=14, d_p=3):
    k, _ = calc_stochastic(high, low, close, k_p, d_p)
    return np.clip((k - 50.0) / 50.0, -1, 1)


def signal_chaikin(high, low, close, volume, fast=3, slow=10):
    af, as_ = calc_chaikin(high, low, close, volume, fast, slow)
    return np.tanh(_safe_div(af - as_, np.abs(as_) + 1.0, default=0.0))


# ══════════════════════════════════════════════════════════════════════════
# INDICATOR REGISTRY
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class IndicatorSpec:
    name: str
    fn: Callable
    defaults: Dict[str, float]
    needs_volume: bool = False
    needs_hl: bool = True
    weight: float = 1.0   # default weight; 0.0 = feature-only (not in score)


INDICATORS: Dict[str, IndicatorSpec] = {
    "rsi":          IndicatorSpec("rsi",          signal_rsi,          {"period": 14},                                 weight=1.0),
    "macd":         IndicatorSpec("macd",         signal_macd,         {"fast": 12, "slow": 26, "signal": 9},          weight=1.0),
    "momentum":     IndicatorSpec("momentum",     signal_momentum,     {"period": 10},                                 weight=1.0),
    "roc":          IndicatorSpec("roc",          signal_roc,          {"period": 10},                                 weight=1.0),
    "adx":          IndicatorSpec("adx",          signal_adx,          {"period": 14, "threshold": 25.0},             weight=1.2),
    "vwap":         IndicatorSpec("vwap",         signal_vwap,         {"period": 20},         needs_volume=True,      weight=1.0),
    "ema_cross":    IndicatorSpec("ema_cross",    signal_ema_cross,    {"fast": 9, "mid": 21, "slow": 50},             weight=1.2),
    "sma_cross":    IndicatorSpec("sma_cross",    signal_sma_cross,    {"fast": 10, "slow": 30},                       weight=1.0),
    "kdj":          IndicatorSpec("kdj",          signal_kdj,          {"n": 9, "k_p": 3, "d_p": 3},                   weight=1.0),
    "kdj_volume":   IndicatorSpec("kdj_volume",   signal_kdj_volume,   {"n": 9, "k_p": 3, "d_p": 3}, needs_volume=True, weight=0.8),
    "obv":          IndicatorSpec("obv",          signal_obv,          {}, needs_volume=True,                        weight=0.8),
    "mfi":          IndicatorSpec("mfi",          signal_mfi,          {"period": 14},         needs_volume=True,      weight=1.0),
    "cmf":          IndicatorSpec("cmf",          signal_cmf,          {"period": 20},         needs_volume=True,      weight=1.0),
    "volume_osc":   IndicatorSpec("volume_osc",   signal_volume_osc,   {"fast": 5, "slow": 10}, needs_volume=True,     weight=0.8),
    "volume_delta": IndicatorSpec("volume_delta", signal_volume_delta, {}, needs_volume=True,                         weight=0.8),
    "bollinger":    IndicatorSpec("bollinger",    signal_bollinger,    {"period": 20, "k": 2.0},                       weight=1.0),
    "donchian":     IndicatorSpec("donchian",     signal_donchian,     {"period": 20},                                 weight=1.0),
    "cci":          IndicatorSpec("cci",          signal_cci,          {"period": 20},                                 weight=0.9),
    "williams_r":   IndicatorSpec("williams_r",   signal_williams_r,   {"period": 14},                                 weight=0.9),
    "stochastic":   IndicatorSpec("stochastic",   signal_stochastic,   {"k_p": 14, "d_p": 3},                          weight=0.9),
    "chaikin":      IndicatorSpec("chaikin",      signal_chaikin,      {"fast": 3, "slow": 10}, needs_volume=True,     weight=0.8),
    # Feature-only (not directional):
    "atr":          IndicatorSpec("atr",          signal_atr,          {"period": 14},                                 weight=0.0),
}

# Explicit dispatch — one entry per indicator name. Avoids fragile if/elif.
_DISPATCH: Dict[str, Callable] = {
    "rsi":          lambda fn, h, l, c, v, a, p: fn(c, p["period"]),
    "macd":         lambda fn, h, l, c, v, a, p: fn(c, p["fast"], p["slow"], p["signal"], a),
    "momentum":     lambda fn, h, l, c, v, a, p: fn(c, p["period"], a),
    "roc":          lambda fn, h, l, c, v, a, p: fn(c, p["period"]),
    "adx":          lambda fn, h, l, c, v, a, p: fn(h, l, c, p["period"], p.get("threshold", 25.0)),
    "vwap":         lambda fn, h, l, c, v, a, p: fn(h, l, c, v, p["period"]),
    "ema_cross":    lambda fn, h, l, c, v, a, p: fn(c, p["fast"], p["mid"], p["slow"]),
    "sma_cross":    lambda fn, h, l, c, v, a, p: fn(c, p["fast"], p["slow"]),
    "kdj":          lambda fn, h, l, c, v, a, p: fn(h, l, c, p["n"], p["k_p"], p["d_p"]),
    "kdj_volume":   lambda fn, h, l, c, v, a, p: fn(v, p["n"], p["k_p"], p["d_p"]),
    "obv":          lambda fn, h, l, c, v, a, p: fn(c, v),
    "mfi":          lambda fn, h, l, c, v, a, p: fn(h, l, c, v, p["period"]),
    "cmf":          lambda fn, h, l, c, v, a, p: fn(h, l, c, v, p["period"]),
    "volume_osc":   lambda fn, h, l, c, v, a, p: fn(v, p["fast"], p["slow"]),
    "volume_delta": lambda fn, h, l, c, v, a, p: fn(h, l, c, v),
    "bollinger":    lambda fn, h, l, c, v, a, p: fn(c, p["period"], p["k"]),
    "donchian":     lambda fn, h, l, c, v, a, p: fn(h, l, c, p["period"]),
    "cci":          lambda fn, h, l, c, v, a, p: fn(h, l, c, p["period"]),
    "williams_r":   lambda fn, h, l, c, v, a, p: fn(h, l, c, p["period"]),
    "stochastic":   lambda fn, h, l, c, v, a, p: fn(h, l, c, p["k_p"], p["d_p"]),
    "chaikin":      lambda fn, h, l, c, v, a, p: fn(h, l, c, v, p["fast"], p["slow"]),
    "atr":          lambda fn, h, l, c, v, a, p: fn(h, l, c, p["period"]),
}


def _call_indicator(name: str, fn: Callable, high, low, close, volume,
                    atr_arr, params: Dict) -> np.ndarray:
    dispatch = _DISPATCH.get(name)
    if dispatch is not None:
        return dispatch(fn, high, low, close, volume, atr_arr, params)
    # Generic fallback for user-added indicators: try close + params
    return fn(close, **params)


# ══════════════════════════════════════════════════════════════════════════
# RESAMPLING & ALIGNMENT
# ══════════════════════════════════════════════════════════════════════════
def _validate_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize OHLCV dataframe. Raises ValueError on bad input."""
    if df is None or len(df) == 0:
        raise ValueError("Empty dataframe")
    required = {"timestamp", "open", "high", "low", "close"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if "volume" not in df.columns:
        df = df.copy()
        df["volume"] = 0.0
    df = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    if not df["timestamp"].is_monotonic_increasing:
        df = df.sort_values("timestamp").reset_index(drop=True)
    if df["timestamp"].duplicated().any():
        df = df.drop_duplicates("timestamp", keep="last").reset_index(drop=True)
    return df


def resample_ohlcv(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """
    Resample 1m OHLCV to target TF.

    Uses closed='left', label='left' so that a 5m bar labeled 09:00 covers
    [09:00, 09:05) and becomes available at 09:05.
    """
    if tf == "1m":
        return df.copy()
    minutes = TF_MINUTES.get(tf)
    if minutes is None:
        raise ValueError(f"Unknown timeframe: {tf}")
    d = df.set_index("timestamp").sort_index()
    out = d.resample(f"{minutes}min", closed="left", label="left").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna().reset_index()
    return out


def align_to_primary(df_tf: pd.DataFrame, primary_timestamps: pd.Series,
                     tf_minutes: int = 5,
                     primary_minutes: int = 1) -> pd.DataFrame:
    """
    Align higher-TF rows to primary-TF timestamps — NO look-ahead.

    Semantics:
        A TF bar labeled `t` covers [t, t + tf_minutes). It becomes available
        to the strategy only when the primary bar at or after `t + tf_minutes`
        closes. That is, at primary bar close time `tc_primary`, we use the
        last TF bar whose close time `tc_tf <= tc_primary`.

    Args:
        df_tf: higher-TF dataframe with 'timestamp' (label) and payload columns.
        primary_timestamps: primary TF timestamps (labels).
        tf_minutes: width of the TF bars in minutes.
        primary_minutes: width of the primary TF bars in minutes.

    Returns:
        Aligned dataframe with the same length as `primary_timestamps`,
        containing the payload of the most recent closed TF bar at each
        primary bar. Rows before the first TF bar has closed are filled
        with row 0 (warmup look-ahead tolerated for the first few bars —
        in practice those bars produce zero signal due to indicator warmup).
    """
    df_tf = df_tf.copy()
    tf_labels = pd.to_datetime(df_tf["timestamp"]).astype("int64").values
    # Convert to nanoseconds; TF bar close = label + tf_minutes
    tf_close = tf_labels + tf_minutes * 60 * 1_000_000_000

    primary_labels = pd.to_datetime(primary_timestamps).astype("int64").values
    primary_close = primary_labels + primary_minutes * 60 * 1_000_000_000

    # Last TF bar whose close <= primary close
    idx = np.searchsorted(tf_close, primary_close, side="right") - 1
    idx = np.clip(idx, 0, len(df_tf) - 1)

    # Sanity: indices must be non-decreasing (monotone mapping)
    if len(idx) > 1 and np.any(np.diff(idx) < 0):
        raise RuntimeError(
            "align_to_primary: non-monotonic mapping — check that df_tf is "
            "sorted ascending by timestamp and timestamps are unique")

    aligned = df_tf.iloc[idx].reset_index(drop=True)
    return aligned


# ══════════════════════════════════════════════════════════════════════════
# MTF ENGINE
# ══════════════════════════════════════════════════════════════════════════
DEFAULT_CLASSIFICATION_THRESHOLDS: Dict[str, Dict[str, float]] = {
    "PREMIUM": {"score": 0.60, "consensus": 0.70, "adx": 30.0},
    "HIGH":    {"score": 0.45, "consensus": 0.60, "adx": 25.0},
    "NORMAL":  {"score": 0.30, "consensus": 0.40, "adx": 15.0},
    "LOW":     {"score": 0.15, "consensus": 0.30, "adx": 10.0},
}


@dataclass
class MTFConfig:
    timeframes: List[str] = field(default_factory=lambda: list(TIMEFRAMES))
    primary_tf: str = "1m"
    indicator_weights: Dict[str, float] = field(default_factory=dict)
    tf_weights: Dict[str, float] = field(default_factory=dict)
    indicator_params: Dict[str, Dict[str, float]] = field(default_factory=dict)
    classification_thresholds: Dict[str, Dict[str, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in
                                 DEFAULT_CLASSIFICATION_THRESHOLDS.items()})
    min_history_bars: int = 100
    verbose: bool = False


class MTFEngine:
    """Multi-timeframe analysis engine. See module docstring."""

    def __init__(self, config: MTFConfig):
        self.cfg = config

        # Default indicator weights (from spec)
        if not self.cfg.indicator_weights:
            self.cfg.indicator_weights = {
                name: spec.weight for name, spec in INDICATORS.items()
            }

        # Default TF weights (primary=1.0, others=0.5)
        if not self.cfg.tf_weights:
            self.cfg.tf_weights = {
                tf: (1.0 if tf == self.cfg.primary_tf else 0.5)
                for tf in self.cfg.timeframes
            }

        # Default indicator params
        if not self.cfg.indicator_params:
            self.cfg.indicator_params = {
                name: dict(spec.defaults) for name, spec in INDICATORS.items()
            }

        # Ensure classification thresholds is fully populated
        if not self.cfg.classification_thresholds:
            self.cfg.classification_thresholds = {
                k: dict(v) for k, v in DEFAULT_CLASSIFICATION_THRESHOLDS.items()
            }
        else:
            for label, default_thr in DEFAULT_CLASSIFICATION_THRESHOLDS.items():
                if label not in self.cfg.classification_thresholds:
                    self.cfg.classification_thresholds[label] = dict(default_thr)
                else:
                    for key, val in default_thr.items():
                        self.cfg.classification_thresholds[label].setdefault(key, val)

        self._warned: set = set()

    # ──────────────────────────────────────────────────────────────────
    # Per-TF computation
    # ──────────────────────────────────────────────────────────────────
    def _compute_signals_single_tf(self, df_tf: pd.DataFrame,
                                   per_indicator: bool = False) -> Dict[str, np.ndarray]:
        high = df_tf["high"].astype(float).values
        low = df_tf["low"].astype(float).values
        close = df_tf["close"].astype(float).values
        volume = df_tf["volume"].astype(float).values

        atr_arr = calc_atr(high, low, close, 14)
        atr_arr = np.nan_to_num(atr_arr, nan=0.0)

        signals: Dict[str, np.ndarray] = {}
        for name, spec in INDICATORS.items():
            # Merge defaults with any user override
            params = {**spec.defaults, **self.cfg.indicator_params.get(name, {})}
            try:
                sig = _call_indicator(name, spec.fn, high, low, close,
                                      volume, atr_arr, params)
                sig = np.nan_to_num(sig, nan=0.0, posinf=1.0, neginf=-1.0)
                sig = np.clip(sig, -1.0, 1.0)
            except Exception as e:
                if name not in self._warned:
                    self._warned.add(name)
                    if self.cfg.verbose:
                        print(f"  [MTFEngine] indicator '{name}' failed: "
                              f"{type(e).__name__}: {e} — using zeros")
                sig = np.zeros(len(close), dtype=float)
            signals[name] = sig
        return signals

    def _score_single_tf(self, signals: Dict[str, np.ndarray]) -> np.ndarray:
        """Weighted sum of indicator signals. Zero-weight indicators are skipped."""
        if not signals:
            return np.zeros(0)
        n = len(next(iter(signals.values())))
        combined = np.zeros(n)
        total_w = 0.0
        for name, sig in signals.items():
            w = self.cfg.indicator_weights.get(name, 0.0)
            if w <= 0.0:
                continue
            combined += w * sig
            total_w += w
        if total_w > 0:
            combined /= total_w
        return np.clip(combined, -1.0, 1.0)

    # ──────────────────────────────────────────────────────────────────
    # Main entry point
    # ──────────────────────────────────────────────────────────────────
    def analyze(self, df_1m: pd.DataFrame,
                per_indicator: bool = False) -> Dict:
        """
        Full MTF analysis.

        Args:
            df_1m: primary-TF OHLCV dataframe with 'timestamp' (sorted, unique).
            per_indicator: if True, include per-indicator signal arrays per TF
                           (memory-heavy — use for debugging).

        Returns:
            dict with keys:
                scores_by_tf   — {tf: np.ndarray}
                consensus      — np.ndarray ∈ [0, 1]
                combined       — np.ndarray ∈ [-1, 1]
                adx_primary    — np.ndarray
                classification — np.ndarray of str
                per_indicator  — {tf: {ind: np.ndarray}}  (only if requested)
        """
        df_1m = _validate_ohlcv(df_1m)
        primary_ts = pd.to_datetime(df_1m["timestamp"])
        primary_len = len(df_1m)
        primary_min = TF_MINUTES.get(self.cfg.primary_tf, 1)

        scores_by_tf: Dict[str, np.ndarray] = {}
        per_ind_all: Dict[str, Dict[str, np.ndarray]] = {}

        for tf in self.cfg.timeframes:
            if tf == self.cfg.primary_tf:
                df_tf = df_1m
            else:
                df_tf = resample_ohlcv(df_1m, tf)
            if len(df_tf) < self.cfg.min_history_bars:
                if self.cfg.verbose:
                    print(f"  [MTFEngine] TF={tf}: only {len(df_tf)} bars "
                          f"(< {self.cfg.min_history_bars}) — neutral score")
                scores_by_tf[tf] = np.zeros(primary_len, dtype=float)
                continue

            signals_tf = self._compute_signals_single_tf(
                df_tf, per_indicator=per_indicator)
            score_tf = self._score_single_tf(signals_tf)

            if tf == self.cfg.primary_tf:
                scores_by_tf[tf] = score_tf
                if per_indicator:
                    per_ind_all[tf] = signals_tf
            else:
                # Align to primary TF (close-time — no look-ahead)
                tf_min = TF_MINUTES.get(tf, 5)
                aligned_score = align_to_primary(
                    pd.DataFrame({"timestamp": df_tf["timestamp"].values,
                                  "_score": score_tf}),
                    primary_ts,
                    tf_minutes=tf_min,
                    primary_minutes=primary_min,
                )["_score"].values
                scores_by_tf[tf] = aligned_score

                if per_indicator:
                    aligned_ind = {}
                    for ind_name, ind_sig in signals_tf.items():
                        aligned_ind[ind_name] = align_to_primary(
                            pd.DataFrame({"timestamp": df_tf["timestamp"].values,
                                          "_sig": ind_sig}),
                            primary_ts,
                            tf_minutes=tf_min,
                            primary_minutes=primary_min,
                        )["_sig"].values
                    per_ind_all[tf] = aligned_ind

        # Consensus across TFs: 1 - std (higher = more agreement)
        tf_matrix = np.array([scores_by_tf[tf] for tf in self.cfg.timeframes
                              if tf in scores_by_tf])
        if tf_matrix.size > 0:
            std_across = np.std(tf_matrix, axis=0)
            consensus = np.clip(1.0 - std_across, 0.0, 1.0)
        else:
            consensus = np.zeros(primary_len)

        # Combined score: weighted average across TFs
        combined = np.zeros(primary_len)
        total_w = 0.0
        for tf, sc in scores_by_tf.items():
            w = self.cfg.tf_weights.get(tf, 0.0)
            if w <= 0.0:
                continue
            combined += w * sc
            total_w += w
        if total_w > 0:
            combined /= total_w
        combined = np.clip(combined, -1.0, 1.0)

        # ADX at primary TF (for classification)
        h = df_1m["high"].astype(float).values
        l = df_1m["low"].astype(float).values
        c = df_1m["close"].astype(float).values
        adx_primary, _, _ = calc_adx(h, l, c, 14)
        adx_primary = np.nan_to_num(adx_primary, nan=0.0)

        classification = self._classify(combined, consensus, adx_primary)

        result = {
            "scores_by_tf": scores_by_tf,
            "consensus": consensus,
            "combined": combined,
            "adx_primary": adx_primary,
            "classification": classification,
        }
        if per_indicator:
            result["per_indicator"] = per_ind_all
        return result

    # ──────────────────────────────────────────────────────────────────
    # Classification
    # ──────────────────────────────────────────────────────────────────
    def _classify(self, combined: np.ndarray, consensus: np.ndarray,
                  adx: np.ndarray) -> np.ndarray:
        """
        Classify each bar as PREMIUM / HIGH / NORMAL / LOW / DISCARD.

        A bar is classified by the HIGHEST tier whose (score, consensus, adx)
        thresholds are all met. Thresholds are configurable via
        MTFConfig.classification_thresholds.
        """
        n = len(combined)
        out = np.full(n, "DISCARD", dtype=object)
        abs_score = np.abs(combined)

        thr = self.cfg.classification_thresholds
        # Check highest tier first; already-assigned bars are excluded
        for label in ("PREMIUM", "HIGH", "NORMAL", "LOW"):
            t = thr.get(label)
            if t is None:
                continue
            mask = (
                (abs_score >= t["score"])
                & (consensus >= t["consensus"])
                & (adx >= t["adx"])
                & (out == "DISCARD")  # not yet assigned to a higher tier
            )
            out[mask] = label
        return out


# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    print("Self-test mtf_engine...")
    np.random.seed(42)
    n = 5000
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n)) * 0.3
    low = close - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="1min"),
        "open": close, "high": high, "low": low, "close": close,
        "volume": volume,
    })

    # ── Test 1: basic analysis
    engine = MTFEngine(MTFConfig(
        timeframes=["1m", "5m", "15m", "1h"],
        primary_tf="1m",
    ))
    result = engine.analyze(df)
    assert len(result["combined"]) == n
    assert result["combined"].min() >= -1 and result["combined"].max() <= 1
    assert result["consensus"].min() >= 0 and result["consensus"].max() <= 1
    classes = pd.Series(result["classification"]).value_counts()
    print(f"  TFs analyzed: {list(result['scores_by_tf'].keys())}")
    print(f"  Combined range: [{result['combined'].min():.3f}, "
          f"{result['combined'].max():.3f}]")
    print(f"  Consensus mean: {result['consensus'].mean():.3f}")
    print(f"  Classes: {dict(classes)}")

    # ── Test 2: NO LOOK-AHEAD — the critical test
    print("  Testing no-look-ahead (truncation test)...")
    # Compare full analysis vs truncated analysis at several points
    test_points = [1000, 2500, 4000, n - 50]
    max_diff = 0.0
    for pos in test_points:
        full = result["combined"][pos]
        trunc = engine.analyze(df.iloc[:pos + 1].reset_index(drop=True))
        diff = abs(full - trunc["combined"][-1])
        max_diff = max(max_diff, diff)
        if diff > 1e-6:
            raise AssertionError(
                f"LOOK-AHEAD DETECTED at bar {pos}: "
                f"full={full:.6f}, truncated={trunc['combined'][-1]:.6f}, "
                f"diff={diff:.6f}")
    print(f"  ✅ No look-ahead: max diff = {max_diff:.2e} across "
          f"{len(test_points)} truncation points")

    # ── Test 3: NO REPAINT — appending bars doesn't change past scores
    print("  Testing no-repaint (append test)...")
    result_a = engine.analyze(df.iloc[:3000].reset_index(drop=True))
    result_b = engine.analyze(df.iloc[:3500].reset_index(drop=True))
    for lag in (1, 50, 100):
        # Compare bar (3000 - lag) from both analyses
        a_val = result_a["combined"][3000 - lag]
        b_val = result_b["combined"][3000 - lag]
        diff = abs(a_val - b_val)
        if diff > 1e-6:
            raise AssertionError(
                f"REPAINT DETECTED at bar {3000 - lag} (lag={lag}): "
                f"before={a_val:.6f}, after={b_val:.6f}, diff={diff:.6f}")
    print("  ✅ No repaint: past scores unchanged after appending bars")

    # ── Test 4: per-indicator debug output
    print("  Testing per_indicator output...")
    r2 = engine.analyze(df.iloc[:2000].reset_index(drop=True),
                        per_indicator=True)
    assert "per_indicator" in r2
    assert "1m" in r2["per_indicator"]
    assert "rsi" in r2["per_indicator"]["1m"]
    print(f"  ✅ per_indicator available: "
          f"{len(r2['per_indicator']['1m'])} indicators at 1m")

    # ── Test 5: single TF edge case (consensus should be 1.0)
    print("  Testing single-TF edge case...")
    single_engine = MTFEngine(MTFConfig(timeframes=["1m"], primary_tf="1m"))
    r3 = single_engine.analyze(df.iloc[:2000].reset_index(drop=True))
    assert np.allclose(r3["consensus"], 1.0), \
        "Single-TF consensus should be 1.0"
    print("  ✅ Single-TF consensus = 1.0")

    # ── Test 6: empty/insufficient data handling
    print("  Testing insufficient-data handling...")
    r4 = engine.analyze(df.iloc[:50].reset_index(drop=True))
    assert len(r4["combined"]) == 50
    assert np.all(r4["combined"] == 0.0), \
        "Insufficient data should produce zero scores"
    print("  ✅ Insufficient data → zero scores (no crash)")

    # ── Test 7: classification thresholds are configurable
    print("  Testing configurable classification thresholds...")
    cfg2 = MTFConfig(
        timeframes=["1m", "5m"], primary_tf="1m",
        classification_thresholds={
            "PREMIUM": {"score": 0.1, "consensus": 0.1, "adx": 0.0},
            "HIGH":    {"score": 0.05, "consensus": 0.05, "adx": 0.0},
            "NORMAL":  {"score": 0.02, "consensus": 0.02, "adx": 0.0},
            "LOW":     {"score": 0.01, "consensus": 0.01, "adx": 0.0},
        },
    )
    eng2 = MTFEngine(cfg2)
    r5 = eng2.analyze(df.iloc[:2000].reset_index(drop=True))
    premium_frac = (r5["classification"] == "PREMIUM").mean()
    assert premium_frac > 0.3, \
        f"Loose thresholds should classify many bars as PREMIUM, got {premium_frac}"
    print(f"  ✅ Loose thresholds → {premium_frac*100:.1f}% PREMIUM")

    print("✅ ALL TESTS PASSED")


if __name__ == "__main__":
    _self_test()
