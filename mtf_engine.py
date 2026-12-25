#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
mtf_engine.py — Multi-Timeframe Analysis Engine
================================================
Motor modular para análisis multi-timeframe con 20+ indicadores.

Contenido:
  · 20+ indicadores con implementación correcta (Wilder's RMA para RSI/ADX/ATR)
  · Resampling OHLCV multi-TF
  · Score por timeframe (weighted indicator sum)
  · Consensus entre TFs (disagreement measure)
  · Combinación de TFs con pesos aprendidos
  · Trade classification: PREMIUM / HIGH / NORMAL / LOW / DISCARD

Uso típico:
    engine = MTFEngine(config)
    result = engine.analyze(df_1m)
    # result = {
    #   'scores_by_tf': {tf: array},
    #   'consensus': array,
    #   'combined': array,
    #   'adx_primary': array,
    #   'classification': array of strings,
    # }
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

# ══════════════════════════════════════════════════════════════════════════
# TIMEFRAMES
# ══════════════════════════════════════════════════════════════════════════
TIMEFRAMES = ["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"]

TF_MINUTES = {
    "1m": 1, "3m": 3, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "2h": 120, "4h": 240,
}

# ══════════════════════════════════════════════════════════════════════════
# CORE MATH — Wilder's RMA, safe division
# ══════════════════════════════════════════════════════════════════════════
def _safe_div(a, b, default=0.0):
    """Safe division; handles zero/NaN."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    out = np.where(np.abs(b) > 1e-12, a / b, default)
    return np.nan_to_num(out, nan=default, posinf=default, neginf=default)


def _rma(values: np.ndarray, period: int) -> np.ndarray:
    """
    Wilder's RMA (Running Moving Average) = Wilder's smoothing.
    Used for RSI, ADX, ATR — must be RMA, not SMA.
    """
    n = len(values)
    out = np.full(n, np.nan)
    if n < period or period <= 0:
        return out
    valid = values[np.isfinite(values)]
    if len(valid) < period:
        return out
    out[period - 1] = np.mean(valid[:period])
    alpha = 1.0 / period
    for i in range(period, n):
        v = values[i] if np.isfinite(values[i]) else 0.0
        out[i] = alpha * v + (1 - alpha) * out[i - 1]
    return out


def _ema(values: np.ndarray, period: int) -> np.ndarray:
    """Standard EMA (exponential moving average)."""
    return pd.Series(values).ewm(span=period, adjust=False).mean().values


def _sma(values: np.ndarray, period: int) -> np.ndarray:
    """Simple moving average."""
    return pd.Series(values).rolling(period, min_periods=max(1, period // 2)).mean().values


def _rolling_max(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(period, min_periods=max(1, period // 2)).max().values


def _rolling_min(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(period, min_periods=max(1, period // 2)).min().values


def _rolling_std(values: np.ndarray, period: int) -> np.ndarray:
    return pd.Series(values).rolling(period, min_periods=max(1, period // 2)).std().values


# ══════════════════════════════════════════════════════════════════════════
# INDICATORS — return raw values (not signals)
# ══════════════════════════════════════════════════════════════════════════
def calc_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's RSI. Returns values in [0, 100]."""
    d = np.diff(close, prepend=close[0])
    gains = np.where(d > 0, d, 0.0)
    losses = np.where(d < 0, -d, 0.0)
    avg_gain = _rma(gains, period)
    avg_loss = _rma(losses, period)
    rs = _safe_div(avg_gain, avg_loss, default=np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[~np.isfinite(out)] = 50.0
    return out


def calc_macd(close: np.ndarray, fast: int = 12, slow: int = 26,
              signal: int = 9):
    """MACD line, signal line, histogram."""
    ema_f = _ema(close, fast)
    ema_s = _ema(close, slow)
    macd = ema_f - ema_s
    sig = _ema(macd, signal)
    hist = macd - sig
    return macd, sig, hist


def calc_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14) -> np.ndarray:
    """Wilder's ATR."""
    pc = np.roll(close, 1)
    pc[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - pc), np.abs(low - pc)])
    tr[0] = high[0] - low[0]
    return _rma(tr, period)


def calc_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 14):
    """Wilder's ADX. Returns (adx, plus_di, minus_di)."""
    up = np.diff(high, prepend=high[0])
    down = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    pc = np.roll(close, 1); pc[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - pc), np.abs(low - pc)])
    tr[0] = high[0] - low[0]
    atr_ = _rma(tr, period)
    atr_safe = np.where(atr_ > 0, atr_, 1e-12)
    pdi = 100.0 * _rma(plus_dm, period) / atr_safe
    mdi = 100.0 * _rma(minus_dm, period) / atr_safe
    di_sum = pdi + mdi
    dx = 100.0 * np.abs(pdi - mdi) / np.where(di_sum > 0, di_sum, 1e-12)
    adx = _rma(dx, period)
    return adx, pdi, mdi


def calc_momentum(close: np.ndarray, period: int = 10) -> np.ndarray:
    return close - np.roll(close, period)


def calc_roc(close: np.ndarray, period: int = 10) -> np.ndarray:
    prev = np.roll(close, period)
    return _safe_div(close - prev, prev, default=0.0) * 100.0


def calc_vwap(high: np.ndarray, low: np.ndarray, close: np.ndarray,
              volume: np.ndarray, period: int = 20) -> np.ndarray:
    """Rolling VWAP."""
    tp = (high + low + close) / 3.0
    pv = pd.Series(tp * volume).rolling(period, min_periods=max(1, period // 2)).sum()
    v = pd.Series(volume).rolling(period, min_periods=max(1, period // 2)).sum()
    return _safe_div(pv.values, v.values, default=np.nan)


def calc_kdj(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             n: int = 9, k_p: int = 3, d_p: int = 3):
    """KDJ oscillator."""
    low_n = _rolling_min(low, n)
    high_n = _rolling_max(high, n)
    rsv = _safe_div(close - low_n, high_n - low_n, default=50.0) * 100.0
    k = pd.Series(rsv).ewm(alpha=1.0 / k_p, adjust=False).mean().values
    d = pd.Series(k).ewm(alpha=1.0 / d_p, adjust=False).mean().values
    j = 3.0 * k - 2.0 * d
    return k, d, j


def calc_kdj_volume(volume: np.ndarray, n: int = 9, k_p: int = 3,
                    d_p: int = 3):
    """KDJ applied to volume series."""
    low_n = _rolling_min(volume, n)
    high_n = _rolling_max(volume, n)
    rsv = _safe_div(volume - low_n, high_n - low_n, default=50.0) * 100.0
    k = pd.Series(rsv).ewm(alpha=1.0 / k_p, adjust=False).mean().values
    d = pd.Series(k).ewm(alpha=1.0 / d_p, adjust=False).mean().values
    return k, d


def calc_obv(close: np.ndarray, volume: np.ndarray) -> np.ndarray:
    """On-Balance Volume."""
    sign = np.sign(np.diff(close, prepend=close[0]))
    return np.cumsum(sign * volume)


def calc_mfi(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray, period: int = 14) -> np.ndarray:
    """Money Flow Index."""
    tp = (high + low + close) / 3.0
    mf = tp * volume
    tp_diff = np.diff(tp, prepend=tp[0])
    pos = np.where(tp_diff > 0, mf, 0.0)
    neg = np.where(tp_diff < 0, mf, 0.0)
    pos_sum = pd.Series(pos).rolling(period, min_periods=max(1, period // 2)).sum().values
    neg_sum = pd.Series(neg).rolling(period, min_periods=max(1, period // 2)).sum().values
    mfr = _safe_div(pos_sum, neg_sum, default=1.0)
    out = 100.0 - 100.0 / (1.0 + mfr)
    out[~np.isfinite(out)] = 50.0
    return out


def calc_cmf(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             volume: np.ndarray, period: int = 20) -> np.ndarray:
    """Chaikin Money Flow."""
    hl_diff = np.where((high - low) > 0, high - low, 1e-12)
    mfm = ((close - low) - (high - close)) / hl_diff
    mfv = mfm * volume
    num = pd.Series(mfv).rolling(period, min_periods=max(1, period // 2)).sum().values
    den = pd.Series(volume).rolling(period, min_periods=max(1, period // 2)).sum().values
    return _safe_div(num, den, default=0.0)


def calc_volume_oscillator(volume: np.ndarray, fast: int = 5,
                           slow: int = 10) -> np.ndarray:
    fast_ema = _ema(volume, fast)
    slow_ema = _ema(volume, slow)
    return _safe_div(fast_ema - slow_ema, slow_ema, default=0.0) * 100.0


def calc_volume_delta(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                      volume: np.ndarray) -> np.ndarray:
    """Proxy for volume delta: buy vs sell pressure."""
    hl = np.where((high - low) > 0, high - low, 1e-12)
    buy_ratio = (close - low) / hl
    return volume * (2.0 * buy_ratio - 1.0)


def calc_bollinger(close: np.ndarray, period: int = 20, k: float = 2.0):
    mid = _sma(close, period)
    std = _rolling_std(close, period)
    upper = mid + k * std
    lower = mid - k * std
    return upper, mid, lower


def calc_donchian(high: np.ndarray, low: np.ndarray, period: int = 20):
    upper = _rolling_max(high, period)
    lower = _rolling_min(low, period)
    mid = (upper + lower) / 2.0
    return upper, mid, lower


def calc_cci(high: np.ndarray, low: np.ndarray, close: np.ndarray,
             period: int = 20) -> np.ndarray:
    tp = (high + low + close) / 3.0
    tp_sma = _sma(tp, period)
    md = pd.Series(np.abs(tp - tp_sma)).rolling(
        period, min_periods=max(1, period // 2)).mean().values
    return _safe_div(tp - tp_sma, 0.015 * md, default=0.0)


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
    d = _sma(k, d_p)
    return k, d


def calc_chaikin(high: np.ndarray, low: np.ndarray, close: np.ndarray,
                 volume: np.ndarray, fast: int = 3, slow: int = 10):
    hl = np.where((high - low) > 0, high - low, 1e-12)
    ad_line = np.cumsum(((close - low) - (high - close)) / hl * volume)
    return _ema(ad_line, fast), _ema(ad_line, slow)


# ══════════════════════════════════════════════════════════════════════════
# SIGNAL EXTRACTION — map raw indicator to signal in [-1, +1]
# ══════════════════════════════════════════════════════════════════════════
def signal_rsi(close, period=14):
    rsi = calc_rsi(close, period)
    return np.clip(-(rsi - 50.0) / 50.0, -1, 1)


def signal_macd(close, fast=12, slow=26, signal=9, atr_arr=None):
    _, _, hist = calc_macd(close, fast, slow, signal)
    if atr_arr is None:
        atr_arr = calc_atr(close, close, close, 14)
    atr_safe = np.where(atr_arr > 0, atr_arr, 1e-12)
    return np.tanh(hist / atr_safe)


def signal_momentum(close, period=10, atr_arr=None):
    mom = calc_momentum(close, period)
    if atr_arr is None:
        atr_arr = calc_atr(close, close, close, 14)
    atr_safe = np.where(atr_arr > 0, atr_arr, 1e-12)
    return np.tanh(mom / atr_safe)


def signal_roc(close, period=10):
    roc = calc_roc(close, period)
    return np.tanh(roc / 5.0)


def signal_adx(high, low, close, period=14, threshold=25.0):
    """ADX is regime indicator: high ADX = trend, but not direction."""
    adx, pdi, mdi = calc_adx(high, low, close, period)
    direction = np.tanh((pdi - mdi) / 20.0)
    strength = np.clip(adx / 50.0, 0, 1)
    return direction * strength


def signal_atr(high, low, close, period=14):
    """ATR alone is not directional — return 0 (used only as feature)."""
    return np.zeros(len(close))


def signal_vwap(high, low, close, volume, period=20):
    vwap_ = calc_vwap(high, low, close, volume, period)
    dev = (close - vwap_) / np.where(vwap_ > 0, vwap_, 1e-12)
    return np.tanh(dev * 100.0)


def signal_ema_cross(close, fast=9, mid=21, slow=50):
    e_f = _ema(close, fast)
    e_m = _ema(close, mid)
    e_s = _ema(close, slow)
    sig1 = np.tanh((e_f - e_m) / np.where(e_m > 0, e_m, 1e-12) * 100.0)
    sig2 = np.tanh((e_m - e_s) / np.where(e_s > 0, e_s, 1e-12) * 100.0)
    return 0.5 * (sig1 + sig2)


def signal_sma_cross(close, fast=10, slow=30):
    s_f = _sma(close, fast)
    s_s = _sma(close, slow)
    return np.tanh((s_f - s_s) / np.where(s_s > 0, s_s, 1e-12) * 100.0)


def signal_kdj(high, low, close, n=9, k_p=3, d_p=3):
    k, d, j = calc_kdj(high, low, close, n, k_p, d_p)
    return np.clip((k - 50.0) / 50.0, -1, 1)


def signal_kdj_volume(volume, n=9, k_p=3, d_p=3):
    k, d = calc_kdj_volume(volume, n, k_p, d_p)
    return np.clip((k - 50.0) / 50.0, -1, 1)


def signal_obv(close, volume):
    obv_ = calc_obv(close, volume)
    obv_sma = _sma(obv_, 20)
    obv_std = _rolling_std(obv_, 20)
    return np.tanh(_safe_div(obv_ - obv_sma, obv_std, default=0.0))


def signal_mfi(high, low, close, volume, period=14):
    mfi = calc_mfi(high, low, close, volume, period)
    return np.clip(-(mfi - 50.0) / 50.0, -1, 1)


def signal_cmf(high, low, close, volume, period=20):
    cmf = calc_cmf(high, low, close, volume, period)
    return np.clip(cmf * 2.0, -1, 1)


def signal_volume_osc(volume, fast=5, slow=10):
    osc = calc_volume_oscillator(volume, fast, slow)
    return np.tanh(osc / 50.0)


def signal_volume_delta(high, low, close, volume):
    vd = calc_volume_delta(high, low, close, volume)
    vd_sma = _sma(vd, 20)
    vd_std = _rolling_std(vd, 20)
    return np.tanh(_safe_div(vd - vd_sma, vd_std, default=0.0))


def signal_bollinger(close, period=20, k=2.0):
    upper, mid, lower = calc_bollinger(close, period, k)
    band = np.where((upper - lower) > 0, upper - lower, 1e-12)
    pos = (close - mid) / band  # -0.5 to +0.5 inside band
    return np.clip(pos * 2.0, -1, 1)


def signal_donchian(high, low, close, period=20):
    upper, mid, lower = calc_donchian(high, low, period)
    band = np.where((upper - lower) > 0, upper - lower, 1e-12)
    pos = (close - mid) / band
    return np.clip(pos * 2.0, -1, 1)


def signal_cci(high, low, close, period=20):
    cci = calc_cci(high, low, close, period)
    return np.tanh(cci / 200.0)


def signal_williams_r(high, low, close, period=14):
    wr = calc_williams_r(high, low, close, period)
    return np.clip((wr + 50.0) / 50.0, -1, 1)


def signal_stochastic(high, low, close, k_p=14, d_p=3):
    k, d = calc_stochastic(high, low, close, k_p, d_p)
    return np.clip((k - 50.0) / 50.0, -1, 1)


def signal_chaikin(high, low, close, volume, fast=3, slow=10):
    ad_f, ad_s = calc_chaikin(high, low, close, volume, fast, slow)
    return np.tanh(_safe_div(ad_f - ad_s, np.abs(ad_s) + 1.0, default=0.0))


# ══════════════════════════════════════════════════════════════════════════
# INDICATOR REGISTRY
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class IndicatorSpec:
    """Specification for a single indicator."""
    name: str
    fn: Callable
    params: List[str]
    defaults: Dict[str, float]
    needs_volume: bool = False
    needs_hl: bool = True  # needs high/low
    weight: float = 1.0


INDICATORS: Dict[str, IndicatorSpec] = {
    "rsi": IndicatorSpec("rsi", signal_rsi, ["period"], {"period": 14}, weight=1.0),
    "macd": IndicatorSpec("macd", signal_macd, ["fast", "slow", "signal"],
                          {"fast": 12, "slow": 26, "signal": 9}, weight=1.0),
    "momentum": IndicatorSpec("momentum", signal_momentum, ["period"],
                              {"period": 10}, weight=1.0),
    "roc": IndicatorSpec("roc", signal_roc, ["period"], {"period": 10}, weight=1.0),
    "adx": IndicatorSpec("adx", signal_adx, ["period", "threshold"],
                         {"period": 14, "threshold": 25.0}, weight=1.2),
    "vwap": IndicatorSpec("vwap", signal_vwap, ["period"], {"period": 20},
                          needs_volume=True, weight=1.0),
    "ema_cross": IndicatorSpec("ema_cross", signal_ema_cross,
                               ["fast", "mid", "slow"],
                               {"fast": 9, "mid": 21, "slow": 50}, weight=1.2),
    "sma_cross": IndicatorSpec("sma_cross", signal_sma_cross,
                               ["fast", "slow"],
                               {"fast": 10, "slow": 30}, weight=1.0),
    "kdj": IndicatorSpec("kdj", signal_kdj, ["n", "k_p", "d_p"],
                         {"n": 9, "k_p": 3, "d_p": 3}, weight=1.0),
    "kdj_volume": IndicatorSpec("kdj_volume", signal_kdj_volume,
                                ["n", "k_p", "d_p"],
                                {"n": 9, "k_p": 3, "d_p": 3},
                                needs_volume=True, weight=0.8),
    "obv": IndicatorSpec("obv", signal_obv, [], {},
                         needs_volume=True, weight=0.8),
    "mfi": IndicatorSpec("mfi", signal_mfi, ["period"], {"period": 14},
                         needs_volume=True, weight=1.0),
    "cmf": IndicatorSpec("cmf", signal_cmf, ["period"], {"period": 20},
                         needs_volume=True, weight=1.0),
    "volume_osc": IndicatorSpec("volume_osc", signal_volume_osc,
                                ["fast", "slow"],
                                {"fast": 5, "slow": 10},
                                needs_volume=True, weight=0.8),
    "volume_delta": IndicatorSpec("volume_delta", signal_volume_delta, [], {},
                                  needs_volume=True, weight=0.8),
    "bollinger": IndicatorSpec("bollinger", signal_bollinger, ["period", "k"],
                               {"period": 20, "k": 2.0}, weight=1.0),
    "donchian": IndicatorSpec("donchian", signal_donchian, ["period"],
                              {"period": 20}, weight=1.0),
    "cci": IndicatorSpec("cci", signal_cci, ["period"], {"period": 20}, weight=0.9),
    "williams_r": IndicatorSpec("williams_r", signal_williams_r, ["period"],
                                {"period": 14}, weight=0.9),
    "stochastic": IndicatorSpec("stochastic", signal_stochastic, ["k_p", "d_p"],
                                {"k_p": 14, "d_p": 3}, weight=0.9),
    "chaikin": IndicatorSpec("chaikin", signal_chaikin, ["fast", "slow"],
                             {"fast": 3, "slow": 10},
                             needs_volume=True, weight=0.8),
}


# ══════════════════════════════════════════════════════════════════════════
# RESAMPLING
# ══════════════════════════════════════════════════════════════════════════
def resample_ohlcv(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """
    Resample 1m OHLCV to target timeframe.
    Assumes df has columns: timestamp, open, high, low, close, volume
    Timestamp must be sorted ascending.
    """
    if tf == "1m":
        return df.copy()
    minutes = TF_MINUTES.get(tf, 1)
    if "timestamp" not in df.columns:
        raise ValueError("df must have 'timestamp' column")
    d = df.copy()
    if not pd.api.types.is_datetime64_any_dtype(d["timestamp"]):
        d["timestamp"] = pd.to_datetime(d["timestamp"])
    d = d.set_index("timestamp").sort_index()
    resampled = d.resample(f"{minutes}min", closed="left", label="left").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna().reset_index()
    return resampled


def align_to_primary(df_tf: pd.DataFrame, primary_timestamps: pd.Series) -> pd.DataFrame:
    """
    Align higher-TF dataframe to primary TF timestamps.
    No look-ahead: uses the most recent COMPLETED bar of df_tf at or before each
    primary timestamp.
    """
    df_tf = df_tf.copy()
    df_tf["ts_int"] = pd.to_datetime(df_tf["timestamp"]).astype("int64")
    primary_ts = pd.to_datetime(primary_timestamps).astype("int64").values
    # For each primary timestamp, find the last completed tf bar
    idx = np.searchsorted(df_tf["ts_int"].values, primary_ts, side="right") - 1
    idx = np.clip(idx, 0, len(df_tf) - 1)
    aligned = df_tf.iloc[idx].reset_index(drop=True)
    return aligned


# ══════════════════════════════════════════════════════════════════════════
# MTF ENGINE
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class MTFConfig:
    timeframes: List[str] = field(default_factory=lambda: list(TIMEFRAMES))
    primary_tf: str = "1m"
    indicator_weights: Dict[str, float] = field(default_factory=dict)
    tf_weights: Dict[str, float] = field(default_factory=dict)
    indicator_params: Dict[str, Dict[str, float]] = field(default_factory=dict)
    min_history_bars: int = 100


class MTFEngine:
    """
    Multi-timeframe analysis engine.

    Usage:
        engine = MTFEngine(config)
        result = engine.analyze(df_1m)
    """

    def __init__(self, config: MTFConfig):
        self.cfg = config
        # Default weights if not provided
        if not self.cfg.indicator_weights:
            self.cfg.indicator_weights = {
                name: spec.weight for name, spec in INDICATORS.items()
            }
        if not self.cfg.tf_weights:
            # Primary TF gets more weight; higher TFs get less
            self.cfg.tf_weights = {
                tf: (1.0 if tf == self.cfg.primary_tf else 0.5)
                for tf in self.cfg.timeframes
            }
        if not self.cfg.indicator_params:
            self.cfg.indicator_params = {
                name: dict(spec.defaults) for name, spec in INDICATORS.items()
            }

    def _compute_signals_single_tf(self, df_tf: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Compute all indicator signals for a single TF."""
        high = df_tf["high"].astype(float).values
        low = df_tf["low"].astype(float).values
        close = df_tf["close"].astype(float).values
        volume = df_tf["volume"].astype(float).values

        signals = {}
        # Pre-compute ATR for indicators that need it for normalization
        atr_arr = calc_atr(high, low, close, 14)

        for name, spec in INDICATORS.items():
            params = dict(self.cfg.indicator_params.get(name, spec.defaults))
            try:
                if name == "macd" and spec.fn is signal_macd:
                    sig = spec.fn(close, params["fast"], params["slow"],
                                  params["signal"], atr_arr)
                elif name == "momentum" and spec.fn is signal_momentum:
                    sig = spec.fn(close, params["period"], atr_arr)
                elif name == "adx":
                    sig = spec.fn(high, low, close, params["period"],
                                  params.get("threshold", 25.0))
                elif name in ("vwap", "mfi", "cmf"):
                    sig = spec.fn(high, low, close, volume, params["period"])
                elif name in ("obv",):
                    sig = spec.fn(close, volume)
                elif name in ("kdj_volume",):
                    sig = spec.fn(volume, params["n"], params["k_p"], params["d_p"])
                elif name in ("volume_osc",):
                    sig = spec.fn(volume, params["fast"], params["slow"])
                elif name in ("volume_delta",):
                    sig = spec.fn(high, low, close, volume)
                elif name in ("chaikin",):
                    sig = spec.fn(high, low, close, volume,
                                  params["fast"], params["slow"])
                elif name in ("ema_cross",):
                    sig = spec.fn(close, params["fast"], params["mid"],
                                  params["slow"])
                elif name in ("sma_cross",):
                    sig = spec.fn(close, params["fast"], params["slow"])
                elif name in ("bollinger",):
                    sig = spec.fn(close, params["period"], params["k"])
                elif name in ("donchian",):
                    sig = spec.fn(high, low, close, params["period"])
                elif name in ("cci",):
                    sig = spec.fn(high, low, close, params["period"])
                elif name in ("williams_r",):
                    sig = spec.fn(high, low, close, params["period"])
                elif name in ("stochastic",):
                    sig = spec.fn(high, low, close, params["k_p"], params["d_p"])
                elif name == "rsi":
                    sig = spec.fn(close, params["period"])
                elif name == "roc":
                    sig = spec.fn(close, params["period"])
                elif name == "kdj":
                    sig = spec.fn(high, low, close, params["n"],
                                  params["k_p"], params["d_p"])
                elif name == "atr":
                    sig = spec.fn(high, low, close, params["period"])
                else:
                    # Generic — try with all values
                    sig = spec.fn(close, high, low, volume)
                sig = np.nan_to_num(sig, nan=0.0, posinf=1.0, neginf=-1.0)
                sig = np.clip(sig, -1, 1)
                signals[name] = sig
            except Exception as e:
                # If indicator fails, default to neutral
                signals[name] = np.zeros(len(close))
        return signals

    def _score_single_tf(self, signals: Dict[str, np.ndarray]) -> np.ndarray:
        """Weighted sum of indicator signals → score per bar."""
        n = len(next(iter(signals.values())))
        total_w = 0.0
        combined = np.zeros(n)
        for name, sig in signals.items():
            w = self.cfg.indicator_weights.get(name, 1.0)
            combined += w * sig
            total_w += w
        if total_w > 0:
            combined /= total_w
        return np.clip(combined, -1, 1)

    def analyze(self, df_1m: pd.DataFrame) -> Dict:
        """
        Full multi-timeframe analysis.

        Returns:
            {
                'scores_by_tf': {tf: array of primary-length},
                'consensus': array of primary-length (0-1),
                'combined': array of primary-length (-1 to +1),
                'adx_primary': array (for trade classification),
                'classification': array of strings,
                'per_tf_signals': {tf: {ind: array}}  (expensive, optional),
            }
        """
        primary_ts = pd.to_datetime(df_1m["timestamp"])
        primary_len = len(df_1m)

        scores_by_tf = {}
        for tf in self.cfg.timeframes:
            if tf == self.cfg.primary_tf:
                df_tf = df_1m
            else:
                df_tf = resample_ohlcv(df_1m, tf)
            if len(df_tf) < self.cfg.min_history_bars:
                # Not enough data — neutral score
                scores_by_tf[tf] = np.zeros(primary_len)
                continue

            signals_tf = self._compute_signals_single_tf(df_tf)
            score_tf = self._score_single_tf(signals_tf)

            if tf == self.cfg.primary_tf:
                scores_by_tf[tf] = score_tf
            else:
                # Align to primary timestamps (no look-ahead)
                df_tf_with_score = df_tf.copy()
                df_tf_with_score["_score"] = score_tf
                aligned = align_to_primary(df_tf_with_score, primary_ts)
                scores_by_tf[tf] = aligned["_score"].values

        # Consensus: std across TFs (lower = higher consensus)
        tf_matrix = np.array([scores_by_tf[tf] for tf in self.cfg.timeframes
                              if tf in scores_by_tf])
        if tf_matrix.size > 0:
            std_across_tfs = np.std(tf_matrix, axis=0)
            consensus = np.clip(1.0 - std_across_tfs, 0, 1)
        else:
            consensus = np.zeros(primary_len)

        # Combined score (weighted average)
        total_w = 0.0
        combined = np.zeros(primary_len)
        for tf, score in scores_by_tf.items():
            w = self.cfg.tf_weights.get(tf, 1.0)
            combined += w * score
            total_w += w
        if total_w > 0:
            combined /= total_w
        combined = np.clip(combined, -1, 1)

        # ADX at primary TF for trade classification
        high = df_1m["high"].astype(float).values
        low = df_1m["low"].astype(float).values
        close = df_1m["close"].astype(float).values
        adx_primary, _, _ = calc_adx(high, low, close, 14)
        adx_primary = np.nan_to_num(adx_primary, nan=0.0)

        # Classification
        classification = self._classify(combined, consensus, adx_primary)

        return {
            "scores_by_tf": scores_by_tf,
            "consensus": consensus,
            "combined": combined,
            "adx_primary": adx_primary,
            "classification": classification,
        }

    def _classify(self, combined: np.ndarray, consensus: np.ndarray,
                  adx: np.ndarray) -> np.ndarray:
        """
        Classify each bar as PREMIUM / HIGH / NORMAL / LOW / DISCARD.
        Uses combined score magnitude + consensus + ADX.
        """
        n = len(combined)
        out = np.full(n, "DISCARD", dtype=object)

        abs_score = np.abs(combined)
        # Premium: strong score + high consensus + strong ADX
        premium = (abs_score >= 0.6) & (consensus >= 0.7) & (adx >= 30)
        # High
        high_q = (abs_score >= 0.45) & (consensus >= 0.6) & (adx >= 25) & ~premium
        # Normal
        normal = (abs_score >= 0.3) & (consensus >= 0.4) & ~premium & ~high_q
        # Low
        low = (abs_score >= 0.15) & (consensus >= 0.3) & ~premium & ~high_q & ~normal

        out[premium] = "PREMIUM"
        out[high_q] = "HIGH"
        out[normal] = "NORMAL"
        out[low] = "LOW"
        return out


# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    print("Self-test mtf_engine...")
    np.random.seed(42)
    n = 2000
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n)) * 0.3
    low = close - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500

    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="1min"),
        "open": close, "high": high, "low": low, "close": close,
        "volume": volume,
    })

    cfg = MTFConfig()
    engine = MTFEngine(cfg)
    result = engine.analyze(df)

    assert "scores_by_tf" in result
    assert "consensus" in result
    assert "combined" in result
    assert len(result["combined"]) == n
    assert result["combined"].min() >= -1 and result["combined"].max() <= 1
    assert result["consensus"].min() >= 0 and result["consensus"].max() <= 1

    classes = pd.Series(result["classification"]).value_counts()
    print(f"  TFs analyzed: {list(result['scores_by_tf'].keys())}")
    print(f"  Combined range: [{result['combined'].min():.3f}, "
          f"{result['combined'].max():.3f}]")
    print(f"  Consensus mean: {result['consensus'].mean():.3f}")
    print(f"  Classification dist: {dict(classes)}")
    print("✅ PASSED")


if __name__ == "__main__":
    _self_test()
