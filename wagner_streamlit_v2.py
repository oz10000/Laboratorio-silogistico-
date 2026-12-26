#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wagner_streamlit_v2.py — Ranking en vivo por Activation Score (DOG Indicator).

Fuentes de velas: OKX (principal) y Kraken (fallback). Sin Binance.
- Descarga velas en vivo para cada activo del perfil.
- Calcula el DOG Indicator (coeficientes congelados del backtester).
- Calcula el Activation Score (qué tan caliente está para short).
- Rankea TODOS los activos por Activation Score (descendente).
- Timeframes disponibles: 1m, 3m, 5m, 15m, 30m, 1h, 2h, 4h.
  (3m y 2h solo con OKX — Kraken no los soporta)
- Por defecto inicia en 1m.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ---------------------------------------------------------------------------
# Configuración
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Wagner Scanner V2 — Ranking por Activation Score",
    page_icon="⚡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
PROFILE_PATH = BASE_DIR / "results" / "scanner_profile.json"

OKX_CANDLES_URL = "https://www.okx.com/api/v5/market/candles"
KRAKEN_OHLC_URL = "https://api.kraken.com/0/public/OHLC"

DEFAULT_INTERVAL = "1m"   # ← cambiado a 1m por defecto
DEFAULT_LIMIT = 300
DEFAULT_THRESHOLD = 25.0

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

OKX_BAR_MAP = {
    "1m": "1m", "3m": "3m", "5m": "5m", "15m": "15m", "30m": "30m",
    "1h": "1H", "2h": "2H", "4h": "4H", "1d": "1D",
}

# Kraken OHLC intervals (minutos). NO soporta 3m ni 2h.
KRAKEN_INTERVAL_MAP = {
    "1m": 1, "5m": 5, "15m": 15, "30m": 30,
    "1h": 60, "4h": 240, "1d": 1440,
}


# ---------------------------------------------------------------------------
# Carga del perfil
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60)
def load_profile(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_symbols(profile: dict) -> list:
    return sorted(profile.get("assets", {}).keys())


# ---------------------------------------------------------------------------
# Descarga de velas — OKX (principal)
# ---------------------------------------------------------------------------
def _okx_inst_id(symbol: str) -> str:
    return f"{symbol}-USDT"


@st.cache_data(ttl=30)
def fetch_klines_okx(symbol: str, interval: str = DEFAULT_INTERVAL, limit: int = DEFAULT_LIMIT) -> pd.DataFrame:
    inst_id = _okx_inst_id(symbol)
    bar = OKX_BAR_MAP.get(interval, "1m")
    params = {"instId": inst_id, "bar": bar, "limit": str(min(limit, 300))}
    try:
        resp = requests.get(OKX_CANDLES_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("code") != "0":
            return pd.DataFrame()
        rows = data.get("data", [])
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=[
            "timestamp", "open", "high", "low", "close",
            "volume", "volCcy", "volCcyQuote", "confirm"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(float), unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df[["timestamp", "open", "high", "low", "close", "volume"]]
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Descarga de velas — Kraken (fallback)
# ---------------------------------------------------------------------------
def _kraken_pair(symbol: str) -> str:
    if symbol.upper() == "BTC":
        return "XBTUSD"
    return f"{symbol}USD"


@st.cache_data(ttl=30)
def fetch_klines_kraken(symbol: str, interval: str = DEFAULT_INTERVAL, limit: int = DEFAULT_LIMIT) -> pd.DataFrame:
    # Kraken no soporta 3m ni 2h → devolver vacío para que no falle
    if interval not in KRAKEN_INTERVAL_MAP:
        return pd.DataFrame()
    pair = _kraken_pair(symbol)
    kraken_interval = KRAKEN_INTERVAL_MAP[interval]
    params = {"pair": pair, "interval": kraken_interval}
    try:
        resp = requests.get(KRAKEN_OHLC_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        if data.get("error"):
            return pd.DataFrame()
        result = data.get("result", {})
        pair_key = next((k for k in result.keys() if k != "last"), None)
        if not pair_key:
            return pd.DataFrame()
        rows = result[pair_key]
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows, columns=[
            "timestamp", "open", "high", "low", "close",
            "vwap", "volume", "count"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"].astype(float), unit="s")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col])
        df = df.sort_values("timestamp").reset_index(drop=True)
        return df[["timestamp", "open", "high", "low", "close", "volume"]]
    except Exception:
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Descarga unificada: OKX primero, Kraken fallback
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_klines(symbol: str, interval: str = DEFAULT_INTERVAL, limit: int = DEFAULT_LIMIT) -> pd.DataFrame:
    df = fetch_klines_okx(symbol, interval, limit)
    if not df.empty and len(df) >= 50:
        return df
    df = fetch_klines_kraken(symbol, interval, limit)
    if not df.empty and len(df) >= 50:
        return df
    return pd.DataFrame()


# ---------------------------------------------------------------------------
# Indicadores técnicos — aceptan Series o ndarray
# ---------------------------------------------------------------------------
def _as_array(x) -> np.ndarray:
    """Convierte Series, lista o ndarray a ndarray 1D de floats."""
    if isinstance(x, pd.Series):
        return x.astype(float).to_numpy()
    arr = np.asarray(x, dtype=float)
    if arr.ndim > 1:
        arr = arr.flatten()
    return arr


def rma(values, period: int) -> np.ndarray:
    """Wilder Moving Average sobre array 1D."""
    arr = _as_array(values)
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return out
    alpha = 1.0 / period
    out[period - 1] = np.mean(arr[:period])
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    high = _as_array(df["high"])
    low = _as_array(df["low"])
    close = _as_array(df["close"])
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    return rma(tr, period)


def rsi(close, period: int = 14) -> np.ndarray:
    """RSI Wilder. Acepta Series o ndarray."""
    arr = _as_array(close)
    delta = np.diff(arr, prepend=arr[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = rma(gain, period)
    avg_loss = rma(loss, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = avg_gain / np.where(avg_loss > 0, avg_loss, np.nan)
        out = 100.0 - 100.0 / (1.0 + rs)
    out[~np.isfinite(out)] = 100.0
    return out


def macd_hist(close, fast: int = 12, slow: int = 26, signal: int = 9) -> np.ndarray:
    arr = _as_array(close)
    s = pd.Series(arr)
    macd_line = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return (macd_line - signal_line).to_numpy()


def compute_adx(df: pd.DataFrame, period: int = 14) -> float:
    if df is None or len(df) < period * 2:
        return 0.0
    high = _as_array(df["high"])
    low = _as_array(df["low"])
    close = _as_array(df["close"])
    up = np.diff(high, prepend=high[0])
    down = -np.diff(low, prepend=low[0])
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    atr_ = rma(tr, period)
    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = 100.0 * rma(plus_dm, period) / np.where(atr_ > 0, atr_, np.nan)
        minus_di = 100.0 * rma(minus_dm, period) / np.where(atr_ > 0, atr_, np.nan)
        dx = 100.0 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) > 0, (plus_di + minus_di), np.nan)
    adx = rma(dx, period)
    return float(adx[-1]) if np.isfinite(adx[-1]) else 0.0


# ---------------------------------------------------------------------------
# DOG Indicator (coeficientes congelados)
# ---------------------------------------------------------------------------
def _to_score(series) -> pd.Series:
    s = pd.Series(_as_array(series))
    rank = s.rolling(100, min_periods=20).apply(
        lambda x: (x < x.iloc[-1]).mean() * 100.0, raw=False
    )
    return rank.fillna(50.0)


def compute_dog_score(df: pd.DataFrame):
    n = len(df)
    if n < 100:
        z = np.full(n, 50.0, dtype=np.float32)
        return z, np.full(n, np.nan, dtype=np.float32), {}

    d = df.copy().reset_index(drop=True)
    close = _as_array(d["close"])
    high = _as_array(d["high"])
    low = _as_array(d["low"])
    open_ = _as_array(d["open"])
    vol = _as_array(d["volume"])

    atr_series = atr(d, 14)
    rsi_series = rsi(close, 14)  # ← recibe ndarray, ya no falla

    e9 = pd.Series(close).ewm(span=9, adjust=False).mean().to_numpy()
    e21 = pd.Series(close).ewm(span=21, adjust=False).mean().to_numpy()
    e50 = pd.Series(close).ewm(span=50, adjust=False).mean().to_numpy()
    mh = macd_hist(close)

    atr_safe = np.where(np.isfinite(atr_series) & (atr_series > 0), atr_series, np.nan)

    roc5 = np.roll(close, 5)
    roc15 = np.roll(close, 15)
    roc30 = np.roll(close, 30)
    r5 = (close - roc5) / np.where(roc5 > 0, roc5, 1.0)
    r15 = (close - roc15) / np.where(roc15 > 0, roc15, 1.0)
    r30 = (close - roc30) / np.where(roc30 > 0, roc30, 1.0)

    momentum = (
        -30 * r5 - 15 * r15 - 5 * r30
        - 20 * (mh / atr_safe)
        + 0.5 * (50 - rsi_series) / 50
    )
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)

    trend = -(e9 - e21) / atr_safe - 0.5 * (close - e50) / atr_safe
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().to_numpy()
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().to_numpy()
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().to_numpy()
    volume_comp = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)

    rh = pd.Series(high).rolling(50, min_periods=25).max().to_numpy()
    weakness = 20 * (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness = np.nan_to_num(weakness, nan=0.0, posinf=0.0, neginf=0.0)

    broke_low = (close < np.roll(low, 1)).astype(float)
    broke_low[0] = 0.0
    vwap_n = pd.Series(close * vol).rolling(20, min_periods=10).sum().to_numpy()
    vwap_d = pd.Series(vol).rolling(20, min_periods=10).sum().to_numpy()
    vwap = vwap_n / np.where(vwap_d > 0, vwap_d, np.nan)
    below_vwap = (close < vwap).astype(float)
    below_e21 = (close < e21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_e21) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)

    sc_m = _to_score(momentum).to_numpy()
    sc_t = _to_score(trend).to_numpy()
    sc_v = _to_score(volume_comp).to_numpy()
    sc_w = _to_score(weakness).to_numpy()
    sc_s = _to_score(structure).to_numpy()

    score = 0.2 * sc_m + 0.2 * sc_t + 0.2 * sc_v + 0.2 * sc_w + 0.2 * sc_s
    return score, atr_series, {
        "momentum": sc_m, "trend": sc_t, "volume": sc_v,
        "weakness": sc_w, "structure": sc_s,
    }


# ---------------------------------------------------------------------------
# Activation Score
# ---------------------------------------------------------------------------
def compute_activation_score(asset, score_arr, threshold, adx):
    cur = float(score_arr[-1])
    dist = cur - threshold
    prox = 1.0 if dist <= 0 else max(0.0, 1.0 - dist / 15.0)

    if len(score_arr) >= 31:
        vel = (float(score_arr[-1]) - float(score_arr[-31])) / 30.0
    else:
        vel = 0.0
    vel_score = max(0.0, min(1.0, -vel / 0.5))

    adx_score = max(0.0, min(1.0, (adx - 15.0) / 35.0))

    now = datetime.now(timezone.utc)
    hb = asset.get("filters", {}).get("best_hours_utc", [])
    db = asset.get("filters", {}).get("best_dows", [])
    h_score = 1.0 if (not hb or now.hour in hb) else 0.3
    d_score = 1.0 if (not db or DOW_NAMES[now.weekday()] in db) else 0.5
    temporal = h_score * d_score

    return prox * 0.35 + vel_score * 0.25 + adx_score * 0.25 + temporal * 0.15


# ---------------------------------------------------------------------------
# Ranking
# ---------------------------------------------------------------------------
def build_ranking(profile: dict, interval: str) -> pd.DataFrame:
    symbols = get_symbols(profile)
    rows = []
    progress = st.progress(0, text="Analizando activos en vivo (OKX/Kraken)...")
    total = len(symbols)

    for i, sym in enumerate(symbols):
        df = fetch_klines(sym, interval=interval)
        asset = profile["assets"][sym]

        if df.empty or len(df) < 100:
            rows.append({
                "Symbol": sym,
                "Class": asset.get("classification", "?"),
                "Activation Score": 0.0,
                "DOG Score": 50.0,
                "ADX": 0.0,
                "Quality": asset.get("quality_index", 0.0),
                "Predictability": asset.get("predictability_index", 0.0),
                "Fuente": "sin datos",
                "Red flags": "; ".join(asset.get("red_flags", [])) or "—",
            })
            progress.progress((i + 1) / total, text=f"{sym} sin datos")
            continue

        score, _, _ = compute_dog_score(df)
        adx = compute_adx(df, period=14)
        act = compute_activation_score(asset, score, DEFAULT_THRESHOLD, adx)

        fuente = "OKX" if not fetch_klines_okx(sym, interval, 50).empty else "Kraken"

        rows.append({
            "Symbol": sym,
            "Class": asset.get("classification", "?"),
            "Activation Score": round(act, 4),
            "DOG Score": round(float(score[-1]), 2),
            "ADX": round(adx, 1),
            "Quality": asset.get("quality_index", 0.0),
            "Predictability": asset.get("predictability_index", 0.0),
            "Fuente": fuente,
            "Red flags": "; ".join(asset.get("red_flags", [])) or "—",
        })
        progress.progress((i + 1) / total, text=f"Analizando {sym}...")

    progress.empty()
    df_rank = pd.DataFrame(rows)
    if df_rank.empty:
        return df_rank

    df_rank = df_rank.sort_values(
        by=["Activation Score", "Quality"],
        ascending=[False, False],
        na_position="last",
    ).reset_index(drop=True)
    df_rank.insert(0, "#", range(1, len(df_rank) + 1))
    return df_rank


# ---------------------------------------------------------------------------
# Gráfico
# ---------------------------------------------------------------------------
def plot_asset(df: pd.DataFrame, score: np.ndarray, symbol: str, interval: str) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=(f"{symbol} — Velas {interval}", "DOG Score", "RSI"),
    )

    fig.add_trace(
        go.Candlestick(
            x=df["timestamp"], open=df["open"], high=df["high"],
            low=df["low"], close=df["close"], name="Precio",
        ),
        row=1, col=1,
    )

    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=score, mode="lines", name="DOG Score",
                   line=dict(color="orange")),
        row=2, col=1,
    )
    fig.add_hline(y=DEFAULT_THRESHOLD, line_dash="dash", line_color="red", row=2, col=1)

    rsi_vals = rsi(df["close"].values, 14)
    fig.add_trace(
        go.Scatter(x=df["timestamp"], y=rsi_vals, mode="lines", name="RSI",
                   line=dict(color="magenta")),
        row=3, col=1,
    )
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)

    fig.update_layout(height=750, xaxis_rangeslider_visible=False)
    return fig


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("⚡ Wagner Scanner V2 — Ranking por Activation Score")
st.caption(
    "Ranking de TODOS los activos por **Activation Score** (qué tan caliente está "
    "para short), calculado en vivo con el DOG Indicator. "
    "Velas desde **OKX** (principal) y **Kraken** (fallback). Sin Binance. "
    "Timeframes 3m y 2h solo con OKX (Kraken no los soporta). "
    "**Por defecto inicia en 1m.**"
)

if not PROFILE_PATH.exists():
    st.error(f"No se encontró `{PROFILE_PATH}`.")
    st.stop()

profile = load_profile(PROFILE_PATH)
symbols = get_symbols(profile)
if not symbols:
    st.warning("El perfil no contiene activos.")
    st.stop()

interval = st.selectbox(
    "Timeframe para el análisis técnico en vivo",
    options=["1m", "3m", "5m", "15m", "30m", "1h", "2h", "4h"],
    index=0,  # ← default 1m
)

if interval in ("3m", "2h"):
    st.info(
        f"ℹ️ **{interval}** solo está disponible en **OKX** "
        "(Kraken no soporta ese intervalo). Si OKX falla para un activo, "
        "quedará como 'sin datos'."
    )

df_rank = build_ranking(profile, interval)
if df_rank.empty:
    st.warning("No se pudo calcular el ranking.")
    st.stop()

c1, c2, c3 = st.columns(3)
c1.metric("Activos totales", len(df_rank))
c2.metric("Mejor Activation Score", f"{df_rank['Activation Score'].max():.3f}")
c3.metric("Activos con DOG < 25", int((df_rank["DOG Score"] < DEFAULT_THRESHOLD).sum()))

st.subheader("Ranking por Activation Score")
st.dataframe(
    df_rank,
    use_container_width=True,
    height=600,
    hide_index=True,
    column_config={
        "Activation Score": st.column_config.ProgressColumn(
            "Activation Score", format="%.3f", min_value=0, max_value=1,
        ),
    },
)

st.caption(
    "**Activation Score** = 0.35 × proximidad al umbral + 0.25 × velocidad de caída "
    "+ 0.25 × ADX + 0.15 × filtro temporal. Valores más altos indican mayor "
    "probabilidad de activación inminente para short."
)

st.subheader("Análisis detallado")
selected = st.selectbox("Selecciona un activo", df_rank["Symbol"].tolist())
if selected:
    df = fetch_klines(selected, interval=interval)
    if not df.empty and len(df) >= 100:
        score, _, _ = compute_dog_score(df)
        adx = compute_adx(df, period=14)
        fig = plot_asset(df, score, selected, interval)
        st.plotly_chart(fig, use_container_width=True)
        st.metric("DOG Score actual", f"{score[-1]:.2f}")
        st.metric("ADX", f"{adx:.1f}")
    else:
        st.warning(
            f"Datos insuficientes para **{selected}** en {interval}. "
            "Prueba otro timeframe o revisa si el par existe en OKX/Kraken."
        )
