#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wagner_streamlit_v2.py — Ranking en vivo por Activation Score (DOG Indicator).

- Descarga velas en vivo de Binance para cada activo del perfil.
- Calcula el DOG Indicator (análisis técnico con coeficientes congelados
  del backtester WagnerJunkToys2.py).
- Calcula el Activation Score (qué tan caliente está el activo para short).
- Rankea TODOS los activos por Activation Score (descendente).
- Muestra gráfico de velas con indicadores y evolución del DOG score.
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

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
DEFAULT_INTERVAL = "15m"
DEFAULT_LIMIT = 200

# Threshold global para el DOG score (usado en activation score)
DEFAULT_THRESHOLD = 25.0

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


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
# Descarga de velas (Binance)
# ---------------------------------------------------------------------------
@st.cache_data(ttl=30)
def fetch_klines(symbol: str, interval: str = DEFAULT_INTERVAL, limit: int = DEFAULT_LIMIT) -> pd.DataFrame:
    pair = f"{symbol}USDT"
    params = {"symbol": pair, "interval": interval, "limit": limit}
    try:
        resp = requests.get(BINANCE_KLINES_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        df = pd.DataFrame(data, columns=[
            "timestamp", "open", "high", "low", "close", "volume",
            "close_time", "quote_asset_volume", "number_of_trades",
            "taker_buy_base_asset_volume", "taker_buy_quote_asset_volume", "ignore"
        ])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        for col in ["open", "high", "low", "close", "volume"]:
            df[col] = pd.to_numeric(df[col])
        return df
    except Exception as e:
        st.warning(f"No se pudieron obtener velas para {pair}: {e}")
        return pd.DataFrame()


# ---------------------------------------------------------------------------
# Indicadores técnicos (implementación manual, sin dependencias externas)
# ---------------------------------------------------------------------------
def rma(series, period):
    arr = series.astype(float).values
    out = np.full(len(arr), np.nan)
    if len(arr) < period:
        return pd.Series(out)
    alpha = 1.0 / period
    out[period - 1] = np.mean(arr[:period])
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return pd.Series(out)


def atr(df, period=14):
    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values
    prev_close = np.roll(close, 1)
    prev_close[0] = close[0]
    tr = np.maximum.reduce([
        high - low,
        np.abs(high - prev_close),
        np.abs(low - prev_close),
    ])
    return rma(pd.Series(tr), period).values


def rsi(close, period=14):
    arr = close.astype(float).values
    delta = np.diff(arr, prepend=arr[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = rma(pd.Series(gain), period).values
    avg_loss = rma(pd.Series(loss), period).values
    rs = avg_gain / np.where(avg_loss > 0, avg_loss, np.nan)
    out = 100.0 - 100.0 / (1.0 + rs)
    out[~np.isfinite(out)] = 100.0
    return out


def macd_hist(close, fast=12, slow=26, signal=9):
    s = close.astype(float)
    macd_line = s.ewm(span=fast, adjust=False).mean() - s.ewm(span=slow, adjust=False).mean()
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    return (macd_line - signal_line).values


def compute_adx(df, period=14):
    """ADX de Wilder (0-100). ADX>25=tendencia, ADX<20=rango."""
    if df is None or len(df) < period * 2:
        return 0.0
    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values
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
    atr_ = rma(pd.Series(tr), period).values
    plus_di = 100.0 * rma(pd.Series(plus_dm), period).values / np.where(atr_ > 0, atr_, np.nan)
    minus_di = 100.0 * rma(pd.Series(minus_dm), period).values / np.where(atr_ > 0, atr_, np.nan)
    dx = 100.0 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) > 0, (plus_di + minus_di), np.nan)
    adx = rma(pd.Series(dx), period).values
    return float(adx[-1]) if np.isfinite(adx[-1]) else 0.0


# ---------------------------------------------------------------------------
# DOG Indicator (coeficientes congelados de WagnerJunkToys2.py)
# ---------------------------------------------------------------------------
def _to_score(series):
    """Normaliza una serie a 0-100 usando percentiles rodantes."""
    s = pd.Series(series)
    rank = s.rolling(100, min_periods=20).apply(
        lambda x: (x < x.iloc[-1]).mean() * 100.0, raw=False
    )
    return rank.fillna(50.0)


def compute_dog_score(df: pd.DataFrame):
    """DOG Indicator scoring — EXACT frozen coefficients."""
    n = len(df)
    if n < 100:
        z = np.full(n, 50.0, dtype=np.float32)
        return z, np.full(n, np.nan, dtype=np.float32), {}

    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float).values
    high = d["high"].astype(float).values
    low = d["low"].astype(float).values
    open_ = d["open"].astype(float).values
    vol = d["volume"].astype(float).values

    atr_series = atr(d, 14)
    rsi_series = rsi(close, 14)

    e9 = d["close"].ewm(span=9, adjust=False).mean().values
    e21 = d["close"].ewm(span=21, adjust=False).mean().values
    e50 = d["close"].ewm(span=50, adjust=False).mean().values
    mh = macd_hist(d["close"])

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

    trend = (
        -(e9 - e21) / atr_safe
        - 0.5 * (close - e50) / atr_safe
    )
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().values
    volume_comp = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)

    rh = pd.Series(high).rolling(50, min_periods=25).max().values
    weakness = 20 * (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness = np.nan_to_num(weakness, nan=0.0, posinf=0.0, neginf=0.0)

    broke_low = (close < np.roll(low, 1)).astype(float)
    broke_low[0] = 0.0
    vwap_n = pd.Series(close * vol).rolling(20, min_periods=10).sum().values
    vwap_d = pd.Series(vol).rolling(20, min_periods=10).sum().values
    vwap = vwap_n / np.where(vwap_d > 0, vwap_d, np.nan)
    below_vwap = (close < vwap).astype(float)
    below_e21 = (close < e21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_e21) / 3.0, nan=0.0, posinf=0.0, neginf=0.0)

    sc_m = _to_score(momentum).values
    sc_t = _to_score(trend).values
    sc_v = _to_score(volume_comp).values
    sc_w = _to_score(weakness).values
    sc_s = _to_score(structure).values

    score = 0.2 * sc_m + 0.2 * sc_t + 0.2 * sc_v + 0.2 * sc_w + 0.2 * sc_s
    return score, atr_series, {
        "momentum": sc_m, "trend": sc_t, "volume": sc_v,
        "weakness": sc_w, "structure": sc_s,
    }


# ---------------------------------------------------------------------------
# Activation Score (lógica de wagner_scanner_v2.py)
# ---------------------------------------------------------------------------
def compute_activation_score(asset, score_arr, threshold, adx):
    """P(activation soon) ∈ [0,1]."""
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
# Construcción del ranking
# ---------------------------------------------------------------------------
def build_ranking(profile: dict, interval: str) -> pd.DataFrame:
    symbols = get_symbols(profile)
    rows = []
    progress = st.progress(0, text="Analizando activos en vivo...")
    total = len(symbols)

    for i, sym in enumerate(symbols):
        df = fetch_klines(sym, interval=interval)
        if df.empty or len(df) < 100:
            rows.append({
                "Symbol": sym, "Class": profile["assets"][sym].get("classification", "?"),
                "Activation Score": 0.0, "DOG Score": 50.0, "ADX": 0.0,
                "Quality": profile["assets"][sym].get("quality_index", 0.0),
                "Predictability": profile["assets"][sym].get("predictability_index", 0.0),
                "Red flags": "; ".join(profile["assets"][sym].get("red_flags", [])) or "—",
            })
            progress.progress((i + 1) / total, text=f"{sym} sin datos suficientes")
            continue

        score, atr_arr, _ = compute_dog_score(df)
        adx = compute_adx(df, period=14)
        asset = profile["assets"][sym]
        act = compute_activation_score(asset, score, DEFAULT_THRESHOLD, adx)

        rows.append({
            "Symbol": sym,
            "Class": asset.get("classification", "?"),
            "Activation Score": round(act, 4),
            "DOG Score": round(float(score[-1]), 2),
            "ADX": round(adx, 1),
            "Quality": asset.get("quality_index", 0.0),
            "Predictability": asset.get("predictability_index", 0.0),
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
# Gráfico de velas + DOG score
# ---------------------------------------------------------------------------
def plot_asset(df: pd.DataFrame, score: np.ndarray, symbol: str) -> go.Figure:
    fig = make_subplots(
        rows=3, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.05,
        row_heights=[0.5, 0.25, 0.25],
        subplot_titles=(f"{symbol}USDT — Velas", "DOG Score", "RSI / ADX"),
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
    "para entrar en short), calculado en vivo con el DOG Indicator del backtester. "
    "No se excluye ningún activo por clasificación."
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
    options=["5m", "15m", "30m", "1h", "2h", "4h"],
    index=1,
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
        fig = plot_asset(df, score, selected)
        st.plotly_chart(fig, use_container_width=True)
        st.metric("DOG Score actual", f"{score[-1]:.2f}")
        st.metric("ADX", f"{adx:.1f}")
    else:
        st.warning("Datos insuficientes para este activo.")
