#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wagner_streamlit_v2.py — Dashboard de ranking en vivo para WagnerJunkToys2.

Carga results/scanner_profile.json y rankea TODOS los activos por un score
compuesto que combina Quality Index, Predictability Index, Inminencia
(tiempo medio hasta TP) y robustez (WFO consistency).

No filtra por clasificación: los activos Clase C también aparecen en el
ranking, tal como se requiere.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

# ---------------------------------------------------------------------------
# Configuración de página
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Wagner Scanner V2 — Ranking en vivo",
    page_icon="⚡",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
PROFILE_PATH = BASE_DIR / "results" / "scanner_profile.json"

# Pesos del score compuesto (suman 1.0)
W_QUALITY = 0.40
W_PREDICT = 0.30
W_IMMINENCE = 0.20
W_ROBUSTNESS = 0.10

# Mapeo de WFO consistency a valor numérico (0-1)
WFO_MAP = {"HIGH": 1.0, "MEDIUM": 0.6, "LOW": 0.2, "UNKNOWN": 0.0}


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------
@st.cache_data(ttl=60)
def load_profile(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_ranking(profile: dict) -> pd.DataFrame:
    """Construye el DataFrame de ranking con score compuesto."""
    rows = []
    for symbol, asset in profile.get("assets", {}).items():
        metrics = asset.get("metrics", {})
        temporal = asset.get("temporal", {})
        robustness = asset.get("robustness", {})
        filters = asset.get("filters", {})

        quality = _safe_float(asset.get("quality_index"), 0.0)
        predict = _safe_float(asset.get("predictability_index"), 0.0)

        # Inminencia: tiempo medio hasta TP (menor = más inminente)
        inminencia = _safe_float(temporal.get("avg_time_to_tp"), -1.0)
        if inminencia < 0:
            inminencia = float("inf")

        # Normalización de inminencia a 0-1 (1 = más inminente)
        # Usamos una escala logarítmica para no penalizar en exceso valores altos
        if np.isfinite(inminencia) and inminencia > 0:
            inminencia_norm = max(0.0, 1.0 - np.log10(inminencia + 1) / 3.0)
        else:
            inminencia_norm = 0.0

        wfo = robustness.get("wfo_consistency", "UNKNOWN")
        robustness_score = WFO_MAP.get(wfo, 0.0)

        # Score compuesto
        composite = (
            W_QUALITY * (quality / 100.0)
            + W_PREDICT * (predict / 100.0)
            + W_IMMINENCE * inminencia_norm
            + W_ROBUSTNESS * robustness_score
        )

        rows.append(
            {
                "Symbol": symbol,
                "Class": asset.get("classification", "?"),
                "Quality": round(quality, 1),
                "Predictability": round(predict, 1),
                "Scoring (compuesto)": round(composite * 100, 1),
                "Inminencia (barras TP)": (
                    round(inminencia, 1) if np.isfinite(inminencia) else None
                ),
                "PF": _safe_float(metrics.get("PF"), 0.0),
                "WR (%)": _safe_float(metrics.get("WR"), 0.0),
                "Exp (bps)": _safe_float(metrics.get("Exp_bps"), 0.0),
                "DD (%)": _safe_float(metrics.get("DD"), 0.0),
                "N": int(_safe_float(metrics.get("N"), 0)),
                "AvgBars": _safe_float(metrics.get("AvgBars"), 0.0),
                "Conc (%)": round(
                    _safe_float(metrics.get("Concentration"), 0.0) * 100.0, 1
                ),
                "WFO": wfo,
                "Red flags": "; ".join(asset.get("red_flags", [])) or "—",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # Orden: score compuesto descendente → Quality descendente → Inminencia ascendente
    df = df.sort_values(
        by=["Scoring (compuesto)", "Quality", "Inminencia (barras TP)"],
        ascending=[False, False, True],
        na_position="last",
    ).reset_index(drop=True)

    df.insert(0, "#", range(1, len(df) + 1))
    return df


def render_asset_details(asset: dict, symbol: str) -> None:
    """Muestra detalles expandibles de un activo."""
    st.markdown(f"### {symbol} — Clasificación {asset.get('classification', '?')}")

    if asset.get("red_flags"):
        st.warning(f"Red flags: {', '.join(asset['red_flags'])}")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Quality Index", f"{asset.get('quality_index', 0):.1f}")
    c2.metric("Predictability", f"{asset.get('predictability_index', 0):.1f}")
    m = asset.get("metrics", {})
    c3.metric("PF", f"{m.get('PF', 0):.3f}")
    c4.metric("WR", f"{m.get('WR', 0):.1f}%")

    with st.expander("Métricas completas"):
        st.json(m)

    with st.expander("Temporal (inminencia y vida media del edge)"):
        st.json(asset.get("temporal", {}))

    with st.expander("Robustez (WFO / Monte Carlo / Bootstrap)"):
        st.json(asset.get("robustness", {}))

    with st.expander("Mejor configuración"):
        st.json(asset.get("best_config", {}))

    with st.expander("Filtros operativos (horas y días)"):
        st.json(asset.get("filters", {}))


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.title("⚡ Wagner Scanner V2 — Ranking en vivo")
st.caption(
    "Ranking obligatorio de **todos** los activos del perfil, ordenados por un "
    "score compuesto que pondera Quality, Predictability, Inminencia y "
    "robustez. Incluye activos no aprobados (Clase C)."
)

if not PROFILE_PATH.exists():
    st.error(
        f"No se encontró `{PROFILE_PATH}`. Ejecuta primero "
        "`python WagnerJunkToys2.py --config WagnerYoungToysV3_4.yml`."
    )
    st.stop()

profile = load_profile(PROFILE_PATH)
df = build_ranking(profile)

if df.empty:
    st.warning("El perfil no contiene activos.")
    st.stop()

# ---------------------------------------------------------------------------
# Métricas rápidas
# ---------------------------------------------------------------------------
total = len(df)
class_b = int((df["Class"] == "B").sum())
class_c = int((df["Class"] == "C").sum())
inminentes = int((df["Inminencia (barras TP)"] <= 30).sum())

c1, c2, c3, c4 = st.columns(4)
c1.metric("Activos totales", total)
c2.metric("Clase B", class_b)
c3.metric("Clase C", class_c)
c4.metric("Inminentes (≤30 barras)", inminentes)

# ---------------------------------------------------------------------------
# Ranking principal
# ---------------------------------------------------------------------------
st.subheader("Ranking por score compuesto")
st.dataframe(
    df,
    use_container_width=True,
    height=650,
    hide_index=True,
    column_config={
        "Scoring (compuesto)": st.column_config.ProgressColumn(
            "Scoring (compuesto)",
            format="%.1f",
            min_value=0,
            max_value=100,
        ),
        "Inminencia (barras TP)": st.column_config.NumberColumn(
            "Inminencia (barras TP)",
            format="%.1f",
        ),
    },
)

st.caption(
    "**Score compuesto** = 0.40 × Quality + 0.30 × Predictability + "
    "0.20 × Inminencia normalizada + 0.10 × Robustez (WFO). "
    "La inminencia se normaliza logarítmicamente: menor tiempo hasta TP "
    "implica mayor puntuación. El ranking no excluye activos por clasificación."
)

# ---------------------------------------------------------------------------
# Detalles por activo
# ---------------------------------------------------------------------------
st.subheader("Análisis profundo por activo")
selected = st.selectbox(
    "Selecciona un activo para ver el desglose completo",
    df["Symbol"].tolist(),
)

if selected:
    asset = profile["assets"].get(selected, {})
    if asset:
        render_asset_details(asset, selected)

# ---------------------------------------------------------------------------
# Pie de página
# ---------------------------------------------------------------------------
st.divider()
st.caption(
    f"Perfil generado: {profile.get('generated_at', '?')} · "
    f"Fuente: {profile.get('source', '?')} · "
    f"Versión: {profile.get('version', '?')}"
)
