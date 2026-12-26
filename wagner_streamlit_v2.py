#!/usr/bin/env python3
""" wagner_streamlit_v2.py — Wagner Scanner V2 Dashboard (robust)
Auto-loads profile from multiple paths, supports upload, demo mode.
Ranking siempre muestra TODOS los activos ordenados por Quality Index.
"""
import json
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Wagner Scanner V2",
    page_icon="⚡",
    layout="wide",
)

# ── Path detection (Streamlit Cloud friendly) ──
try:
    BASE_DIR = Path(__file__).resolve().parent
except Exception:
    BASE_DIR = Path(".")

CANDIDATE_PROFILES = [
    BASE_DIR / "results" / "scanner_profile.json",
    BASE_DIR / "scanner_profile.json",
    Path("results") / "scanner_profile.json",
    Path("scanner_profile.json"),
]
CANDIDATE_SIGNALS = [
    BASE_DIR / "results" / "live_signals.json",
    BASE_DIR / "live_signals.json",
    Path("results") / "live_signals.json",
    Path("live_signals.json"),
]

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

RECLASS_CRITERIA = {
    "quality_min": 48.0,
    "n_trades_min": 10,
    "pf_min": 2.0,
    "concentration_max": 0.70,
    "wfo_allowed": ["LOW", "MEDIUM", "HIGH"],
}

# ══════════════════════════════════════════════════════════════════════════
# LOADERS
# ══════════════════════════════════════════════════════════════════════════
def find_file(candidates):
    for p in candidates:
        if p.exists():
            return p
    return None

def load_json_from_path(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        st.error(f"Error reading `{path}`: {e}")
        return None

def load_json_uploaded(uploaded_file):
    try:
        return json.loads(uploaded_file.getvalue().decode("utf-8"))
    except Exception as e:
        st.error(f"Error parsing uploaded JSON: {e}")
        return None

def demo_profile():
    """Sample data so the UI works even without a real profile."""
    return {
        "generated_at": "2026-12-22T00:00:00 (DEMO)",
        "version": "2.0",
        "source": "DEMO",
        "assets": {
            "ATOM": {
                "symbol": "ATOM",
                "classification": "C",
                "quality_index": 56.5,
                "predictability_index": 47.4,
                "best_config": {
                    "sl_atr_mult": 2.5,
                    "tp_rr": 2.5,
                    "be_trigger_pct": 0.2,
                    "be_offset_pct": 0.2,
                    "trail_mode": "activation",
                    "trail_activation_pct": 0.6,
                    "trail_dist_atr": 1.0,
                },
                "metrics": {
                    "PF": 3.787,
                    "WR": 64.0,
                    "Exp_bps": 21.956,
                    "DD": -0.97,
                    "N": 25,
                    "AvgBars": 15.1,
                    "Concentration": 0.088,
                    "Sharpe": 24.2,
                },
                "robustness": {"wfo_consistency": "LOW"},
                "filters": {"best_hours_utc": [1, 14, 18], "best_dows": ["Mon", "Tue"]},
                "red_flags": ["WFO consistency LOW"],
            },
            "BTC": {
                "symbol": "BTC",
                "classification": "C",
                "quality_index": 57.09,
                "predictability_index": 43.74,
                "best_config": {
                    "sl_atr_mult": 2.5,
                    "tp_rr": 3.0,
                    "be_trigger_pct": 0.2,
                    "be_offset_pct": 0.1,
                    "trail_mode": "none",
                    "trail_activation_pct": 0.0,
                    "trail_dist_atr": 0.0,
                },
                "metrics": {
                    "PF": 3.732,
                    "WR": 45.45,
                    "Exp_bps": 27.6,
                    "DD": -0.34,
                    "N": 11,
                    "AvgBars": 96.1,
                    "Concentration": 0.33,
                    "Sharpe": 17.4,
                },
                "robustness": {"wfo_consistency": "LOW"},
                "filters": {"best_hours_utc": [13, 22, 7], "best_dows": ["Fri", "Mon"]},
                "red_flags": ["WFO consistency LOW"],
            },
            "UNI": {
                "symbol": "UNI",
                "classification": "C",
                "quality_index": 61.42,
                "predictability_index": 44.24,
                "best_config": {
                    "sl_atr_mult": 2.5,
                    "tp_rr": 1.0,
                    "be_trigger_pct": 0.8,
                    "be_offset_pct": 0.0,
                    "trail_mode": "none",
                    "trail_activation_pct": 0.0,
                    "trail_dist_atr": 0.0,
                },
                "metrics": {
                    "PF": 4.716,
                    "WR": 69.23,
                    "Exp_bps": 38.455,
                    "DD": -1.01,
                    "N": 13,
                    "AvgBars": 24.6,
                    "Concentration": 0.133,
                    "Sharpe": 27.4,
                },
                "robustness": {"wfo_consistency": "LOW"},
                "filters": {"best_hours_utc": [3, 1, 16], "best_dows": ["Mon", "Wed"]},
                "red_flags": ["WFO consistency LOW"],
            },
            "DOGE": {
                "symbol": "DOGE",
                "classification": "C",
                "quality_index": 44.65,
                "predictability_index": 39.96,
                "best_config": {
                    "sl_atr_mult": 3.0,
                    "tp_rr": 1.0,
                    "be_trigger_pct": 0.0,
                    "be_offset_pct": 0.0,
                    "trail_mode": "none",
                    "trail_activation_pct": 0.0,
                    "trail_dist_atr": 0.0,
                },
                "metrics": {
                    "PF": 2.673,
                    "WR": 72.22,
                    "Exp_bps": 30.139,
                    "DD": -1.56,
                    "N": 18,
                    "AvgBars": 36.3,
                    "Concentration": 0.397,
                    "Sharpe": 9.96,
                },
                "robustness": {"wfo_consistency": "MEDIUM"},
                "filters": {"best_hours_utc": [1, 18, 5], "best_dows": ["Wed", "Sun"]},
                "red_flags": [],
            },
        },
    }

# ══════════════════════════════════════════════════════════════════════════
# SESSION STATE — profile & signals
# ══════════════════════════════════════════════════════════════════════════
if "profile" not in st.session_state:
    st.session_state["profile"] = None
if "profile_source" not in st.session_state:
    st.session_state["profile_source"] = None
if "signals" not in st.session_state:
    st.session_state["signals"] = {"signals": [], "idles": [], "info": {}}

# ── Try auto-load profile ──
if st.session_state["profile"] is None:
    profile_path = find_file(CANDIDATE_PROFILES)
    if profile_path:
        st.session_state["profile"] = load_json_from_path(profile_path)
        st.session_state["profile_source"] = f"file: {profile_path.name}"

# Try auto-load signals (optional)
signals_path = find_file(CANDIDATE_SIGNALS)
if signals_path:
    sig_data = load_json_from_path(signals_path)
    if sig_data:
        st.session_state["signals"] = sig_data

# ══════════════════════════════════════════════════════════════════════════
# HEADER + UPLOAD FALLBACK
# ══════════════════════════════════════════════════════════════════════════
st.title("⚡ Wagner Scanner V2 — Live Dashboard")

# If still no profile, show upload widget + demo button
if st.session_state["profile"] is None:
    st.error("### ❌ `scanner_profile.json` not found in repo")
    st.markdown(
        "**Why this happens:** the file `results/scanner_profile.json` is not "
        "committed to the GitHub repo. Streamlit Cloud cloned the repo and "
        "couldn't find it."
    )
    st.markdown("### Three ways to fix it")
    st.markdown(
        "**Option 1 (permanent):** Commit the file to your repo:\n"
        "```bash\n"
        "git add results/scanner_profile.json\n"
        "git commit -m 'Add scanner profile'\n"
        "git push\n"
        "```\n"
        "Then refresh this page."
    )
    st.markdown("**Option 2 (temporary):** Upload the file below. "
                "It stays in your session only.")
    uploaded = st.file_uploader(
        "Upload scanner_profile.json", type=["json"], key="uploader_profile",
    )
    if uploaded is not None:
        data = load_json_uploaded(uploaded)
        if data and "assets" in data:
            st.session_state["profile"] = data
            st.session_state["profile_source"] = f"upload: {uploaded.name}"
            st.success(
                f"✅ Loaded `{uploaded.name}` with "
                f"{len(data.get('assets', {}))} assets"
            )
            st.rerun()
        else:
            st.error("Invalid profile (must have 'assets' dict)")

    st.markdown("**Option 3 (demo):** Use sample data to see the UI.")
    if st.button("▶️ Load DEMO data (4 sample assets)", type="primary"):
        st.session_state["profile"] = demo_profile()
        st.session_state["profile_source"] = "demo"
        st.rerun()
    st.stop()

# ══════════════════════════════════════════════════════════════════════════
# RECLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════
def apply_reclassification(profile):
    recl = []
    for sym, asset in profile.get("assets", {}).items():
        if asset.get("classification") == "C":
            q = asset.get("quality_index", 0)
            m = asset.get("metrics", {})
            r = asset.get("robustness", {})
            ok = (
                q >= RECLASS_CRITERIA["quality_min"]
                and m.get("N", 0) >= RECLASS_CRITERIA["n_trades_min"]
                and m.get("PF", 0) >= RECLASS_CRITERIA["pf_min"]
                and m.get("Concentration", 1) <= RECLASS_CRITERIA["concentration_max"]
                and r.get("wfo_consistency", "?") in RECLASS_CRITERIA["wfo_allowed"]
            )
            asset["classification_v2"] = "B_PROVISIONAL" if ok else "C"
            if ok:
                recl.append(sym)
        else:
            asset["classification_v2"] = asset.get("classification")
    return recl

profile = st.session_state["profile"]
data = st.session_state["signals"]
reclassified = apply_reclassification(profile)

# ── Source badge ──
src = st.session_state.get("profile_source", "?")
if src.startswith("demo"):
    st.info(f" **DEMO MODE** — showing sample data. Source: `{src}`")
else:
    st.success(f"✅ Profile loaded from `{src}`")

# ── Metrics ──
n_signals = len(data.get("signals", []))
n_idles = len(data.get("idles", []))
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Assets", len(profile.get("assets", {})))
c2.metric("B_PROVISIONAL", len(reclassified))
c3.metric("Active Signals", n_signals)
c4.metric("Idle", n_idles)

if len(reclassified) > 0:
    st.warning(
        f"⚠️ **{len(reclassified)} assets reclassified C → B_PROVISIONAL**: "
        f"{', '.join(sorted(reclassified))}"
    )

# ── Sidebar: reload ──
with st.sidebar:
    st.markdown("### Controls")
    if st.button(" Clear cached profile"):
        st.session_state["profile"] = None
        st.session_state["profile_source"] = None
        st.rerun()
    st.markdown("---")
    st.markdown("### Profile info")
    st.write(f"**Source:** `{st.session_state.get('profile_source','?')}`")
    st.write(f"**Generated:** {profile.get('generated_at','?')}")
    st.write(f"**Version:** {profile.get('version','?')}")
    st.write(f"**Assets:** {len(profile.get('assets',{}))}")

# ══════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════
tabs = st.tabs([
    "⚡ Signals",
    " Ranking",
    " Reclassification",
    " Details",
    " Documentation",
])

# ══════════════════════════════════════════════════════════════════════════
# TAB 0 — SIGNALS
# ══════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.subheader("Active Signals")
    info = data.get("info", {})
    if info:
        ic = st.columns(4)
        ic[0].metric("Threshold", info.get("threshold", "?"))
        ic[1].metric("Hour UTC", info.get("hour_utc", "?"))
        ic[2].metric("DOW", info.get("dow", "?"))
        ic[3].metric("Signals", info.get("n_signals", 0))

    signals = data.get("signals", [])
    if not signals:
        st.info(
            "No active signals yet. Run `wagner_scanner_v2.py --once` to "
            "generate `live_signals.json`, then upload it."
        )
        # Optional upload of signals
        sig_up = st.file_uploader(
            "Upload live_signals.json", type=["json"], key="uploader_signals",
        )
        if sig_up is not None:
            sd = load_json_uploaded(sig_up)
            if sd:
                st.session_state["signals"] = sd
                st.rerun()
    else:
        for i, s in enumerate(signals, 1):
            tc = s.get("trade_class", "?")
            tc_emoji = {"A": "", "B": "", "C": ""}.get(tc, "⚪")
            header = (
                f"{tc_emoji} [{i}] {s['symbol']} — Trade {tc} "
                f"(Priority {s.get('priority', 0):.3f}, "
                f"ADX {s.get('adx', 0):.1f})"
            )
            with st.expander(header, expanded=(i == 1)):
                a, b, c = st.columns(3)
                with a:
                    st.write("**Signal**")
                    st.write(f"Score: `{s.get('score')}` (thr `{s.get('threshold')}`)")
                    st.write(f"Distance: `{s.get('distance', 0):+.2f}`")
                    st.write(f"ADX: `{s.get('adx')}`")
                    st.write(f"Activation: `{s.get('activation_score', 0):.3f}`")
                with b:
                    st.write("**Execution**")
                    st.write(f"Entry: `{s.get('price')}`")
                    st.write(f"SL: `{s.get('sl')}` (risk `{s.get('risk_pct', 0):.2f}%`)")
                    st.write(f"TP: `{s.get('tp')}` (reward `{s.get('reward_pct', 0):.2f}%`)")
                with c:
                    st.write("**Expected**")
                    st.write(f"Bars: `{s.get('expected_bars')}`")
                    st.write(f"PF: `{s.get('expected_PF')}`")
                    st.write(f"WR: `{s.get('expected_WR')}%`")
                    eta = s.get("eta", {})
                    st.write(f"ETA: `{eta.get('eta_bars', 0)}` bars")
                if s.get("trade_criteria"):
                    st.write("**Trade classification criteria**")
                    for name, ok in s["trade_criteria"]:
                        st.write(f"{'✅' if ok else '❌'} {name}")

# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — RANKING (MODIFICADO: ordena por Quality para TODOS los activos)
# ══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Asset Ranking — ALL assets sorted by Quality Index")
    st.caption(
        "Todos los activos del perfil se muestran aquí, ordenados de mayor a menor "
        "Quality Index, sin importar su clasificación (A/B/C)."
    )

    rows = []
    for sym, d in profile.get("assets", {}).items():
        rows.append({
            "Symbol": sym,
            "Class": d.get("classification", "?"),
            "Class_v2": d.get("classification_v2", "?"),
            "Quality": d.get("quality_index", 0),
            "Pred": d.get("predictability_index", 0),
            "PF": d.get("metrics", {}).get("PF", 0),
            "WR": d.get("metrics", {}).get("WR", 0),
            "Exp_bps": d.get("metrics", {}).get("Exp_bps", 0),
            "AvgBars": d.get("metrics", {}).get("AvgBars", 0),
            "Conc%": round(d.get("metrics", {}).get("Concentration", 0) * 100, 1),
            "WFO": d.get("robustness", {}).get("wfo_consistency", "?"),
        })

    if rows:
        df = pd.DataFrame(rows)
        # ★ CAMBIO CLAVE: ordenar solo por Quality (descendente) ★
        df = df.sort_values("Quality", ascending=False).reset_index(drop=True)
        st.dataframe(df, use_container_width=True, height=600)
        st.caption(
            "**Class_v2**: A=Premium · B=Normal · "
            "B_PROVISIONAL=Reclassified · C=Not recommended"
        )
    else:
        st.info("No assets in profile.")

# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — RECLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Reclassification: C → B_PROVISIONAL")
    st.markdown("### Criteria")
    st.markdown(
        "Original classification marks assets as **Class C** when "
        "`WFO consistency LOW` red flag triggers. Reclassification relaxes "
        "thresholds to allow provisional operation with warnings."
    )
    st.markdown(
        "| Criterion | Threshold |\n"
        "|---|---|\n"
        "| **Quality** | ≥ 48 |\n"
        "| **N trades** | ≥ 10 |\n"
        "| **Profit Factor** | ≥ 2.0 |\n"
        "| **Concentration** | < 70% |\n"
        "| **WFO** | LOW / MEDIUM / HIGH |"
    )

    passed = [
        (s, d) for s, d in profile.get("assets", {}).items()
        if d.get("classification_v2") == "B_PROVISIONAL"
    ]
    passed.sort(key=lambda x: -x[1].get("quality_index", 0))

    st.markdown(f"### ✅ {len(passed)} PASSED → B_PROVISIONAL")
    for sym, d in passed:
        q = d.get("quality_index", 0)
        p = d.get("predictability_index", 0)
        m = d.get("metrics", {})
        wfo = d.get("robustness", {}).get("wfo_consistency", "?")
        with st.expander(f"**{sym}** — Quality {q:.1f}, Pred {p:.1f}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Why it passes:**")
                st.markdown(
                    f"- Quality **{q:.1f} ≥ 48** ✓\n"
                    f"- N **{m.get('N')} ≥ 10** ✓\n"
                    f"- PF **{m.get('PF')} ≥ 2.0** ✓\n"
                    f"- Conc **{m.get('Concentration', 0) * 100:.1f}% < 70%** ✓\n"
                    f"- WFO **{wfo}** ✓"
                )
            with col2:
                st.markdown("**Gap to Class A:**")
                st.markdown(
                    f"- Quality **{q:.1f} → 75** (+{75 - q:.1f})\n"
                    f"- Predictability **{p:.1f} → 70** (+{70 - p:.1f})\n"
                    f"- WFO **{wfo} → HIGH**"
                )

    passed_syms = set(s for s, _ in passed)
    failed = [
        (s, d) for s, d in profile.get("assets", {}).items()
        if d.get("classification") == "C" and s not in passed_syms
    ]
    failed.sort(key=lambda x: -x[1].get("quality_index", 0))

    if failed:
        st.markdown(f"### ❌ {len(failed)} FAILED → stay Class C")
        for sym, d in failed:
            q = d.get("quality_index", 0)
            m = d.get("metrics", {})
            with st.expander(f"**{sym}** — Quality {q:.1f}"):
                reasons = []
                if q < 48:
                    reasons.append(f"Quality {q:.1f} < 48")
                if m.get("PF", 0) < 2.0:
                    reasons.append(f"PF {m.get('PF')} < 2.0")
                if m.get("N", 0) < 10:
                    reasons.append(f"N {m.get('N')} < 10")
                if m.get("Concentration", 1) > 0.70:
                    reasons.append(f"Conc {m.get('Concentration', 0) * 100:.1f}% > 70%")
                for r in reasons:
                    st.markdown(f"- ❌ {r}")

# ══════════════════════════════════════════════════════════════════════════
# TAB 3 — DETAILS
# ══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("Asset Details")
    all_syms = sorted(profile.get("assets", {}).keys())
    if not all_syms:
        st.info("No assets.")
    else:
        sym = st.selectbox("Select asset", all_syms)
        if sym:
            d = profile["assets"][sym]
            cls_v2 = d.get("classification_v2", "?")
            emoji = {"A": "", "B": "", "B_PROVISIONAL": "", "C": "⚪"}.get(cls_v2, "⚪")
            st.markdown(
                f"### {emoji} {sym} — Original {d.get('classification')} | V2 {cls_v2}"
            )
            if d.get("red_flags"):
                st.error(f"⚠️ Red flags: {', '.join(d['red_flags'])}")

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Quality", f"{d.get('quality_index', 0):.1f}")
            c2.metric("Predictability", f"{d.get('predictability_index', 0):.1f}")
            c3.metric("PF", d.get("metrics", {}).get("PF", 0))
            c4.metric("WR", f"{d.get('metrics', {}).get('WR', 0):.1f}%")

            for section, key in [
                ("Config", "best_config"),
                ("Metrics", "metrics"),
                ("Temporal", "temporal"),
                ("Filters", "filters"),
                ("Robustness", "robustness"),
                ("Asset Profile", "profile"),
            ]:
                val = d.get(key, {})
                if val:
                    st.markdown(f"#### {section}")
                    st.json(val)

# ══════════════════════════════════════════════════════════════════════════
# TAB 4 — DOCUMENTATION
# ══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("Technical Documentation")
    st.markdown("## How the Scanner Works")
    st.markdown("### Pipeline (13 steps)")
    st.markdown(
        "1. **Load profile** — `scanner_profile.json`\n"
        "2. **Reclassification** — C → B_PROVISIONAL (6 assets pass)\n"
        "3. **Focus filter** — only the 6, or `--assets` override\n"
        "4. **Hour/DOW filter** — from `best_hours_utc`, `best_dows`\n"
        "5. **Fetch 500 bars 1m** — multi-exchange fallback\n"
        "6. **Compute DOG score** — same frozen code as backtester\n"
        "7. **Compute ADX** — 14-period Wilder, fresh\n"
        "8. **Detect signal** — `score < threshold`\n"
        "9. **Activation score** — P(trigger soon)\n"
        "10. **ETA** — bars until next signal\n"
        "11. **Trade class** — A/B/C per trade\n"
        "12. **Rank** — composite priority\n"
        "13. **Output** — TXT + JSON"
    )

    st.markdown("### ADX Formula (Wilder 14)")
    st.code(
        "up = high[t] - high[t-1]\n"
        "down = low[t-1] - low[t]\n"
        "+DM = up if (up>down and up>0) else 0\n"
        "-DM = down if (down>up and down>0) else 0\n"
        "TR = max(high-low, |high-prev_close|, |low-prev_close|)\n"
        "+DI = 100 * Wilder(+DM) / Wilder(TR)\n"
        "-DI = 100 * Wilder(-DM) / Wilder(TR)\n"
        "DX = 100 * |+DI - -DI| / (+DI + -DI)\n"
        "ADX = Wilder(DX)",
        language="python",
    )
    st.markdown(
        "**Interpretation:** ADX > 30 = strong trend (fast trades); "
        "ADX < 20 = range (slow trades)"
    )

    st.markdown("### Activation Score")
    st.markdown(
        "| Component | Weight | Formula |\n"
        "|---|---|---|\n"
        "| Proximity | 0.35 | `max(0, 1 - distance/15)` |\n"
        "| Velocity | 0.25 | `min(1, -velocity/0.5)` |\n"
        "| ADX regime | 0.25 | `clip((ADX-15)/35, 0, 1)` |\n"
        "| Temporal | 0.15 | `hour_score * dow_score` |"
    )

    st.markdown("### Priority Formula")
    st.code(
        "priority = 0.25 * ADX_norm\n"
        " + 0.20 * Speed_norm # 60 / AvgBars\n"
        " + 0.15 * Freq_norm # 2000 / AvgGap\n"
        " + 0.20 * Activation\n"
        " + 0.10 * Precision # 1 - wait_was_better_pct\n"
        " + 0.05 * Quality/100\n"
        " + 0.05 * Predictability/100",
        language="python",
    )

    st.markdown("### Trade Classification (per trade, not per asset)")
    st.markdown(
        "A trade is **A** if ≥ 5/6 criteria pass:\n"
        "1. **ADX ≥ 30** — strong trend\n"
        "2. **Activation ≥ 0.7** — likely to trigger\n"
        "3. **Distance ≥ 5** — score deep enough\n"
        "4. **Hour optimal** — in `best_hours_utc`\n"
        "5. **DOW optimal** — in `best_dows`\n"
        "6. **Quality ≥ 55** — asset quality"
    )
    st.markdown(
        "**Important:** Trade class is per-trade, not per-asset. "
        "A B_PROVISIONAL asset can produce A-class trades when criteria align."
    )

    st.markdown("### Expected signals per day")
    st.markdown(
        "| Threshold | Signals/day | Selectivity |\n"
        "|---|---|---|\n"
        "| 20 | ~2.6 | Very selective |\n"
        "| 25 (default) | ~4.0 | Selective |\n"
        "| 30 | ~5.5 | Moderate |\n"
        "| 35 | ~7.0 | Permissive |"
    )
    st.caption("Target 6/day requires threshold ~30-32 OR more assets.")

    st.markdown("### How to ADD/REMOVE assets")
    st.markdown("**Add:**")
    st.markdown(
        "1. Run `WagnerJunkToys2.py --symbols NEWSYM`\n"
        "2. Merge new entry into `scanner_profile.json`\n"
        "3. Add to `focus_assets` in config, or leave empty for auto-include"
    )
    st.markdown("**Remove:**")
    st.markdown(
        "1. Delete from `scanner_profile.json`, OR\n"
        "2. Add to `exclude_assets` in config, OR\n"
        "3. Use `--exclude NEWSYM` CLI flag"
    )
    st.markdown("**Quick test of just 6:**")
    st.code(
        "python wagner_scanner_v2.py "
        "--config wagner_scanner_v2.yml "
        "--assets ATOM,BTC,GRT,LINK,SOL,UNI "
        "--once",
        language="bash",
    )
    st.divider()
    st.caption(
        f"Profile: {profile.get('generated_at', '?')} · "
        f"Source: {st.session_state.get('profile_source', '?')} · "
        f"Signals: {data.get('generated_at', 'no signals loaded')}"
    )
