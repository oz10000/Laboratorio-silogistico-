#!/usr/bin/env python3
"""
wagner_streamlit_v2.py — Dashboard + Technical Documentation
Uso: streamlit run wagner_streamlit_v2.py
"""
import json
import pandas as pd
from pathlib import Path
import streamlit as st

st.set_page_config(page_title="Wagner Scanner V2", page_icon="⚡", layout="wide")

BASE_DIR = Path(__file__).parent
RESULTS_DIR = BASE_DIR / "results"
PROFILE_PATH = RESULTS_DIR / "scanner_profile.json"
SIGNALS_PATH = RESULTS_DIR / "live_signals.json"

DOW_NAMES = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

RECLASS_CRITERIA = {
    "quality_min": 48.0,
    "n_trades_min": 10,
    "pf_min": 2.0,
    "concentration_max": 0.70,
    "wfo_allowed": ["LOW", "MEDIUM", "HIGH"],
}

@st.cache_data(ttl=60)
def load_profile():
    if not PROFILE_PATH.exists(): return None
    try:
        with open(PROFILE_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None

@st.cache_data(ttl=60)
def load_signals():
    if not SIGNALS_PATH.exists():
        return {"signals": [], "idles": [], "info": {}}
    try:
        with open(SIGNALS_PATH, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"signals": [], "idles": [], "info": {}}

def apply_reclassification(profile):
    recl = []
    for sym, asset in profile.get("assets", {}).items():
        if asset.get("classification") == "C":
            q = asset.get("quality_index", 0)
            m = asset.get("metrics", {})
            r = asset.get("robustness", {})
            ok = (q >= RECLASS_CRITERIA["quality_min"]
                  and m.get("N", 0) >= RECLASS_CRITERIA["n_trades_min"]
                  and m.get("PF", 0) >= RECLASS_CRITERIA["pf_min"]
                  and m.get("Concentration", 1) <= RECLASS_CRITERIA["concentration_max"]
                  and r.get("wfo_consistency", "?") in RECLASS_CRITERIA["wfo_allowed"])
            asset["classification_v2"] = "B_PROVISIONAL" if ok else "C"
            if ok: recl.append(sym)
        else:
            asset["classification_v2"] = asset.get("classification")
    return recl

# ══════════════════════════════════════════════════════════════════════════
st.title("⚡ Wagner Scanner V2 — Live Dashboard")

profile = load_profile()
data = load_signals()
if profile is None:
    st.error(f"❌ `{PROFILE_PATH}` not found.")
    st.stop()

reclassified = apply_reclassification(profile)

n_signals = len(data.get("signals", []))
n_idles = len(data.get("idles", []))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Assets", len(profile.get("assets", {})))
c2.metric("B_PROVISIONAL", len(reclassified))
c3.metric("Active Signals", n_signals)
c4.metric("Idle", n_idles)

st.warning(
    f"⚠️ **{len(reclassified)} assets reclassified C → B_PROVISIONAL**. "
    "See 'Reclassification' tab for full explanation of why these and not others."
)

tabs = st.tabs(["⚡ Signals", "📊 Ranking", "🔍 Reclassification",
                "📈 Details", "📖 Documentation"])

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
        st.info("No active signals.")
    else:
        for i, s in enumerate(signals, 1):
            tc = s.get("trade_class", "?")
            tc_emoji = {"A":"🟢","B":"🔵","C":"🟡"}.get(tc, "⚪")
            with st.expander(
                f"{tc_emoji} [{i}] {s['symbol']} — Trade {tc} "
                f"(Priority {s.get('priority',0):.3f}, ADX {s.get('adx',0):.1f})",
                expanded=(i == 1)):
                a, b, c = st.columns(3)
                with a:
                    st.write("**Signal**")
                    st.write(f"Score: `{s.get('score')}` (thr `{s.get('threshold')}`)")
                    st.write(f"Distance: `{s.get('distance'):+.2f}`")
                    st.write(f"ADX: `{s.get('adx')}`")
                    st.write(f"Activation: `{s.get('activation_score'):.3f}`")
                with b:
                    st.write("**Execution**")
                    st.write(f"Entry: `{s.get('price')}`")
                    st.write(f"SL: `{s.get('sl')}` (risk `{s.get('risk_pct'):.2f}%`)")
                    st.write(f"TP: `{s.get('tp')}` (reward `{s.get('reward_pct'):.2f}%`)")
                with c:
                    st.write("**Expected**")
                    st.write(f"Bars: `{s.get('expected_bars')}`")
                    st.write(f"PF: `{s.get('expected_PF')}`")
                    st.write(f"WR: `{s.get('expected_WR')}%`")
                    eta = s.get("eta", {})
                    st.write(f"ETA: `{eta.get('eta_bars',0)}` bars")
                if s.get("trade_criteria"):
                    st.write("**Trade classification criteria**")
                    for name, ok in s["trade_criteria"]:
                        st.write(f"{'✅' if ok else '❌'} {name}")

# ══════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.subheader("Asset Ranking")
    rows = []
    for sym, d in profile["assets"].items():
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
            "AvgGap": d.get("profile", {}).get("avg_gap_bars", 0),
            "Conc%": round(d.get("metrics", {}).get("Concentration", 0)*100, 1),
            "WFO": d.get("robustness", {}).get("wfo_consistency", "?"),
        })
    df = pd.DataFrame(rows)
    order = {"A":0,"B":1,"B_PROVISIONAL":2,"C":3}
    df["_o"] = df["Class_v2"].map(lambda x: order.get(x, 4))
    df = df.sort_values(["_o", "Quality"], ascending=[True, False]).drop(columns=["_o"])
    st.dataframe(df, use_container_width=True, height=600)
    st.caption("**Class_v2**: A=Premium · B=Normal · B_PROVISIONAL=Reclassified · C=Not recommended")

# ══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Reclassification: C → B_PROVISIONAL")
    st.markdown("""
### Why 6 pass, others don't

Original classification marks these **6 as Class C** due to `WFO consistency LOW` (red flag).
But they meet a **provisional** criteria that allows them to operate with warnings.

| Criterion | Threshold | Weight |
|---|---|---|
| **Quality** | ≥ 48 | PRIMARY — composite of PF, Exp, DD, Sharpe, Recovery, Conc |
| **N trades** | ≥ 10 | Statistical validity |
| **Profit Factor** | ≥ 2.0 | Edge exists |
| **Concentration** | < 70% | No single-trade dependency |
| **WFO** | LOW / MEDIUM / HIGH | Any accepted |
""")

    passed = [(s, d) for s, d in profile["assets"].items()
              if d.get("classification_v2") == "B_PROVISIONAL"]
    passed.sort(key=lambda x: -x[1].get("quality_index", 0))

    st.markdown("### ✅ The 6 that PASSED")
    for sym, d in passed:
        q = d.get("quality_index", 0)
        p = d.get("predictability_index", 0)
        m = d.get("metrics", {})
        with st.expander(f"**{sym}** — Quality {q:.1f}, Predictability {p:.1f}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                **Why it passes:**
                - Quality **{q:.1f} ≥ 48** ✓
                - N **{m.get('N')} ≥ 10** ✓
                - PF **{m.get('PF')} ≥ 2.0** ✓
                - Conc **{m.get('Concentration',0)*100:.1f}% < 70%** ✓
                - WFO **{d.get('robustness',{}).get('wfo_consistency')}** accepted ✓
                """)
            with col2:
                st.markdown(f"""
                **What's missing for Class A:**
                - Quality: **{q:.1f} → need 75** (gap {75-q:.1f})
                - Predictability: **{p:.1f} → need 70** (gap {70-p:.1f})
                - WFO: **LOW → need HIGH** (structural)
                - Requires re-run with more data or different params
                """)

    failed = [(s, d) for s, d in profile["assets"].items()
              if d.get("classification") == "C" and s not in [p[0] for p in passed]]
    failed.sort(key=lambda x: -x[1].get("quality_index", 0))

    st.markdown("### ❌ The 2 that FAILED")
    for sym, d in failed:
        q = d.get("quality_index", 0)
        m = d.get("metrics", {})
        with st.expander(f"**{sym}** — Quality {q:.1f} (stays C)"):
            reasons = []
            if q < 48: reasons.append(f"Quality {q:.1f} < 48")
            if m.get("PF", 0) < 2.0: reasons.append(f"PF {m.get('PF')} < 2.0")
            if m.get("N", 0) < 10: reasons.append(f"N {m.get('N')} < 10")
            if m.get("Concentration", 1) > 0.70:
                reasons.append(f"Conc {m.get('Concentration',0)*100:.1f}% > 70%")
            st.markdown("**Failed criteria:**")
            for r in reasons:
                st.markdown(f"- ❌ {r}")
            st.markdown(f"""
            **Verdict**: Cannot be reclassified even provisionally.
            Needs deeper rework (more data, different params, or new backtest).
            """)

# ══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("Asset Details")
    all_syms = sorted(profile["assets"].keys())
    sym = st.selectbox("Select asset", all_syms)
    if sym:
        d = profile["assets"][sym]
        cls_v2 = d.get("classification_v2", "?")
        emoji = {"A":"🟢","B":"🔵","B_PROVISIONAL":"🟡","C":"⚪"}.get(cls_v2, "⚪")
        st.markdown(f"### {emoji} {sym} — Original {d.get('classification')} | V2 {cls_v2}")

        if d.get("red_flags"):
            st.error(f"⚠️ Red flags: {', '.join(d['red_flags'])}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Quality", f"{d.get('quality_index',0):.1f}")
        c2.metric("Predictability", f"{d.get('predictability_index',0):.1f}")
        c3.metric("PF", d.get("metrics",{}).get("PF",0))
        c4.metric("WR", f"{d.get('metrics',{}).get('WR',0):.1f}%")

        st.subheader("Config")
        st.json(d.get("best_config", {}))
        st.subheader("Metrics")
        st.json(d.get("metrics", {}))
        st.subheader("Temporal")
        st.json(d.get("temporal", {}))
        st.subheader("Filters")
        st.json(d.get("filters", {}))
        st.subheader("Robustness")
        st.json(d.get("robustness", {}))

# ══════════════════════════════════════════════════════════════════════════
with tabs[4]:
    st.subheader("Technical Documentation")

    st.markdown("""
## How the Scanner Works

### Pipeline

1. **Load profile** (`scanner_profile.json`)
2. **Reclassification** (C → B_PROVISIONAL) — 6 assets pass
3. **Focus filter** — only the 6 (or `--assets` override)
4. **Hour/DOW filter** — using `best_hours_utc`, `best_dows`
5. **Fetch 500 bars 1m** — multi-exchange fallback
6. **Compute DOG score** — same frozen code as backtester
7. **Compute ADX** — 14-period Wilder, fresh
8. **Detect signal** — `score < threshold`
9. **Activation score** — P(trigger soon)
10. **ETA** — bars until next signal
11. **Trade class** — A/B/C (per trade, not per asset)
12. **Rank** — composite priority
13. **Output** — TXT + JSON

### ADX Formula (Wilder)

```python
up   = high[t] - high[t-1]
down = low[t-1] - low[t]    # positive when price DROPS
+DM  = up   if (up>down and up>0) else 0
-DM  = down if (down>up and down>0) else 0
TR   = max(high-low, |high-prev_close|, |low-prev_close|)

+DI  = 100 × Wilder(+DM) / Wilder(TR)
-DI  = 100 × Wilder(-DM) / Wilder(TR)
DX   = 100 × |+DI - -DI| / (+DI + -DI)
ADX  = Wilder(DX)
