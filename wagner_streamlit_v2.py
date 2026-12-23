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

DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

RECLASS_CRITERIA = {
    "quality_min": 48.0,
    "n_trades_min": 10,
    "pf_min": 2.0,
    "concentration_max": 0.70,
    "wfo_allowed": ["LOW", "MEDIUM", "HIGH"],
}


@st.cache_data(ttl=60)
def load_profile():
    if not PROFILE_PATH.exists():
        return None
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


# ══════════════════════════════════════════════════════════════════════════
st.title("⚡ Wagner Scanner V2 — Live Dashboard")

profile = load_profile()
data = load_signals()

if profile is None:
    st.error(f"❌ `{PROFILE_PATH}` not found.")
    st.info("Run `WagnerJunkToys2.py` first.")
    st.stop()

reclassified = apply_reclassification(profile)

n_signals = len(data.get("signals", []))
n_idles = len(data.get("idles", []))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Assets", len(profile.get("assets", {})))
c2.metric("B_PROVISIONAL", len(reclassified))
c3.metric("Active Signals", n_signals)
c4.metric("Idle", n_idles)

if len(reclassified) > 0:
    st.warning(
        f"⚠️ **{len(reclassified)} assets reclassified C → B_PROVISIONAL**. "
        "See 'Reclassification' tab for details."
    )

tabs = st.tabs([
    "⚡ Signals",
    "📊 Ranking",
    "🔍 Reclassification",
    "📈 Details",
    "📖 Documentation",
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
        st.info("No active signals.")
    else:
        for i, s in enumerate(signals, 1):
            tc = s.get("trade_class", "?")
            tc_emoji = {"A": "🟢", "B": "🔵", "C": "🟡"}.get(tc, "⚪")
            header = (
                f"{tc_emoji} [{i}] {s['symbol']} — Trade {tc} "
                f"(Priority {s.get('priority', 0):.3f}, ADX {s.get('adx', 0):.1f})"
            )
            with st.expander(header, expanded=(i == 1)):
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
                    st.write(f"ETA: `{eta.get('eta_bars', 0)}` bars")

                if s.get("trade_criteria"):
                    st.write("**Trade classification criteria**")
                    for name, ok in s["trade_criteria"]:
                        st.write(f"{'✅' if ok else '❌'} {name}")

# ══════════════════════════════════════════════════════════════════════════
# TAB 1 — RANKING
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
            "Conc%": round(d.get("metrics", {}).get("Concentration", 0) * 100, 1),
            "WFO": d.get("robustness", {}).get("wfo_consistency", "?"),
        })
    df = pd.DataFrame(rows)
    order = {"A": 0, "B": 1, "B_PROVISIONAL": 2, "C": 3}
    df["_o"] = df["Class_v2"].map(lambda x: order.get(x, 4))
    df = df.sort_values(["_o", "Quality"], ascending=[True, False]).drop(columns=["_o"])
    st.dataframe(df, use_container_width=True, height=600)
    st.caption(
        "**Class_v2**: A=Premium · B=Normal · B_PROVISIONAL=Reclassified · C=Not recommended"
    )

# ══════════════════════════════════════════════════════════════════════════
# TAB 2 — RECLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.subheader("Reclassification: C → B_PROVISIONAL")

    st.markdown("### Criteria")
    st.markdown(
        "Original classification marks these as **Class C** due to "
        "`WFO consistency LOW`. Reclassification relaxes thresholds to allow "
        "provisional operation with warnings."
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
        (s, d) for s, d in profile["assets"].items()
        if d.get("classification_v2") == "B_PROVISIONAL"
    ]
    passed.sort(key=lambda x: -x[1].get("quality_index", 0))

    st.markdown(f"### ✅ The {len(passed)} that PASSED")
    for sym, d in passed:
        q = d.get("quality_index", 0)
        p = d.get("predictability_index", 0)
        m = d.get("metrics", {})
        wfo = d.get("robustness", {}).get("wfo_consistency", "?")
        with st.expander(f"**{sym}** — Quality {q:.1f}, Predictability {p:.1f}"):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**Why it passes:**")
                st.markdown(
                    f"- Quality **{q:.1f} ≥ 48** ✓\n"
                    f"- N **{m.get('N')} ≥ 10** ✓\n"
                    f"- PF **{m.get('PF')} ≥ 2.0** ✓\n"
                    f"- Conc **{m.get('Concentration', 0) * 100:.1f}% < 70%** ✓\n"
                    f"- WFO **{wfo}** accepted ✓"
                )
            with col2:
                st.markdown("**What's missing for Class A:**")
                st.markdown(
                    f"- Quality: **{q:.1f} → need 75** (gap {75 - q:.1f})\n"
                    f"- Predictability: **{p:.1f} → need 70** (gap {70 - p:.1f})\n"
                    f"- WFO: **{wfo} → need HIGH** (structural)\n"
                    f"- Requires re-run with more data"
                )

    passed_syms = set(s for s, _ in passed)
    failed = [
        (s, d) for s, d in profile["assets"].items()
        if d.get("classification") == "C" and s not in passed_syms
    ]
    failed.sort(key=lambda x: -x[1].get("quality_index", 0))

    st.markdown(f"### ❌ The {len(failed)} that FAILED")
    for sym, d in failed:
        q = d.get("quality_index", 0)
        m = d.get("metrics", {})
        with st.expander(f"**{sym}** — Quality {q:.1f} (stays C)"):
            st.markdown("**Failed criteria:**")
            reasons = []
            if q < 48:
                reasons.append(f"Quality {q:.1f} < 48")
            if m.get("PF", 0) < 2.0:
                reasons.append(f"PF {m.get('PF')} < 2.0")
            if m.get("N", 0) < 10:
                reasons.append(f"N {m.get('N')} < 10")
            if m.get("Concentration", 1) > 0.70:
                reasons.append(
                    f"Conc {m.get('Concentration', 0) * 100:.1f}% > 70%"
                )
            for r in reasons:
                st.markdown(f"- ❌ {r}")
            st.markdown(
                "**Verdict**: Cannot be reclassified. Needs deeper rework "
                "(more data, different params, or new backtest)."
            )

# ══════════════════════════════════════════════════════════════════════════
# TAB 3 — DETAILS
# ══════════════════════════════════════════════════════════════════════════
with tabs[3]:
    st.subheader("Asset Details")
    all_syms = sorted(profile["assets"].keys())
    sym = st.selectbox("Select asset", all_syms)
    if sym:
        d = profile["assets"][sym]
        cls_v2 = d.get("classification_v2", "?")
        emoji = {"A": "🟢", "B": "🔵", "B_PROVISIONAL": "🟡", "C": "⚪"}.get(cls_v2, "⚪")
        st.markdown(f"### {emoji} {sym} — Original {d.get('classification')} | V2 {cls_v2}")

        if d.get("red_flags"):
            st.error(f"⚠️ Red flags: {', '.join(d['red_flags'])}")

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Quality", f"{d.get('quality_index', 0):.1f}")
        c2.metric("Predictability", f"{d.get('predictability_index', 0):.1f}")
        c3.metric("PF", d.get("metrics", {}).get("PF", 0))
        c4.metric("WR", f"{d.get('metrics', {}).get('WR', 0):.1f}%")

        st.markdown("#### Config")
        st.json(d.get("best_config", {}))

        st.markdown("#### Metrics")
        st.json(d.get("metrics", {}))

        st.markdown("#### Temporal")
        st.json(d.get("temporal", {}))

        st.markdown("#### Filters")
        st.json(d.get("filters", {}))

        st.markdown("#### Robustness")
        st.json(d.get("robustness", {}))

# ══════════════════════════════════════════════════════════════════════════
# TAB 4 — DOCUMENTATION (SAFE: many small chunks + st.code)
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

    st.markdown("### ADX Formula (Wilder 14-period)")
    st.code(
        "up   = high[t] - high[t-1]\n"
        "down = low[t-1] - low[t]       # positive when price DROPS\n"
        "\n"
        "+DM  = up   if (up>down and up>0) else 0\n"
        "-DM  = down if (down>up and down>0) else 0\n"
        "TR   = max(high-low, |high-prev_close|, |low-prev_close|)\n"
        "\n"
        "+DI  = 100 * Wilder(+DM) / Wilder(TR)\n"
        "-DI  = 100 * Wilder(-DM) / Wilder(TR)\n"
        "DX   = 100 * |+DI - -DI| / (+DI + -DI)\n"
        "ADX  = Wilder(DX)",
        language="python"
    )
    st.markdown(
        "**Interpretation:**\n"
        "- `ADX > 30` — strong trend, trades fast\n"
        "- `ADX 20-30` — moderate trend\n"
        "- `ADX < 20` — range, slow trades"
    )

    st.markdown("### Activation Score (4 components)")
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
        "         + 0.20 * Speed_norm      # 60 / AvgBars\n"
        "         + 0.15 * Freq_norm       # 2000 / AvgGap\n"
        "         + 0.20 * Activation\n"
        "         + 0.10 * Precision       # 1 - wait_was_better_pct\n"
        "         + 0.05 * Quality/100\n"
        "         + 0.05 * Predictability/100",
        language="python"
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
    st.caption(
        "Target 6/day requires threshold ~30-32 OR more assets in universe."
    )

    st.markdown("### What's missing for A-class ASSETS")
    st.markdown(
        "| Gap | Best current | Threshold |\n"
        "|---|---|---|\n"
        "| Quality | 61.4 (UNI) | 75 |\n"
        "| Predictability | 48.9 (SOL) | 70 |\n"
        "| WFO consistency | LOW | HIGH |"
    )
    st.markdown("**Fix path:**")
    st.markdown(
        "1. Re-run backtester with `days: 90` and `wfo_folds: 2`\n"
        "2. Expand universe (add 50 more assets)\n"
        "3. Improve WFO methodology for small samples"
    )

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
        language="bash"
    )

st.divider()
st.caption(
    f"Profile: {profile.get('generated_at', '?')} · "
    f"Signals: {data.get('generated_at', '?')}"
)
