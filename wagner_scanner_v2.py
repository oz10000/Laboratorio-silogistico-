#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wagner_scanner_v2.py — Live Signal Scanner v2 (with ADX + Reclassification)
============================================================================
Consume scanner_profile.json + reclassification criteria.
Computes ADX live (not in profile), activation score, ETA, trade class.

Uso:
  python wagner_scanner_v2.py --config wagner_scanner_v2.yml --once
  python wagner_scanner_v2.py --config wagner_scanner_v2.yml --test
  python wagner_scanner_v2.py --threshold 20 --assets ATOM,BTC,GRT,LINK,SOL,UNI --once
"""

import argparse, json, os, sys, time, traceback
from datetime import datetime, timezone

import numpy as np
import pandas as pd

try:
    import yaml
except ImportError:
    print("ERROR: pip install pyyaml"); sys.exit(1)

try:
    from WagnerJunkToys2 import fetch_recent, compute_dog_score
except ImportError:
    print("ERROR: WagnerJunkToys2.py must be in same directory"); sys.exit(1)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

RESET="\033[0m"; BOLD="\033[1m"; GREEN="\033[92m"; RED="\033[91m"
YELLOW="\033[93m"; CYAN="\033[96m"; GRAY="\033[90m"

DOW_NAMES = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]

def log(msg, color=None):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    if color: print(f"  [{ts}] {color}{msg}{RESET}", flush=True)
    else:     print(f"  [{ts}] {msg}", flush=True)

def head(title, w=80):
    print(); print("═"*w); print(title.center(w)); print("═"*w)

# ══════════════════════════════════════════════════════════════════════════
# ADX (Wilder, fresh compute — NOT in profile)
# ══════════════════════════════════════════════════════════════════════════
def compute_adx(df, period=14):
    """
    Wilder's ADX (0-100). ADX>25=trending, ADX<20=ranging.
    Fórmula:
      up = high[t] - high[t-1]
      down = low[t-1] - low[t]   (positivo cuando precio BAJA)
      +DM = up if (up>down and up>0) else 0
      -DM = down if (down>up and down>0) else 0
      TR  = max(high-low, |high-prev_close|, |low-prev_close|)
      +DI = 100 * Wilder(+DM) / Wilder(TR)
      -DI = 100 * Wilder(-DM) / Wilder(TR)
      DX  = 100 * |+DI - -DI| / (+DI + -DI)
      ADX = Wilder(DX)
    """
    if df is None or len(df) < period * 2:
        return 0.0
    high = df["high"].astype(float).values
    low  = df["low"].astype(float).values
    close = df["close"].astype(float).values

    up = np.diff(high, prepend=high[0])
    down = -np.diff(low, prepend=low[0])

    plus_dm  = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)

    pc = np.roll(close, 1); pc[0] = close[0]
    tr = np.maximum.reduce([high - low, np.abs(high - pc), np.abs(low - pc)])
    tr[0] = high[0] - low[0]

    alpha = 1.0 / period
    atr = pd.Series(tr).ewm(alpha=alpha, adjust=False).mean().values
    atr_safe = np.where(atr > 0, atr, 1e-9)
    pdi = 100 * pd.Series(plus_dm).ewm(alpha=alpha, adjust=False).mean().values / atr_safe
    mdi = 100 * pd.Series(minus_dm).ewm(alpha=alpha, adjust=False).mean().values / atr_safe

    di_sum = pdi + mdi
    dx = 100 * np.abs(pdi - mdi) / np.where(di_sum > 0, di_sum, 1e-9)
    adx = pd.Series(dx).ewm(alpha=alpha, adjust=False).mean().values

    finite = adx[np.isfinite(adx)]
    return float(finite[-1]) if len(finite) > 0 else 0.0

# ══════════════════════════════════════════════════════════════════════════
# RECLASSIFICATION C → B_PROVISIONAL
# ══════════════════════════════════════════════════════════════════════════
def evaluate_reclassification(asset, criteria):
    """Returns (passes: bool, reasons: list[str])."""
    reasons = []
    q = asset.get("quality_index", 0)
    m = asset.get("metrics", {})
    r = asset.get("robustness", {})
    n = m.get("N", 0)
    pf = m.get("PF", 0)
    conc = m.get("Concentration", 1.0)
    wfo = r.get("wfo_consistency", "UNKNOWN")

    q_min = criteria.get("quality_min", 48)
    n_min = criteria.get("n_trades_min", 10)
    pf_min = criteria.get("pf_min", 2.0)
    conc_max = criteria.get("concentration_max", 0.70)
    wfo_allowed = criteria.get("wfo_allowed", ["LOW","MEDIUM","HIGH"])

    if q < q_min:         reasons.append(f"Q={q:.1f}<{q_min}")
    if n < n_min:         reasons.append(f"N={n}<{n_min}")
    if pf < pf_min:       reasons.append(f"PF={pf:.2f}<{pf_min}")
    if conc > conc_max:   reasons.append(f"Conc={conc:.0%}>{conc_max:.0%}")
    if wfo not in wfo_allowed: reasons.append(f"WFO={wfo}")
    return (len(reasons) == 0, reasons)

def reclassify_profile(profile, criteria):
    """Apply reclassification. Modifies profile in-place. Returns list."""
    reclassified = []
    for sym, asset in profile.get("assets", {}).items():
        if asset.get("classification") == "C":
            passes, reasons = evaluate_reclassification(asset, criteria)
            if passes:
                asset["classification_v2"] = "B_PROVISIONAL"
                asset["reclassification_reasons"] = []
                reclassified.append(sym)
            else:
                asset["classification_v2"] = "C"
                asset["reclassification_reasons"] = reasons
        else:
            asset["classification_v2"] = asset.get("classification")
    return reclassified

# ══════════════════════════════════════════════════════════════════════════
# LIVE EVALUATION
# ══════════════════════════════════════════════════════════════════════════
def compute_activation_score(asset, score_arr, threshold, adx):
    """
    P(activation soon) ∈ [0,1].
    Components:
      prox 0.35:  max(0, 1 - distance/15)
      vel  0.25:  min(1, -velocity/0.5)     [neg velocity = dropping = good]
      adx  0.25:  clip((adx-15)/35, 0, 1)
      temp 0.15:  hour_score × dow_score
    """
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

    return prox*0.35 + vel_score*0.25 + adx_score*0.25 + temporal*0.15

def estimate_time_to_next(asset, score_arr, threshold, adx):
    cur = float(score_arr[-1])
    dist = cur - threshold
    if dist <= 0:
        return {"status":"ACTIVE","eta_bars":0,"eta_hours":0.0,
                "velocity":0.0,"confidence":1.0}
    if len(score_arr) >= 31:
        vel = (float(score_arr[-1]) - float(score_arr[-31])) / 30.0
    else:
        vel = 0.0
    avg_gap = asset.get("profile", {}).get("avg_gap_bars", 5000)
    if vel < -0.01:
        eta_vel = dist / abs(vel); conf = 0.7
    else:
        eta_vel = avg_gap; conf = 0.4
    if adx > 30:   eta_vel *= 0.7
    elif adx < 20: eta_vel *= 1.3
    eta_bars = max(1, min(int(eta_vel), 14400))
    return {"status":"APPROACHING","eta_bars":eta_bars,
            "eta_hours": round(eta_bars/60.0, 2),
            "velocity": round(vel,4),"confidence": conf}

def classify_trade_quality(asset, signal, adx):
    """A/B/C per-trade. A if ≥5/6, B if ≥3/6, else C."""
    now = datetime.now(timezone.utc)
    hb = asset.get("filters", {}).get("best_hours_utc", [])
    db = asset.get("filters", {}).get("best_dows", [])
    crit = [
        ("ADX>=30",            adx >= 30),
        ("Activation>=0.7",    signal.get("activation_score",0) >= 0.7),
        ("Distance>=5",        abs(signal.get("distance",0)) >= 5),
        ("Hour optimal",       not hb or now.hour in hb),
        ("DOW optimal",        not db or DOW_NAMES[now.weekday()] in db),
        ("Quality>=55",        asset.get("quality_index",0) >= 55),
    ]
    n_pass = sum(1 for _,ok in crit if ok)
    if n_pass >= 5:   tc = "A"
    elif n_pass >= 3: tc = "B"
    else:             tc = "C"
    return tc, crit

def compute_priority(asset, signal, adx, w):
    q = asset.get("quality_index",0) / 100.0
    p = asset.get("predictability_index",0) / 100.0
    adx_n = max(0.0, min(1.0, adx/50.0))
    avg_bars = asset.get("metrics",{}).get("AvgBars", 60)
    speed_n = max(0.0, min(1.0, 60.0 / max(avg_bars, 1)))
    avg_gap = asset.get("profile",{}).get("avg_gap_bars", 5000)
    freq_n = max(0.0, min(1.0, 2000.0 / max(avg_gap, 100)))
    activation = signal.get("activation_score", 0)
    wait_pct = asset.get("wait",{}).get("wait_was_better_pct", 0) / 100.0
    precision_n = 1.0 - wait_pct
    return (w["adx"]*adx_n + w["speed"]*speed_n + w["frequency"]*freq_n
            + w["activation"]*activation + w["precision"]*precision_n
            + w["quality"]*q + w["predictability"]*p)

def evaluate_asset_live(asset, df, config):
    sym = asset.get("symbol","?")
    thr = config["thresholds"]["score_threshold"]
    w = config["ranking"]["weights"]

    try:
        score, atr_arr, _ = compute_dog_score(df)
    except Exception as e:
        log(f"[{sym}] score error: {e}", RED); return None
    if len(score) == 0: return None

    cur_score = float(score[-1])
    cur_price = float(df["close"].iloc[-1])
    if not np.isfinite(cur_price) or cur_price <= 0: return None

    try:
        adx = compute_adx(df, config["adx"]["period"])
    except Exception as e:
        log(f"[{sym}] ADX error: {e}", YELLOW); adx = 0.0

    cls_v2 = asset.get("classification_v2", asset.get("classification","?"))

    if cur_score >= thr:
        eta = estimate_time_to_next(asset, score, thr, adx)
        act = compute_activation_score(asset, score, thr, adx)
        return {"symbol":sym,"status":"IDLE","classification":cls_v2,
                "quality_index": asset.get("quality_index",0),
                "score": round(cur_score,2), "threshold": thr,
                "distance": round(cur_score-thr,2),
                "adx": round(adx,1), "eta": eta,
                "activation_score": round(act,3)}

    cur_atr = float(atr_arr[-1]) if len(atr_arr) else 0.0
    if not np.isfinite(cur_atr) or cur_atr <= 0: return None

    bc = asset.get("best_config", {})
    sl_mult = bc.get("sl_atr_mult", 2.0)
    tp_rr = bc.get("tp_rr", 2.0)
    sl_price = cur_price + sl_mult*cur_atr
    risk = sl_price - cur_price
    tp_price = cur_price - tp_rr*risk

    eta = estimate_time_to_next(asset, score, thr, adx)
    act = compute_activation_score(asset, score, thr, adx)

    sig = {"symbol":sym,"status":"SIGNAL","classification":cls_v2,
           "quality_index": asset.get("quality_index",0),
           "predictability_index": asset.get("predictability_index",0),
           "score": round(cur_score,2),"threshold":thr,
           "distance": round(cur_score-thr,2),
           "price": round(cur_price,6),"atr": round(cur_atr,6),
           "adx": round(adx,1),
           "sl": round(sl_price,6),"tp": round(tp_price,6),
           "risk_pct": round(risk/cur_price*100,3),
           "reward_pct": round(tp_rr*risk/cur_price*100,3),
           "be_trigger_pct": bc.get("be_trigger_pct",0.0),
           "be_offset_pct": bc.get("be_offset_pct",0.0),
           "trail_mode": bc.get("trail_mode","none"),
           "trail_activation_pct": bc.get("trail_activation_pct",0.0),
           "trail_dist_atr": bc.get("trail_dist_atr",0.0),
           "activation_score": round(act,3),"eta": eta,
           "expected_bars": asset.get("metrics",{}).get("AvgBars",0),
           "expected_PF": asset.get("metrics",{}).get("PF",0),
           "expected_WR": asset.get("metrics",{}).get("WR",0)}

    tc, crit = classify_trade_quality(asset, sig, adx)
    sig["trade_class"] = tc
    sig["trade_criteria"] = [(n, bool(ok)) for n, ok in crit]
    sig["priority"] = round(compute_priority(asset, sig, adx, w), 4)
    return sig

# ══════════════════════════════════════════════════════════════════════════
# SCAN ORCHESTRATION
# ══════════════════════════════════════════════════════════════════════════
def scan_once(profile, config, focus=None, exclude=None):
    now = datetime.now(timezone.utc)
    hour, dow = now.hour, DOW_NAMES[now.weekday()]

    allowed = config["thresholds"].get("allow_class", ["A","B","B_PROVISIONAL"])

    focus_set = set(s.upper() for s in focus) if focus else None
    exclude_set = set(s.upper() for s in exclude) if exclude else set()

    candidates = []
    for sym, asset in profile.get("assets", {}).items():
        if focus_set is not None and sym not in focus_set:
            continue
        if sym in exclude_set:
            continue
        cls = asset.get("classification_v2", asset.get("classification","?"))
        if cls in allowed:
            candidates.append((sym, asset))

    if not candidates:
        return [], {"mode":"empty","n_candidates":0,
                    "reason":"no_class_matched"}, []

    filtered = []
    n_hours = n_dows = 0
    for sym, asset in candidates:
        if config["filters"]["apply_hours_filter"]:
            hb = asset.get("filters", {}).get("best_hours_utc", [])
            if hb and hour not in hb:
                n_hours += 1; continue
        if config["filters"]["apply_dows_filter"]:
            db = asset.get("filters", {}).get("best_dows", [])
            if db and dow not in db:
                n_dows += 1; continue
        filtered.append((sym, asset))

    bars = config["fetch"]["bars"]
    days = config["fetch"]["days"]
    offline = config["fetch"]["offline"]

    signals, idles = [], []
    n_err = 0

    for sym, asset in filtered:
        try:
            df = fetch_recent(sym, days, offline=offline)
        except Exception as e:
            log(f"[{sym}] fetch error: {e}", RED); n_err += 1; continue
        if df is None or len(df) < bars:
            log(f"[{sym}] insufficient data", YELLOW); n_err += 1; continue
        df = df.tail(bars).reset_index(drop=True)
        result = evaluate_asset_live(asset, df, config)
        if result is None:
            n_err += 1; continue
        (signals if result["status"]=="SIGNAL" else idles).append(result)

    signals.sort(key=lambda x: -x.get("priority",0))
    idles.sort(key=lambda x: -x.get("activation_score",0))

    info = {"timestamp_utc": now.isoformat(),"hour_utc":hour,"dow":dow,
            "n_candidates":len(candidates),"n_filtered_hours":n_hours,
            "n_filtered_dows":n_dows,"n_evaluated":len(filtered),
            "n_signals":len(signals),"n_idles":len(idles),"n_errors":n_err,
            "threshold": config["thresholds"]["score_threshold"],
            "weights": config["ranking"]["weights"]}

    return signals, info, idles

# ══════════════════════════════════════════════════════════════════════════
# OUTPUT
# ══════════════════════════════════════════════════════════════════════════
def print_signals(signals, idles, info):
    head("WAGNER SCANNER V2 — LIVE SIGNALS", 80)
    log(f"Threshold: {info['threshold']} | Hour UTC: {info['hour_utc']} | "
        f"DOW: {info['dow']}", CYAN)
    log(f"Candidates: {info['n_candidates']} | Evaluated: {info['n_evaluated']} | "
        f"Signals: {info['n_signals']} | Idle: {info['n_idles']}", CYAN)

    if not signals:
        log("No active signals.", YELLOW)

    for i, s in enumerate(signals, 1):
        tc = s.get("trade_class","?")
        tc_col = {"A":GREEN,"B":CYAN,"C":YELLOW}.get(tc, GRAY)
        print(f"\n  ═{'═'*78}")
        print(f"  [{i}] {BOLD}{s['symbol']}{RESET} — "
              f"Asset {s['classification']} | Trade {tc_col}{tc}{RESET} | "
              f"Priority {s['priority']:.3f}")
        print(f"  ─{'─'*78}")
        print(f"  Score:      {s['score']} (thr {s['threshold']}, dist {s['distance']:+.2f})")
        print(f"  ADX:        {s['adx']} "
              f"{'(trending)' if s['adx']>=25 else '(ranging)'}")
        print(f"  Entry:      {s['price']}")
        print(f"  SL / TP:    {s['sl']} / {s['tp']} "
              f"(risk {s['risk_pct']:.2f}%, reward {s['reward_pct']:.2f}%)")
        print(f"  Activation: {s['activation_score']:.3f}")
        print(f"  ETA:        {s['eta']['eta_bars']} bars "
              f"({s['eta']['eta_hours']}h) [{s['eta']['status']}]")
        print(f"  Expected:   {s['expected_bars']} bars, "
              f"PF={s['expected_PF']}, WR={s['expected_WR']}%")
        if s.get("trade_criteria"):
            print(f"  Trade classification ({tc}):")
            for name, ok in s["trade_criteria"]:
                print(f"    {'✓' if ok else '✗'} {name}")

    if idles:
        print(f"\n  {'─'*78}")
        print(f"  IDLE (waiting for signal):")
        print(f"  {'─'*78}")
        print(f"  {'SYM':6} {'SCORE':>7} {'DIST':>7} {'ADX':>5} "
              f"{'ETA_bars':>10} {'ACT':>5} {'CLASS':>15}")
        for idle in idles[:15]:
            cls = idle.get("classification","?")
            print(f"  {idle['symbol']:6} {idle['score']:>7.2f} "
                  f"{idle['distance']:>+7.2f} {idle['adx']:>5.1f} "
                  f"{idle['eta']['eta_bars']:>10d} "
                  f"{idle['activation_score']:>5.2f} {cls:>15}")
    print()

def write_outputs(signals, idles, info, config):
    paths = []
    if config["alerts"].get("on_file_txt"):
        p = os.path.join(BASE_DIR, config["alerts"]["on_file_txt"])
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            f.write("# WAGNER SCANNER V2\n")
            f.write(f"Generated: {info['timestamp_utc']}\n")
            f.write(f"Threshold: {info['threshold']} | "
                    f"Hour UTC: {info['hour_utc']} | DOW: {info['dow']}\n\n")
            if not signals:
                f.write("(no signals)\n")
            else:
                for i, s in enumerate(signals, 1):
                    f.write(f"\n{'='*80}\n")
                    f.write(f"[{i}] {s['symbol']} — "
                            f"Asset {s['classification']} | "
                            f"Trade {s.get('trade_class','?')} | "
                            f"Priority {s['priority']:.3f}\n")
                    f.write(f"{'='*80}\n")
                    for k in ["score","threshold","distance","adx","price","atr",
                              "sl","tp","risk_pct","reward_pct","activation_score",
                              "expected_bars","expected_PF","expected_WR"]:
                        f.write(f"  {k:22}: {s.get(k)}\n")
                    f.write(f"  {'eta':22}: {s['eta']}\n")
        paths.append(p)

    if config["alerts"].get("on_file_json"):
        p = os.path.join(BASE_DIR, config["alerts"]["on_file_json"])
        os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump({"generated_at": info["timestamp_utc"],
                       "info": info, "signals": signals, "idles": idles},
                      f, indent=2, default=str)
        paths.append(p)

    return paths

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    log("Self-test...", CYAN)
    np.random.seed(42)
    n = 500
    base = 100 + np.cumsum(np.random.randn(n) * 0.5)
    df = pd.DataFrame({
        "high": base + np.abs(np.random.randn(n)) * 0.3,
        "low":  base - np.abs(np.random.randn(n)) * 0.3,
        "close": base,
        "volume": np.abs(np.random.randn(n)) * 1000,
    })
    adx = compute_adx(df)
    assert 0 <= adx <= 100, f"ADX={adx}"
    log(f"ADX={adx:.2f}", GREEN)

    crit = {"quality_min":48,"n_trades_min":10,"pf_min":2.0,
            "concentration_max":0.70,"wfo_allowed":["LOW","MEDIUM","HIGH"]}
    atom = {"quality_index":56.5,
            "metrics":{"N":25,"PF":3.787,"Concentration":0.088},
            "robustness":{"wfo_consistency":"LOW"}}
    p, r = evaluate_reclassification(atom, crit)
    assert p, r
    log("ATOM reclassification PASS ✓", GREEN)

    doge = {"quality_index":44.6,
            "metrics":{"N":18,"PF":2.673,"Concentration":0.397},
            "robustness":{"wfo_consistency":"MEDIUM"}}
    p, r = evaluate_reclassification(doge, crit)
    assert not p
    log(f"DOGE reclassification FAIL ✓ ({r})", GREEN)

    xrp = {"quality_index":30.5,
           "metrics":{"N":34,"PF":1.327,"Concentration":0.126},
           "robustness":{"wfo_consistency":"MEDIUM"}}
    p, r = evaluate_reclassification(xrp, crit)
    assert not p
    log(f"XRP reclassification FAIL ✓ ({r})", GREEN)

    score_arr = np.array([80.0]*30 + [40.0]*5 + [25.0]*3)
    asset = {"filters":{"best_hours_utc":[],"best_dows":[]}}
    act = compute_activation_score(asset, score_arr, 20.0, 35.0)
    assert 0 <= act <= 1
    log(f"Activation: {act:.3f}", GREEN)

    eta = estimate_time_to_next(asset, score_arr, 20.0, 35.0)
    assert eta["eta_bars"] > 0
    log(f"ETA: {eta['eta_bars']} bars", GREEN)

    w = {"adx":0.25,"speed":0.20,"frequency":0.15,
         "activation":0.20,"precision":0.10,
         "quality":0.05,"predictability":0.05}
    sig = {"activation_score":0.8,"distance":-3}
    prio = compute_priority(atom, sig, 35.0, w)
    assert 0 <= prio <= 1
    log(f"Priority: {prio:.3f}", GREEN)

    tc, crits = classify_trade_quality(atom, sig, 35.0)
    log(f"Trade class: {tc} ({sum(1 for _,o in crits if o)}/6)", GREEN)

    log("✅ SELF-TEST PASSED", GREEN + BOLD)

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
DEFAULT_CONFIG = {
    "scanner": {"profile_path":"results/scanner_profile.json",
                "refresh_interval_minutes":15},
    "reclassification": {"enabled": True,
        "criteria":{"quality_min":48.0,"n_trades_min":10,"pf_min":2.0,
                    "concentration_max":0.70,
                    "wfo_allowed":["LOW","MEDIUM","HIGH"]}},
    "thresholds": {"score_threshold":25.0,
                   "allow_class":["A","B","B_PROVISIONAL"]},
    "focus_assets": [],
    "exclude_assets": [],
    "fetch": {"bars":500,"days":1,"offline":False},
    "adx": {"period":14,"regime_threshold":25.0},
    "filters": {"apply_hours_filter":True,"apply_dows_filter":True},
    "ranking": {"weights":{"adx":0.25,"speed":0.20,"frequency":0.15,
                           "activation":0.20,"precision":0.10,
                           "quality":0.05,"predictability":0.05}},
    "alerts": {"on_screen":True,
               "on_file_txt":"results/live_signals.txt",
               "on_file_json":"results/live_signals.json",
               "dedup_minutes":60},
}

def deep_merge(base, override):
    r = dict(base)
    for k, v in (override or {}).items():
        if k in r and isinstance(r[k], dict) and isinstance(v, dict):
            r[k] = deep_merge(r[k], v)
        else: r[k] = v
    return r

def load_config(path):
    if not os.path.exists(path):
        log(f"Config not found: {path}. Using defaults.", YELLOW)
        return DEFAULT_CONFIG
    with open(path, "r", encoding="utf-8") as f:
        return deep_merge(DEFAULT_CONFIG, yaml.safe_load(f) or {})

def load_profile(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="wagner_scanner_v2.yml")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--assets", type=str, default=None,
                    help="Comma-separated focus override (e.g. ATOM,BTC,GRT,LINK,SOL,UNI)")
    ap.add_argument("--exclude", type=str, default=None)
    args = ap.parse_args()

    if args.test:
        _self_test(); return

    config = load_config(args.config)

    if args.threshold is not None:
        config["thresholds"]["score_threshold"] = args.threshold
        log(f"Threshold override: {args.threshold}", CYAN)

    print()
    print("  ╔═══════════════════════════════════════════════════════════════╗")
    print("  ║  WAGNER SCANNER V2 — Live Detection with ADX & Reclassify   ║")
    print("  ╚═══════════════════════════════════════════════════════════════╝")

    profile_path = config["scanner"]["profile_path"]
    if not os.path.isabs(profile_path):
        profile_path = os.path.join(BASE_DIR, profile_path)

    try:
        profile = load_profile(profile_path)
    except Exception as e:
        log(f"Profile load error: {e}", RED); sys.exit(1)

    if config["reclassification"]["enabled"]:
        log("Applying reclassification criteria...", CYAN)
        recl = reclassify_profile(profile, config["reclassification"]["criteria"])
        log(f"→ {len(recl)} assets reclassified to B_PROVISIONAL", GREEN)
        if recl:
            log(f"  {', '.join(sorted(recl))}", GRAY)

    focus = None
    if args.assets:
        focus = [s.strip().upper() for s in args.assets.split(",") if s.strip()]
    elif config["focus_assets"]:
        focus = list(config["focus_assets"])

    exclude = None
    if args.exclude:
        exclude = [s.strip().upper() for s in args.exclude.split(",") if s.strip()]
    elif config["exclude_assets"]:
        exclude = list(config["exclude_assets"])

    if focus:
        log(f"Focus: {sorted(focus)}", CYAN)
    if exclude:
        log(f"Exclude: {sorted(exclude)}", CYAN)

    refresh = config["scanner"]["refresh_interval_minutes"]

    while True:
        try:
            signals, info, idles = scan_once(profile, config, focus, exclude)
            print_signals(signals, idles, info)
            paths = write_outputs(signals, idles, info, config)
            for p in paths:
                log(f"→ {p}", GRAY)
            if args.once: break
            log(f"Next scan in {refresh} min...", GRAY)
            time.sleep(refresh * 60)
        except KeyboardInterrupt:
            log("Interrupted.", YELLOW); break
        except Exception as e:
            log(f"Error: {e}", RED); traceback.print_exc()
            if args.once: sys.exit(1)
            time.sleep(refresh * 60)

if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: print("\nInterrupted.")
    except Exception: traceback.print_exc(); sys.exit(1)
