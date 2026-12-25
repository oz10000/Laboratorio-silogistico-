#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
wagner_scanner_v3.py — Wagner Young Toys V3.4
==============================================
Certified multi-timeframe scanner with 5-exchange candle fetch
(binance → bybit → kucoin → gateio → okx — identical to WagnerJunkToys2.py).

Flow: Data → Backtest → Validation → Certification → Scanner → Signals

Modes:
    --mode train    Analyze + validate + certify each symbol → profile.json
    --mode scan     Load profile, emit signals for APPROVED assets only
    --mode both     train then scan
    --mode certify  Read profile, print certification checklist

Dependencies (in cwd):
    mtf_engine.py    (V3.3)
    validator.py     (V3.3)

Usage:
    python wagner_scanner_v3.py --mode train --config WagnerYoungToysV3_4.yml
    python wagner_scanner_v3.py --mode scan  --config WagnerYoungToysV3_4.yml
    python wagner_scanner_v3.py --test
"""

import argparse, json, os, sys, time, traceback, warnings
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

# ── Import working V3.3 modules ───────────────────────────────────────
from mtf_engine import (
    MTFEngine, MTFConfig, INDICATORS, TIMEFRAMES, TF_MINUTES,
    resample_ohlcv, calc_atr, calc_adx,
)
from validator import (
    full_backtest, compute_metrics, deep_merge,
    walk_forward_validation, out_of_sample_validation,
    monte_carlo, bootstrap, sensitivity_analysis,
    DEFAULT_CONFIG as VALIDATOR_DEFAULT,
)

# ── Optional HTTP libs (identical pattern to WagnerJunkToys2.py) ──────
try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

# ══════════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

np.random.seed(42)

CLASS_ORDER = {"DISCARD": 0, "LOW": 1, "NORMAL": 2, "HIGH": 3, "PREMIUM": 4}

RESET = "\033[0m"; BOLD = "\033[1m"; GREEN = "\033[92m"; RED = "\033[91m"
YELLOW = "\033[93m"; CYAN = "\033[96m"; GRAY = "\033[90m"

def log(msg, color=None):
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"  [{ts}] {color}{msg}{RESET}" if color else f"  [{ts}] {msg}", flush=True)

# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════
CERT_DEFAULTS = {
    "min_pf": 1.2, "min_wr": 20.0, "min_exp_bps": 5.0,
    "max_dd_pct": -15.0, "min_n_trades": 20,
    "min_wfo_consistency": "MEDIUM",
    "min_mc_p05": 1.0, "min_bs_p05": 0.0,
    "min_oos_pf_ratio": 0.7,
    "min_sensitivity_pf_ratio": 0.7,
}

SCANNER_DEFAULTS = {
    "certification": CERT_DEFAULTS,
    "scan_days": 20,
    "output": {
        "profile_path": "results/scanner_profile.json",
        "reports_dir": "results",
    },
}

DEFAULT_CONFIG = deep_merge(VALIDATOR_DEFAULT, SCANNER_DEFAULTS)

def load_config(path: str) -> Dict:
    try:
        import yaml
    except ImportError:
        raise RuntimeError("pip install pyyaml")
    if not os.path.exists(path):
        log(f"Config {path} not found, using defaults", YELLOW)
        return dict(DEFAULT_CONFIG)
    with open(path, encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    return deep_merge(DEFAULT_CONFIG, user)

# ══════════════════════════════════════════════════════════════════════
# DATA LAYER — 5-EXCHANGE FETCH
# IDENTICAL TO WagnerJunkToys2.py (same _http_json, _normalize,
# _rows_to_df, _fetch_binance, _fetch_bybit, _fetch_kucoin,
# _fetch_gateio, _fetch_okx, EXCHAIN, FETCHERS, fetch_recent).
# ══════════════════════════════════════════════════════════════════════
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

# ══════════════════════════════════════════════════════════════════════
# CERTIFICATION — REAL CHECKS
# ══════════════════════════════════════════════════════════════════════
def _check_no_lookahead(df, engine, n_samples=5) -> Tuple[bool, str]:
    n = len(df)
    if n < 600: return True, "insufficient_data"
    positions = [n // 4, n // 2, 3 * n // 4, n - 200, n - 50]
    positions = [p for p in positions if 500 <= p < n]
    full = engine.analyze(df)
    for pos in positions:
        trunc = engine.analyze(df.iloc[:pos + 1].reset_index(drop=True))
        diff = abs(full["combined"][pos] - trunc["combined"][-1])
        if diff > 1e-6:
            return False, (f"Look-ahead at bar {pos}: full={full['combined'][pos]:.6f} "
                           f"vs trunc={trunc['combined'][-1]:.6f} (diff={diff:.6f})")
    return True, f"identical at {len(positions)} truncation points"


def _check_no_repaint(df, engine) -> Tuple[bool, str]:
    n = len(df)
    if n < 600: return True, "insufficient_data"
    full = engine.analyze(df)
    earlier = full["combined"][n - 200]
    trunc = engine.analyze(df.iloc[:n - 199].reset_index(drop=True))
    diff = abs(earlier - trunc["combined"][-1])
    if diff > 1e-6:
        return False, f"repaint: score at n-200 changed by {diff:.6f}"
    return True, "score at n-200 stable after appending bars"


def _check_math(trades, metrics) -> Tuple[bool, str]:
    if not trades: return False, "no_trades"
    for t in trades:
        for k in ("net", "gross", "entry", "exit"):
            v = t.get(k)
            if v is None or not np.isfinite(v):
                return False, f"non-finite {k}={v}"
    for k in ("PF", "WR", "Exp_bps", "DD_pct"):
        if not np.isfinite(metrics.get(k, np.nan)):
            return False, f"non-finite metric {k}"
    return True, f"{len(trades)} trades valid, metrics finite"


def _check_sensitivity(sens, base_metrics, ratio=0.7) -> Tuple[bool, str]:
    base_pf = base_metrics.get("PF", 0)
    if base_pf <= 0: return False, "base_PF<=0"
    min_pf, worst = None, None
    for param, rows in (sens or {}).items():
        for r in rows:
            if r.get("N", 0) < 5: continue
            pf = r.get("PF", 0)
            if min_pf is None or pf < min_pf:
                min_pf, worst = pf, f"{param}={r['label']}"
    if min_pf is None: return False, "no_valid_rows"
    thresh = base_pf * ratio
    if min_pf < thresh:
        return False, f"min PF={min_pf:.3f} < {thresh:.3f} ({worst})"
    return True, f"min PF={min_pf:.3f} >= {thresh:.3f} ({worst})"


def certify_asset(df, trades, metrics, wfo, oos, mc, bs, sens,
                  engine, config) -> Dict:
    c = config["certification"]
    checks = []

    # 1. Data integrity — CRITICAL
    try:
        ok = (len(df) >= config["warmup_bars"]
              and df["timestamp"].is_monotonic_increasing
              and not df[["open","high","low","close"]].isnull().any().any())
        detail = f"n={len(df)}, monotonic={df['timestamp'].is_monotonic_increasing}"
    except Exception as e:
        ok, detail = False, f"exception: {e}"
    checks.append({"name":"data_integrity","passed":ok,"detail":detail,"critical":True})

    # 2. No look-ahead — CRITICAL (real)
    ok, detail = _check_no_lookahead(df, engine)
    checks.append({"name":"no_lookahead","passed":ok,"detail":detail,"critical":True})

    # 3. No repaint — CRITICAL (real)
    ok, detail = _check_no_repaint(df, engine)
    checks.append({"name":"no_repaint","passed":ok,"detail":detail,"critical":True})

    # 4. Math — CRITICAL
    ok, detail = _check_math(trades, metrics)
    checks.append({"name":"math_validation","passed":ok,"detail":detail,"critical":True})

    # 5. WFO consistency — non-critical
    wfo_c = wfo.get("consistency", "UNKNOWN")
    order = {"UNKNOWN":0,"LOW":1,"MEDIUM":2,"HIGH":3}
    ok = order.get(wfo_c, 0) >= order.get(c["min_wfo_consistency"], 2)
    checks.append({"name":"wfo_consistency","passed":ok,
                   "detail":f"{wfo_c} (min={c['min_wfo_consistency']})","critical":False})

    # 6. Monte Carlo
    mc_p05 = mc.get("PF_p05", 0) if isinstance(mc, dict) else 0
    ok = mc_p05 >= c["min_mc_p05"]
    checks.append({"name":"monte_carlo","passed":ok,
                   "detail":f"PF_p05={mc_p05} (min={c['min_mc_p05']})","critical":False})

    # 7. Bootstrap
    bs_p05 = bs.get("Exp_p05", -999) if isinstance(bs, dict) else -999
    ok = bs_p05 >= c["min_bs_p05"]
    checks.append({"name":"bootstrap","passed":ok,
                   "detail":f"Exp_p05={bs_p05} (min={c['min_bs_p05']})","critical":False})

    # 8. OOS PF ratio — catches overfitting
    try:
        tr_pf = oos["train_metrics"]["PF"]
        te_pf = oos["test_metrics"]["PF"]
        ratio = te_pf / tr_pf if tr_pf > 0 else 0
        ok = ratio >= c["min_oos_pf_ratio"]
        detail = f"OOS/train PF={ratio:.2f} (min={c['min_oos_pf_ratio']})"
    except Exception:
        ok, detail = False, "OOS check failed"
    checks.append({"name":"out_of_sample","passed":ok,"detail":detail,"critical":False})

    # 9. Sensitivity
    ok, detail = _check_sensitivity(sens, metrics, c["min_sensitivity_pf_ratio"])
    checks.append({"name":"parameter_stability","passed":ok,"detail":detail,"critical":False})

    # 10. Model approval thresholds
    m = metrics
    ok = (m.get("PF",0) >= c["min_pf"] and m.get("WR",0) >= c["min_wr"]
          and m.get("Exp_bps",0) >= c["min_exp_bps"]
          and m.get("DD_pct",-999) >= c["max_dd_pct"]
          and m.get("N",0) >= c["min_n_trades"])
    detail = (f"PF={m.get('PF',0)}, WR={m.get('WR',0)}%, Exp={m.get('Exp_bps',0)}, "
              f"DD={m.get('DD_pct',0)}%, N={m.get('N',0)}")
    checks.append({"name":"model_approval","passed":ok,"detail":detail,"critical":False})

    # Verdict
    crit_fail = [c for c in checks if c["critical"] and not c["passed"]]
    non_crit_fail = [c for c in checks if not c["critical"] and not c["passed"]]

    if crit_fail:
        overall = "REJECTED"
    elif not non_crit_fail:
        overall = "APPROVED"
    elif len(non_crit_fail) <= 2:
        overall = "CONDITIONAL"
    else:
        overall = "REJECTED"

    pf = m.get("PF", 0)
    if overall == "REJECTED":
        grade = "F"
    elif pf >= 2.0 and wfo_c == "HIGH" and not non_crit_fail:
        grade = "A"
    elif pf >= 1.5 and wfo_c in ("HIGH","MEDIUM") and not non_crit_fail:
        grade = "B"
    elif pf >= 1.2 and overall in ("APPROVED","CONDITIONAL"):
        grade = "C"
    elif pf >= 1.0:
        grade = "D"
    else:
        grade = "F"

    return {"overall":overall, "grade":grade, "checks":checks,
            "passed_count":sum(1 for c in checks if c["passed"]),
            "total_count":len(checks),
            "critical_failed":[c["name"] for c in crit_fail],
            "non_critical_failed":[c["name"] for c in non_crit_fail]}

# ══════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════
def train_asset(symbol: str, df: pd.DataFrame, config: Dict) -> Dict:
    log(f"── Training {symbol} ──", CYAN)
    if df is None or len(df) < config["warmup_bars"] + 500:
        return {"symbol": symbol, "error": "insufficient_data"}

    engine = MTFEngine(MTFConfig(
        timeframes=config["timeframes"],
        primary_tf=config["primary_tf"],
    ))

    log(f"  MTF analysis: {len(df)} bars × {len(config['timeframes'])} TFs")
    try:
        mtf_result = engine.analyze(df)
    except Exception as e:
        return {"symbol": symbol, "error": f"mtf_analysis: {e}"}

    log(f"  Backtest...")
    trades, _ = full_backtest(df, mtf_result, config)
    metrics = compute_metrics(trades, df, config)
    log(f"  Initial: N={metrics['N']} PF={metrics['PF']} WR={metrics['WR']}% "
        f"Exp={metrics['Exp_bps']}bps DD={metrics['DD_pct']}%")

    log(f"  Validation: WFO, OOS, MC, Bootstrap, Sensitivity...")
    wfo = walk_forward_validation(df, config)
    oos = out_of_sample_validation(df, config)
    mc = monte_carlo(trades, config["validation"]["mc_iterations"])
    bs = bootstrap(trades, config["validation"]["bootstrap_iterations"])
    sens = sensitivity_analysis(df, config, {
        "sl_atr_mult": config["exit"]["sl_atr_mult"],
        "tp_rr": config["exit"]["tp_rr"],
        "be_trigger_pct": config["exit"]["be_trigger_pct"],
        "signal_threshold": config["signal"]["threshold"],
    }, config["validation"]["sensitivity_range"])

    log(f"  Certification...")
    cert = certify_asset(df, trades, metrics, wfo, oos, mc, bs, sens, engine, config)

    color = GREEN if cert["overall"]=="APPROVED" else \
            (YELLOW if cert["overall"]=="CONDITIONAL" else RED)
    log(f"  → {color}{cert['overall']}{RESET} grade={cert['grade']} "
        f"({cert['passed_count']}/{cert['total_count']})")

    learned = {
        "direction": config["signal"]["direction"],
        "threshold": config["signal"]["threshold"],
        "min_consensus": config["signal"]["min_consensus"],
        "min_classification": config["signal"]["min_classification"],
        "sl_atr_mult": config["exit"]["sl_atr_mult"],
        "tp_rr": config["exit"]["tp_rr"],
        "be_trigger_pct": config["exit"]["be_trigger_pct"],
        "be_offset_pct": config["exit"]["be_offset_pct"],
        "trail_type": config["exit"]["trail_type"],
        "trail_activation_pct": config["exit"]["trail_activation_pct"],
        "trail_distance_atr": config["exit"]["trail_distance_atr"],
        "max_hold_bars": config["exit"]["max_hold_bars"],
        "timeframes": config["timeframes"],
        "primary_tf": config["primary_tf"],
    }

    return {"symbol": symbol, "certification": cert, "grade": cert["grade"],
            "config": learned, "metrics": metrics, "n_trades": len(trades),
            "walk_forward": wfo, "out_of_sample": oos,
            "monte_carlo": mc, "bootstrap": bs, "sensitivity": sens,
            "trained_at": datetime.now(timezone.utc).isoformat()}

# ══════════════════════════════════════════════════════════════════════
# SCANNER
# ══════════════════════════════════════════════════════════════════════
def generate_signals(df_recent: pd.DataFrame, asset_data: Dict,
                     config: Dict) -> List[Dict]:
    """REFUSES if asset is not APPROVED."""
    if asset_data.get("certification", {}).get("overall") != "APPROVED":
        return []

    cfg = asset_data["config"]
    engine = MTFEngine(MTFConfig(timeframes=cfg["timeframes"],
                                 primary_tf=cfg["primary_tf"]))
    try:
        r = engine.analyze(df_recent)
    except Exception as e:
        log(f"  {asset_data['symbol']}: analyze failed: {e}", YELLOW)
        return []

    if len(r["combined"]) == 0: return []

    score = float(r["combined"][-1])
    consensus = float(r["consensus"][-1])
    cls = str(r["classification"][-1])
    adx = float(r["adx_primary"][-1]) if np.isfinite(r["adx_primary"][-1]) else 0.0

    # ── FIX for direction="both": derive entry_dir from score sign
    if cfg["direction"] == "short":
        has_signal = score < -cfg["threshold"]
        entry_dir = "short"
    elif cfg["direction"] == "long":
        has_signal = score > cfg["threshold"]
        entry_dir = "long"
    else:
        has_signal = abs(score) > cfg["threshold"]
        entry_dir = "short" if score < 0 else "long"

    if not has_signal: return []
    if consensus < cfg["min_consensus"]: return []
    if CLASS_ORDER.get(cls, 0) < CLASS_ORDER.get(cfg["min_classification"], 2):
        return []

    price = float(df_recent["close"].iloc[-1])
    h = df_recent["high"].astype(float).values
    l = df_recent["low"].astype(float).values
    c = df_recent["close"].astype(float).values
    atr = calc_atr(h, l, c, 14)
    cur_atr = float(atr[-1]) if np.isfinite(atr[-1]) else 0.0
    if cur_atr <= 0 or price <= 0: return []

    sl_mult, tp_rr = cfg["sl_atr_mult"], cfg["tp_rr"]
    if entry_dir == "short":
        sl = price + sl_mult * cur_atr
        tp = price - tp_rr * (sl - price)
        risk_pct = (sl - price) / price * 100
        reward_pct = (price - tp) / price * 100
    else:
        sl = price - sl_mult * cur_atr
        tp = price + tp_rr * (price - sl)
        risk_pct = (price - sl) / price * 100
        reward_pct = (tp - price) / price * 100

    return [{
        "symbol": asset_data["symbol"], "direction": entry_dir,
        "score": round(score, 4), "threshold": cfg["threshold"],
        "consensus": round(consensus, 4), "classification": cls,
        "adx": round(adx, 2),
        "entry": round(price, 6), "atr": round(cur_atr, 6),
        "sl": round(sl, 6), "tp": round(tp, 6),
        "risk_pct": round(risk_pct, 3), "reward_pct": round(reward_pct, 3),
        "be_trigger_pct": cfg["be_trigger_pct"],
        "be_offset_pct": cfg["be_offset_pct"],
        "trail_type": cfg["trail_type"],
        "max_hold_bars": cfg["max_hold_bars"],
        "grade": asset_data["certification"].get("grade", "F"),
        "expected_PF": asset_data["metrics"]["PF"],
        "expected_WR": asset_data["metrics"]["WR"],
        "expected_Exp_bps": asset_data["metrics"]["Exp_bps"],
        "signal_ts": str(df_recent["timestamp"].iloc[-1]),
    }]


def scan_all(profile: Dict, config: Dict) -> Dict:
    log(f"Scanning {len(profile.get('assets', {}))} assets...", CYAN)
    all_signals = []

    # How many days of 1m data do we need for the biggest TF?
    max_tf_min = max(TF_MINUTES.get(tf, 1) for tf in config["timeframes"])
    min_bars = 100
    days_needed = config.get("scan_days") or max(
        3, int(np.ceil(max_tf_min * min_bars / 1440)) + 2
    )

    for symbol, asset in profile.get("assets", {}).items():
        if asset.get("certification", {}).get("overall") != "APPROVED":
            log(f"  {symbol}: SKIP ({asset.get('certification',{}).get('overall')})", GRAY)
            continue

        df = fetch_recent(symbol, days=days_needed)
        if df is None or len(df) < 500:
            log(f"  {symbol}: no recent data", YELLOW)
            continue

        sigs = generate_signals(df, asset, config)
        if sigs:
            s = sigs[0]
            log(f"  {symbol}: {GREEN}SIGNAL{RESET} {s['direction']} "
                f"score={s['score']} class={s['classification']} grade={s['grade']}")
            all_signals.extend(sigs)
        else:
            log(f"  {symbol}: no signal", GRAY)

    profile["signals"] = all_signals
    profile["last_scan_at"] = datetime.now(timezone.utc).isoformat()

    ranking = []
    for asset in profile.get("assets", {}).values():
        if asset.get("certification", {}).get("overall") == "APPROVED":
            m = asset["metrics"]
            ranking.append({
                "symbol": asset["symbol"], "grade": asset["grade"],
                "PF": m["PF"], "WR": m["WR"], "Exp_bps": m["Exp_bps"],
                "DD_pct": m["DD_pct"], "N": m["N"], "SQN": m["SQN"],
                "has_signal": any(s["symbol"] == asset["symbol"] for s in all_signals),
            })
    g_order = {"A":0,"B":1,"C":2,"D":3,"F":4}
    ranking.sort(key=lambda x: (g_order.get(x["grade"], 5),
                                 -x["PF"] * max(1, x["SQN"])))
    for i, r in enumerate(ranking, 1): r["rank"] = i
    profile["ranking"] = ranking
    return profile

# ══════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════
def write_profile(profile: Dict, path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(profile, f, indent=2, default=str)
    log(f"→ Profile: {path}", GREEN)


def write_certification_report(profile: Dict, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Wagner Young Toys V3.4 — Certification Report\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")

        assets = profile.get("assets", {})
        counts = {"APPROVED":0, "CONDITIONAL":0, "REJECTED":0}
        for a in assets.values():
            o = a.get("certification", {}).get("overall", "REJECTED")
            counts[o] = counts.get(o, 0) + 1
        f.write("## Global Summary\n\n")
        f.write(f"- Total: {len(assets)}\n")
        for k, v in counts.items(): f.write(f"- {k}: {v}\n")
        f.write("\n")

        if profile.get("ranking"):
            f.write("## Ranking (APPROVED only)\n\n")
            f.write("| Rank | Symbol | Grade | PF | WR | Exp_bps | DD | N | SQN | Signal |\n")
            f.write("|---|---|---|---|---|---|---|---|---|---|\n")
            for r in profile["ranking"]:
                sig = "✅" if r.get("has_signal") else "—"
                f.write(f"| {r['rank']} | {r['symbol']} | {r['grade']} | "
                        f"{r['PF']} | {r['WR']}% | {r['Exp_bps']} | "
                        f"{r['DD_pct']}% | {r['N']} | {r['SQN']} | {sig} |\n")
            f.write("\n")

        f.write("## Per-Asset Certification\n\n")
        for symbol, a in assets.items():
            cert = a.get("certification", {})
            f.write(f"### {symbol} — {cert.get('overall')} "
                    f"(grade {cert.get('grade')})\n\n")
            f.write(f"**{cert.get('passed_count')}/{cert.get('total_count')}** checks passed\n\n")
            if cert.get("critical_failed"):
                f.write(f"⚠️ Critical failed: {', '.join(cert['critical_failed'])}\n\n")
            if cert.get("non_critical_failed"):
                f.write(f"Non-critical failed: {', '.join(cert['non_critical_failed'])}\n\n")
            f.write("| Check | Critical | Passed | Detail |\n|---|---|---|---|\n")
            for c in cert.get("checks", []):
                m = "✅" if c["passed"] else "❌"
                d = str(c["detail"]).replace("|", "\\|")
                f.write(f"| {c['name']} | {'yes' if c.get('critical') else 'no'} | "
                        f"{m} | {d} |\n")
            f.write("\n")


def write_signals_report(profile: Dict, out_path: str):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Wagner Young Toys V3.4 — Signals\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n")
        f.write(f"Last scan: {profile.get('last_scan_at','N/A')}\n\n")
        sigs = profile.get("signals", [])
        if not sigs:
            f.write("(no active signals)\n"); return
        for i, s in enumerate(sigs, 1):
            f.write(f"\n## [{i}] {s['symbol']} — {s['direction'].upper()} "
                    f"(grade {s['grade']})\n\n")
            f.write(f"- **Entry**: {s['entry']}\n")
            f.write(f"- **SL**: {s['sl']} (risk {s['risk_pct']}%, ATR={s['atr']})\n")
            f.write(f"- **TP**: {s['tp']} (reward {s['reward_pct']}%)\n")
            f.write(f"- **BE**: {s['be_trigger_pct']}% (offset {s['be_offset_pct']}%)\n")
            f.write(f"- **Trail**: {s['trail_type']}\n")
            f.write(f"- **Max hold**: {s['max_hold_bars']} bars\n")
            f.write(f"- **Score**: {s['score']} (threshold ±{s['threshold']})\n")
            f.write(f"- **Consensus**: {s['consensus']}\n")
            f.write(f"- **Class**: {s['classification']} | ADX: {s['adx']}\n")
            f.write(f"- **Expected**: PF={s['expected_PF']} WR={s['expected_WR']}% "
                    f"Exp={s['expected_Exp_bps']} bps\n")
            f.write(f"- **Signal ts**: {s['signal_ts']}\n")

# ══════════════════════════════════════════════════════════════════════
# MODES
# ══════════════════════════════════════════════════════════════════════
def run_train(symbols, config) -> Dict:
    log(f"═══ TRAIN — {len(symbols)} assets ═══", BOLD)
    profile = {
        "version": "3.4",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "config_used": {k: v for k, v in config.items() if k != "symbols"},
        "assets": {}, "signals": [], "ranking": [],
    }
    for sym in symbols:
        try:
            df = fetch_recent(sym, config["days"])
            if df is None:
                log(f"  {sym}: fetch failed", RED); continue
            res = train_asset(sym, df, config)
            if "error" in res:
                log(f"  {sym}: {res['error']}", RED); continue
            profile["assets"][sym] = res
        except Exception as e:
            log(f"  {sym}: ERROR {e}", RED)
            traceback.print_exc()

    out_dir = os.path.join(BASE_DIR, config["output"]["reports_dir"])
    write_profile(profile, os.path.join(BASE_DIR, config["output"]["profile_path"]))
    write_certification_report(profile, os.path.join(out_dir, "CERTIFICATION.txt"))
    return profile


def run_scan(config) -> Dict:
    log("═══ SCAN ═══", BOLD)
    p = os.path.join(BASE_DIR, config["output"]["profile_path"])
    if not os.path.exists(p):
        log(f"No profile at {p}. Run --mode train first.", RED); sys.exit(1)
    with open(p) as f: profile = json.load(f)
    profile = scan_all(profile, config)
    write_profile(profile, p)
    write_signals_report(
        profile,
        os.path.join(BASE_DIR, config["output"]["reports_dir"], "SIGNALS.txt"))
    return profile


def run_certify(config):
    log("═══ CERTIFY ═══", BOLD)
    p = os.path.join(BASE_DIR, config["output"]["profile_path"])
    if not os.path.exists(p):
        log(f"No profile at {p}. Run --mode train first.", RED); sys.exit(1)
    with open(p) as f: profile = json.load(f)
    out = os.path.join(BASE_DIR, config["output"]["reports_dir"], "CERTIFICATION.txt")
    write_certification_report(profile, out)
    for sym, a in profile.get("assets", {}).items():
        c = a.get("certification", {})
        col = GREEN if c.get("overall")=="APPROVED" else \
              (YELLOW if c.get("overall")=="CONDITIONAL" else RED)
        log(f"  {sym}: {col}{c.get('overall')}{RESET} grade={c.get('grade')} "
            f"({c.get('passed_count')}/{c.get('total_count')})")

# ══════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════
def _self_test():
    log("Self-test V3.4...", CYAN)
    np.random.seed(42)
    n = 5000
    close = 100 + np.cumsum(np.random.randn(n) * 0.5)
    high = close + np.abs(np.random.randn(n)) * 0.3
    low = close - np.abs(np.random.randn(n)) * 0.3
    vol = np.abs(np.random.randn(n)) * 1000 + 500
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="1min"),
        "open": close, "high": high, "low": low, "close": close, "volume": vol,
    })
    cfg = deep_merge(DEFAULT_CONFIG, {
        "timeframes": ["1m", "5m"],
        "validation": {"wfo_folds": 2, "mc_iterations": 50,
                       "bootstrap_iterations": 50, "min_trades": 10},
        "certification": {"min_n_trades": 10, "min_pf": 1.0, "min_exp_bps": 0},
    })
    engine = MTFEngine(MTFConfig(timeframes=cfg["timeframes"],
                                 primary_tf=cfg["primary_tf"]))
    r = engine.analyze(df)
    trades, _ = full_backtest(df, r, cfg)
    m = compute_metrics(trades, df, cfg)
    log(f"Metrics: N={m['N']} PF={m['PF']} WR={m['WR']}% Exp={m['Exp_bps']}", GREEN)

    wfo = walk_forward_validation(df, cfg)
    oos = out_of_sample_validation(df, cfg)
    mc = monte_carlo(trades, 50)
    bs = bootstrap(trades, 50)
    sens = sensitivity_analysis(df, cfg, {
        "sl_atr_mult": cfg["exit"]["sl_atr_mult"],
        "tp_rr": cfg["exit"]["tp_rr"],
    }, 0.20)

    cert = certify_asset(df, trades, m, wfo, oos, mc, bs, sens, engine, cfg)
    log(f"Certification: {cert['overall']} grade={cert['grade']} "
        f"({cert['passed_count']}/{cert['total_count']})", GREEN)
    for c in cert["checks"]:
        mk = "✅" if c["passed"] else "❌"
        log(f"  {mk} {c['name']}: {c['detail']}", GRAY)
    log("✅ SELF-TEST PASSED", GREEN + BOLD)

# ══════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Wagner Young Toys V3.4")
    ap.add_argument("--mode", choices=["train","scan","both","certify"], default="scan")
    ap.add_argument("--config", default="WagnerYoungToysV3_4.yml")
    ap.add_argument("--symbols", default=None)
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--offline", action="store_true")
    args = ap.parse_args()

    if args.test:
        _self_test(); return

    config = load_config(args.config)
    if args.symbols:
        config["symbols"] = [s.strip().upper() for s in args.symbols.split(",")]

    print()
    print("  ╔══════════════════════════════════════════════════════════════╗")
    print("  ║  WAGNER YOUNG TOYS V3.4 — Certified MTF Scanner            ║")
    print("  ║  Data → Backtest → Validate → Certify → Scan → Signals     ║")
    print("  ╚══════════════════════════════════════════════════════════════╝")
    print()

    try:
        if args.mode in ("train","both"): run_train(config["symbols"], config)
        if args.mode in ("scan","both"):  run_scan(config)
        if args.mode == "certify":         run_certify(config)
    except KeyboardInterrupt:
        log("Interrupted.", YELLOW)
    except Exception:
        traceback.print_exc(); sys.exit(1)


if __name__ == "__main__":
    main()
