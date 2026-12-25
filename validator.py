#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
validator.py — Validation & Backtesting Engine
===============================================
Motor completo de validación con todos los tests estadísticos y reportes.

Contenido:
  · Backtester completo (con SL/TP/BE/trail/max_hold correctos)
  · Métricas completas: PF, WR, Exp, Sharpe, Sortino, Calmar, DD, CAGR,
    Recovery, SQN, IC, MFE, MAE
  · Walk Forward con N folds y embargo
  · Out-of-Sample split (train/test)
  · Monte Carlo (shuffle trades)
  · Bootstrap (resample trades)
  · Sensitivity analysis (parámetros ±%)
  · Parameter stability
  · Equity curve analysis (DD duration, recovery time, consecutive losses)
  · Trade distribution (histogram, percentiles)
  · MFE/MAE analysis
  · Classification (PREMIUM/HIGH/NORMAL/LOW/DISCARD)
  · Reporte completo con tablas comparativas

Uso:
    python validator.py --config WagnerYoungToysV3_3.yml
    python validator.py --test
"""

import argparse
import json
import os
import sys
import traceback
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mtf_engine import (
    MTFEngine, MTFConfig, TIMEFRAMES, TF_MINUTES,
    resample_ohlcv, calc_atr, calc_adx, INDICATORS,
)
from optimizer import (
    Optimizer, OptimizationConfig, quick_backtest, INDICATOR_PARAM_GRIDS,
)

# ══════════════════════════════════════════════════════════════════════════
# DATA LAYER
# ══════════════════════════════════════════════════════════════════════════
def fetch_ohlcv(symbol: str, days: int, offline: bool = False) -> Optional[pd.DataFrame]:
    """Fetch OHLCV from exchanges. Same logic as V3.2/V3."""
    try:
        from WagnerJunkToys2 import fetch_recent
        return fetch_recent(symbol, days, offline=offline)
    except ImportError:
        raise RuntimeError("WagnerJunkToys2.py must be present for data fetch")


# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
DEFAULT_CONFIG = {
    "symbols": ["BTC", "ETH", "SOL", "ATOM", "GRT", "LINK", "UNI", "DOGE", "XRP"],
    "days": 60,
    "warmup_bars": 500,
    "timeframes": ["1m", "5m", "15m", "1h"],
    "primary_tf": "1m",

    "signal": {
        "direction": "short",
        "threshold": 0.35,           # |combined| >= 0.35 to fire
        "min_consensus": 0.5,        # consensus >= 0.5 required
        "min_classification": "NORMAL",  # NORMAL / HIGH / PREMIUM
    },

    "costs_bps": 7.0,                # total (commission + slippage + spread)

    "exit": {
        "sl_atr_mult": 3.0,          # MINIMUM 2.0 (fixes V3.2 bug)
        "tp_rr": 2.0,                # risk:reward 1:2
        "be_trigger_pct": 1.0,       # BE active at +1%
        "be_offset_pct": 0.0,        # BE at entry
        "trail_type": "none",        # none / immediate / activation
        "trail_activation_pct": 1.0,
        "trail_distance_atr": 1.0,
        "max_hold_bars": 1440,       # 24h max
    },

    "filters": {
        "sessions": ["ALL"],         # ALL / Asia / EU / USA
        "days": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
    },

    "validation": {
        "wfo_folds": 4,
        "oos_split": 0.7,
        "mc_iterations": 500,
        "bootstrap_iterations": 500,
        "sensitivity_range": 0.20,
        "min_trades": 20,
    },

    "output": {
        "dir": "results",
        "save_reports": True,
    },
}


def deep_merge(base: Dict, override: Dict) -> Dict:
    """Recursive dict merge."""
    result = dict(base)
    for k, v in (override or {}).items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def load_config(path: str) -> Dict:
    """Load YAML config, merged with defaults."""
    try:
        import yaml
    except ImportError:
        raise RuntimeError("PyYAML required: pip install pyyaml")
    if not os.path.exists(path):
        return dict(DEFAULT_CONFIG)
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    return deep_merge(DEFAULT_CONFIG, user)


# ══════════════════════════════════════════════════════════════════════════
# FULL BACKTESTER
# ══════════════════════════════════════════════════════════════════════════
def full_backtest(df: pd.DataFrame, mtf_result: Dict, cfg: Dict) -> Tuple[List[Dict], pd.DataFrame]:
    """
    Full backtest with SL, TP, BE, trailing, max_hold.
    Uses MTF combined scores and classifications.
    Filters signals by classification and consensus.
    """
    signal_cfg = cfg["signal"]
    exit_cfg = cfg["exit"]
    filters_cfg = cfg.get("filters", {})

    direction = signal_cfg.get("direction", "short")
    threshold = signal_cfg.get("threshold", 0.35)
    min_consensus = signal_cfg.get("min_consensus", 0.5)
    min_class = signal_cfg.get("min_classification", "NORMAL")
    class_order = {"DISCARD": 0, "LOW": 1, "NORMAL": 2, "HIGH": 3, "PREMIUM": 4}
    min_class_ord = class_order.get(min_class, 2)

    sl_mult = exit_cfg.get("sl_atr_mult", 3.0)
    tp_rr = exit_cfg.get("tp_rr", 2.0)
    be_trigger = exit_cfg.get("be_trigger_pct", 1.0)
    be_offset = exit_cfg.get("be_offset_pct", 0.0)
    trail_type = exit_cfg.get("trail_type", "none")
    trail_activation = exit_cfg.get("trail_activation_pct", 1.0)
    trail_dist = exit_cfg.get("trail_distance_atr", 1.0)
    max_hold = exit_cfg.get("max_hold_bars", 1440)
    costs = cfg.get("costs_bps", 7.0) / 10000.0

    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values
    ts = pd.to_datetime(df["timestamp"]).values

    scores = mtf_result["combined"]
    consensus = mtf_result["consensus"]
    classification = mtf_result["classification"]
    adx = mtf_result["adx_primary"]

    atr = calc_atr(high, low, close, 14)
    atr = np.nan_to_num(atr, nan=0.0)

    # Session filter helper
    def session_of_hour(h):
        if 0 <= h < 8: return "Asia"
        if 8 <= h < 16: return "EU"
        return "USA"

    sessions_allowed = filters_cfg.get("sessions", ["ALL"])
    days_allowed = filters_cfg.get("days",
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    n = len(close)
    trades = []
    i = 0
    while i < n:
        # Signal conditions
        if direction == "short":
            has_signal = scores[i] < -threshold
        elif direction == "long":
            has_signal = scores[i] > threshold
        else:  # both
            has_signal = abs(scores[i]) > threshold

        if not has_signal:
            i += 1
            continue
        if consensus[i] < min_consensus:
            i += 1
            continue
        if class_order.get(classification[i], 0) < min_class_ord:
            i += 1
            continue
        if atr[i] <= 0:
            i += 1
            continue

        # Session/day filter
        try:
            hour = pd.Timestamp(ts[i]).hour
            dow = day_names[pd.Timestamp(ts[i]).weekday()]
            if "ALL" not in sessions_allowed:
                if session_of_hour(hour) not in sessions_allowed:
                    i += 1
                    continue
            if dow not in days_allowed:
                i += 1
                continue
        except Exception:
            pass

        # Determine direction
        if direction == "both":
            entry_dir = "short" if scores[i] < 0 else "long"
        else:
            entry_dir = direction

        entry = close[i]
        a = atr[i]

        if entry_dir == "short":
            sl = entry + sl_mult * a
            risk = sl - entry
            tp = entry - tp_rr * risk
        else:
            sl = entry - sl_mult * a
            risk = entry - sl
            tp = entry + tp_rr * risk

        if risk <= 0:
            i += 1
            continue

        be_active = False
        trail_active = False
        if entry_dir == "short":
            be_price = entry * (1.0 + be_offset / 100.0)
        else:
            be_price = entry * (1.0 - be_offset / 100.0)

        mfe = 0.0
        mae = 0.0
        exit_idx = None
        exit_price = None
        exit_reason = None
        time_to_tp = -1
        time_to_sl = -1
        time_to_be = -1
        time_to_trail = -1
        time_to_mfe = -1
        time_to_mae = -1

        for j in range(i + 1, min(i + max_hold + 1, n)):
            hj, lj = high[j], low[j]

            # SL first (conservative)
            if entry_dir == "short":
                if hj >= sl:
                    exit_idx, exit_price, exit_reason = j, sl, "SL"
                    time_to_sl = j - i
                    break
                if lj <= tp:
                    exit_idx, exit_price, exit_reason = j, tp, "TP"
                    time_to_tp = j - i
                    break
                gain = entry - lj
                loss = hj - entry
            else:
                if lj <= sl:
                    exit_idx, exit_price, exit_reason = j, sl, "SL"
                    time_to_sl = j - i
                    break
                if hj >= tp:
                    exit_idx, exit_price, exit_reason = j, tp, "TP"
                    time_to_tp = j - i
                    break
                gain = hj - entry
                loss = entry - lj

            if gain > mfe:
                mfe = gain
                time_to_mfe = j - i
            if loss > mae:
                mae = loss
                time_to_mae = j - i

            profit_pct = (gain / entry * 100.0) if entry > 0 else 0.0

            # BE activation
            if not be_active and be_trigger > 0 and profit_pct >= be_trigger:
                be_active = True
                time_to_be = j - i
                if entry_dir == "short":
                    if be_price < sl: sl = be_price
                else:
                    if be_price > sl: sl = be_price

            # Trailing
            if trail_type == "immediate":
                if entry_dir == "short":
                    new_sl = lj + trail_dist * atr[j]
                    if new_sl < sl: sl = new_sl
                else:
                    new_sl = hj - trail_dist * atr[j]
                    if new_sl > sl: sl = new_sl
            elif trail_type == "activation":
                if not trail_active and profit_pct >= trail_activation:
                    trail_active = True
                    time_to_trail = j - i
                if trail_active:
                    if entry_dir == "short":
                        new_sl = lj + trail_dist * atr[j]
                        if new_sl < sl: sl = new_sl
                    else:
                        new_sl = hj - trail_dist * atr[j]
                        if new_sl > sl: sl = new_sl

        if exit_idx is None:
            exit_idx = min(i + max_hold, n - 1)
            exit_price = close[exit_idx]
            exit_reason = "MAX_HOLD"

        bars = exit_idx - i
        if entry_dir == "short":
            gross = (entry - exit_price) / entry
        else:
            gross = (exit_price - entry) / entry
        net = gross - costs

        trades.append({
            "entry_idx": i, "exit_idx": exit_idx, "bars": bars,
            "entry_ts": ts[i], "exit_ts": ts[exit_idx],
            "entry_dir": entry_dir,
            "entry": float(entry), "exit": float(exit_price),
            "sl_at_entry": float(sl), "tp_at_entry": float(tp),
            "gross": float(gross), "net": float(net),
            "win": net > 0, "reason": exit_reason,
            "mfe": float(mfe), "mae": float(mae),
            "time_to_tp": time_to_tp, "time_to_sl": time_to_sl,
            "time_to_be": time_to_be, "time_to_trail": time_to_trail,
            "time_to_mfe": time_to_mfe, "time_to_mae": time_to_mae,
            "score_at_entry": float(scores[i]),
            "consensus_at_entry": float(consensus[i]),
            "classification_at_entry": classification[i],
            "adx_at_entry": float(adx[i]) if np.isfinite(adx[i]) else 0.0,
        })
        i = exit_idx + 1

    trades_df = pd.DataFrame(trades) if trades else pd.DataFrame()
    return trades, trades_df


# ══════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════
def compute_metrics(trades: List[Dict], df: pd.DataFrame,
                    cfg: Dict) -> Dict:
    """Complete metric suite from trade list."""
    if not trades:
        return {
            "N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
            "Sharpe": 0.0, "Sortino": 0.0, "Calmar": 0.0,
            "DD_pct": 0.0, "CAGR_pct": 0.0, "Recovery": 0.0,
            "SQN": 0.0, "IC": 0.0, "Profit_net_pct": 0.0,
            "AvgBars": 0.0, "MaxBars": 0, "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0,
            "MFE_pct": 0.0, "MAE_pct": 0.0, "Ulcer": 0.0,
        }

    nets = np.array([t["net"] for t in trades])
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    n = len(nets)

    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = (gp / gl) if gl > 0 else (999.0 if gp > 0 else 0.0)
    exp_bps = float(nets.mean() * 10000)

    eq = np.cumprod(1 + nets)
    peak = np.maximum.accumulate(eq)
    dd_series = eq / peak - 1
    dd_pct = float(dd_series.min() * 100) if len(eq) else 0.0

    # Time span
    try:
        t0 = pd.Timestamp(trades[0]["entry_ts"])
        t1 = pd.Timestamp(trades[-1]["exit_ts"])
        years = max((t1 - t0).total_seconds() / (365.25 * 86400), 1e-6)
        profit_net = float(eq[-1] - 1) if len(eq) else 0.0
        cagr = (1 + profit_net) ** (1 / years) - 1 if profit_net > -1 else -1.0
        cagr_pct = float(cagr * 100)
    except Exception:
        profit_net = float(eq[-1] - 1) if len(eq) else 0.0
        cagr_pct = 0.0

    # Sharpe / Sortino (per-trade, annualized)
    if n >= 2:
        rets = nets
        ann_factor = np.sqrt(252 * 24 * 60 / max(
            np.mean([t["bars"] for t in trades]), 1))
        sharpe = float(rets.mean() / (rets.std() + 1e-9)) * ann_factor
        downside = rets[rets < 0]
        dstd = float(downside.std()) if len(downside) > 1 else 0.0
        sortino = float(rets.mean() / (dstd + 1e-9)) * ann_factor if dstd > 0 else 0.0
    else:
        sharpe = 0.0
        sortino = 0.0

    calmar = float(cagr * 100 / abs(dd_pct)) if dd_pct != 0 else 0.0
    recovery = float(profit_net * 100 / abs(dd_pct)) if dd_pct != 0 else 0.0

    # SQN (System Quality Number)
    sqn = float(np.sqrt(n) * nets.mean() / (nets.std() + 1e-9)) if n >= 2 else 0.0

    # Ulcer index
    if len(eq):
        dd_pct_arr = np.abs(dd_series) * 100
        ulcer = float(np.sqrt(np.mean(dd_pct_arr ** 2)))
    else:
        ulcer = 0.0

    # Bars stats
    bars = np.array([t["bars"] for t in trades])
    avg_bars = float(bars.mean())
    max_bars = int(bars.max())

    avg_win_bps = float(wins.mean() * 10000) if len(wins) else 0.0
    avg_loss_bps = float(losses.mean() * 10000) if len(losses) else 0.0

    # MFE/MAE
    mfes = np.array([t["mfe"] for t in trades])
    maes = np.array([t["mae"] for t in trades])
    entries = np.array([max(t["entry"], 1e-9) for t in trades])
    mfe_pct = float((mfes / entries).mean() * 100)
    mae_pct = float((maes / entries).mean() * 100)

    # IC: correlation between score_at_entry and net
    try:
        from scipy.stats import spearmanr as _sp
        sc = np.array([t["score_at_entry"] for t in trades])
        ic, _ = _sp(sc, nets)
        if not np.isfinite(ic): ic = 0.0
    except ImportError:
        sc = np.array([t["score_at_entry"] for t in trades])
        if len(sc) > 2 and sc.std() > 1e-9 and nets.std() > 1e-9:
            ic = float(np.corrcoef(sc, nets)[0, 1])
        else:
            ic = 0.0

    return {
        "N": n, "WR": round(wr, 2), "PF": round(pf, 3),
        "Exp_bps": round(exp_bps, 3), "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3), "Calmar": round(calmar, 3),
        "DD_pct": round(dd_pct, 2), "CAGR_pct": round(cagr_pct, 2),
        "Recovery": round(recovery, 3), "SQN": round(sqn, 3),
        "IC": round(ic, 4), "Profit_net_pct": round(profit_net * 100, 3),
        "AvgBars": round(avg_bars, 1), "MaxBars": max_bars,
        "AvgWin_bps": round(avg_win_bps, 2),
        "AvgLoss_bps": round(avg_loss_bps, 2),
        "MFE_pct": round(mfe_pct, 3), "MAE_pct": round(mae_pct, 3),
        "Ulcer": round(ulcer, 3),
    }


# ══════════════════════════════════════════════════════════════════════════
# VALIDATION TESTS
# ══════════════════════════════════════════════════════════════════════════
def walk_forward_validation(df: pd.DataFrame, cfg: Dict) -> Dict:
    """Walk-forward: N folds with embargo. Tests if params generalize."""
    n = len(df)
    n_folds = cfg["validation"]["wfo_folds"]
    fold_size = n // n_folds
    embargo = 60  # bars between train and test

    folds = []
    for i in range(n_folds):
        train_end = (i + 1) * fold_size - embargo
        test_start = (i + 1) * fold_size
        test_end = min((i + 2) * fold_size, n)
        if train_end < 500 or test_end - test_start < 100:
            continue
        train_df = df.iloc[:train_end].reset_index(drop=True)
        test_df = df.iloc[test_start:test_end].reset_index(drop=True)

        # Analyze & backtest on train
        engine = MTFEngine(MTFConfig(
            timeframes=cfg["timeframes"],
            primary_tf=cfg["primary_tf"],
        ))
        train_result = engine.analyze(train_df)
        train_trades, _ = full_backtest(train_df, train_result, cfg)
        train_metrics = compute_metrics(train_trades, train_df, cfg)

        # Analyze & backtest on test (same config)
        test_result = engine.analyze(test_df)
        test_trades, _ = full_backtest(test_df, test_result, cfg)
        test_metrics = compute_metrics(test_trades, test_df, cfg)

        folds.append({
            "fold": i + 1,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "train_n": len(train_df),
            "test_n": len(test_df),
        })

    # Consistency
    test_pfs = [f["test_metrics"]["PF"] for f in folds
                if f["test_metrics"]["N"] >= 5]
    test_composites = [f["test_metrics"]["PF"] * f["test_metrics"]["WR"] / 100
                       for f in folds if f["test_metrics"]["N"] >= 5]
    if test_pfs:
        pf_std = float(np.std(test_pfs))
        consistency = ("HIGH" if pf_std < 0.5 and np.mean(test_pfs) > 1.2
                       else "MEDIUM" if pf_std < 1.5 and np.mean(test_pfs) > 1.0
                       else "LOW")
    else:
        consistency = "UNKNOWN"
        pf_std = 0.0

    return {
        "folds": folds,
        "n_folds": len(folds),
        "consistency": consistency,
        "test_pf_std": round(pf_std, 3),
        "test_pf_mean": round(float(np.mean(test_pfs)), 3) if test_pfs else 0.0,
    }


def out_of_sample_validation(df: pd.DataFrame, cfg: Dict) -> Dict:
    """Train/test split validation."""
    split = cfg["validation"]["oos_split"]
    n = len(df)
    split_idx = int(n * split)

    train_df = df.iloc[:split_idx].reset_index(drop=True)
    test_df = df.iloc[split_idx:].reset_index(drop=True)

    engine = MTFEngine(MTFConfig(
        timeframes=cfg["timeframes"], primary_tf=cfg["primary_tf"],
    ))
    train_result = engine.analyze(train_df)
    train_trades, _ = full_backtest(train_df, train_result, cfg)
    train_metrics = compute_metrics(train_trades, train_df, cfg)

    test_result = engine.analyze(test_df)
    test_trades, _ = full_backtest(test_df, test_result, cfg)
    test_metrics = compute_metrics(test_trades, test_df, cfg)

    return {
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "split_idx": split_idx,
        "train_n": len(train_df),
        "test_n": len(test_df),
    }


def monte_carlo(trades: List[Dict], n_iter: int = 500,
                seed: int = 42) -> Dict:
    """Monte Carlo: shuffle trades, measure PF distribution."""
    if len(trades) < 10:
        return {"note": "insufficient_trades", "N": len(trades)}
    nets = np.array([t["net"] for t in trades])
    rng = np.random.default_rng(seed)
    pfs = []
    for _ in range(n_iter):
        sample = rng.choice(nets, size=len(nets), replace=False)
        wins = sample[sample > 0]
        losses = sample[sample < 0]
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(-losses.sum()) if len(losses) else 0.0
        pf = (gp / gl) if gl > 0 else (999.0 if gp > 0 else 0.0)
        pfs.append(pf)
    pfs = np.array(pfs)
    pfs_clean = pfs[pfs < 999]
    return {
        "N_iter": n_iter,
        "PF_mean": round(float(pfs.mean()), 3),
        "PF_std": round(float(pfs.std()), 3),
        "PF_p05": round(float(np.percentile(pfs_clean, 5)), 3) if len(pfs_clean) else 0,
        "PF_p50": round(float(np.percentile(pfs_clean, 50)), 3) if len(pfs_clean) else 0,
        "PF_p95": round(float(np.percentile(pfs_clean, 95)), 3) if len(pfs_clean) else 0,
    }


def bootstrap(trades: List[Dict], n_iter: int = 500, seed: int = 42) -> Dict:
    """Bootstrap: resample trades with replacement, measure Exp distribution."""
    if len(trades) < 10:
        return {"note": "insufficient_trades", "N": len(trades)}
    nets = np.array([t["net"] for t in trades])
    rng = np.random.default_rng(seed)
    exps = []
    for _ in range(n_iter):
        sample = rng.choice(nets, size=len(nets), replace=True)
        exps.append(float(sample.mean() * 10000))
    exps = np.array(exps)
    return {
        "N_iter": n_iter,
        "Exp_mean": round(float(exps.mean()), 3),
        "Exp_std": round(float(exps.std()), 3),
        "Exp_p05": round(float(np.percentile(exps, 5)), 3),
        "Exp_p50": round(float(np.percentile(exps, 50)), 3),
        "Exp_p95": round(float(np.percentile(exps, 95)), 3),
    }


def sensitivity_analysis(df: pd.DataFrame, cfg: Dict,
                         param_changes: Dict[str, float],
                         sensitivity_range: float = 0.20) -> Dict:
    """
    Vary one parameter at a time ± range.
    Tests if performance is stable or fragile.
    """
    results = {}
    for param, base_val in param_changes.items():
        variations = [
            ("-20%", base_val * (1 - sensitivity_range)),
            ("-10%", base_val * (1 - sensitivity_range / 2)),
            ("0",    base_val),
            ("+10%", base_val * (1 + sensitivity_range / 2)),
            ("+20%", base_val * (1 + sensitivity_range)),
        ]
        rows = []
        for label, val in variations:
            cfg_copy = deep_merge(cfg, {})
            # Apply variation
            if param == "sl_atr_mult":
                cfg_copy["exit"]["sl_atr_mult"] = max(1.0, val)
            elif param == "tp_rr":
                cfg_copy["exit"]["tp_rr"] = max(0.5, val)
            elif param == "be_trigger_pct":
                cfg_copy["exit"]["be_trigger_pct"] = max(0.0, val)
            elif param == "signal_threshold":
                cfg_copy["signal"]["threshold"] = max(0.1, val)
            else:
                cfg_copy["exit"][param] = max(0.0, val)

            engine = MTFEngine(MTFConfig(
                timeframes=cfg_copy["timeframes"],
                primary_tf=cfg_copy["primary_tf"],
            ))
            result = engine.analyze(df)
            trades, _ = full_backtest(df, result, cfg_copy)
            m = compute_metrics(trades, df, cfg_copy)
            rows.append({
                "label": label, "value": round(val, 4),
                "PF": m["PF"], "WR": m["WR"], "Exp_bps": m["Exp_bps"],
                "DD_pct": m["DD_pct"], "N": m["N"],
            })
        results[param] = rows
    return results


def parameter_stability(trades: List[Dict]) -> Dict:
    """
    Measure how stable performance is across parameter grid.
    Uses the existing grid_results (from optimizer) or trade log stats.
    """
    if not trades:
        return {"note": "no_trades"}

    # Distribution of returns
    nets = np.array([t["net"] for t in trades])
    return {
        "net_mean": round(float(nets.mean()), 6),
        "net_median": round(float(np.median(nets)), 6),
        "net_std": round(float(nets.std()), 6),
        "net_p05": round(float(np.percentile(nets, 5)), 6),
        "net_p25": round(float(np.percentile(nets, 25)), 6),
        "net_p50": round(float(np.percentile(nets, 50)), 6),
        "net_p75": round(float(np.percentile(nets, 75)), 6),
        "net_p95": round(float(np.percentile(nets, 95)), 6),
        "net_min": round(float(nets.min()), 6),
        "net_max": round(float(nets.max()), 6),
        "win_rate_pct": round(float((nets > 0).mean() * 100), 2),
    }


def equity_curve_analysis(trades: List[Dict]) -> Dict:
    """Equity curve statistics: DD duration, recovery time, consecutive losses."""
    if not trades:
        return {"note": "no_trades"}

    nets = np.array([t["net"] for t in trades])
    eq = np.cumprod(1 + nets)
    peak = np.maximum.accumulate(eq)

    # DD duration (in trades)
    in_dd = eq < peak
    max_dd_duration = 0
    current_dd_duration = 0
    for flag in in_dd:
        if flag:
            current_dd_duration += 1
            max_dd_duration = max(max_dd_duration, current_dd_duration)
        else:
            current_dd_duration = 0

    # Recovery time (trades until new peak)
    recovery_times = []
    current_duration = 0
    for i in range(1, len(eq)):
        if eq[i] >= peak[i - 1]:
            recovery_times.append(current_duration)
            current_duration = 0
        else:
            current_duration += 1

    # Consecutive losses
    max_consec_losses = 0
    current_losses = 0
    for net in nets:
        if net < 0:
            current_losses += 1
            max_consec_losses = max(max_consec_losses, current_losses)
        else:
            current_losses = 0

    return {
        "max_dd_duration_trades": max_dd_duration,
        "avg_recovery_trades": round(float(np.mean(recovery_times)), 2) if recovery_times else 0,
        "max_recovery_trades": max(recovery_times) if recovery_times else 0,
        "max_consecutive_losses": max_consec_losses,
        "n_losses_total": int((nets < 0).sum()),
        "n_wins_total": int((nets > 0).sum()),
    }


def trade_distribution_analysis(trades: List[Dict]) -> Dict:
    """Trade distribution: histograms, percentiles, MFE/MAE quantiles."""
    if not trades:
        return {"note": "no_trades"}
    nets = np.array([t["net"] for t in trades])
    mfes = np.array([t["mfe"] for t in trades])
    maes = np.array([t["mae"] for t in trades])
    bars = np.array([t["bars"] for t in trades])

    return {
        "net_percentiles": {
            "p05": round(float(np.percentile(nets, 5)), 6),
            "p25": round(float(np.percentile(nets, 25)), 6),
            "p50": round(float(np.percentile(nets, 50)), 6),
            "p75": round(float(np.percentile(nets, 75)), 6),
            "p95": round(float(np.percentile(nets, 95)), 6),
        },
        "bars_percentiles": {
            "p05": int(np.percentile(bars, 5)),
            "p50": int(np.percentile(bars, 50)),
            "p95": int(np.percentile(bars, 95)),
        },
        "mfe_mean": round(float(mfes.mean()), 6),
        "mae_mean": round(float(maes.mean()), 6),
        "mfe_p95": round(float(np.percentile(mfes, 95)), 6),
        "mae_p95": round(float(np.percentile(maes, 95)), 6),
        "win_loss_ratio": round(
            float(nets[nets > 0].mean() / abs(nets[nets < 0].mean()))
            if (nets < 0).sum() > 0 and (nets > 0).sum() > 0 else 0.0, 4),
    }


# ══════════════════════════════════════════════════════════════════════════
# FULL VALIDATION PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def run_full_validation(df: pd.DataFrame, cfg: Dict) -> Dict:
    """Run all validation tests on the full dataset."""
    engine = MTFEngine(MTFConfig(
        timeframes=cfg["timeframes"],
        primary_tf=cfg["primary_tf"],
    ))
    mtf_result = engine.analyze(df)
    trades, trades_df = full_backtest(df, mtf_result, cfg)

    metrics = compute_metrics(trades, df, cfg)
    wfo = walk_forward_validation(df, cfg)
    oos = out_of_sample_validation(df, cfg)
    mc = monte_carlo(trades, cfg["validation"]["mc_iterations"])
    bs = bootstrap(trades, cfg["validation"]["bootstrap_iterations"])

    # Sensitivity on 4 key params
    sens = sensitivity_analysis(df, cfg, {
        "sl_atr_mult": cfg["exit"]["sl_atr_mult"],
        "tp_rr": cfg["exit"]["tp_rr"],
        "be_trigger_pct": cfg["exit"]["be_trigger_pct"],
        "signal_threshold": cfg["signal"]["threshold"],
    }, cfg["validation"]["sensitivity_range"])

    eq_analysis = equity_curve_analysis(trades)
    dist_analysis = trade_distribution_analysis(trades)
    stability = parameter_stability(trades)

    return {
        "metrics": metrics,
        "n_trades": len(trades),
        "trades": trades,
        "walk_forward": wfo,
        "out_of_sample": oos,
        "monte_carlo": mc,
        "bootstrap": bs,
        "sensitivity": sens,
        "equity_analysis": eq_analysis,
        "distribution": dist_analysis,
        "parameter_stability": stability,
        "mtf_result": mtf_result,
        "trades_df": trades_df,
    }


# ══════════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════════
def write_validation_report(results: Dict, symbol: str, out_path: str):
    """Write complete validation report with all comparative tables."""
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# Validation Report — {symbol}\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")

        m = results["metrics"]
        f.write("## Core Metrics\n\n")
        f.write("| Metric | Value |\n|---|---|\n")
        for k in ["N", "WR", "PF", "Exp_bps", "Sharpe", "Sortino",
                  "Calmar", "DD_pct", "CAGR_pct", "Recovery", "SQN",
                  "IC", "Profit_net_pct", "AvgBars", "MaxBars",
                  "AvgWin_bps", "AvgLoss_bps", "MFE_pct", "MAE_pct", "Ulcer"]:
            f.write(f"| {k} | {m.get(k, 0)} |\n")

        # Walk-Forward
        f.write("\n## Walk-Forward Validation\n\n")
        wfo = results["walk_forward"]
        f.write(f"- Consistency: **{wfo['consistency']}**\n")
        f.write(f"- Test PF mean: {wfo['test_pf_mean']} "
                f"(std {wfo['test_pf_std']})\n\n")
        if wfo["folds"]:
            f.write("| Fold | Train N | Test N | Train PF | Test PF | "
                    "Train WR | Test WR | Train Exp | Test Exp |\n")
            f.write("|---|---|---|---|---|---|---|---|---|\n")
            for fold in wfo["folds"]:
                tm = fold["train_metrics"]
                ts = fold["test_metrics"]
                f.write(f"| {fold['fold']} | {fold['train_n']} | {fold['test_n']} | "
                        f"{tm['PF']} | {ts['PF']} | {tm['WR']}% | {ts['WR']}% | "
                        f"{tm['Exp_bps']} | {ts['Exp_bps']} |\n")

        # Out-of-sample
        f.write("\n## Out-of-Sample Validation\n\n")
        oos = results["out_of_sample"]
        f.write("| Metric | Train | Test |\n|---|---|---|\n")
        for k in ["N", "WR", "PF", "Exp_bps", "DD_pct"]:
            f.write(f"| {k} | {oos['train_metrics'][k]} | "
                    f"{oos['test_metrics'][k]} |\n")

        # Monte Carlo
        f.write("\n## Monte Carlo (shuffled trades)\n\n")
        mc = results["monte_carlo"]
        if "note" not in mc:
            f.write(f"- Iterations: {mc['N_iter']}\n")
            f.write(f"- PF mean: {mc['PF_mean']}\n")
            f.write(f"- PF std: {mc['PF_std']}\n")
            f.write(f"- PF p05: {mc['PF_p05']}\n")
            f.write(f"- PF p50: {mc['PF_p50']}\n")
            f.write(f"- PF p95: {mc['PF_p95']}\n")
        else:
            f.write(f"- {mc['note']}\n")

        # Bootstrap
        f.write("\n## Bootstrap (resample trades)\n\n")
        bs = results["bootstrap"]
        if "note" not in bs:
            f.write(f"- Iterations: {bs['N_iter']}\n")
            f.write(f"- Exp mean: {bs['Exp_mean']} bps\n")
            f.write(f"- Exp std: {bs['Exp_std']} bps\n")
            f.write(f"- Exp p05: {bs['Exp_p05']} bps\n")
            f.write(f"- Exp p95: {bs['Exp_p95']} bps\n")
        else:
            f.write(f"- {bs['note']}\n")

        # Sensitivity
        f.write("\n## Sensitivity Analysis\n\n")
        for param, rows in results["sensitivity"].items():
            f.write(f"### {param}\n\n")
            f.write("| Variation | Value | PF | WR | Exp | DD | N |\n")
            f.write("|---|---|---|---|---|---|---|\n")
            for r in rows:
                f.write(f"| {r['label']} | {r['value']} | {r['PF']} | "
                        f"{r['WR']}% | {r['Exp_bps']} | {r['DD_pct']}% | "
                        f"{r['N']} |\n")
            f.write("\n")

        # Equity curve
        f.write("\n## Equity Curve Analysis\n\n")
        eq = results["equity_analysis"]
        f.write(f"- Max DD duration: {eq.get('max_dd_duration_trades')} trades\n")
        f.write(f"- Avg recovery: {eq.get('avg_recovery_trades')} trades\n")
        f.write(f"- Max recovery: {eq.get('max_recovery_trades')} trades\n")
        f.write(f"- Max consecutive losses: {eq.get('max_consecutive_losses')}\n")

        # Distribution
        f.write("\n## Trade Distribution\n\n")
        dist = results["distribution"]
        f.write("### Net return percentiles\n\n")
        for k, v in dist.get("net_percentiles", {}).items():
            f.write(f"- {k}: {v}\n")
        f.write("\n### Bar duration percentiles\n\n")
        for k, v in dist.get("bars_percentiles", {}).items():
            f.write(f"- {k}: {v} bars\n")
        f.write("\n### MFE / MAE\n\n")
        f.write(f"- MFE mean: {dist.get('mfe_mean')}\n")
        f.write(f"- MAE mean: {dist.get('mae_mean')}\n")
        f.write(f"- Win/Loss ratio: {dist.get('win_loss_ratio')}\n")

        # Stability
        f.write("\n## Parameter Stability\n\n")
        stab = results["parameter_stability"]
        if "note" not in stab:
            f.write(f"- Win Rate: {stab.get('win_rate_pct')}%\n")
            f.write(f"- Net mean: {stab.get('net_mean')}\n")
            f.write(f"- Net median: {stab.get('net_median')}\n")
            f.write(f"- Net std: {stab.get('net_std')}\n")

        # System classification
        f.write("\n## System Classification\n\n")
        grade = _classify_system(results)
        f.write(f"**Grade: {grade}**\n\n")
        f.write(f"- {_grade_reason(grade, results)}\n")


def _classify_system(results: Dict) -> str:
    """Classify system quality based on metrics."""
    m = results["metrics"]
    wfo = results["walk_forward"]
    mc = results["monte_carlo"]
    bs = results["bootstrap"]

    if m["N"] < 10:
        return "D — INSUFFICIENT_DATA"

    # Check failures first
    if m["PF"] <= 1.0:
        return "F — BROKEN (PF<=1)"
    if m["WR"] <= 10:
        return "F — BROKEN (WR<=10%)"

    # Grades
    pf = m["PF"]
    exp = m["Exp_bps"]
    dd = abs(m["DD_pct"])
    wfo_cons = wfo["consistency"]
    mc_p05 = mc.get("PF_p05", 0)
    bs_p05 = bs.get("Exp_p05", 0)

    if pf >= 2.0 and exp >= 15 and dd < 5 and wfo_cons == "HIGH" and \
       mc_p05 >= 1.5 and bs_p05 > 5:
        return "A — ELITE"
    if pf >= 1.5 and exp >= 10 and dd < 10 and wfo_cons in ("HIGH", "MEDIUM") and \
       mc_p05 >= 1.2 and bs_p05 > 0:
        return "B — STRONG"
    if pf >= 1.2 and exp >= 5 and dd < 15 and wfo_cons in ("HIGH", "MEDIUM", "LOW") and \
       mc_p05 >= 1.0:
        return "C — MARGINAL"
    return "D — WEAK"


def _grade_reason(grade: str, results: Dict) -> str:
    m = results["metrics"]
    wfo = results["walk_forward"]
    if "A —" in grade:
        return "Strong PF, positive Exp, controlled DD, WFO HIGH, MC/Bootstrap positive"
    if "B —" in grade:
        return f"Solid metrics: PF={m['PF']}, Exp={m['Exp_bps']}, DD={m['DD_pct']}%, WFO={wfo['consistency']}"
    if "C —" in grade:
        return f"Marginal: PF={m['PF']}, Exp={m['Exp_bps']}, DD={m['DD_pct']}%, WFO={wfo['consistency']}"
    if "D —" in grade:
        return "Weak metrics — needs improvement"
    if "F —" in grade:
        return f"System broken: PF={m['PF']}, WR={m['WR']}%"
    return "Unknown"


# ══════════════════════════════════════════════════════════════════════════
# MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════
def run_full_pipeline(cfg: Dict):
    """Run the full V3.3 pipeline: fetch → MTF → optimize → validate → report."""
    out_dir = cfg["output"]["dir"]
    os.makedirs(out_dir, exist_ok=True)

    all_symbols_results = {}

    for symbol in cfg["symbols"]:
        print(f"\n{'='*70}")
        print(f"Analyzing {symbol}")
        print(f"{'='*70}")

        try:
            df = fetch_ohlcv(symbol, cfg["days"])
            if df is None or len(df) < cfg["warmup_bars"]:
                print(f"  SKIP: insufficient data")
                continue
        except Exception as e:
            print(f"  ERROR fetching: {e}")
            continue

        # Full validation
        print("  Running full validation...")
        results = run_full_validation(df, cfg)
        all_symbols_results[symbol] = results

        # Write per-symbol report
        if cfg["output"]["save_reports"]:
            report_path = os.path.join(out_dir, f"validation_{symbol}.txt")
            write_validation_report(results, symbol, report_path)
            print(f"  → {report_path}")

            # Write trade log
            trades_df = results["trades_df"]
            if len(trades_df) > 0:
                trade_log_path = os.path.join(out_dir, f"trade_log_{symbol}.csv")
                trades_df.to_csv(trade_log_path, index=False)
                print(f"  → {trade_log_path}")

        # Summary
        m = results["metrics"]
        grade = _classify_system(results)
        print(f"  N={m['N']}  PF={m['PF']}  WR={m['WR']}%  "
              f"Exp={m['Exp_bps']} bps  DD={m['DD_pct']}%  "
              f"Grade: {grade}")

    # Global report
    global_path = os.path.join(out_dir, "MASTER_REPORT.txt")
    with open(global_path, "w", encoding="utf-8") as f:
        f.write("# WagnerYoungToys V3.3 — Master Report\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")
        f.write("## Ranking\n\n")
        f.write("| Rank | Symbol | Grade | PF | WR | Exp | DD | N | "
                "Sharpe | SQN | WFO |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
        rows = []
        for sym, r in all_symbols_results.items():
            m = r["metrics"]
            grade = _classify_system(r)
            rows.append((sym, grade, m, r["walk_forward"]["consistency"]))
        # Sort by grade (A first)
        grade_order = {"A": 0, "B": 1, "C": 2, "D": 3, "F": 4}
        rows.sort(key=lambda x: (grade_order.get(x[1][0], 5),
                                 -x[2]["PF"]))
        for i, (sym, grade, m, wfo) in enumerate(rows, 1):
            f.write(f"| {i} | {sym} | {grade[:1]} | {m['PF']} | "
                    f"{m['WR']}% | {m['Exp_bps']} | {m['DD_pct']}% | "
                    f"{m['N']} | {m['Sharpe']} | {m['SQN']} | {wfo} |\n")

    print(f"\n→ {global_path}")

    return all_symbols_results


# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    print("Self-test validator...")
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

    cfg = deep_merge(DEFAULT_CONFIG, {
        "timeframes": ["1m", "5m"],
        "validation": {"wfo_folds": 3, "mc_iterations": 100,
                       "bootstrap_iterations": 100, "min_trades": 5},
    })

    # Test single validation
    results = run_full_validation(df, cfg)
    m = results["metrics"]
    print(f"  N={m['N']}  PF={m['PF']}  WR={m['WR']}%  Exp={m['Exp_bps']}")
    print(f"  WFO consistency: {results['walk_forward']['consistency']}")
    print(f"  MC PF p05: {results['monte_carlo'].get('PF_p05', 'N/A')}")
    print(f"  Bootstrap Exp p05: {results['bootstrap'].get('Exp_p05', 'N/A')}")

    # Test report
    import tempfile
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tf:
        report_path = tf.name
    write_validation_report(results, "TEST", report_path)
    assert os.path.exists(report_path)
    print(f"  Report written to {report_path}")
    os.unlink(report_path)

    print("✅ PASSED")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="WagnerYoungToysV3_3.yml")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--symbols", default=None)
    args = ap.parse_args()

    if args.test:
        _self_test()
        sys.exit(0)

    try:
        cfg = load_config(args.config)
        if args.symbols:
            cfg["symbols"] = [s.strip().upper() for s in args.symbols.split(",")]
        run_full_pipeline(cfg)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
