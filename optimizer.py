#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
optimizer.py — Optimization Engine
===================================
Búsqueda sistemática de parámetros, pesos, timeframes y combinaciones.

Contenido:
  · Param grids por indicador
  · Grid search por indicador (busca el mejor período/parámetro)
  · Ablation study (qué indicador aporta, cuál es redundante)
  · Optimización de pesos por indicador
  · Optimización de pesos por timeframe
  · Walk-forward de selección de parámetros
  · Reporte con tablas comparativas

Uso:
    from optimizer import Optimizer, OptimizationConfig
    opt = Optimizer(config)
    results = opt.run_full_optimization(df_1m)
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any
import warnings

import numpy as np
import pandas as pd

from mtf_engine import (
    MTFEngine, MTFConfig, INDICATORS, TIMEFRAMES, TF_MINUTES,
    resample_ohlcv, calc_atr, calc_adx,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ══════════════════════════════════════════════════════════════════════════
# PARAMETER GRIDS
# ══════════════════════════════════════════════════════════════════════════
INDICATOR_PARAM_GRIDS: Dict[str, Dict[str, List]] = {
    "rsi": {"period": [7, 10, 14, 21, 28]},
    "macd": {
        "fast": [8, 12, 16],
        "slow": [21, 26, 32],
        "signal": [7, 9, 11],
    },
    "momentum": {"period": [5, 10, 15, 20]},
    "roc": {"period": [5, 10, 15, 20]},
    "adx": {"period": [10, 14, 20], "threshold": [20.0, 25.0, 30.0]},
    "vwap": {"period": [10, 20, 30]},
    "ema_cross": {
        "fast": [5, 9, 13], "mid": [15, 21, 30], "slow": [40, 50, 70],
    },
    "sma_cross": {"fast": [5, 10, 20], "slow": [20, 30, 50]},
    "kdj": {"n": [7, 9, 14], "k_p": [2, 3, 5], "d_p": [2, 3, 5]},
    "kdj_volume": {"n": [7, 9, 14], "k_p": [2, 3, 5], "d_p": [2, 3, 5]},
    "mfi": {"period": [10, 14, 20]},
    "cmf": {"period": [10, 20, 30]},
    "volume_osc": {"fast": [3, 5, 8], "slow": [8, 10, 15]},
    "bollinger": {"period": [10, 20, 30], "k": [1.5, 2.0, 2.5]},
    "donchian": {"period": [10, 20, 30]},
    "cci": {"period": [10, 20, 30]},
    "williams_r": {"period": [7, 14, 21]},
    "stochastic": {"k_p": [9, 14, 21], "d_p": [2, 3, 5]},
    "chaikin": {"fast": [2, 3, 5], "slow": [8, 10, 15]},
    # obv, volume_delta: no params
}


# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
@dataclass
class OptimizationConfig:
    """Config for the optimization engine."""
    metric: str = "composite"  # composite | pf | exp | sharpe
    min_trades: int = 10
    n_ablation_samples: int = 1  # number of configs to test per indicator
    weight_step: float = 0.25  # for weight optimization (e.g., 0, 0.25, 0.5, 1.0)
    tf_weight_step: float = 0.25
    walk_forward_folds: int = 4
    random_seed: int = 42
    # Which indicators to include in ablation
    ablation_indicators: Optional[List[str]] = None  # None = all


# ══════════════════════════════════════════════════════════════════════════
# SIMPLE BACKTESTER — used inside optimizer to measure indicator performance
# ══════════════════════════════════════════════════════════════════════════
def quick_backtest(df: pd.DataFrame, scores: np.ndarray, cfg: Dict) -> Dict:
    """
    Fast backtest to measure a score's quality.

    Args:
        df: OHLCV DataFrame (primary TF)
        scores: signal array in [-1, +1]
        cfg: dict with keys:
            'direction': 'short' | 'long' | 'both'
            'signal_threshold': float (e.g. 0.3)
            'sl_atr_mult': float (e.g. 3.0)
            'tp_rr': float (e.g. 2.0)
            'costs_bps': float (e.g. 7.0)
            'max_hold_bars': int (e.g. 1440)

    Returns:
        dict with metrics
    """
    direction = cfg.get("direction", "short")
    threshold = cfg.get("signal_threshold", 0.3)
    sl_mult = cfg.get("sl_atr_mult", 3.0)
    tp_rr = cfg.get("tp_rr", 2.0)
    costs_bps = cfg.get("costs_bps", 7.0)
    max_hold = cfg.get("max_hold_bars", 1440)

    high = df["high"].astype(float).values
    low = df["low"].astype(float).values
    close = df["close"].astype(float).values
    atr = calc_atr(high, low, close, 14)
    atr = np.nan_to_num(atr, nan=0.0)

    n = len(close)
    comm_frac = costs_bps / 10000.0
    trades = []
    i = 0
    while i < n:
        signal = None
        if direction in ("short", "both") and scores[i] < -threshold:
            signal = "short"
        elif direction in ("long", "both") and scores[i] > threshold:
            signal = "long"
        if signal is None or atr[i] <= 0:
            i += 1
            continue

        entry = close[i]
        a = atr[i]
        if signal == "short":
            sl = entry + sl_mult * a
            tp = entry - tp_rr * (sl - entry)
            sign = 1  # profit = entry - exit
        else:
            sl = entry - sl_mult * a
            tp = entry + tp_rr * (entry - sl)
            sign = -1  # profit = exit - entry

        exit_idx = None
        exit_price = None
        for j in range(i + 1, min(i + max_hold + 1, n)):
            if signal == "short":
                if high[j] >= sl:
                    exit_idx, exit_price = j, sl
                    break
                if low[j] <= tp:
                    exit_idx, exit_price = j, tp
                    break
            else:
                if low[j] <= sl:
                    exit_idx, exit_price = j, sl
                    break
                if high[j] >= tp:
                    exit_idx, exit_price = j, tp
                    break

        if exit_idx is None:
            exit_idx = min(i + max_hold, n - 1)
            exit_price = close[exit_idx]

        if signal == "short":
            gross = (entry - exit_price) / entry
        else:
            gross = (exit_price - entry) / entry
        net = gross - comm_frac

        trades.append({
            "entry_idx": i, "exit_idx": exit_idx,
            "net": net, "win": net > 0,
        })
        i = exit_idx + 1

    return _compute_quick_metrics(trades)


def _compute_quick_metrics(trades: List[Dict]) -> Dict:
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "DD": 0.0,
                "composite": 0.0, "Sharpe": 0.0}
    nets = np.array([t["net"] for t in trades], dtype=float)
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
    dd = float((eq / peak - 1).min() * 100)

    if n >= 2:
        sharpe = float(nets.mean() / (nets.std() + 1e-9)) * np.sqrt(252)
    else:
        sharpe = 0.0

    composite = _composite(pf, exp_bps, dd, n, sharpe)
    return {
        "N": n, "WR": round(wr, 2), "PF": round(pf, 3),
        "Exp_bps": round(exp_bps, 3), "DD": round(dd, 2),
        "Sharpe": round(sharpe, 3), "composite": round(composite, 4),
    }


def _composite(pf: float, exp_bps: float, dd: float, n: int,
               sharpe: float) -> float:
    """
    Composite score combining PF, Exp, DD, Sharpe, N.
    Tuned to reward good PF with sufficient trades.
    """
    if n < 10:
        return 0.0
    if pf <= 1.0:
        return 0.0
    exp_pos = max(0.0, exp_bps)
    dd_pen = max(0.0, 1.0 - abs(dd) / 20.0)  # 1.0 at 0 DD, 0.0 at -20%
    n_factor = min(1.0, np.log10(n + 1) / 2.0)
    sharpe_pos = max(0.0, sharpe)
    return (min(pf, 5.0) / 5.0) * (exp_pos / 100.0) * (0.3 + 0.7 * dd_pen) * \
           n_factor * (1.0 + 0.1 * sharpe_pos)


# ══════════════════════════════════════════════════════════════════════════
# OPTIMIZER
# ══════════════════════════════════════════════════════════════════════════
class Optimizer:
    """
    Optimization engine. Uses MTFEngine + quick_backtest for validation.
    """

    def __init__(self, config: OptimizationConfig,
                 mtf_config: MTFConfig,
                 backtest_cfg: Dict):
        self.cfg = config
        self.mtf_cfg = mtf_config
        self.bt_cfg = backtest_cfg
        np.random.seed(config.random_seed)

    def _eval_config(self, df: pd.DataFrame,
                     mtf_cfg: MTFConfig) -> Dict:
        """Run full MTF analysis + quick backtest."""
        engine = MTFEngine(mtf_cfg)
        result = engine.analyze(df)
        scores = result["combined"]
        return quick_backtest(df, scores, self.bt_cfg), result

    # ────────────────────────────────────────────────────────────────
    # 1. GRID SEARCH PER INDICATOR
    # ────────────────────────────────────────────────────────────────
    def grid_search_indicator(self, df: pd.DataFrame,
                              indicator_name: str) -> Dict[str, Any]:
        """
        Search all parameter combinations for one indicator.
        Uses only that indicator (weight = 1, others = 0) to measure
        its standalone performance.
        """
        if indicator_name not in INDICATOR_PARAM_GRIDS:
            return {"error": f"No grid for {indicator_name}"}

        grid = INDICATOR_PARAM_GRIDS[indicator_name]
        param_names = list(grid.keys())
        # Cartesian product
        from itertools import product
        combos = list(product(*[grid[p] for p in param_names]))

        results = []
        for combo in combos:
            params = dict(zip(param_names, combo))
            # Build a config where only this indicator has weight 1
            mtf_cfg = MTFConfig(
                timeframes=[self.mtf_cfg.primary_tf],  # single TF for speed
                primary_tf=self.mtf_cfg.primary_tf,
                indicator_weights={name: (1.0 if name == indicator_name else 0.0)
                                   for name in INDICATORS},
                tf_weights={self.mtf_cfg.primary_tf: 1.0},
                indicator_params={indicator_name: params},
            )
            metrics, _ = self._eval_config(df, mtf_cfg)
            results.append({"params": params, **metrics})

        results.sort(key=lambda x: -x["composite"])
        return {
            "indicator": indicator_name,
            "n_configs": len(results),
            "best": results[0] if results else None,
            "all_results": results,
        }

    # ────────────────────────────────────────────────────────────────
    # 2. ABLATION STUDY
    # ────────────────────────────────────────────────────────────────
    def ablation_study(self, df: pd.DataFrame,
                       base_weights: Optional[Dict[str, float]] = None) -> Dict:
        """
        For each indicator, measure the impact of REMOVING it.
        - If removing hurts metrics → indicator adds edge
        - If removing improves metrics → indicator is noise/harmful
        - If removing has no effect → indicator is redundant
        """
        if base_weights is None:
            base_weights = {name: spec.weight for name, spec in INDICATORS.items()}

        indicators = self.cfg.ablation_indicators or list(INDICATORS.keys())

        # Baseline (all indicators active)
        base_cfg = MTFConfig(
            timeframes=self.mtf_cfg.timeframes,
            primary_tf=self.mtf_cfg.primary_tf,
            indicator_weights=base_weights,
            tf_weights=self.mtf_cfg.tf_weights,
            indicator_params=self.mtf_cfg.indicator_params,
        )
        base_metrics, _ = self._eval_config(df, base_cfg)

        results = []
        for name in indicators:
            # Remove this indicator
            weights = dict(base_weights)
            weights[name] = 0.0
            cfg = MTFConfig(
                timeframes=self.mtf_cfg.timeframes,
                primary_tf=self.mtf_cfg.primary_tf,
                indicator_weights=weights,
                tf_weights=self.mtf_cfg.tf_weights,
                indicator_params=self.mtf_cfg.indicator_params,
            )
            metrics, _ = self._eval_config(df, cfg)

            # Measure delta vs baseline
            delta_pf = metrics["PF"] - base_metrics["PF"]
            delta_exp = metrics["Exp_bps"] - base_metrics["Exp_bps"]
            delta_dd = metrics["DD"] - base_metrics["DD"]
            delta_composite = metrics["composite"] - base_metrics["composite"]

            # Determine contribution
            if delta_composite > 0.01:
                contribution = "ADD_EDGE"  # removing HURTS = indicator helps
            elif delta_composite < -0.01:
                contribution = "HARMFUL"  # removing HELPS = indicator hurts
            else:
                contribution = "NEUTRAL"

            results.append({
                "indicator": name,
                "removed_metrics": metrics,
                "delta_pf": round(delta_pf, 4),
                "delta_exp": round(delta_exp, 3),
                "delta_dd": round(delta_dd, 3),
                "delta_composite": round(delta_composite, 4),
                "contribution": contribution,
            })

        # Categorize
        adds = [r for r in results if r["contribution"] == "ADD_EDGE"]
        neutral = [r for r in results if r["contribution"] == "NEUTRAL"]
        harmful = [r for r in results if r["contribution"] == "HARMFUL"]

        adds.sort(key=lambda x: -x["delta_composite"])
        harmful.sort(key=lambda x: x["delta_composite"])

        return {
            "baseline": base_metrics,
            "adds_edge": adds,
            "neutral": neutral,
            "harmful": harmful,
            "all_results": results,
        }

    # ────────────────────────────────────────────────────────────────
    # 3. WEIGHT OPTIMIZATION
    # ────────────────────────────────────────────────────────────────
    def optimize_indicator_weights(self, df: pd.DataFrame,
                                   n_trials: int = 50) -> Dict:
        """
        Random search over indicator weights.
        Uses ablation results as hint but explores the space.
        """
        indicators = list(INDICATORS.keys())
        base = {name: spec.weight for name, spec in INDICATORS.items()}

        # Include baseline
        all_trials = []

        base_cfg = MTFConfig(
            timeframes=self.mtf_cfg.timeframes,
            primary_tf=self.mtf_cfg.primary_tf,
            indicator_weights=base,
            tf_weights=self.mtf_cfg.tf_weights,
            indicator_params=self.mtf_cfg.indicator_params,
        )
        base_metrics, _ = self._eval_config(df, base_cfg)
        all_trials.append({"weights": base, "metrics": base_metrics})

        # Random search
        for trial in range(n_trials):
            weights = {}
            for name in indicators:
                # Random weight from {0, step, 2*step, ..., 2.0}
                w = np.random.choice([0.0, 0.25, 0.5, 1.0, 1.5, 2.0])
                weights[name] = float(w)
            cfg = MTFConfig(
                timeframes=self.mtf_cfg.timeframes,
                primary_tf=self.mtf_cfg.primary_tf,
                indicator_weights=weights,
                tf_weights=self.mtf_cfg.tf_weights,
                indicator_params=self.mtf_cfg.indicator_params,
            )
            metrics, _ = self._eval_config(df, cfg)
            all_trials.append({"weights": weights, "metrics": metrics})

        all_trials.sort(key=lambda x: -x["metrics"]["composite"])
        return {
            "n_trials": len(all_trials),
            "best": all_trials[0],
            "all_trials": all_trials[:20],  # top 20
        }

    # ────────────────────────────────────────────────────────────────
    # 4. TF WEIGHT OPTIMIZATION
    # ────────────────────────────────────────────────────────────────
    def optimize_tf_weights(self, df: pd.DataFrame,
                            n_trials: int = 30) -> Dict:
        """
        Optimize weights per timeframe.
        """
        tfs = self.mtf_cfg.timeframes
        trials = []

        # Baseline: primary=1.0, others=0.5
        base = {tf: (1.0 if tf == self.mtf_cfg.primary_tf else 0.5)
                for tf in tfs}
        base_cfg = MTFConfig(
            timeframes=tfs,
            primary_tf=self.mtf_cfg.primary_tf,
            indicator_weights=self.mtf_cfg.indicator_weights,
            tf_weights=base,
            indicator_params=self.mtf_cfg.indicator_params,
        )
        base_metrics, _ = self._eval_config(df, base_cfg)
        trials.append({"tf_weights": base, "metrics": base_metrics})

        # Random search
        for _ in range(n_trials):
            w = {}
            for tf in tfs:
                w[tf] = float(np.random.choice([0.0, 0.25, 0.5, 1.0, 1.5]))
            # Ensure at least primary has weight > 0
            if w[self.mtf_cfg.primary_tf] == 0:
                w[self.mtf_cfg.primary_tf] = 1.0
            cfg = MTFConfig(
                timeframes=tfs,
                primary_tf=self.mtf_cfg.primary_tf,
                indicator_weights=self.mtf_cfg.indicator_weights,
                tf_weights=w,
                indicator_params=self.mtf_cfg.indicator_params,
            )
            metrics, _ = self._eval_config(df, cfg)
            trials.append({"tf_weights": w, "metrics": metrics})

        trials.sort(key=lambda x: -x["metrics"]["composite"])
        return {
            "n_trials": len(trials),
            "best": trials[0],
            "all_trials": trials[:10],
        }

    # ────────────────────────────────────────────────────────────────
    # 5. WALK-FORWARD FOR PARAMETERS
    # ────────────────────────────────────────────────────────────────
    def walk_forward_params(self, df: pd.DataFrame,
                            indicator_name: str) -> Dict:
        """
        Walk-forward: select best params on train, evaluate on test.
        Tests whether the grid search generalizes.
        """
        n = len(df)
        n_folds = self.cfg.walk_forward_folds
        fold_size = n // n_folds
        folds = []

        for i in range(n_folds):
            train_end = (i + 1) * fold_size - fold_size // 5
            test_start = train_end
            test_end = min((i + 1) * fold_size, n)
            train_df = df.iloc[:train_end].reset_index(drop=True)
            test_df = df.iloc[test_start:test_end].reset_index(drop=True)

            if len(train_df) < 200 or len(test_df) < 100:
                continue

            # Find best params on train
            grid_result = self.grid_search_indicator(train_df, indicator_name)
            if "best" not in grid_result or grid_result["best"] is None:
                continue
            best_params = grid_result["best"]["params"]

            # Evaluate best_params on test (OOS)
            mtf_cfg = MTFConfig(
                timeframes=[self.mtf_cfg.primary_tf],
                primary_tf=self.mtf_cfg.primary_tf,
                indicator_weights={name: (1.0 if name == indicator_name else 0.0)
                                   for name in INDICATORS},
                tf_weights={self.mtf_cfg.primary_tf: 1.0},
                indicator_params={indicator_name: best_params},
            )
            oos_metrics, _ = self._eval_config(test_df, mtf_cfg)

            folds.append({
                "fold": i + 1,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "best_params": best_params,
                "train_composite": grid_result["best"]["composite"],
                "oos_metrics": oos_metrics,
            })

        # Overall OOS consistency
        oos_composites = [f["oos_metrics"]["composite"] for f in folds]
        oos_pfs = [f["oos_metrics"]["PF"] for f in folds]
        if oos_composites:
            consistency = (
                "HIGH" if np.std(oos_composites) < 0.1 and np.mean(oos_composites) > 0.2
                else "MEDIUM" if np.mean(oos_composites) > 0.05
                else "LOW"
            )
        else:
            consistency = "UNKNOWN"

        return {
            "indicator": indicator_name,
            "n_folds": len(folds),
            "folds": folds,
            "oos_composite_mean": round(float(np.mean(oos_composites)), 4) if oos_composites else 0,
            "oos_composite_std": round(float(np.std(oos_composites)), 4) if oos_composites else 0,
            "oos_pf_mean": round(float(np.mean(oos_pfs)), 3) if oos_pfs else 0,
            "consistency": consistency,
        }

    # ────────────────────────────────────────────────────────────────
    # 6. FULL PIPELINE
    # ────────────────────────────────────────────────────────────────
    def run_full_optimization(self, df: pd.DataFrame) -> Dict:
        """
        Full optimization pipeline:
          1. Grid search per indicator (top 5 by standalone composite)
          2. Ablation study
          3. Weight optimization
          4. TF weight optimization
          5. Walk-forward for top indicators
        """
        all_indicators = list(INDICATORS.keys())
        grid_results = {}
        for name in all_indicators:
            if name in INDICATOR_PARAM_GRIDS:
                grid_results[name] = self.grid_search_indicator(df, name)

        # Rank indicators by best standalone composite
        ranked_indicators = sorted(
            [(name, r.get("best", {}).get("composite", 0.0))
             for name, r in grid_results.items()],
            key=lambda x: -x[1],
        )
        top_5 = [name for name, _ in ranked_indicators[:5]]

        # Ablation on all indicators
        ablation = self.ablation_study(df)

        # Weight optimization
        weight_opt = self.optimize_indicator_weights(df, n_trials=30)

        # TF weight optimization (only if multi-TF enabled)
        tf_opt = None
        if len(self.mtf_cfg.timeframes) > 1:
            tf_opt = self.optimize_tf_weights(df, n_trials=15)

        # Walk-forward for top 5
        wfo_results = {}
        for name in top_5:
            wfo_results[name] = self.walk_forward_params(df, name)

        return {
            "grid_results": grid_results,
            "ranked_indicators": ranked_indicators,
            "top_5_indicators": top_5,
            "ablation": ablation,
            "weight_optimization": weight_opt,
            "tf_weight_optimization": tf_opt,
            "walk_forward": wfo_results,
        }


# ══════════════════════════════════════════════════════════════════════════
# REPORTING
# ══════════════════════════════════════════════════════════════════════════
def write_optimization_report(results: Dict, path: str):
    """Write comprehensive optimization report with comparative tables."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# Optimization Report\n\n")

        # ── Indicator ranking
        f.write("## Indicator Ranking (Standalone Composite)\n\n")
        f.write("| Rank | Indicator | Best Params | PF | WR | Exp_bps | N | Composite |\n")
        f.write("|---|---|---|---|---|---|---|---|\n")
        for i, (name, score) in enumerate(results["ranked_indicators"], 1):
            grid = results["grid_results"].get(name)
            if grid and grid.get("best"):
                b = grid["best"]
                params_str = ", ".join(f"{k}={v}" for k, v in b["params"].items())
                f.write(f"| {i} | {name} | {params_str} | {b['PF']} | "
                        f"{b['WR']}% | {b['Exp_bps']} | {b['N']} | "
                        f"{b['composite']:.4f} |\n")
            else:
                f.write(f"| {i} | {name} | — | — | — | — | — | — |\n")

        # ── Ablation
        f.write("\n## Ablation Study\n\n")
        ablation = results["ablation"]
        f.write(f"**Baseline** (all indicators): PF={ablation['baseline']['PF']}, "
                f"Exp={ablation['baseline']['Exp_bps']} bps, "
                f"Composite={ablation['baseline']['composite']:.4f}\n\n")

        f.write("### Indicators that ADD edge (removing hurts)\n\n")
        if ablation["adds_edge"]:
            f.write("| Indicator | ΔPF | ΔExp | ΔDD | ΔComposite |\n")
            f.write("|---|---|---|---|---|\n")
            for r in ablation["adds_edge"]:
                f.write(f"| {r['indicator']} | {r['delta_pf']:+.3f} | "
                        f"{r['delta_exp']:+.2f} | {r['delta_dd']:+.2f} | "
                        f"{r['delta_composite']:+.4f} |\n")
        else:
            f.write("(none)\n")

        f.write("\n### Indicators that are HARMFUL (removing helps)\n\n")
        if ablation["harmful"]:
            f.write("| Indicator | ΔPF | ΔExp | ΔDD | ΔComposite |\n")
            f.write("|---|---|---|---|---|\n")
            for r in ablation["harmful"]:
                f.write(f"| {r['indicator']} | {r['delta_pf']:+.3f} | "
                        f"{r['delta_exp']:+.2f} | {r['delta_dd']:+.2f} | "
                        f"{r['delta_composite']:+.4f} |\n")
        else:
            f.write("(none)\n")

        f.write("\n### Indicators that are NEUTRAL\n\n")
        if ablation["neutral"]:
            f.write(", ".join(r["indicator"] for r in ablation["neutral"]) + "\n")
        else:
            f.write("(none)\n")

        # ── Weight optimization
        f.write("\n## Weight Optimization\n\n")
        wopt = results["weight_optimization"]
        f.write(f"**Trials**: {wopt['n_trials']} | **Best composite**: "
                f"{wopt['best']['metrics']['composite']:.4f}\n\n")
        f.write("### Best weights\n\n")
        f.write("| Indicator | Weight |\n|---|---|\n")
        for name, w in sorted(wopt["best"]["weights"].items(),
                              key=lambda x: -x[1]):
            if w > 0:
                f.write(f"| {name} | {w:.2f} |\n")

        # ── TF optimization
        if results["tf_weight_optimization"]:
            f.write("\n## Timeframe Weight Optimization\n\n")
            tf_opt = results["tf_weight_optimization"]
            f.write(f"**Trials**: {tf_opt['n_trials']} | **Best composite**: "
                    f"{tf_opt['best']['metrics']['composite']:.4f}\n\n")
            f.write("### Best TF weights\n\n")
            f.write("| TF | Weight |\n|---|---|\n")
            for tf, w in sorted(tf_opt["best"]["tf_weights"].items(),
                                key=lambda x: -x[1]):
                f.write(f"| {tf} | {w:.2f} |\n")

        # ── Walk-forward
        f.write("\n## Walk-Forward Validation (Top 5 indicators)\n\n")
        for name, wfo in results["walk_forward"].items():
            f.write(f"### {name}\n")
            f.write(f"- Consistency: **{wfo['consistency']}**\n")
            f.write(f"- OOS Composite mean: {wfo['oos_composite_mean']} "
                    f"(std {wfo['oos_composite_std']})\n")
            f.write(f"- OOS PF mean: {wfo['oos_pf_mean']}\n\n")
            f.write("| Fold | Best Params (train) | Train Composite | "
                    "OOS PF | OOS Composite |\n")
            f.write("|---|---|---|---|---|\n")
            for fold in wfo["folds"]:
                params_str = ", ".join(f"{k}={v}" for k, v in
                                       fold["best_params"].items())
                f.write(f"| {fold['fold']} | {params_str} | "
                        f"{fold['train_composite']:.4f} | "
                        f"{fold['oos_metrics']['PF']} | "
                        f"{fold['oos_metrics']['composite']:.4f} |\n")
            f.write("\n")


# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    print("Self-test optimizer...")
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

    bt_cfg = {
        "direction": "short",
        "signal_threshold": 0.3,
        "sl_atr_mult": 3.0,
        "tp_rr": 2.0,
        "costs_bps": 7.0,
        "max_hold_bars": 500,
    }
    mtf_cfg = MTFConfig(timeframes=["1m"], primary_tf="1m")
    opt_cfg = OptimizationConfig()

    opt = Optimizer(opt_cfg, mtf_cfg, bt_cfg)

    # Test single indicator grid search
    rsi_result = opt.grid_search_indicator(df, "rsi")
    print(f"  RSI grid: {rsi_result['n_configs']} configs, "
          f"best composite: {rsi_result['best']['composite']:.4f}")

    # Test ablation
    ablation = opt.ablation_study(df)
    print(f"  Ablation: {len(ablation['adds_edge'])} add edge, "
          f"{len(ablation['harmful'])} harmful, "
          f"{len(ablation['neutral'])} neutral")

    print("✅ PASSED")


if __name__ == "__main__":
    _self_test()
