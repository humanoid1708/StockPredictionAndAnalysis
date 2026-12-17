"""Turn out-of-sample forecasts into portfolios and backtest them with the C++ engine.

Strategies (weights decided at the close of t, held from close t to close t+1):
* ``long_only_topk``: equal-weight the k names with the highest forecast.
* ``long_short``: +0.5 spread over the top quintile, -0.5 over the bottom quintile
  (dollar-neutral, gross exposure 1); isolates cross-sectional skill from market beta.
* ``benchmark``: equal-weight every available name (daily rebalanced buy-and-hold proxy).

A stationary block bootstrap (blocks of ~20 days) gives a confidence interval for
the Sharpe ratio, because daily strategy returns are autocorrelated.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from quantnews.backtest.engine import HAVE_CPP, run_backtest
from quantnews.config import get_paths

log = logging.getLogger(__name__)

SPECS = [
    "ridge__price", "ridge__price+lora",
    "xgb__price", "xgb__price+finbert", "xgb__price+lora", "xgb__price+lora_sameday", "xgb__price+lora+peers",
    "xgb__price+lora+novelty",
    "tft__price", "tft__price+finbert", "tft__price+lora", "tft__price+lora+novelty",
]


def wide(pred: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pred.pivot(index="date", columns="ticker", values="pred").sort_index()
    r = np.expm1(pred.pivot(index="date", columns="ticker", values="y")).reindex(index=p.index, columns=p.columns)
    return p, r


def weights_topk(p: pd.DataFrame, k: int) -> np.ndarray:
    rank = p.rank(axis=1, ascending=False, method="first")
    w = (rank <= k).astype(float)
    return (w.div(w.sum(1).replace(0, np.nan), axis=0)).fillna(0).to_numpy()


def weights_long_short(p: pd.DataFrame, q: float) -> np.ndarray:
    pct = p.rank(axis=1, pct=True)
    n = p.notna().sum(1)
    long = (pct > 1 - q).astype(float)
    short = (pct <= q).astype(float)
    long = long.div(long.sum(1).replace(0, np.nan), axis=0) * 0.5
    short = short.div(short.sum(1).replace(0, np.nan), axis=0) * -0.5
    w = (long.fillna(0) + short.fillna(0))
    w[n < 10] = 0
    return w.to_numpy()


def weights_equal(p: pd.DataFrame) -> np.ndarray:
    a = p.notna().astype(float)
    return a.div(a.sum(1).replace(0, np.nan), axis=0).fillna(0).to_numpy()


HALFLIVES = [0, 1, 2, 5, 10, 20]  # 0 = no smoothing


def smooth(p: pd.DataFrame, halflife: float) -> pd.DataFrame:
    """Causal EWMA of each stock's forecast over time.  Daily forecasts are noisy, so
    the raw signal flips the book ~100%/day; smoothing trades a little signal decay for
    far lower turnover (and therefore cost)."""
    return p if halflife == 0 else p.ewm(halflife=halflife, min_periods=1, ignore_na=True).mean().where(p.notna())


def select_halflife(pred_all: pd.DataFrame, bt: dict, builder) -> tuple[float, dict]:
    """Pick the smoothing half-life on the VALIDATION blocks only (each fold's val block is
    out-of-sample for that fold's model), so the test years never influence the choice."""
    grid = {}
    val = pred_all[pred_all["split"] == "val"].dropna(subset=["pred"])
    for hl in HALFLIVES:
        sharpes = []
        for _, g in val.groupby("fold"):
            p, r = wide(g)
            out = run_backtest(builder(smooth(p, hl)), r.to_numpy(), bt["cost_bps"], bt["slippage_bps"])
            sharpes.append(out["metrics_net"]["sharpe"])
        grid[str(hl)] = float(np.mean(sharpes))
    best = max(grid, key=grid.get)
    return float(best), grid


def block_bootstrap_sharpe(r: np.ndarray, block: int = 20, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    T = len(r)
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = []
        while len(idx) < T:  # stationary bootstrap: geometric block lengths
            start = rng.integers(T)
            length = rng.geometric(1 / block)
            idx.extend((start + np.arange(length)) % T)
        s = r[np.array(idx[:T])]
        out[b] = s.mean() / s.std(ddof=1) * np.sqrt(252) if s.std() > 0 else 0
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def run_backtests(cfg: dict) -> dict:
    paths = get_paths(cfg)
    bt = cfg["backtest"]
    pdir = paths.reports / "predictions"
    results, curves = {"engine": "C++ (pybind11)" if HAVE_CPP else "NumPy reference", "strategies": {}}, {}

    for spec in SPECS:
        f = pdir / f"{spec}.parquet"
        if not f.exists():
            continue
        pred = pd.read_parquet(f)
        pred = pred[pred["split"] == "test"].dropna(subset=["pred"])
        p, r = wide(pred)
        R = r.to_numpy()
        for strat, W in (("long_only_topk", weights_topk(p, bt["top_k"])), ("long_short", weights_long_short(p, bt["quantile"]))):
            out = run_backtest(W, R, bt["cost_bps"], bt["slippage_bps"])
            lo, hi = block_bootstrap_sharpe(out["net"])
            results["strategies"][f"{spec}|{strat}"] = {
                "net": out["metrics_net"], "gross": out["metrics_gross"], "sharpe_ci95": [lo, hi],
            }
            curves[f"{spec}|{strat}"] = pd.Series(out["equity"], index=p.index)
        # turnover-aware variant: smoothing half-life chosen on validation blocks
        pred_all = pd.read_parquet(f)
        for strat, builder in (("long_short", lambda x: weights_long_short(x, bt["quantile"])),
                               ("long_only_topk", lambda x: weights_topk(x, bt["top_k"]))):
            hl, grid = select_halflife(pred_all, bt, builder)
            out = run_backtest(builder(smooth(p, hl)), R, bt["cost_bps"], bt["slippage_bps"])
            results["strategies"][f"{spec}|{strat}_smoothed"] = {
                "net": out["metrics_net"], "gross": out["metrics_gross"], "sharpe_ci95": list(block_bootstrap_sharpe(out["net"])),
                "halflife": hl, "val_sharpe_by_halflife": grid,
            }
            curves[f"{spec}|{strat}_smoothed"] = pd.Series(out["equity"], index=p.index)
        if spec == "xgb__price":
            out = run_backtest(weights_equal(p), R, bt["cost_bps"], bt["slippage_bps"])
            results["strategies"]["benchmark|equal_weight"] = {
                "net": out["metrics_net"], "gross": out["metrics_gross"], "sharpe_ci95": list(block_bootstrap_sharpe(out["net"]))}
            curves["benchmark|equal_weight"] = pd.Series(out["equity"], index=p.index)

    # cost sensitivity for every long-short book
    sens = {}
    for spec in SPECS:
        f = pdir / f"{spec}.parquet"
        if not f.exists():
            continue
        pred = pd.read_parquet(f)
        pred = pred[pred["split"] == "test"].dropna(subset=["pred"])
        p, r = wide(pred)
        W = weights_long_short(p, bt["quantile"])
        sens[spec] = {str(c): run_backtest(W, r.to_numpy(), c, 0)["metrics_net"]["sharpe"] for c in (0, 2, 5, 10, 20)}
    results["cost_sensitivity_long_short_sharpe"] = sens

    pd.DataFrame(curves).to_parquet(paths.reports / "equity_curves.parquet")
    (paths.reports / "backtest_summary.json").write_text(json.dumps(results, indent=2, default=float))
    log.info("backtests written (%s)", results["engine"])
    return results
