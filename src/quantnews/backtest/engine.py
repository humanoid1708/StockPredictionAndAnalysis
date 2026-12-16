"""Python front-end for the C++ backtester, plus a pure-NumPy reference implementation.

The reference implementation exists for two reasons: unit tests assert that the
C++ engine matches it to 1e-12, and it is a fallback if the extension is not built.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

try:
    from quantnews.backtest import _backtester  # compiled extension

    HAVE_CPP = True
except ImportError:  # pragma: no cover
    _backtester = None
    HAVE_CPP = False


def _metrics(r: np.ndarray, turnover: np.ndarray, cost: np.ndarray, periods: float = 252.0) -> dict:
    T = len(r)
    mean, sd = r.mean(), r.std(ddof=1)
    dd = np.sqrt(np.mean(np.minimum(r, 0) ** 2))
    eq = np.cumprod(1 + r)
    mdd = float(np.min(eq / np.maximum.accumulate(np.maximum(eq, 1.0)) - 1)) if T else 0.0
    mdd = min(mdd, 0.0)
    ann = float(np.exp(np.log1p(r).sum() * periods / T) - 1)
    active = r != 0
    return {
        "ann_return": ann,
        "ann_vol": float(sd * np.sqrt(periods)),
        "sharpe": float(mean / sd * np.sqrt(periods)) if sd > 0 else 0.0,
        "sortino": float(mean / dd * np.sqrt(periods)) if dd > 0 else 0.0,
        "max_drawdown": mdd,
        "calmar": ann / -mdd if mdd < 0 else 0.0,
        "hit_rate": float((r[active] > 0).mean()) if active.any() else 0.0,
        "avg_turnover": float(turnover.mean()),
        "total_cost": float(cost.sum()),
    }


def run_backtest_py(weights: np.ndarray, returns: np.ndarray, cost_bps: float = 5.0, slippage_bps: float = 2.0,
                    periods_per_year: float = 252.0) -> dict:
    W = np.nan_to_num(np.asarray(weights, float))
    R = np.nan_to_num(np.asarray(returns, float))
    T, N = W.shape
    c = (cost_bps + slippage_bps) / 1e4
    drift = np.zeros(N)
    gross, turnover = np.zeros(T), np.zeros(T)
    for t in range(T):
        turnover[t] = np.abs(W[t] - drift).sum()
        gross[t] = W[t] @ R[t]
        denom = 1 + gross[t]
        drift = W[t] * (1 + R[t]) / denom if denom != 0 else np.zeros(N)
    cost = turnover * c
    net = gross - cost
    return {
        "gross": gross, "net": net, "turnover": turnover, "cost": cost, "equity": np.cumprod(1 + net),
        "metrics_net": _metrics(net, turnover, cost, periods_per_year),
        "metrics_gross": _metrics(gross, turnover, np.zeros(T), periods_per_year),
    }


def run_backtest(weights: np.ndarray, returns: np.ndarray, cost_bps: float = 5.0, slippage_bps: float = 2.0,
                 periods_per_year: float = 252.0) -> dict:
    if HAVE_CPP:
        out = _backtester.run_backtest(np.ascontiguousarray(weights, float), np.ascontiguousarray(returns, float),
                                       cost_bps, slippage_bps, periods_per_year)
        return {k: (np.asarray(v) if not isinstance(v, dict) else dict(v)) for k, v in out.items()}
    log.warning("C++ backtester not built; using the NumPy reference implementation")
    return run_backtest_py(weights, returns, cost_bps, slippage_bps, periods_per_year)
