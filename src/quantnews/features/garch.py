"""GARCH(1,1) conditional-volatility features without look-ahead.

Parameters (mu, omega, alpha, beta) are estimated by maximum likelihood with the
``arch`` package on the training window only.  The variance recursion

    sigma2_{t+1} = omega + alpha * (r_t - mu)^2 + beta * sigma2_t

is then run forward through the whole series with those frozen parameters, so
the feature at the close of day t (the one-step-ahead volatility forecast) only
uses returns up to and including t.
"""

from __future__ import annotations

import warnings

import numpy as np


def fit_garch(returns: np.ndarray) -> dict:
    """Fit GARCH(1,1) with constant mean on (percent) returns.  Falls back to an
    EWMA-like parameter set if the optimiser fails (short or degenerate series)."""
    from arch import arch_model

    r = returns[np.isfinite(returns)] * 100.0
    if len(r) < 250:
        v = np.var(r) if len(r) else 1.0
        return {"mu": float(np.mean(r)) if len(r) else 0.0, "omega": 0.06 * v, "alpha": 0.06, "beta": 0.88}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="normal", rescale=False).fit(disp="off")
    p = res.params
    out = {"mu": float(p["mu"]), "omega": float(p["omega"]), "alpha": float(p["alpha[1]"]), "beta": float(p["beta[1]"])}
    if not np.isfinite(list(out.values())).all() or out["alpha"] + out["beta"] >= 0.9999:
        v = np.var(r)
        out = {"mu": float(np.mean(r)), "omega": 0.06 * v * (1 - 0.94), "alpha": 0.06, "beta": 0.94 - 0.06}
    return out


def garch_filter(returns: np.ndarray, params: dict) -> np.ndarray:
    """One-step-ahead conditional volatility forecast (in return units, not percent).
    out[t] = sigma_{t+1 | t}.  NaN returns leave the variance unchanged (holiday / pre-IPO)."""
    mu, om, al, be = params["mu"], params["omega"], params["alpha"], params["beta"]
    uncond = om / max(1e-8, 1 - al - be)
    s2 = uncond
    out = np.full(len(returns), np.nan)
    for t, r in enumerate(returns):
        if np.isfinite(r):
            e = r * 100.0 - mu
            s2 = om + al * e * e + be * s2
            out[t] = np.sqrt(s2) / 100.0
    return out
