"""Market-regime probabilities from a Gaussian Hidden Markov Model.

The HMM (2 states: calm / turbulent) is fitted with EM (``hmmlearn``) on the
equal-weighted market return over the training window.

Leakage trap: ``GaussianHMM.predict_proba`` runs the forward-BACKWARD algorithm,
i.e. returns smoothed probabilities P(state_t | x_1..x_T) that use future
observations.  We implement the forward recursion ourselves to get filtered
probabilities P(state_t | x_1..x_t), which are available in real time.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def fit_hmm(x: np.ndarray, n_states: int = 2, seed: int = 0) -> dict:
    from hmmlearn.hmm import GaussianHMM

    x = x[np.isfinite(x)].reshape(-1, 1) * 100.0
    best, best_ll = None, -np.inf
    for s in range(3):  # EM is sensitive to initialisation: keep the best of 3 restarts
        m = GaussianHMM(n_components=n_states, covariance_type="full", n_iter=200, random_state=seed + s)
        m.fit(x)
        ll = m.score(x)
        if ll > best_ll:
            best, best_ll = m, ll
    sd = np.sqrt(best.covars_.reshape(n_states))
    order = np.argsort(sd)  # state 0 = calm (lowest vol), last = turbulent
    return {
        "start": best.startprob_[order],
        "trans": best.transmat_[np.ix_(order, order)],
        "mean": best.means_.reshape(n_states)[order],
        "sd": sd[order],
    }


def forward_filter(x: np.ndarray, params: dict) -> np.ndarray:
    """Filtered state probabilities, shape (T, K).  Missing observations only propagate."""
    A, mu, sd = params["trans"], params["mean"], params["sd"]
    alpha = params["start"].copy()
    out = np.zeros((len(x), len(mu)))
    for t, xt in enumerate(x):
        pred = alpha @ A if t > 0 else alpha
        if np.isfinite(xt):
            lik = norm.pdf(xt * 100.0, mu, sd)
            a = pred * lik
            s = a.sum()
            alpha = a / s if s > 0 else pred
        else:
            alpha = pred
        out[t] = alpha
    return out
