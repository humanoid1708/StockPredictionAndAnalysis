"""Tests that guard against look-ahead bias - the most common way a backtest lies."""

import numpy as np
import pandas as pd

from quantnews.data.news import align_to_trading_days, decay_fill
from quantnews.eval.cv import walk_forward_folds
from quantnews.features.garch import garch_filter
from quantnews.features.regime import forward_filter

CAL = pd.bdate_range("2015-01-01", "2023-12-31")


def test_safe_alignment_is_strictly_after_news_date():
    dates = pd.Series(pd.to_datetime(["2020-03-02", "2020-03-06", "2020-03-07"]))  # Mon, Fri, Sat
    safe = align_to_trading_days(dates, CAL, "safe")
    assert list(safe.dt.strftime("%Y-%m-%d")) == ["2020-03-03", "2020-03-09", "2020-03-09"]
    assert (safe > dates).all()


def test_same_day_alignment_is_the_leaky_variant():
    dates = pd.Series(pd.to_datetime(["2020-03-02", "2020-03-07"]))
    same = align_to_trading_days(dates, CAL, "same_day")
    assert list(same.dt.strftime("%Y-%m-%d")) == ["2020-03-02", "2020-03-09"]


def test_decay_fill_is_causal():
    d = pd.Series(pd.bdate_range("2020-01-01", periods=6))
    v = pd.Series([0.0, 0.8, 0.0, 0.0, -0.5, 0.0])
    has = pd.Series([False, True, False, False, True, False])
    out = decay_fill(v, has, d, lam=0.1)
    assert out[0] == 0.0  # nothing known yet
    assert out[1] == 0.8
    assert 0 < out[3] < out[2] < 0.8  # decays toward 0
    # changing the future must not change the past
    v2 = v.copy()
    v2.iloc[4] = 0.9
    assert np.allclose(decay_fill(v2, has, d, 0.1)[:4], out[:4])


def test_walk_forward_blocks_are_ordered_and_embargoed():
    folds = walk_forward_folds(CAL, 2018, 2023, embargo=5, val_days=252)
    assert [f.test_year for f in folds] == list(range(2018, 2024))
    for f in folds:
        assert f.train[1] < f.val[0] < f.val[1] < f.test[0]
        gap1 = len(CAL[(CAL > f.train[1]) & (CAL < f.val[0])])
        gap2 = len(CAL[(CAL > f.val[1]) & (CAL < f.test[0])])
        assert gap1 == 5 and gap2 == 5
        assert f.test[0].year == f.test[1].year == f.test_year


def test_hmm_forward_filter_is_prefix_invariant():
    """Filtered probabilities at t must not change when future observations are appended
    (smoothed forward-backward probabilities would fail this test)."""
    rng = np.random.default_rng(0)
    x = rng.normal(0, 0.01, 300)
    params = {"start": np.array([0.5, 0.5]), "trans": np.array([[0.97, 0.03], [0.05, 0.95]]),
              "mean": np.array([0.05, -0.1]), "sd": np.array([0.7, 2.0])}
    full = forward_filter(x, params)
    prefix = forward_filter(x[:200], params)
    assert np.allclose(full[:200], prefix)
    assert np.allclose(full.sum(1), 1)


def test_garch_filter_is_prefix_invariant_and_positive():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.015, 500)
    p = {"mu": 0.03, "omega": 0.02, "alpha": 0.08, "beta": 0.9}
    full, pre = garch_filter(r, p), garch_filter(r[:300], p)
    assert np.allclose(full[:300], pre)
    assert (full > 0).all()


def test_garch_filter_matches_arch_package():
    """Our recursion must reproduce arch's conditional volatility for the same parameters.
    Parameters are fixed (not estimated) so the test does not depend on the optimiser,
    which can land on different, near-degenerate solutions on different platforms."""
    from arch import arch_model

    mu, om, al, be = 0.05, 0.02, 0.08, 0.90  # percent units, persistence 0.98
    rng = np.random.default_rng(2)
    n, s2, r = 1500, om / (1 - al - be), np.empty(1500)
    for t in range(n):  # simulate a genuine GARCH(1,1) process
        r[t] = mu + np.sqrt(s2) * rng.standard_t(6) / np.sqrt(1.5)
        s2 = om + al * (r[t] - mu) ** 2 + be * s2
    r = r / 100
    res = arch_model(r * 100, mean="Constant", vol="GARCH", p=1, q=1, rescale=False).fix([mu, om, al, be])
    ours = garch_filter(r, {"mu": mu, "omega": om, "alpha": al, "beta": be})  # sigma_{t+1|t}
    theirs = res.conditional_volatility / 100  # sigma_{t|t-1}
    assert np.allclose(ours[300:-1], theirs[301:], rtol=1e-6)  # identical once the different start values have decayed
