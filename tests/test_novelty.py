"""Tests for the two project-specific methods: headline novelty and event-conditional conformal."""

import numpy as np
import pandas as pd

from quantnews.eval import conformal as cp
from quantnews.sentiment.novelty import novelty_scores


def _unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_repeat_is_stale_and_new_story_is_fresh():
    d = np.array(["2020-01-01", "2020-01-02", "2020-01-02"], dtype="datetime64[D]")
    e = _unit([[1, 0, 0], [1, 0, 0], [0, 1, 0]])  # day 2 repeats day 1, plus one unrelated story
    nov = novelty_scores(d, e, window_days=5)
    assert nov[0] == 1.0  # nothing earlier
    assert nov[1] < 1e-6  # exact repeat
    assert abs(nov[2] - 1.0) < 1e-6  # orthogonal story


def test_novelty_is_causal_and_ignores_same_day_and_old_news():
    d = np.array(["2020-01-01", "2020-01-10", "2020-01-10"], dtype="datetime64[D]")
    e = _unit([[1, 0], [1, 0], [1, 0]])
    nov = novelty_scores(d, e, window_days=5)
    # day 1 is outside the 5-day window of day 10, and same-day headlines are not compared
    assert np.allclose(nov, 1.0)
    # changing a FUTURE embedding must not change an earlier score
    e2 = e.copy()
    e2[2] = _unit([[0, 1]])[0]
    assert novelty_scores(d, e2, 5)[0] == nov[0]


def test_mondrian_restores_coverage_inside_the_event_group():
    rng = np.random.default_rng(1)
    n_cal, n_test = 20000, 40000
    g_cal = (rng.random(n_cal) < 0.1).astype(int)
    g_test = (rng.random(n_test) < 0.1).astype(int)
    def scale(g):
        return np.where(g == 1, 3.0, 1.0)  # event days are 3x more volatile than the model thinks
    y_cal = rng.normal(size=n_cal) * scale(g_cal)
    y_test = rng.normal(size=n_test) * scale(g_test)
    scores = cp.normalized_scores(y_cal, np.zeros(n_cal), np.ones(n_cal))
    test = pd.DataFrame({"pred": 0.0, "sigma": 1.0, "y": y_test, "group": g_test,
                         "date": np.repeat(np.arange(n_test // 40), 40)})
    lo, hi = cp.static_intervals(test, scores, 0.2, "norm")
    pooled = cp.group_coverage(y_test, lo, hi, g_test)
    lo, hi = cp.mondrian_static_intervals(test, scores, g_cal, 0.2, "norm")
    mond = cp.group_coverage(y_test, lo, hi, g_test)
    assert pooled["event_coverage"] < 0.6  # marginal calibration fails on events
    assert abs(mond["event_coverage"] - 0.8) < 0.03 and abs(mond["normal_coverage"] - 0.8) < 0.02
    lo, hi = cp.mondrian_aci_intervals(test, scores, g_cal, 0.2, 0.005, "norm")
    aci = cp.group_coverage(y_test, lo, hi, g_test)
    assert abs(aci["event_coverage"] - 0.8) < 0.03
