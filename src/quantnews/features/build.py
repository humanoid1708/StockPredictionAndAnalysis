"""Feature panel: one row per (date, ticker), every feature computable at the close of ``date``.

Target ``y`` = log(close_{t+1} / close_t): the next-day log return.  We predict
returns rather than price levels because levels are non-stationary (a tree model
cannot extrapolate beyond the price range it saw in training, which is why the
v1 project produced R^2 = -1.98 on NVDA) and because a price-level R^2 of 0.97
is achieved by the trivial "tomorrow = today" forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantnews.data.news import align_to_trading_days, daily_sentiment, decay_fill
from quantnews.data.prices import trading_calendar

PRICE_FEATURES = [
    "r1", "r5", "r20", "mom60", "rv5", "rv20", "hl", "gap", "vol_z", "dist_ma20",
    "mkt_r1", "mkt_r5", "mkt_rv20",
]
FOLD_FEATURES = ["garch_vol", "regime_turb"]  # fitted inside each walk-forward fold
GRAPH_FEATURES = ["peer_lo_net", "peer_lo_decay"]  # news spillover over the fold's company graph
# Novelty-weighted news (see quantnews.sentiment.novelty): stale, re-reported headlines get little weight.
NOVELTY_FEATURES = ["nv_net", "nv_fresh", "nv_decay"]


def sentiment_cols(prefix: str) -> list[str]:
    return [f"{prefix}_net", f"{prefix}_n", f"{prefix}_decay", f"{prefix}_net5"]


FEATURE_SETS = {
    "price": PRICE_FEATURES + FOLD_FEATURES,
    "price+finbert": PRICE_FEATURES + FOLD_FEATURES + sentiment_cols("fb"),
    "price+lora": PRICE_FEATURES + FOLD_FEATURES + sentiment_cols("lo"),
    # Ablation: same features, but news dated D is allowed to inform the close of D (leaky).
    "price+lora_sameday": PRICE_FEATURES + FOLD_FEATURES + sentiment_cols("losd"),
    "price+lora+peers": PRICE_FEATURES + FOLD_FEATURES + sentiment_cols("lo") + GRAPH_FEATURES,
    "price+lora+novelty": PRICE_FEATURES + FOLD_FEATURES + sentiment_cols("lo") + NOVELTY_FEATURES,
}


def _price_features(prices: pd.DataFrame) -> pd.DataFrame:
    p = prices.sort_values(["ticker", "date"]).copy()
    g = p.groupby("ticker", group_keys=False)
    p["r1"] = np.log(p["close"] / g["close"].shift(1))
    g = p.groupby("ticker", group_keys=False)
    p["r5"] = g["r1"].transform(lambda s: s.rolling(5).sum())
    p["r20"] = g["r1"].transform(lambda s: s.rolling(20).sum())
    p["mom60"] = g["r1"].transform(lambda s: s.shift(20).rolling(40).sum())  # 3m momentum skipping last month
    p["rv5"] = g["r1"].transform(lambda s: s.rolling(5).std())
    p["rv20"] = g["r1"].transform(lambda s: s.rolling(20).std())
    p["hl"] = np.log(p["high"] / p["low"])
    p["gap"] = np.log(p["open"] / g["close"].shift(1))
    lv = np.log1p(p["volume"])
    p["vol_z"] = (lv - lv.groupby(p["ticker"]).transform(lambda s: s.rolling(20).mean())) / lv.groupby(
        p["ticker"]
    ).transform(lambda s: s.rolling(20).std()).replace(0, np.nan)
    p["dist_ma20"] = np.log(p["close"] / g["close"].transform(lambda s: s.rolling(20).mean()))
    p["y"] = g["close"].shift(-1).pipe(lambda nxt: np.log(nxt / p["close"]))

    mkt = p.groupby("date")["r1"].mean().rename("mkt_r1").to_frame()
    mkt["mkt_r5"] = mkt["mkt_r1"].rolling(5).sum()
    mkt["mkt_rv20"] = mkt["mkt_r1"].rolling(20).std()
    return p.merge(mkt, left_on="date", right_index=True, how="left")


def _sentiment_block(scored: pd.DataFrame, panel: pd.DataFrame, cal: pd.DatetimeIndex, src: str, mode: str,
                     prefix: str, lam: float) -> pd.DataFrame:
    s = scored.rename(columns={f"{src}_pos": "p_pos", f"{src}_neg": "p_neg", f"{src}_neu": "p_neu"})
    daily = daily_sentiment(s[["date", "ticker", "p_pos", "p_neg", "p_neu"]], cal, mode, prefix)
    m = panel[["date", "ticker"]].merge(daily, on=["date", "ticker"], how="left")
    has = m[f"{prefix}_n"].notna()
    m[f"{prefix}_n"] = np.log1p(m[f"{prefix}_n"].fillna(0))
    m[f"{prefix}_net"] = m[f"{prefix}_net"].fillna(0.0)
    m["_has"] = has
    out = []
    for _, d in m.groupby("ticker", sort=False):
        d = d.sort_values("date").copy()
        d[f"{prefix}_decay"] = decay_fill(d[f"{prefix}_net"], d["_has"], d["date"], lam)
        w = np.expm1(d[f"{prefix}_n"])
        d[f"{prefix}_net5"] = (d[f"{prefix}_net"] * w).rolling(5, min_periods=1).sum() / w.rolling(5, min_periods=1).sum().replace(0, np.nan)
        d[f"{prefix}_net5"] = d[f"{prefix}_net5"].fillna(0.0)
        out.append(d)
    m = pd.concat(out)
    return m[["date", "ticker", *sentiment_cols(prefix)]]


def _novelty_block(scored: pd.DataFrame, novelty: pd.DataFrame, panel: pd.DataFrame, cal: pd.DatetimeIndex,
                   lam: float) -> pd.DataFrame:
    """Per trading day (safe T+1 alignment):
    nv_net   = sum(novelty * net) / sum(novelty)   novelty-weighted LoRA tone
    nv_fresh = log(1 + sum(novelty))                effective number of fresh stories
    nv_decay = nv_net decayed toward 0 on days without fresh news."""
    nv = novelty[["date", "ticker", "headline", "novelty"]].copy()
    nv["date"] = pd.to_datetime(nv["date"])
    s = scored[["date", "ticker", "headline", "lo_pos", "lo_neg"]].copy()
    s["date"] = pd.to_datetime(s["date"]).dt.normalize()
    s = s.merge(nv, on=["date", "ticker", "headline"], how="left")
    s["novelty"] = s["novelty"].fillna(1.0)
    s["tday"] = align_to_trading_days(s["date"], cal, "safe")
    s = s.dropna(subset=["tday"])
    s["wnet"] = s["novelty"] * (s["lo_pos"] - s["lo_neg"])
    agg = s.groupby(["tday", "ticker"]).agg(w=("novelty", "sum"), wnet=("wnet", "sum")).reset_index()
    agg = agg.rename(columns={"tday": "date"})
    m = panel[["date", "ticker"]].merge(agg, on=["date", "ticker"], how="left")
    w = m["w"].fillna(0.0)
    m["nv_net"] = np.where(w > 1e-6, m["wnet"].fillna(0.0) / np.maximum(w, 1e-6), 0.0)
    m["nv_fresh"] = np.log1p(w)
    m["_has"] = w > 0.2  # at least one genuinely new story
    out = []
    for _, d in m.groupby("ticker", sort=False):
        d = d.sort_values("date").copy()
        d["nv_decay"] = decay_fill(d["nv_net"], d["_has"], d["date"], lam)
        out.append(d)
    return pd.concat(out)[["date", "ticker", *NOVELTY_FEATURES]]


def build_feature_panel(prices: pd.DataFrame, scored: pd.DataFrame, cfg: dict,
                        novelty: pd.DataFrame | None = None) -> pd.DataFrame:
    lam = cfg["news"]["decay_lambda"]
    cal = trading_calendar(prices)
    panel = _price_features(prices)
    for src, mode, prefix in [("fb", "safe", "fb"), ("lo", "safe", "lo"), ("lo", "same_day", "losd")]:
        panel = panel.merge(_sentiment_block(scored, panel, cal, src, mode, prefix, lam), on=["date", "ticker"], how="left")
    if novelty is None:  # e.g. unit tests: every headline counts as new
        novelty = scored[["date", "ticker", "headline"]].assign(novelty=1.0)
    panel = panel.merge(_novelty_block(scored, novelty, panel, cal, lam), on=["date", "ticker"], how="left")
    keep = ["date", "ticker", "close", "y", *PRICE_FEATURES, *{c for fs in FEATURE_SETS.values() for c in fs if c not in FOLD_FEATURES + GRAPH_FEATURES}]
    panel = panel[list(dict.fromkeys(keep))]
    panel = panel.dropna(subset=PRICE_FEATURES).reset_index(drop=True)
    return panel
