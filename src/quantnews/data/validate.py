"""Data-quality contracts enforced with Pandera before anything is modelled."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

PRICE_SCHEMA = DataFrameSchema(
    {
        "date": Column("datetime64[ns]"),
        "ticker": Column(str),
        "open": Column(float, Check.gt(0)),
        "high": Column(float, Check.gt(0)),
        "low": Column(float, Check.gt(0)),
        "close": Column(float, Check.gt(0)),
        "volume": Column(float, Check.ge(0), coerce=True),
    },
    checks=[
        Check(lambda d: (d["high"] >= d["low"] * 0.999).all(), error="high < low"),
        Check(lambda d: ~d.duplicated(["date", "ticker"]).any(), error="duplicate (date, ticker)"),
    ],
    strict=False,
)


def check_no_split_artifacts(prices: pd.DataFrame, max_abs_logret: float = 0.6) -> pd.DataFrame:
    """Flag daily log moves larger than ``max_abs_logret`` (~ -45% / +82%).  On adjusted
    data these essentially never happen for large caps; on unadjusted data every split does."""
    p = prices.sort_values(["ticker", "date"]).copy()
    p["lr"] = np.log(p["close"] / p.groupby("ticker")["close"].shift(1))
    return p.loc[p["lr"].abs() > max_abs_logret, ["date", "ticker", "lr"]]


def validate_prices(prices: pd.DataFrame) -> pd.DataFrame:
    PRICE_SCHEMA.validate(prices, lazy=True)
    bad = check_no_split_artifacts(prices)
    if len(bad):
        raise pa.errors.SchemaError(PRICE_SCHEMA, prices, f"suspicious jumps (unadjusted split?):\n{bad}")
    return prices


SENTIMENT_SCHEMA = DataFrameSchema(
    {
        "p_pos": Column(float, Check.in_range(0, 1), coerce=True),
        "p_neg": Column(float, Check.in_range(0, 1), coerce=True),
        "p_neu": Column(float, Check.in_range(0, 1), coerce=True),
    },
    checks=[Check(lambda d: ((d["p_pos"] + d["p_neg"] + d["p_neu"]) - 1).abs().max() < 1e-3, error="probs must sum to 1")],
    strict=False,
)
