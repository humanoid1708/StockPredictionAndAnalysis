"""Walk-forward (expanding-window) cross-validation with embargo gaps.

For each test year Y:

    |------------- train ------------|-gap-|---- val (252d) ----|-gap-|--- test: year Y ---|
    first date                                                       Jan 1st Y         Dec 31st Y

* Train and validation always precede the test block (no shuffling, no future data).
* ``embargo`` trading days are dropped between blocks so that labels and rolling
  features near a boundary cannot overlap the next block (Lopez de Prado's
  purging/embargo idea; with a 1-day label it mainly guards the 20/60-day features).
* Validation is used only for early stopping, hyper-parameter selection and
  conformal calibration; test years are touched exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    test_year: int
    train: tuple[pd.Timestamp, pd.Timestamp]
    val: tuple[pd.Timestamp, pd.Timestamp]
    test: tuple[pd.Timestamp, pd.Timestamp]

    def masks(self, dates: pd.Series) -> dict[str, np.ndarray]:
        d = pd.to_datetime(dates)
        return {k: ((d >= a) & (d <= b)).to_numpy() for k, (a, b) in
                (("train", self.train), ("val", self.val), ("test", self.test))}


def walk_forward_folds(calendar: pd.DatetimeIndex, first_test_year: int, last_test_year: int,
                       embargo: int, val_days: int) -> list[Fold]:
    cal = pd.DatetimeIndex(np.sort(calendar.unique()))
    folds = []
    for y in range(first_test_year, last_test_year + 1):
        in_year = cal[(cal.year == y)]
        if len(in_year) == 0:
            continue
        t0 = cal.get_loc(in_year[0])
        val_end_i = t0 - embargo - 1
        val_start_i = val_end_i - val_days + 1
        train_end_i = val_start_i - embargo - 1
        if train_end_i < 252:
            raise ValueError(f"not enough history before {y}")
        folds.append(Fold(y, (cal[0], cal[train_end_i]), (cal[val_start_i], cal[val_end_i]), (in_year[0], in_year[-1])))
    return folds
