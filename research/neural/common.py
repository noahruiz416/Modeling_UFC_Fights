"""Shared pieces of the style and neural network study.

Every year is predicted by models fitted on earlier years only. All forecasts are log-odds that fighter a wins, so
swapping the two fighters flips the sign.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

import data
from ufcdata.modeling import model

df, Z = data.load()
y = df.target_a_win.to_numpy().astype(int)
yr = df.date.dt.year.to_numpy()
NAMES, SIDE, STY = model.FEATURES, data.SIDE, [*data.STYLE, *data.BODY]
FIRST, LAST = 2023, int(yr.max())  # the final test
_V3 = data.DATA / "neural_v3.npy"


def recency(year, rows):
    """Fight weights for a model fitted on January 1 of `year`. They halve every 8 years."""
    return (.5 ** ((pd.Timestamp(f"{year}-01-01") - df.date.iloc[rows]).dt.days / 365.25 / 8)).to_numpy()


def folds(first=FIRST, last=LAST):
    """year, training rows, test rows, training weights"""
    for year in range(first, last + 1):
        train = np.where(yr < year)[0]
        yield year, train, np.where(yr == year)[0], recency(year, train)


def logistic(extra=None, extra_c=None, first=FIRST, c=.01):
    """Version 3, optionally with extra columns that change sign when the fighters swap.

    extra    (n, k) array, or a function (year, train) -> (n, k) array for columns that must be fitted on earlier fights
    extra_c  separate penalty strength for the extra columns
    """
    out = np.full(len(y), np.nan)
    for year, train, test, w in folds(first):
        x = Z["X"]
        if extra is not None:
            e = extra(year, train) if callable(extra) else extra
            x = np.c_[x, e]
        sd = x[train].std(0)
        sd[sd == 0] = 1
        x = x / sd
        if extra_c:
            x[:, -e.shape[1]:] *= (extra_c / c) ** .5
        fit = LogisticRegression(C=c, fit_intercept=False, max_iter=3000).fit(x[train], y[train], sample_weight=w)
        out[test] = x[test] @ fit.coef_[0]
    return out


def losses(z):
    """Log loss of each fight."""
    return np.logaddexp(0, -(2 * y - 1) * z)


def version3():
    """Version 3's out-of-sample forecasts from 2008 on."""
    if _V3.exists() and len(z := np.load(_V3)) == len(y):
        return z
    z = logistic(first=2008)
    np.save(_V3, z)
    return z


V3 = version3()
