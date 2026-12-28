"""How a fighter has done against past opponents who fought like the next one.

For each past fight, take the result (1 or 0) minus the probability Version 3 gave at the time. Average those, giving more
weight to opponents whose 18 style rates are close to the next opponent's. A second average ignores style and serves
as a control. Both enter as a small correction to Version 3's log-odds.
"""
from collections import defaultdict

import numpy as np

from common import FIRST, LAST, V3, Z, df, losses, recency, y, yr

RATES, SHARPNESS, START = 18, 3., 2012
PENALTIES = (3000, 1000, 300, 100, 30, 10)
known = np.isfinite(V3)
p3 = 1 / (1 + np.exp(-V3))
date = df.date.to_numpy()


def past_pairs():
    """(fight, side, earlier fight, side in it) for every fighter. Side 0 is fighter a."""
    seen, out = defaultdict(list), []
    for i, ids in enumerate(zip(df.a_id, df.b_id)):
        for side, f in enumerate(ids):
            out += [(i, side, j, q) for j, q in seen[f] if date[j] < date[i]]
        if known[i]:
            for side, f in enumerate(ids):
                seen[f].append((i, side))
    return np.array(out).T


def history(year, pairs):
    """(n, 2) columns, a minus b: past results against anyone, and against similar opponents."""
    before = yr < year
    s = np.r_[Z["SA"][before], Z["SB"][before]][:, :RATES].astype(float)
    a, b = (((Z[k][:, :RATES] - s.mean(0)) / s.std(0)).clip(-4, 4) for k in ("SA", "SB"))
    i, side, j, q = pairs
    surprise = (y - p3)[j] * np.where(q == 0, 1, -1)
    nxt = np.where((side == 0)[:, None], b[i], a[i])
    old = np.where((q == 0)[:, None], b[j], a[j])
    d = ((nxt - old) ** 2).sum(1)

    def average(w, prior):
        key, size = 2 * i + side, 2 * len(y)
        h = np.bincount(key, w * surprise, size) / (np.bincount(key, w, size) + prior)
        return h[0::2] - h[1::2]

    # the scale of "close" is the median distance over all pairs. It uses no results
    return np.c_[average(np.ones(len(d)), 3), average(np.exp(-SHARPNESS * d / np.median(d)), 1)]


def correction(x, won, start, w, penalty):
    """Weights b for logit = start + x @ b, by penalized logistic regression."""
    b = np.zeros(x.shape[1])
    for _ in range(10):
        p = 1 / (1 + np.exp(-start - x @ b))
        hess = (x * (w * p * (1 - p))[:, None]).T @ x + penalty * np.eye(len(b))
        b += np.linalg.solve(hess, x.T @ (w * (won - p)) - penalty * b)
    return b


def predict(first=FIRST):
    """The penalty for each year is the one that did best on earlier years."""
    pairs, out = past_pairs(), np.full((len(PENALTIES), len(y)), np.nan)
    z = np.full(len(y), np.nan)
    for year in range(START, LAST + 1):
        train, test = known & (yr < year), yr == year
        x = history(year, pairs)
        x = x / (x[train] ** 2).mean(0) ** .5
        w = recency(year, train)
        for k, penalty in enumerate(PENALTIES):
            out[k, test] = V3[test] + x[test] @ correction(x[train], y[train], V3[train], w, penalty)
        if year >= first:
            past = (yr >= START) & (yr < year)
            z[test] = out[losses(out)[:, past].mean(1).argmin(), test]
    return z
