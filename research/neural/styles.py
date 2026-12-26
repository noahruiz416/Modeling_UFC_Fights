"""Style groups: k-means on 12 rates that say how a fighter fights, not how well.

Groups are fitted on earlier fights only. Fighters with fewer than three UFC fights get no group.
"""
import numpy as np
from sklearn.cluster import KMeans

from common import SIDE, STY, Z, y

RATES = ["volume", "distance", "clinch", "ground", "leg", "body", "takedown tries", "submission tries", "control",
         "volume faced", "controlled", "fight length"]
MIN_FIGHTS = 3
n = len(y)
_rates = np.r_[Z["SA"], Z["SB"]].astype(float)
_fights = np.expm1(np.r_[Z["A"], Z["B"]].astype(float)[:, SIDE.index("log_fights")]).round().astype(int)


def labels(train, k=3, seed=0):
    """(n, k) one-hot group of fighter a and of fighter b. All zeros when a fighter has no group.

    Groups run from the most distance striking to the most takedowns, so with k=3 they are distance strikers,
    clinch fighters and wrestlers.
    """
    fit = np.zeros(2 * n, bool)
    fit[train] = fit[np.asarray(train) + n] = True
    fit &= _fights >= MIN_FIGHTS
    x = np.where(np.isnan(_rates), np.nanmedian(_rates[fit], 0), _rates)
    sd = x[fit].std(0)
    sd[sd == 0] = 1
    x = ((x - x[fit].mean(0)) / sd).clip(-4, 4)
    how = x[:, [STY.index(r) for r in RATES]]
    centers = KMeans(k, n_init=10, random_state=seed).fit(how[fit]).cluster_centers_
    group = ((how[:, None] - centers) ** 2).sum(2).argmin(1)
    lean = x[:, STY.index("distance")] - x[:, STY.index("takedown tries")]
    order = np.argsort([-lean[fit & (group == g)].mean() for g in range(k)])
    hot = (group[:, None] == order) * (_fights >= MIN_FIGHTS)[:, None].astype(float)
    return hot[:n], hot[n:]


def label_gap(k):
    """Extra columns for the logistic regression: a's group minus b's group."""
    def columns(year, train):
        a, b = labels(train, k)
        return a - b
    return columns


def rate_gap():
    """The 22 style rates themselves, a minus b."""
    return np.nan_to_num(Z["SA"] - Z["SB"])
