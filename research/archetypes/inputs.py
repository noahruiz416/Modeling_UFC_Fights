"""Does knowing the archetypes improve the forecast? Writes input_scores.csv and matchups.csv. Takes about four minutes.

There is no look-ahead: groups are fitted on careers before January 1 of the test year, and each
fighter is placed using only fights before the one being predicted.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "neural"))
import common as c  # noqa: E402
from ufcdata import store  # noqa: E402
from ufcdata.modeling import archetypes as a  # noqa: E402

FIRST, ENOUGH = 2017, 3
f = a.fights(pd.read_parquet(store.DATA_DIR / "processed" / "fighter_fights.parquet"))
CAREER = {k: (g.date.to_numpy(), np.vstack([np.zeros(len(a.TOTALS)), g[a.TOTALS].cumsum().to_numpy()]))
          for k, g in f.groupby("fighter_id")}
K, NOW = len(a.NAMES), a.Groups.load()
_kinds = {}
np.seterr(invalid="ignore")  # years outside the test have no forecast


def before(fid, day):
    if fid not in CAREER:
        return np.zeros(len(a.TOTALS))
    days, sums = CAREER[fid]
    return sums[np.searchsorted(days, day)]


SIDES = [np.array([before(i, d) for i, d in zip(ids, c.df.date.to_numpy())]) for ids in (c.df.a_id, c.df.b_id)]


def kinds(year):
    """One-hot archetype and partial membership for both fighters of every bout, as known in `year`."""
    if year not in _kinds:
        s = np.array([before(i, np.datetime64(f"{year}-01-01")) for i in CAREER])
        average = s.sum(0) / s[:, 0].sum()
        s = s[s[:, 0] >= a.MIN_FIGHTS]
        g = a.Groups.fit(s, average)
        # Refitted groups come out in any order, so match each one to the nearest group of today
        centers = (g.centers * g.sd + g.mean - NOW.mean) / NOW.sd
        _, order = linear_sum_assignment(((NOW.centers[:, None] - centers) ** 2).sum(2))
        g.centers = g.centers[order]
        d = np.sort(g.distance(s), 1)
        width = np.median(d[:, 1] - d[:, 0])
        out = []
        for side in SIDES:
            d = g.distance(side)
            part = np.exp(-(d - d.min(1, keepdims=True)) / width)
            out.append((np.eye(K)[d.argmin(1)] * (side[:, [0]] >= ENOUGH), part / part.sum(1, keepdims=True)))
        _kinds[year] = out
    return _kinds[year]


def pairs(p, q):
    return np.column_stack([p[:, i] * q[:, j] - p[:, j] * q[:, i] for i in range(K) for j in range(i)])


def label(year, train):
    (p, _), (q, _) = kinds(year)
    return p - q


def partial(year, train):
    (_, p), (_, q) = kinds(year)
    return p - q


def matchup(year, train):
    (p, _), (q, _) = kinds(year)
    return np.c_[p - q, pairs(p, q)]


def partial_matchup(year, train):
    (_, p), (_, q) = kinds(year)
    return np.c_[p - q, pairs(p, q)]


def own_weights(year, train):
    (_, p), (_, q) = kinds(year)
    mix = (p + q) / 2
    main = c.Z["X"][:, [c.NAMES.index(n) for n in ("rating", "pm_bt", "adj_strike", "adj_grapple", "age", "abt")]]
    return np.c_[p - q, (main[:, :, None] * (mix - mix[train].mean(0))[:, None]).reshape(len(main), -1)]


def main():
    chance = lambda z: 1 / (1 + np.exp(-z))
    stages = {"2017 to 2022": (c.yr >= 2017) & (c.yr < 2023), "2023 to 2026": c.yr >= 2023}
    days, rng, out = c.df.date.to_numpy(), np.random.default_rng(1), []

    def score(name, z, base):
        for stage, k in stages.items():
            gain, flip = (c.losses(base) - c.losses(z))[k], ((z > 0) != (base > 0))[k]
            _, event = np.unique(days[k], return_inverse=True)
            s, n = np.bincount(event, gain), np.bincount(event)
            w = rng.multinomial(len(n), np.full(len(n), 1 / len(n)), 4000)
            low, high = np.percentile(w @ s / (w @ n), [2.5, 97.5])
            right = ((z > 0) == c.y)[k]
            out.append((name, stage, k.sum(), c.losses(z)[k].mean(), right.mean(), gain.mean(), low, high,
                        100 * np.abs(chance(z) - chance(base))[k].mean(), flip.sum(), right[flip].sum()))
        print(name, [round(float(v), 4) for v in out[-1][3:]], flush=True)

    score("Version 3", c.V3, c.V3)
    for name, extra in {"Archetype": label, "Partial membership": partial, "Archetype matchup": matchup,
                        "Partial membership matchup": partial_matchup, "Own weights for each archetype": own_weights}.items():
        score("Version 3 + " + name, c.logistic(extra, first=FIRST), c.V3)
    full, coin = c.Z["X"], np.zeros(len(c.y))
    for name, cols in {"Rating": ["rating"], "Rating and age": ["rating", "age", "over_33"]}.items():
        c.Z["X"] = full[:, [c.NAMES.index(n) for n in cols]]
        base = c.logistic(first=FIRST)
        score(name, base, coin)
        score(name + " + Archetype", c.logistic(label, first=FIRST), base)
    c.Z["X"] = full
    # The archetype and nothing else, on fights where both fighters have one
    z = np.full(len(c.y), np.nan)
    for year, train, test, w in c.folds(FIRST):
        e = label(year, train)
        z[test] = e[test] @ LogisticRegression(C=.01, fit_intercept=False).fit(e[train], c.y[train], sample_weight=w).coef_[0]
    both = (SIDES[0][:, 0] >= ENOUGH) & (SIDES[1][:, 0] >= ENOUGH)
    differ = np.zeros(len(c.y), bool)
    for year in range(FIRST, c.LAST + 1):
        (p, _), (q, _) = kinds(year)
        differ |= (c.yr == year) & both & (p.argmax(1) != q.argmax(1))
    for stage, k in stages.items():
        m = k & differ
        print("archetype alone,", stage, "different archetypes:", m.sum(), "accuracy %.3f" % ((z > 0) == c.y)[m].mean(), "Version 3 on the same %.3f" % ((c.V3 > 0) == c.y)[m].mean())
    pd.DataFrame(out, columns=["model", "stage", "fights", "log_loss", "accuracy", "gain", "low", "high",
                               "average_move_points", "picks_changed", "changed_and_right"]).round(5).to_csv(HERE / "input_scores.csv", index=False)

    rows = []
    for stage, k in stages.items():
        won, said, n = np.zeros((3, K, K))
        for year in range(FIRST, c.LAST + 1):
            (p, _), (q, _) = kinds(year)
            for i in np.where(k & both & (c.yr == year))[0]:
                u, v, pa = p[i].argmax(), q[i].argmax(), chance(c.V3[i])
                for s, t, w, e in ((u, v, c.y[i], pa), (v, u, 1 - c.y[i], 1 - pa)):
                    won[s, t] += w
                    said[s, t] += e
                    n[s, t] += 1
        rows += [(stage, a.NAMES[i], a.NAMES[j], int(n[i, j]), said[i, j] / n[i, j], won[i, j] / n[i, j]) for i in range(K) for j in range(K) if i != j]
        o = ~np.eye(K, dtype=bool)
        rows += [(stage, a.NAMES[i], "Any other", int(n[i][o[i]].sum()), said[i][o[i]].sum() / n[i][o[i]].sum(), won[i][o[i]].sum() / n[i][o[i]].sum()) for i in range(K)]
    m = pd.DataFrame(rows, columns=["stage", "archetype", "against", "fights", "version_3_expected", "won"]).round(4)
    m.to_csv(HERE / "matchups.csv", index=False)
    print(m[m.against == "Any other"].to_string())
    m["gap"], m["se"] = m.won - m.version_3_expected, .48 / m.fights ** .5
    print(m[m.against != "Any other"].assign(z=lambda d: d.gap / d.se).pivot_table(index=["archetype", "against"], columns="stage", values=["gap", "z", "fights"]).round(3).to_string())


if __name__ == "__main__":
    main()
