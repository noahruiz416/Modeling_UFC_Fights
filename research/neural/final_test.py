"""The one-time test of the seven finalists on 2023 to 2026. The plan was fixed beforehand, see PLAN.md.

    python research/neural/final_test.py

Takes about 11 minutes and writes final_scores.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import career_nets
import data
import fighter_vectors
import similar
import styles
import tabular_nets
from common import FIRST, V3, Z, df, folds, logistic, losses, y, yr

HERE = Path(__file__).parent
STATE = dict(seeds=range(5), epochs=40, wide=True, d=16, drop=.4, lr=.002, aux=.3)
PAIR = dict(depth=2, width=32, drop=.5, wd=3, inp="mix", sty=1, epochs=29)


def by_year(fit):
    z = np.full(len(y), np.nan)
    for year, train, test, w in folds():
        z[test] = fit(train, test, w)
    return z


def fighter_state():
    d = career_nets.bundle(df, Z, pd.read_parquet(data.DATA / "fighter_fights.parquet"))
    return by_year(lambda train, test, w: career_nets.fighter_state(d, train, test, w, **STATE))


def pair_network():
    return by_year(lambda train, test, w: tabular_nets.predict(
        "pair", PAIR, Z, y, yr, df.date, train, test, w, range(10)))


FINALISTS = {
    "Group label, three groups": lambda: logistic(styles.label_gap(3)),
    "Group label, four groups": lambda: logistic(styles.label_gap(4)),
    "22 style rates": lambda: logistic(styles.rate_gap()),
    "Vectors from fight history": lambda: logistic(fighter_vectors.vector_gap, extra_c=.01),
    "Results against similar opponents": similar.predict,
    "Fighter-state network correction": fighter_state,
    "Pair network with style rates": pair_network,
}


def score(name, z, draws=10_000):
    """Log loss, accuracy and gain over Version 3, with a 95% interval from resampling whole event dates."""
    k = yr >= FIRST
    gain, night = (losses(V3) - losses(z))[k], pd.factorize(df.date[k])[0]
    n = night.max() + 1
    w = np.random.default_rng(0).multinomial(n, np.ones(n) / n, draws)
    low, high = np.quantile((w @ np.bincount(night, gain, n)) / (w @ np.bincount(night, minlength=n)), [.025, .975])
    return dict(model=name, fights=k.sum(), log_loss=losses(z)[k].mean(), accuracy=((z > 0) == y)[k].mean(),
                gain=gain.mean(), low=low, high=high)


if __name__ == "__main__":
    rows = [score("Version 3", V3)]
    for name, fit in FINALISTS.items():
        rows.append(score(name, fit()))
        print({k: v if isinstance(v, str) else round(float(v), 4) for k, v in rows[-1].items()}, flush=True)
    pd.DataFrame(rows).round(6).to_csv(HERE / "final_scores.csv", index=False)
