"""Fighter archetypes: which of six groups a fighter's career statistics are closest to.

The groups come from k-means on the career rates of fighters with at least five UFC fights. The centers are saved in
archetypes.json so that names stay put when new fights arrive. Run `python -m ufcdata.modeling.archetypes` to fit them again.
Archetypes describe a fighter. They are not used in the predictions, because they did not improve them.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

FILE = Path(__file__).with_name("archetypes.json")
MIN_FIGHTS = 5
PRIOR = 2  # each career is pulled toward the UFC average by this many average fights
NAMES = ["Mauler", "Knockout artist", "Brawler", "Submission hunter", "Point fighter", "Technical kicker"]
TOTALS = ["fights", "ko", "sub", "dec", "duration_seconds", "kd", "sub_att", "ctrl_seconds", "opp_ctrl_seconds",
          "td_landed", "sig_landed", "sig_attempted", "opp_sig_landed", "ground_landed", "clinch_attempted",
          "leg_attempted", "body_attempted"]
RATES = ["knockout wins", "submission wins", "decision wins", "knockdowns", "submission attempts", "takedowns",
         "control time", "time controlled", "ground strikes", "strikes thrown", "accuracy", "strikes absorbed",
         "clinch striking", "leg kicks", "body strikes", "fight length"]


def fights(table: pd.DataFrame) -> pd.DataFrame:
    """One row per fighter per bout with the numbers that get added up."""
    f = table[table.sig_attempted.notna() & (table.duration_seconds > 0)].sort_values(["date", "fight_id", "fighter_id"])
    won = f.result == "win"
    f = f.assign(fights=1, ko=won & (f.method == "KO/TKO"), sub=won & (f.method == "Submission"),
                 dec=won & (f.method == "Decision"))
    f[TOTALS] = f[TOTALS].astype(float).fillna(0)
    return f[["fighter_id", "fighter", "date", *TOTALS]].reset_index(drop=True)


def rates(totals: np.ndarray, average: np.ndarray) -> np.ndarray:
    """(n, 17) career totals -> (n, 16) career rates, on a square-root scale to tame extreme values."""
    t = dict(zip(TOTALS, (np.atleast_2d(totals) + PRIOR * average).T))
    minutes, thrown = t["duration_seconds"] / 60, t["sig_attempted"]
    return np.sqrt(np.column_stack([
        t["ko"] / t["fights"], t["sub"] / t["fights"], t["dec"] / t["fights"], t["kd"] / minutes,
        t["sub_att"] / minutes, t["td_landed"] / minutes, t["ctrl_seconds"] / t["duration_seconds"],
        t["opp_ctrl_seconds"] / t["duration_seconds"], t["ground_landed"] / minutes, thrown / minutes,
        t["sig_landed"] / thrown, t["opp_sig_landed"] / minutes, t["clinch_attempted"] / thrown,
        t["leg_attempted"] / thrown, t["body_attempted"] / thrown, minutes / t["fights"]]))


def careers(f: pd.DataFrame) -> pd.DataFrame:
    t = f.groupby("fighter_id")[TOTALS].sum()
    return t[t.fights >= MIN_FIGHTS]


class Groups:
    def __init__(self, average, mean, sd, centers):
        self.average, self.mean, self.sd, self.centers = map(np.asarray, (average, mean, sd, centers))

    @classmethod
    def fit(cls, totals: np.ndarray, average: np.ndarray, k: int = len(NAMES), seed: int = 0) -> "Groups":
        r = rates(totals, average)
        g = cls(average, r.mean(0), r.std(0), np.zeros((k, r.shape[1])))
        g.centers = KMeans(k, n_init=20, random_state=seed).fit(g.scale(totals)).cluster_centers_
        return g

    @classmethod
    def load(cls) -> "Groups":
        return cls(**json.loads(FILE.read_text()))

    def save(self) -> None:
        FILE.write_text(json.dumps({k: np.round(v, 6).tolist() for k, v in vars(self).items()}) + "\n")

    def scale(self, totals) -> np.ndarray:
        """Career rates in standard deviations from the average fighter."""
        return ((rates(totals, self.average) - self.mean) / self.sd).clip(-3.5, 3.5)

    def distance(self, totals) -> np.ndarray:
        return ((self.scale(totals)[:, None] - self.centers) ** 2).sum(2)

    def nearest(self, totals) -> np.ndarray:
        return self.distance(totals).argmin(1)


def shares(g: Groups, rows: np.ndarray, rng, draws: int = 200) -> np.ndarray:
    """How often a fighter lands in each group when their own fights are drawn again at random."""
    picks = rng.multinomial(len(rows), np.full(len(rows), 1 / len(rows)), draws)
    return np.bincount(g.nearest(picks @ rows), minlength=len(g.centers)) / draws


def describe(table: pd.DataFrame) -> dict:
    """fighter_id -> archetype, how firmly it fits, the numbers behind it and similar fighters. This feeds the app."""
    g, f = Groups.load(), fights(table)
    t, names = careers(f), f.groupby("fighter_id").fighter.last()
    x = g.scale(t.to_numpy())
    pct = pd.DataFrame(x).rank(pct=True).to_numpy() * 100
    rows, rng, out = dict(list(f.groupby("fighter_id"))), np.random.default_rng(0), {}
    for i, fid in enumerate(t.index):
        s = shares(g, rows[fid][TOTALS].to_numpy(), rng)
        k = int(g.nearest(t.to_numpy()[[i]])[0])
        other = int(np.argsort(-np.where(np.arange(len(s)) == k, -1, s))[0])
        # The habits that mark this archetype, strongest first for this fighter
        habits = sorted(np.argsort(-g.centers[k])[:5], key=lambda j: -pct[i, j])[:3]
        near = np.argsort(((x - x[i]) ** 2).sum(1))[1:4]
        out[fid] = [k, round(float(s[k]), 2), other if s[other] >= .15 else None, round(float(s[other]), 2),
                    [[int(j), min(99, int(pct[i, j]))] for j in habits], [names[t.index[j]] for j in near]]
    return out


def refit() -> Groups:
    from .. import store
    f = fights(pd.read_parquet(store.DATA_DIR / "processed" / "fighter_fights.parquet"))
    g = Groups.fit(careers(f).to_numpy(), f[TOTALS].mean().to_numpy())
    # Put the groups in the order of NAMES by the habit each is known for
    left, order = list(range(len(NAMES))), []
    for habit in ("takedowns", "submission wins", "knockdowns", "knockdowns", "leg kicks"):
        k = max(left, key=lambda c: g.centers[c, RATES.index(habit)])
        order.append(k)
        left.remove(k)
    order += left
    mauler, sub, first, second, kicker, last = order
    # Two groups knock people down. The one with the shorter fights holds the knockout artists
    power = sorted([first, second], key=lambda c: g.centers[c, RATES.index("fight length")])
    g.centers = g.centers[[mauler, power[0], power[1], sub, last, kicker]]
    return g


if __name__ == "__main__":
    g = refit()
    print(pd.DataFrame(g.centers, NAMES, RATES).round(1).T.to_string())
    g.save()
