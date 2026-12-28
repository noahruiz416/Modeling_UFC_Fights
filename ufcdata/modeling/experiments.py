"""Every experiment uses walk-forward validation: each year is predicted by a model trained only on earlier years.

To try your own, add an entry to EXPERIMENTS and run `python -m ufcdata experiments`.
Select on 2017-2022. The 2023+ column is the holdout, which is there to confirm the selected model and not to select it.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import model, ratings

CHOOSE, CHECK = (2017, 2022), 2023
G = model.V2_GROUPS
CORNER = {"Red corner": model.CORNER}


def _with(name=None, features=(), C=0.01, corner=True):
    return {"groups": G | ({name: list(features)} if name else {}) | (CORNER if corner else {}), "C": C}


EXPERIMENTS = {
    "V.2": model.V2,
    "V.2 + red corner": _with(),
    "V.2 + red corner + opponent-adjusted stats": _with("Adjusted", ratings.PM),
    "V.2 + red corner + skill gaps": _with("Skills", ratings.SK),
    "V.2 + red corner + pre-UFC record": _with("Record", ratings.PRE),
    "V.2 + red corner + all-promotion rating": _with("Career", ratings.CAREER),
    "V.3": model.V3,
    "V.3 without the red corner": {"groups": {k: v for k, v in model.GROUPS.items() if k != "Red corner"}, "C": 0.01},
}


def loss(p, y):
    return -np.log(np.where(y == 1, p, 1 - p))


def _linear(job):
    df, spec = job
    return model.backtest(df, CHOOSE[0], spec).a_win


def _xgb(df):
    """The V.3 features in XGBoost, trained on both orderings of every fight and averaged."""
    from xgboost import XGBClassifier
    X = df[model.columns(model.FEATURES)].astype(float).to_numpy()
    y, year, out = df.target_a_win.to_numpy(), df.date.dt.year.to_numpy(), pd.Series(np.nan, df.index)
    for t in range(CHOOSE[0], year.max() + 1):
        tr, te = (year < t) & (df.date >= model.TRAIN_FROM), year == t
        w = .5 ** ((pd.Timestamp(f"{t}-01-01") - df.date[tr]).dt.days / 365.25 / model.HALF_LIFE_YEARS)
        m = XGBClassifier(n_estimators=400, learning_rate=.02, max_depth=2, min_child_weight=20, subsample=.6,
                          colsample_bytree=.3, reg_lambda=20, n_jobs=2, random_state=0)
        m.fit(np.r_[X[tr], -X[tr]], np.r_[y[tr], 1 - y[tr]], sample_weight=np.r_[w, w])
        out[te] = (m.predict_proba(X[te])[:, 1] + 1 - m.predict_proba(-X[te])[:, 1]) / 2
    return out.dropna()


def run(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(leaderboard, predictions). Everything is the estimated probability that a wins."""
    df = df[df.date >= model.TRAIN_FROM].reset_index(drop=True)
    with ProcessPoolExecutor(3) as ex:
        tree = ex.submit(_xgb, df)
        preds = dict(zip(EXPERIMENTS, ex.map(_linear, [(df, s) for s in EXPERIMENTS.values()])))
        try:
            preds["XGBoost on the V.3 inputs"] = tree.result()
        except ImportError:
            print("xgboost is not installed, skipping it")
    preds["Betting odds"] = df.market_a_win
    test = df[df.date.dt.year >= CHOOSE[0]]
    P, y, year = pd.DataFrame(preds).loc[test.index], test.target_a_win, test.date.dt.year
    base, rows = loss(P["V.2"], y), []
    odds = P["Betting odds"].notna() & (year >= CHECK)
    for name in P:
        p, r = P[name], {"name": name}
        for col, k in (("choose", year <= CHOOSE[1]), ("check", year >= CHECK), ("odds", odds)):
            k = k & (p.notna() if col == "odds" else True)
            full = p[k].notna().all()
            r |= {f"{col}_loss": loss(p[k], y[k]).mean() if full else None,
                  f"{col}_acc": ((p[k] > .5) == (y[k] == 1)).mean() if full else None, f"{col}_n": int(k.sum())}
        gain = (base - loss(p, y))[year <= CHOOSE[1]]
        r["gain"], r["gain_se"] = gain.mean(), gain.std() / len(gain) ** .5
        rows.append(r)
    return pd.DataFrame(rows), pd.concat([test[["fight_id"]], P], axis=1)


def write(st, folder: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    board, preds = run(st.tables["model_fights"])
    board.to_csv(folder / "leaderboard.csv", index=False)
    preds.to_parquet(folder / "experiment_predictions.parquet", index=False)
    return board, preds
