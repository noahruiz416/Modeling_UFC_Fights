"""Win and method predictions from the model_fights table.

Win: logistic regression on a-minus-b differences with no intercept, so swapping the fighters
(and the corners) exactly flips the answer. Method: multinomial regression on KO/TKO, submission or decision, given
who wins. Both are stored as plain numbers so the web app can run them without Python.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import ratings

# scikit-learn 1.10+ warns that C will become alpha in 1.14; pyproject.toml pins below that.
warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)

V2_GROUPS = {
    "Record and rating": ["rating", "opp_rating", "form", "win_pct_s", "log_fights", "streak",
                          "ufc_losses", "title_fights"],
    "Striking": ["adj_strike", "strike_margin", "sig_rate_s", "sig_absorbed_s", "sig_acc_s",
                 "sig_def_s", "kd_rate_s"],
    "Grappling": ["adj_grapple", "ctrl_margin", "td_rate_s", "td_def_s", "sub_att_per_15"],
    "Age": ["age", "over_33"],
    "Size and stance": ["reach_in", "height_in", "southpaw"],
    "Chin and layoff": ["kd_against_s", "ko_losses", "recent_ko_loss", "long_layoff"],
}
NEW = {  # what V.3 adds to each group
    "Record and rating": ["pm_bt", "pm_bt_fast"],
    "Striking": [f"pm_{k}_{s}" for k in ("sig", "kd", "head") for s in ("off", "def")]
                + ["sk_ss", "sk_sg", "sk_dmg", "sk_ko"],
    "Grappling": [f"pm_{k}_{s}" for k in ("td", "ctrl", "subs") for s in ("off", "def")]
                 + ["sk_td", "sk_ct", "sk_sub", "sk_sw"],
}
GROUPS = {g: c + NEW.get(g, []) for g, c in V2_GROUPS.items()} | {
    "Career outside the UFC": ratings.CAREER + ratings.PRE,
    "Red corner": ["red", "red_debut", "red_main"],
}
CORNER = GROUPS["Red corner"]  # already signed towards a, so these have no diff_ column
V2 = {"groups": V2_GROUPS, "C": 0.005}
V3 = {"groups": GROUPS, "C": 0.01}
FEATURES = [f for g in GROUPS.values() for f in g]
METHODS = ["KO/TKO", "Submission", "Decision"]
METHOD_SIDE = ["kd_rate_s", "kd_against_s", "sig_rate_s", "sig_absorbed_s", "td_rate_s",
               "ko_share", "sub_share", "ko_loss_share", "log_fights"]
METHOD_FEATURES = ([f"win_{f}" for f in METHOD_SIDE] + [f"lose_{f}" for f in METHOD_SIDE]
                   + ["limit", "womens", "five_rounds"])
TRAIN_FROM = "2005-01-01"
HALF_LIFE_YEARS = 8  # older fights count for less


def _side(df: pd.DataFrame, p: str) -> pd.DataFrame:
    s = df[[f"{p}_{f}" for f in METHOD_SIDE if f"{p}_{f}" in df]].rename(columns=lambda c: c[2:])
    s["ko_share"] = (df[f"{p}_ko_wins"] + 0.33 * 3) / (df[f"{p}_ufc_wins"] + 3)
    s["sub_share"] = (df[f"{p}_sub_wins"] + 0.18 * 3) / (df[f"{p}_ufc_wins"] + 3)
    s["ko_loss_share"] = (df[f"{p}_ko_losses"] + 0.33 * 3) / (df[f"{p}_ufc_losses"] + 3)
    return s[METHOD_SIDE]


def method_inputs(df: pd.DataFrame, a_wins) -> pd.DataFrame:
    """One row per fight from the winner's point of view."""
    a, b, w = _side(df, "a"), _side(df, "b"), np.asarray(a_wins, bool)[:, None]
    win, lose = (pd.DataFrame(np.where(w, x, y), index=df.index, columns=METHOD_SIDE)
                 for x, y in ((a, b), (b, a)))
    out = pd.concat([win.add_prefix("win_"), lose.add_prefix("lose_")], axis=1)
    out["limit"] = df["weight_limit_lbs"].fillna(170.0)
    out["womens"] = df["is_womens"].astype(float)
    out["five_rounds"] = (df["scheduled_rounds"] == 5).astype(float)
    return out[METHOD_FEATURES].astype(float)


def columns(features: list[str]) -> list[str]:
    return [f if f in CORNER else f"diff_{f}" for f in features]


def train(df: pd.DataFrame, as_of: pd.Timestamp | None = None, spec: dict = V3) -> dict:
    """Fit on fights before as_of (default: everything)."""
    names = [f for g in spec["groups"].values() for f in g]
    df = df[df.date >= TRAIN_FROM]
    as_of = as_of or df.date.max() + pd.Timedelta(days=1)
    df = df[df.date < as_of]
    weight = 0.5 ** ((as_of - df.date).dt.days / 365.25 / HALF_LIFE_YEARS)

    X = df[columns(names)].astype(float).fillna(0).to_numpy()
    scale = X.std(axis=0)
    scale[scale == 0] = 1
    win = LogisticRegression(C=spec["C"], fit_intercept=False, max_iter=3000)
    win.fit(X / scale, df.target_a_win, sample_weight=weight)

    k = df.target_method.isin(METHODS)
    M = method_inputs(df[k], df.target_a_win[k]).to_numpy()
    mean, sd = M.mean(axis=0), M.std(axis=0)
    sd[sd == 0] = 1
    how = LogisticRegression(C=0.05, max_iter=3000)
    how.fit((M - mean) / sd, df.target_method[k], sample_weight=weight[k])
    order = [list(how.classes_).index(m) for m in METHODS]
    return {
        "features": names, "coef": (win.coef_[0] / scale).tolist(), "groups": spec["groups"],
        "corner": [f for f in names if f in CORNER],
        "methods": METHODS, "method_features": METHOD_FEATURES,
        "method_mean": mean.tolist(), "method_sd": sd.tolist(),
        "method_coef": how.coef_[order].tolist(),
        "method_intercept": how.intercept_[order].tolist(),
        "trained_through": str(df.date.max().date()), "trained_on": len(df),
    }


def predict(m: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Win chance for a, chance of each method for each fighter, and what drove the pick."""
    X = df[columns(m["features"])].astype(float).fillna(0).to_numpy()
    parts = X * np.array(m["coef"])
    p = 1 / (1 + np.exp(-parts.sum(axis=1)))
    out = pd.DataFrame({"a_win": p, "b_win": 1 - p}, index=df.index)
    for side, prob in (("a", p), ("b", 1 - p)):
        M = method_inputs(df, np.full(len(df), side == "a")).to_numpy()
        z = ((M - m["method_mean"]) / m["method_sd"]) @ np.array(m["method_coef"]).T
        z = np.exp(z + m["method_intercept"])
        z /= z.sum(axis=1, keepdims=True)
        for i, name in enumerate(m["methods"]):
            out[f"{side}_{name}"] = prob * z[:, i]
    for g, cols in m["groups"].items():
        out[f"why_{g}"] = parts[:, [m["features"].index(c) for c in cols]].sum(axis=1)
    return out


def backtest(df: pd.DataFrame, first_year: int = 2019, spec: dict = V3) -> pd.DataFrame:
    """Predict each year with a model that has only seen earlier years."""
    out = []
    for year in range(first_year, df.date.dt.year.max() + 1):
        test = df[df.date.dt.year == year]
        out.append(test.join(predict(train(df, pd.Timestamp(f"{year}-01-01"), spec), test)))
    return pd.concat(out)
