"""Inputs for the neural experiments. Everything is what was known before the fight.

X      the 63 inputs of Version 3, a minus b
A, B   the 60 per-fighter inputs of Version 3 for each side (corner terms left out)
SA, SB 22 style rates per side: how a fighter fights, not how well (18 from fight stats, 4 body)
HA, HB the last 12 UFC fights of each side as a sequence, oldest first, zero padded
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from ufcdata.modeling import model  # noqa: E402

DATA, CACHE, LEN = ROOT / "data/processed", ROOT / "data/processed/neural.npz", 12
SIDE = [f for f in model.FEATURES if f not in model.CORNER]
# name: numerator, denominator, prior weight in units of the denominator
STYLE = {"volume": ("sig_attempted", "min", 15), "distance": ("distance_attempted", "sig_attempted", 60),
         "clinch": ("clinch_attempted", "sig_attempted", 60), "ground": ("ground_attempted", "sig_attempted", 60),
         "leg": ("leg_attempted", "sig_attempted", 60), "body": ("body_attempted", "sig_attempted", 60),
         "takedown tries": ("td_attempted", "min", 15), "submission tries": ("sub_att", "min", 30),
         "control": ("ctrl_seconds", "duration_seconds", 900), "knockdowns": ("kd", "sig_attempted", 150),
         "volume faced": ("opp_sig_attempted", "min", 15), "takedowns given up": ("opp_td_landed", "opp_td_attempted", 6),
         "controlled": ("opp_ctrl_seconds", "duration_seconds", 900), "knocked down": ("opp_kd", "opp_sig_attempted", 150),
         "submission tries faced": ("opp_sub_att", "min", 30), "accuracy": ("sig_landed", "sig_attempted", 60),
         "accuracy allowed": ("opp_sig_landed", "opp_sig_attempted", 60), "fight length": ("duration_seconds", "one", 2)}
BODY = ["height_in", "reach_in", "southpaw", "age"]
COUNTS = ["sig_landed", "sig_attempted", "head_landed", "body_landed", "leg_landed", "distance_landed", "clinch_landed",
          "ground_landed", "kd", "td_landed", "td_attempted", "sub_att", "ctrl_seconds"]


def _years(d):
    return pd.to_datetime(d).values.astype("datetime64[D]").astype(int) / 365.25


def load():
    m = pd.read_parquet(DATA / "model_fights.parquet")
    df = m[m.date >= model.TRAIN_FROM].sort_values(["date", "fight_id"]).reset_index(drop=True)
    if CACHE.exists():
        z = np.load(CACHE)
        if len(z["X"]) == len(df):
            return df, {k: z[k] for k in z.files}
    f32 = lambda x: np.asarray(x, np.float32)
    out = {"X": f32(df[model.columns(model.FEATURES)].astype(float).fillna(0))}
    a, b = (df[[f"{s}_{c}" for c in SIDE]].astype(float).to_numpy() for s in "ab")
    gap = np.isnan(a) | np.isnan(b)
    out["A"], out["B"] = f32(np.where(gap, np.nan, a)), f32(np.where(gap, np.nan, b))

    ff = pd.read_parquet(DATA / "fighter_fights.parquet").sort_values(["date", "fight_id"])
    ff = ff[(ff.duration_seconds > 0) & ff.sig_attempted.notna()].reset_index(drop=True)
    ff["min"], ff["one"], T, t = ff.duration_seconds / 60, 1., _years(ff.date), _years(df.date)
    rows = ff.groupby("fighter_id").indices

    cols = sorted({c for v in STYLE.values() for c in v[:2]})
    V, at = ff[cols].astype(float).fillna(0).to_numpy(), {c: i for i, c in enumerate(cols)}
    league = np.vstack([np.zeros(len(cols)), np.cumsum(V, 0)])[np.searchsorted(T, t, "left")]
    # one token per past fight: own and opposing work rates, result, how good the opponent was
    mins = ff["min"].clip(lower=1).to_numpy()[:, None]
    W = np.c_[tuple(ff[p + c].astype(float).fillna(0) for p in ("", "opp_") for c in COUNTS)] / mins
    won, lost = ff.result.eq("win"), ff.result.eq("loss")
    fin = ff.method.isin(["KO/TKO", "Submission"])
    sides = pd.concat([m[["fight_id", f"{s}_id", f"{o}_rating", f"{o}_pm_bt", f"{o}_abt", f"{o}_log_fights"]].set_axis(
        ["fight_id", "fighter_id", "r", "pm", "abt", "n"], axis=1) for s, o in ("ab", "ba")])
    o = ff[["fight_id", "fighter_id"]].merge(sides, how="left", on=["fight_id", "fighter_id"])
    opp = np.c_[(o.r.fillna(1500) - 1500) / 100, o.pm.fillna(0), o.abt.fillna(0), o.n.fillna(0)]
    W = np.log1p(W)
    k = ff.date < "2017"  # scaling comes from before the first test year
    W = np.c_[(W - W[k].mean(0)) / W[k].std(0), won, lost, won & fin, lost & fin, np.log(mins) - 2, opp,
              ff.is_title_fight.astype(float)].clip(-4, 4)
    for s in "ab":
        S, H = np.zeros((len(df), len(cols))), np.zeros((len(df), LEN, W.shape[1] + 2))
        for i, f in enumerate(df[f"{s}_id"]):
            g = rows.get(f)
            g = g[T[g] < t[i]] if g is not None else []
            if len(g):
                S[i] = .5 ** ((t[i] - T[g]) / 4) @ V[g]
                g = g[-LEN:]
                H[i, -len(g):] = np.c_[W[g], np.log1p(t[i] - T[g]), np.ones(len(g))]  # last column: real, not padding
        Z = []
        for n, d, p in STYLE.values():
            mean = (league[:, at[n]] + 1e-3) / (league[:, at[d]] + 1)
            Z.append((S[:, at[n]] + p * mean) / (S[:, at[d]] + p) - mean)
        out["S" + s.upper()], out["H" + s.upper()] = np.array(Z).T, f32(H)
    body = [df[[f"{s}_{c}" for c in BODY]].astype(float).to_numpy() for s in "ab"]
    mid = pd.DataFrame((body[0] + body[1]) / 2).groupby(df.weight_class.astype(str)).transform(
        lambda x: x.expanding().mean().shift()).to_numpy()  # body measured against the weight class so far
    for s, x in zip("AB", body):
        out["S" + s] = f32(np.c_[out["S" + s], np.nan_to_num(x - mid)])
    np.savez(CACHE, **out)
    return df, out
