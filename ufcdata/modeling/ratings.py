"""Ratings that judge a fighter by who they faced.

plus_minus  strikes, takedowns, control and so on, split into each fighter's offense and defense
skills      eight actions rated as attacker x defender rates (after Holmes, McHale and Zychaluk, 2023).
            sk_ is attack minus defense and feeds the win model. at_ and df_ keep the two apart for the method model
career      win-loss rating over every promotion ESPN covers, not only the UFC
pre_ufc     the record each fighter brought into the UFC

Every function takes the date it is asked about and only uses fights before that date.
"""
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy import sparse as sp
from scipy.sparse.linalg import cg, splu, spsolve
from threadpoolctl import threadpool_limits

PM_STATS = ["sig", "kd", "td", "ctrl", "head", "subs"]
PM = [f"pm_{k}_{s}" for k in PM_STATS for s in ("off", "def")] + ["pm_bt", "pm_bt_fast"]
# Prior strength in expected events, and half-life in years. Chosen on 2008-2016 action counts.
ACTIONS = {"ss": (60, 3), "sg": (30, 6), "dmg": (2, 3), "ko": (2, 3), "td": (4, 6), "ct": (4, 3),
           "sub": (2, 3), "sw": (2, 3)}
SINCE, CORNERS_FROM = "2005-01-01", "2010-03-21"  # before March 2010 the source lists the winner first
NEVER = pd.Timestamp("2200-01-01")  # stands in for a UFC debut that has not happened
AWAY, AFTER = pd.Timedelta(days=1000), pd.Timedelta(days=180)  # see form()
SK = [f"sk_{a}" for a in ACTIONS]
SIDES = [f"{s}_{a}" for s in ("at", "df") for a in ACTIONS]  # high df_ = allows more than average
CAREER = ["abt", "abtopp"]
PRE = ["prepct", "prepct_z", "prew", "prew_z", "prel_z", "major_z", "totfights"]
MAJOR = {"bellator", "strikeforce", "wec", "pride", "lfa", "cage-warriors", "ksw", "invicta-fc", "rizin", "one",
         "pfl", "wsof", "affliction", "dream", "m1"}


def _age(t0, dates):
    return (np.datetime64(t0) - dates).astype("timedelta64[D]").astype(float) / 365.25


def dominance(fights: pd.DataFrame, scores: pd.DataFrame) -> np.ndarray:
    """How clear the win was: 1 for an early finish, about 0.55 for a split decision."""
    m = fights.fight_id.map((scores.winner_points - scores.loser_points).groupby(scores.fight_id).mean())
    decision = np.where(m.notna(), (.66 + .09 * m.clip(-1, 3)).clip(.55, .95),
                        np.where(fights.method_raw.fillna("").str.contains("Split"), .62, .85))
    early = fights["round"].fillna(3) <= 1
    return np.where(fights.method.isin(["KO/TKO", "Submission"]), np.where(early, 1.0, .96), decision)


class PlusMinus:
    def __init__(self, tables):
        a = tables["fighter_fights"]
        a = a[a.duration_seconds.notna() & a.sig_landed.notna() & (a.date >= "1997")]
        mins = (a.duration_seconds / 60).clip(lower=1)
        self.ids = pd.Index(tables["fighters"].fighter_id)
        self.i, self.j = self.ids.get_indexer(a.fighter_id), self.ids.get_indexer(a.opponent_id)
        self.date, self.w0 = a.date.values, np.sqrt(mins.clip(upper=15).values / 15)
        self.y = {"sig": a.sig_landed / mins, "kd": a.kd / mins * 5, "td": a.td_landed / mins * 5,
                  "ctrl": a.ctrl_seconds / a.duration_seconds.clip(lower=60), "head": a.head_landed / mins,
                  "subs": a.sub_att / mins * 5}
        f = tables["fights"].sort_values(["date", "card_position"], ascending=[True, False])
        f = f[f.winner_id.notna()]
        lose = np.where(f.winner_id == f.fighter_1_id, f.fighter_2_id, f.fighter_1_id)
        self.wi, self.li = self.ids.get_indexer(f.winner_id), self.ids.get_indexer(lose)
        self.wdate, self.dom = f.date.values, dominance(f, tables["judge_scores"])
        self.start = {}

    def at(self, t0) -> pd.DataFrame:
        n_f, out = len(self.ids), {}
        k = self.date < np.datetime64(t0)
        w, n = self.w0[k] * .5 ** (_age(t0, self.date[k]) / 4), k.sum()
        r = np.arange(n)
        X = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[r, r], np.r_[self.i[k], n_f + self.j[k]])),
                          (n, 2 * n_f))
        if n == 0:
            return pd.DataFrame(0., index=self.ids, columns=PM)
        lu = splu((X.T @ sp.diags(w) @ X + sp.eye(2 * n_f) * 1.5).tocsc())
        for name in PM_STATS:
            y = self.y[name].to_numpy(float)[k]
            ok = np.isfinite(y)
            b = lu.solve(X.T @ (w * np.where(ok, y - (np.average(y[ok], weights=w[ok]) if ok.any() else 0), 0)))
            out[f"pm_{name}_off"], out[f"pm_{name}_def"] = b[:n_f], b[n_f:]
        k = self.wdate < np.datetime64(t0)
        age, n = _age(t0, self.wdate[k]), k.sum()
        r = np.arange(n)
        X = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n)], (np.r_[r, r], np.r_[self.wi[k], self.li[k]])), (n, n_f))
        for name, half in (("pm_bt", 5), ("pm_bt_fast", 2)):
            w, b = .5 ** (age / half), self.start.get(name, np.zeros(n_f))
            for _ in range(3):
                p = 1 / (1 + np.exp(-X @ b))
                H = (X.T @ sp.diags(w * p * (1 - p)) @ X + sp.eye(n_f) * .9).tocsc()
                b = b + spsolve(H, X.T @ (w * (self.dom[k] - p)) - .9 * b)
            self.start[name] = out[name] = b
        return pd.DataFrame(out, index=self.ids)


class Skills:
    def __init__(self, tables):
        f = tables["fights"][["fight_id", "is_womens"]]
        a = tables["fighter_fights"].merge(f, on="fight_id")
        a = a[a.duration_seconds.gt(0) & a.sig_landed.notna()].sort_values(["date", "fight_id", "fighter_id"])
        T, c, o = a.duration_seconds / 60, a.ctrl_seconds / 60, a.opp_ctrl_seconds / 60
        ok = c.notna() & o.notna()
        c, o = c.fillna(0), o.fillna(0)
        stand, free, win = (T - c - o).clip(lower=.1), (T - c).clip(lower=.1), a.result.eq("win")
        ko, sub = win & a.method.eq("KO/TKO"), win & a.method.eq("Submission")
        # action: events, minutes in which it could happen, needs control time
        t = {"ss": (a.distance_landed + a.clinch_landed, stand, 1), "sg": (a.ground_landed, c + .1, 1),
             "dmg": (np.maximum(a.kd, ko), T, 0), "ko": (ko * 1., T, 0), "td": (a.td_landed + a.rev, free, 1),
             "ct": (c, free, 1), "sub": (np.maximum(a.sub_att, sub), T, 0), "sw": (sub * 1., T, 0)}
        self.y = {k: np.where(ok | (not need), y, 0.).astype(float) for k, (y, _, need) in t.items()}
        self.e = {k: np.where(ok | (not need), e, 0.).astype(float) for k, (_, e, need) in t.items()}
        cls = a.is_womens.astype(int).astype(str) + a.weight_class.astype(str)
        self.ids, classes = pd.Index(tables["fighters"].fighter_id), pd.Index(cls.unique())
        self.i, self.j = self.ids.get_indexer(a.fighter_id), self.ids.get_indexer(a.opponent_id)
        self.c, self.m, self.date = classes.get_indexer(cls), len(classes), a.date.values

    def at(self, t0) -> pd.DataFrame:
        e = np.searchsorted(self.date, np.datetime64(t0), "left")
        I, J, C, n = self.i[:e], self.j[:e], self.c[:e], len(self.ids)
        age, out = _age(t0, self.date[:e]), {}
        for a, (k, half) in ACTIONS.items():
            w = .5 ** (age / half)
            y, x = w * self.y[a][:e], w * self.e[a][:e]
            off, dfn = np.ones(n), np.ones(n)
            yi, yj, yc = np.bincount(I, y, n), np.bincount(J, y, n), np.bincount(C, y, self.m)
            for _ in range(8 if x.sum() >= 500 else 0):
                r = x * off[I] * dfn[J]
                mu = (20 * y.sum() / r.sum() + yc) / (20 + np.bincount(C, r, self.m))
                r = x * mu[C]
                off = (k + yi) / (k + np.bincount(I, r * dfn[J], n))
                dfn = (k + yj) / (k + np.bincount(J, r * off[I], n))
            out[f"at_{a}"], out[f"df_{a}"] = np.log(off), np.log(dfn)
            out[f"sk_{a}"] = out[f"at_{a}"] - out[f"df_{a}"]
        return pd.DataFrame(out, index=self.ids)


def all_bouts(tables, espn) -> pd.DataFrame:
    """UFC results plus every outside fight, with ESPN's ids replaced by ours where we have one."""
    f = tables["fights"][tables["fights"].result.isin(["win", "draw"])]
    r = np.where(f.winner_id == f.fighter_1_id, 1., np.where(f.winner_id == f.fighter_2_id, 0., .5))
    ufc = pd.DataFrame({"cid": f.fight_id, "event": f.event_id, "org": "UFC", "date": f.date, "x": f.fighter_1_id,
                        "y": f.fighter_2_id, "x_win": r})
    a = espn["athletes"].dropna(subset="fighter_id")
    ours = dict(zip(a.espn_id, a.fighter_id))
    b = espn["bouts"].copy()
    b["date"], b["x_win"] = pd.to_datetime(b.date), b.x_win.astype(float)
    for s in "xy":
        b[s] = [ours.get(i, "e" + i) for i in b[s]]
    known = {(frozenset(p), t + pd.Timedelta(days=d)) for *p, t in zip(ufc.x, ufc.y, ufc.date) for d in (-1, 0, 1)}
    b = b[np.array([(frozenset(p), t) not in known for *p, t in zip(b.x, b.y, b.date)], dtype=bool)]
    T = pd.concat([ufc, b[b.x != b.y]]).sort_values(["date", "cid"]).reset_index(drop=True)
    # We only know an outside card because someone on it reached the UFC. Until that person's first
    # UFC-family fight the card would not have been looked up, so it stays hidden until then.
    fam = T[T.org.isin(["UFC", "dwcs", "tuf"])]
    first = pd.concat([fam.groupby("x").date.min(), fam.groupby("y").date.min()]).groupby(level=0).min()
    seen = pd.concat([T.x.map(first), T.y.map(first)], axis=1).min(axis=1)
    out = ~T.org.isin(["UFC", "dwcs", "tuf"])
    T["seen"] = T.date.where(~out, seen.groupby(T.event).transform("min").fillna(NEVER))
    T["seen"] = T.seen.where(T.seen > T.date, T.date)
    return T


class Career:
    HALF, RIDGE = 6., .5

    def __init__(self, bouts: pd.DataFrame, fighters: pd.DataFrame):
        T = bouts
        self.ids = pd.Index(pd.unique(np.r_[fighters.fighter_id, T.x, T.y]))
        self.x, self.y, self.r = self.ids.get_indexer(T.x), self.ids.get_indexer(T.y), T.x_win.to_numpy(float)
        self.date, self.seen, self.out = T.date.values, T.seen.values, (T.org != "UFC").values
        u = T[T.org == "UFC"]
        first = pd.concat([u.groupby("x").date.min(), u.groupby("y").date.min()]).groupby(level=0).min()
        self.first = first.reindex(self.ids).fillna(NEVER).values
        self.b = np.zeros(len(self.ids) + 1)

    def at(self, t0, until=None) -> pd.DataFrame:
        """until: last day of the window being predicted, for which cards count as looked up."""
        t0, n_f = np.datetime64(t0), len(self.ids)
        k = np.where((self.date < t0) & (self.seen <= np.datetime64(until or t0)))[0]
        x, y, r, n = self.x[k], self.y[k], self.r[k], len(k)
        w, i, g = .5 ** (_age(t0, self.date[k]) / self.HALF), np.arange(n), (self.first < t0).astype(float)
        Z = sp.csr_matrix((np.r_[np.ones(n), -np.ones(n), g[x] - g[y]], (np.r_[i, i, i], np.r_[x, y, np.full(n, n_f)])),
                          (n, n_f + 1))
        ridge, b = np.r_[np.full(n_f, self.RIDGE), .1], self.b
        for _ in range(2 if b.any() else 4):
            p = 1 / (1 + np.exp(-(Z @ b)))
            H = (Z.T @ sp.diags(w * p * (1 - p)) @ Z + sp.diags(ridge)).tocsr()
            b = b + cg(H, Z.T @ (w * (r - p)) - ridge * b, rtol=1e-6, maxiter=300, M=sp.diags(1 / H.diagonal()))[0]
        self.b, rating = b, b[:n_f] + g * b[n_f]
        count = lambda q: np.bincount(x[q], minlength=n_f) + np.bincount(y[q], minlength=n_f)
        o = self.out[k]
        faced = np.bincount(x[o], rating[y[o]], n_f) + np.bincount(y[o], rating[x[o]], n_f)
        fought, outside = count(slice(None)), count(o)
        return pd.DataFrame({"abt": np.where(fought > 0, rating, np.nan),
                             "abtopp": np.where(outside > 0, faced / (outside + 2), np.nan)}, index=self.ids)


def pre_ufc(bouts: pd.DataFrame) -> pd.DataFrame:
    """Record before the first UFC fight. Fixed from that day on, so one row per fighter."""
    T = bouts
    long = pd.concat([T[["date", "org", "x", "x_win"]].set_axis(["date", "org", "id", "won"], axis=1),
                      T[["date", "org", "y"]].set_axis(["date", "org", "id"], axis=1).assign(won=1 - T.x_win)])
    first = long[long.org == "UFC"].groupby("id").date.min()
    long["debut"] = long.id.map(first)
    q = long[(long.org != "UFC") & (long.debut.isna() | (long.date < long.debut))]
    g = q.groupby("id")
    return pd.DataFrame({"pn": g.size(), "pw": g.won.apply(lambda s: (s == 1).sum()),
                         "pl": g.won.apply(lambda s: (s == 0).sum()), "major": g.org.apply(lambda s: s.isin(MAJOR).sum())})


def pre_features(pre: pd.DataFrame, ids, ufc_fights) -> pd.DataFrame:
    """The outside record matters less with every UFC fight (the _z columns). Unknown stays null."""
    q, n = pre.reindex(ids).astype(float), np.asarray(ufc_fights, float)
    z = 1 / (1 + n / 3)
    pct = ((q.pw + 3.2) / (q.pw + q.pl + 4)).values
    return pd.DataFrame({"prepct": pct, "prepct_z": pct * z, "prew": np.log1p(q.pw.values),
                         "prew_z": np.log1p(q.pw.values) * z, "prel_z": np.log1p(q.pl.values) * z,
                         "major_z": np.log1p(q.major.values) * z, "totfights": np.log1p(q.pn.values + n)})


def _pair(df, a, b, cols):
    """a_, b_ and diff_ columns. A value missing on one side is dropped on both."""
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        gap = np.isnan(x) | np.isnan(y)
        df[f"a_{c}"], df[f"b_{c}"] = np.where(gap, np.nan, x), np.where(gap, np.nan, y)
        df[f"diff_{c}"] = df[f"a_{c}"] - df[f"b_{c}"]


COLUMNS = PM + CAREER + SK + SIDES + PRE


def pair(a: pd.DataFrame, b: pd.DataFrame, index) -> pd.DataFrame:
    """a_, b_ and diff_ columns. A value missing for one fighter is dropped for both."""
    x, y = a[COLUMNS].to_numpy(float), b[COLUMNS].to_numpy(float)
    gap = np.isnan(x) | np.isnan(y)
    x, y = np.where(gap, np.nan, x), np.where(gap, np.nan, y)
    return pd.concat([pd.DataFrame(v, index=index, columns=[f"{p}_{c}" for c in COLUMNS])
                      for p, v in (("a", x), ("b", y), ("diff", x - y))], axis=1)


def _walk(job):
    """Rate both fighters before each period. Returns one frame per side."""
    rater, periods = job
    out = {"a": [], "b": []}
    with threadpool_limits(1):  # the jobs already run side by side, and extra threads only get in each other's way
        for args, a, b, index in periods:
            r = rater.at(*args)
            out["a"].append(r.reindex(a).set_index(index))
            out["b"].append(r.reindex(b).set_index(index))
    return {s: pd.concat(v) for s, v in out.items()}


def build(model_fights: pd.DataFrame, tables: dict, espn: dict) -> pd.DataFrame:
    """One row per training fight since 2005: every rating as it stood before the fight."""
    m = model_fights[model_fights.date >= SINCE].sort_values(["date", "fight_id"]).reset_index(drop=True)
    bouts = all_bouts(tables, espn)
    months = [((p.start_time, p.end_time), g.a_id, g.b_id, g.index) for p, g in m.groupby(m.date.dt.to_period("M"))]
    days = [((d,), g.a_id, g.b_id, g.index) for d, g in m.groupby("date")]
    jobs = [(PlusMinus(tables), [((a[0],), *rest) for a, *rest in months]),
            (Career(bouts, tables["fighters"]), months), (Skills(tables), days)]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as ex:
        done = list(ex.map(_walk, jobs))
    pre = pre_ufc(bouts)
    sides = [pd.concat([d[s] for d in done] + [pre_features(pre, m[f"{s}_id"], m[f"{s}_ufc_fights"])], axis=1)
             for s in "ab"]
    f = tables["fights"].set_index("fight_id").reindex(m.fight_id)
    red = np.where(f.fighter_1_id.values == m.a_id, 1., -1.)
    red = np.where(m.date < CORNERS_FROM, 0., red)
    debut = (m.a_ufc_fights == 0) | (m.b_ufc_fights == 0)
    return pd.concat([m[["fight_id"]], pair(*sides, m.index),
                      corner(red, debut.values, f.card_position.values <= 2, m.index)], axis=1)


def form(tables: dict, espn: dict, today: pd.Timestamp) -> pd.DataFrame:
    """Ratings as they stood about 180 days after the last fight, for everyone who has been away for years.

    Old fights count for less with time, so today's ratings pull a retired fighter toward the average.
    """
    f = tables["fights"]
    last = pd.concat([f.groupby(f"fighter_{k}_id").date.max() for k in (1, 2)]).groupby(level=0).max()
    last = last[today - last > AWAY - pd.Timedelta(days=100)]  # a margin, since this is only refreshed with new data
    months = [((p.start_time,), i.index, i.index, i.index) for p, i in last.groupby((last + AFTER).dt.to_period("M"))]
    if not months:
        return pd.DataFrame(columns=PM + SK + SIDES + CAREER, dtype=float)
    jobs = [(PlusMinus(tables), months[k::2]) for k in (0, 1) if months[k::2]]  # the slow one, so it is split in two
    jobs += [(Skills(tables), months), (Career(all_bouts(tables, espn), tables["fighters"]), [((*t, NEVER), *i) for t, *i in months])]
    with ProcessPoolExecutor(min(len(jobs), os.cpu_count() or 1)) as ex:
        done = [d["a"] for d in ex.map(_walk, jobs)]
    return pd.concat([pd.concat(done[:-2]), *done[-2:]], axis=1)


def corner(red, debut, top_two, index) -> pd.DataFrame:
    """red: 1 when fighter a has the red corner, -1 when b does, 0 when unknown."""
    red = np.asarray(red, float)
    return pd.DataFrame({"red": red, "red_debut": red * debut, "red_main": red * top_two}, index=index)


class Current:
    """Every fighter's ratings as of one day, for upcoming fights and the app."""

    def __init__(self, tables: dict, espn: dict, today: pd.Timestamp, form: pd.DataFrame | None = None):
        self.today, self.form = today, form
        bouts = all_bouts(tables, espn)
        career = Career(bouts, tables["fighters"])
        for _ in range(3):  # from a cold start the solver needs a few extra steps
            rated = career.at(today, NEVER)  # every card on file has been looked up, so none is hidden
        self.table = PlusMinus(tables).at(today).join(Skills(tables).at(today)).join(rated, how="outer")
        self.pre = pre_ufc(bouts)

    def of(self, fid: str, ufc_fights: int, day: pd.Timestamp | None = None) -> pd.DataFrame:
        """day: the date the fighter is rated as of. Only a day long past makes a difference, and only for retired fighters."""
        past = day is not None and self.form is not None and fid in self.form.index and self.today - day > pd.Timedelta(days=365)
        r = (self.form if past else self.table).reindex([fid])
        r[PM + SK + SIDES] = r[PM + SK + SIDES].fillna(0)  # no UFC fights yet: an average fighter
        p = pre_features(self.pre, [fid], [ufc_fights]).set_index(r.index)
        return pd.concat([r, p], axis=1)[COLUMNS]
