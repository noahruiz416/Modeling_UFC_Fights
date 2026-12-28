"""Learned fighter vectors: a 16-dimensional embedding per fighter, from a network that is never told who won.

A recurrent network reads a fighter's last 12 UFC fights. From both fighters' vectors, their size and the format of the
bout, it must predict each side's 13 strike and grappling rates in the next fight, how long it lasts and how it ends.

The network is refitted for each test year on earlier fights. Encoding a fight with a network that was
fitted to it would leak its outcome, so training fights are encoded out of fold, by networks that did not see that event.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

import data
from common import Z, df, yr

torch.set_num_threads(1)
COUNTS = data.COUNTS
# rates landed and faced, log minutes, opponent experience, title fight, years ago. No results, no opponent rating
CH = [*range(26), 30, 34, 35, 36]
MASK = 37
SEEDS = (0, 1, 2)
n = len(df)
HA, HB = (np.concatenate([Z[h][..., CH], Z[h][..., [MASK]]], -1).astype("f4") for h in ("HA", "HB"))


def targets():
    """per side: 13 log rates in this fight (scaled on pre-2017) ; per fight: log minutes, KO, submission"""
    ff = pd.read_parquet(data.DATA / "fighter_fights.parquet")
    ff = ff[ff.date >= "2005"].drop_duplicates(["fight_id", "fighter_id"]).set_index(["fight_id", "fighter_id"])
    T = []
    for s in "ab":
        r = ff.reindex(pd.MultiIndex.from_arrays([df.fight_id, df[s + "_id"]]))
        m = (r.duration_seconds / 60).clip(lower=1).values[:, None]
        T.append(np.log1p(r[COUNTS].astype(float).values / m))
    k = yr < 2017
    both = np.r_[T[0][k], T[1][k]]
    mu, sd = np.nanmean(both, 0), np.nanstd(both, 0)
    T = [((t - mu) / sd).clip(-4, 4).astype("f4") for t in T]
    lm = np.log(m[:, 0])
    g = np.c_[
        (lm - np.nanmean(lm[k])) / np.nanstd(lm[k]), r.method.values == "KO/TKO", r.method.values == "Submission"
    ].astype("f4")
    ok = np.isfinite(np.c_[T[0], T[1], g]).all(1)
    return np.nan_to_num(T[0]), np.nan_to_num(T[1]), np.nan_to_num(g), ok


TA, TB, TG, OK = targets()
_b = np.c_[Z["SA"][:, 18:], Z["SB"][:, 18:]]
_s = np.tile(np.r_[Z["SA"], Z["SB"]][np.tile(yr < 2017, 2)].std(0)[18:], 2)
SIZE = np.c_[
    (df.weight_limit_lbs.astype(float).fillna(170).clip(115, 265) - 165) / 35,
    df.is_womens,
    df.scheduled_rounds.astype(float).fillna(3) == 5,
].astype("f4")
CA = np.c_[_b / _s, SIZE].astype("f4")
CB = np.c_[_b[:, 4:] / _s[4:], _b[:, :4] / _s[:4], SIZE].astype("f4")


class CareerEncoder(nn.Module):
    def __init__(self, k, h=32, p=0.2):
        super().__init__()
        self.inp = nn.Linear(len(CH), h)
        self.g = nn.GRU(h, h, batch_first=True)
        self.out = nn.Linear(h, k)
        self.d = nn.Dropout(p)
        self.k = k

    def forward(self, x):  # zero padding sits at the front; its hidden state stays 0
        m = x[..., -1]
        L = m.sum(1).long()
        T = x.shape[1]
        i = (torch.arange(T)[None] + (T - L)[:, None]) % T
        x = torch.gather(x, 1, i[..., None].expand_as(x))  # real fights first
        h, _ = self.g(self.d(torch.tanh(self.inp(x[..., :-1]))))
        h = h[torch.arange(len(x)), (L - 1).clamp(min=0)] * (L > 0)[:, None]
        return self.out(self.d(h))


class VectorNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.e = CareerEncoder(k)
        c = CA.shape[1]
        self.lin = nn.Linear(2 * k + c, 16)
        self.mlp = nn.Sequential(nn.Linear(2 * k + c, 32), nn.GELU(), nn.Dropout(0.2), nn.Linear(32, 16))

    def head(self, a, b, c):
        x = torch.cat([a, b, c], 1)
        return self.lin(x) + self.mlp(x)

    def forward(self, ha, hb, ca, cb):
        a, b = self.e(ha), self.e(hb)
        pa, pb = self.head(a, b, ca), self.head(b, a, cb)
        return pa[:, :13], pb[:, :13], (pa[:, 13:] + pb[:, 13:]) / 2


t = torch.from_numpy


def vector_loss(m, i):
    a, b, g = m(t(HA[i]), t(HB[i]), t(CA[i]), t(CB[i]))
    G = t(TG[i])
    return (F.mse_loss(a, t(TA[i])) + F.mse_loss(b, t(TB[i]))) / 2 + 0.1 * (
        F.mse_loss(g[:, 0], G[:, 0]) + F.binary_cross_entropy_with_logits(g[:, 1:], G[:, 1:])
    )


def fit_vectors(tr, k=8, seed=0, ep=25, lr=3e-3, bs=128, wd=0.1, val=None):
    torch.manual_seed(seed)
    r = np.random.default_rng(seed)
    tr = tr[OK[tr]]
    m = VectorNet(k)
    o = torch.optim.AdamW(m.parameters(), lr, weight_decay=wd)
    sc = torch.optim.lr_scheduler.OneCycleLR(o, lr, total_steps=ep * (len(tr) // bs))
    hist = []
    for _ in range(ep):
        m.train()
        p = r.permutation(tr)
        for j in range(len(tr) // bs):
            l = vector_loss(m, p[j * bs : j * bs + bs])
            o.zero_grad()
            l.backward()
            o.step()
            sc.step()
        if val is not None:
            m.eval()
            with torch.no_grad():
                hist.append(vector_loss(m, val).item())
    m.eval()
    return (m, hist) if val is not None else m


def enc(e, X):
    e.eval()
    with torch.no_grad():
        return e(t(X)).numpy()


def amap(src, dst):
    """linear map (with intercept) taking src vectors onto dst axes"""
    q = lambda x: np.c_[x, np.ones(len(x))]
    M = np.linalg.lstsq(q(src), dst, rcond=None)[0]
    return lambda x: q(x) @ M


def pcafit(X, k):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    _, _, v = np.linalg.svd((X - mu) / sd, full_matrices=False)
    v = v[:k] * np.sign(v[:k][np.arange(k), np.abs(v[:k]).argmax(1)])[:, None]
    P = ((X - mu) / sd) @ v.T
    s = P.std(0)
    return lambda x: ((x - mu) / sd) @ v.T / s * (s / s[0])  # keeps relative importance of axes


def merge(As, Bs, Y, k):
    """several seeds -> one k-vector: concatenate, PCA on training rows"""
    A, B = np.concatenate(As, 1), np.concatenate(Bs, 1)
    tr = yr < Y
    f = pcafit(np.r_[A[tr], B[tr]], k)
    return f(A), f(B)


def blank(v, Y):
    v = np.array(v, "f4")
    v[yr > Y] = np.nan
    return v


def vectors_for(Y, k=8, K=3, seeds=SEEDS, ep=25):
    tr = np.where(yr < Y)[0]
    ev = pd.factorize(df.date)[0]
    As, Bs, Ai, Bi, q = [], [], [], [], []
    for s in seeds:
        m = fit_vectors(tr, k, s, ep)
        a, b = enc(m.e, HA), enc(m.e, HB)
        Ai.append(a)
        Bi.append(b)
        a, b = a.copy(), b.copy()
        a0, b0 = a.copy(), b.copy()
        part = np.random.default_rng(99 + s).integers(0, K, ev.max() + 1)[ev]
        for c in range(K):
            mc = fit_vectors(tr[part[tr] != c], k, s, ep)
            x, z = enc(mc.e, HA), enc(mc.e, HB)
            u = tr[part[tr] != c]
            f = amap(np.r_[x[u], z[u]], np.r_[a0[u], b0[u]])
            i = tr[part[tr] == c]
            a[i], b[i] = f(x[i]), f(z[i])
            q.append(1 - ((a[i] - a0[i]) ** 2).sum() / ((a0[i] - a0[i].mean(0)) ** 2).sum())
        As.append(a)
        Bs.append(b)
    return merge(As, Bs, Y, k), merge(Ai, Bi, Y, k), float(np.mean(q))


def vector_gap(year, train):
    """Extra columns for the logistic regression: a's vector minus b's vector."""
    (a, b), _, _ = vectors_for(year, 16)
    return a - b
