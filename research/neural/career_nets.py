"""Networks that read a fighter's past UFC fights. Swapping the two fighters always gives exactly the opposite log-odds.

D = bundle(df, Z, ff) holds the data. Every network is called as
    network(D, tr, te, w, seeds, **settings) -> log-odds for rows te, averaged over seeds
where tr and te are row numbers of df and w holds the training weights.

gru            recurrent network: GRU: one fight at a time, updating a hidden state
transformer    all past fights at once, weighted by self-attention
conv           1D convolution over neighboring fights
attnpool       a learned weighted average of past fights
cross          each fighter's past fights attend to the other fighter's
opp_match      past fights weighted by how alike that opponent's style is to today's
fighter_state  one state per fighter, carried through every fight. The update reads the opponent's state

Settings: static=True also feeds in Version 3's features. wide=True starts from Version 3's forecast, so the network only
adds a correction. aux > 0 also asks for the difference in strikes, takedowns, control and knockdowns, and whether
there was a finish.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(1)
COUNTS = [
    "sig_landed",
    "sig_attempted",
    "head_landed",
    "body_landed",
    "leg_landed",
    "distance_landed",
    "clinch_landed",
    "ground_landed",
    "kd",
    "td_landed",
    "td_attempted",
    "sub_att",
    "ctrl_seconds",
]
OPP = slice(31, 35)  # channels of HA/HB that hold Version 3's ratings of the past opponent; 37 = real-fight flag


def _t(x):
    return torch.as_tensor(np.asarray(x, np.float32))


def bundle(df, Z, ff):
    """Adds what the nets need: auxiliary targets, past-opponent styles, and the event timeline for fighter_state."""
    n = len(df)
    D = dict(
        y=_t(df.target_a_win), X=Z["X"], A=Z["A"], B=Z["B"], SA=Z["SA"], SB=Z["SB"], HA=_t(Z["HA"]), HB=_t(Z["HB"])
    )
    ff = ff.sort_values(["date", "fight_id"])
    ff = ff[(ff.duration_seconds > 0) & ff.sig_attempted.notna()].reset_index(drop=True)
    mins = (ff.duration_seconds / 60).clip(lower=1).to_numpy()

    def r(c):
        return (ff[c].fillna(0) - ff["opp_" + c].fillna(0)).to_numpy() / mins

    aux = np.c_[r("sig_landed") / 3, r("td_landed") * 5, r("ctrl_seconds") / 20, r("kd") * 5].clip(-3, 3)
    ff["row"] = np.arange(len(ff))
    key = ff.set_index(["fight_id", "fighter_id"]).row
    key = key[~key.index.duplicated()]

    def at(s):
        return key.reindex(pd.MultiIndex.from_arrays([df.fight_id, df[s + "_id"]])).to_numpy()

    ra = at("a")
    ok = ~np.isnan(ra)
    Y = np.zeros((n, 5))
    Y[ok, :4] = aux[ra[ok].astype(int)]
    Y[:, 4] = ~df.target_method.astype(str).str.contains("Dec").to_numpy()
    D["aux"], D["auxok"] = _t(Y), _t(ok)
    # style of each past opponent at the time of that past fight, aligned with HA/HB
    st = {}
    for s, o in ("ab", "ba"):
        st.update(zip(zip(df.fight_id, df[s + "_id"]), Z["S" + o.upper()]))
    past = {f: (g.date.to_numpy(), g.fight_id.to_numpy()) for f, g in ff.groupby("fighter_id")}
    L = Z["HA"].shape[1]
    for s in "ab":
        O = np.zeros((n, L, Z["SA"].shape[1] + 1), np.float32)
        for i, (f, d) in enumerate(zip(df[s + "_id"], df.date.to_numpy())):
            if f not in past:
                continue
            g = past[f][1][past[f][0] < d][-L:]
            for j, q in enumerate(g):
                v = st.get((q, f))
                if v is not None:
                    O[i, L - len(g) + j] = np.r_[v, 1]
        D["O" + s.upper()] = O
    # timeline
    u = ff[ff.date >= "1997"].reset_index(drop=True)
    ids = {f: i for i, f in enumerate(pd.unique(pd.concat([u.fighter_id, df.a_id, df.b_id])))}
    m = (u.duration_seconds / 60).clip(lower=1).to_numpy()[:, None]
    W = np.log1p(np.c_[tuple(u[p + c].astype(float).fillna(0) for p in ("", "opp_") for c in COUNTS)] / m)
    k = (u.date < "2017").to_numpy()
    won, lost, fin = u.result.eq("win"), u.result.eq("loss"), u.method.isin(["KO/TKO", "Submission"])
    M = np.c_[
        (W - W[k].mean(0)) / W[k].std(0),
        won,
        lost,
        won & fin,
        lost & fin,
        np.log(m) - 2,
        u.is_title_fight.astype(float),
    ].clip(-4, 4)
    me, op, day = (
        u.fighter_id.map(ids).to_numpy(),
        u.opponent_id.map(ids).fillna(-1).astype(int).to_numpy(),
        u.date.to_numpy(),
    )
    part = u.groupby(["date", "fighter_id"]).cumcount().to_numpy()
    da, db = df.a_id.map(ids).to_numpy(), df.b_id.map(ids).to_numpy()
    dd = df.date.to_numpy()
    last, steps = {}, []
    U, P = u.groupby("date").indices, df.groupby("date").indices

    def gap(f, t):
        return [np.log1p((t - last[f]) / np.timedelta64(1, "D") / 365.25) if f in last else 0, f not in last]

    for t in np.unique(np.r_[day, dd]):
        T = pd.Timestamp(t)
        p, q = P.get(T, np.zeros(0, int)), U.get(T, np.zeros(0, int))
        q = q[op[q] >= 0]
        s = dict(
            t=t,
            p=p,
            a=da[p],
            b=db[p],
            ea=_t([gap(f, t) for f in da[p]]).reshape(-1, 2),
            eb=_t([gap(f, t) for f in db[p]]).reshape(-1, 2),
            up=[],
        )
        for c in range(part[q].max() + 1 if len(q) else 0):  # a fighter's 2nd bout of one night is a 2nd update
            z = q[part[q] == c]
            s["up"].append((me[z], op[z], _t(M[z]), _t([gap(f, t) for f in me[z]])))
        for f in me[q]:
            last[f] = t
        steps.append(s)
    D["steps"], D["nf"] = steps, len(ids)
    return D


def v3_logit(D, tr, w, C=0.01):
    """Version 3 fitted on tr; logits for all rows."""
    s = D["X"][tr].std(0)
    s[s == 0] = 1
    x = D["X"] / s
    return (
        x
        @ LogisticRegression(C=C, fit_intercept=False, max_iter=3000)
        .fit(x[tr], D["y"][tr].numpy(), sample_weight=w)
        .coef_[0]
    ).astype(np.float32)


def _std(D, tr, keys):
    """Per-side inputs scaled with both sides pooled, missing -> 0."""
    p = np.concatenate([D[k][tr] for k in keys])
    m, s = np.nanmean(p, 0), np.nanstd(p, 0)
    s[s < 1e-6] = 1
    return [_t(np.nan_to_num(((D[k] - m) / s)).clip(-4, 4)) for k in keys]


class Pool(nn.Module):
    def __init__(self, kind, i, d, drop, heads=2, layers=1):
        super().__init__()
        self.kind = kind
        self.inp = nn.Sequential(nn.Linear(i, d), nn.Dropout(drop))
        if kind == "gru":
            self.r = nn.GRU(d, d, batch_first=True)
        if kind == "conv":
            self.c1, self.c2 = nn.Conv1d(d, d, 3, padding=1), nn.Conv1d(d, d, 3, padding=1)
        if kind == "attn":
            self.q, self.pos = nn.Linear(d, 1), nn.Parameter(torch.zeros(12))
        if kind in ("trf", "cross"):
            self.cls, self.pos = nn.Parameter(torch.randn(d) * 0.1), nn.Parameter(torch.randn(13, d) * 0.02)
            self.e = nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d, heads, 2 * d, drop, "gelu", batch_first=True, norm_first=True),
                layers,
                enable_nested_tensor=False,
            )
        if kind == "cross":
            self.x, self.n1, self.n2 = (
                nn.MultiheadAttention(d, heads, drop, batch_first=True),
                nn.LayerNorm(d),
                nn.LayerNorm(d),
            )

    def tokens(self, H, m):
        z = torch.cat([self.cls.expand(len(H), 1, -1), self.inp(H)], 1) + self.pos
        pad = torch.cat([torch.zeros(len(H), 1, dtype=torch.bool), m == 0], 1)
        return self.e(z, src_key_padding_mask=pad), pad

    def forward(self, HA, HB):
        ma, mb = HA[..., -1], HB[..., -1]
        if self.kind == "cross":
            (a, pa), (b, pb) = self.tokens(HA, ma), self.tokens(HB, mb)

            def f(q, k, p):
                return self.x(
                    self.n1(q[:, :1]), self.n2(k), self.n2(k), key_padding_mask=p, need_weights=not self.training
                )

            (xa, wa), (xb, wb) = f(a, b, pb), f(b, a, pa)
            self.att = (wa, wb)
            return torch.cat([a[:, 0], xa[:, 0]], 1), torch.cat([b[:, 0], xb[:, 0]], 1)
        n = len(HA)
        H, m = torch.cat([HA, HB]), torch.cat([ma, mb])  # same encoder for both sides
        if self.kind == "trf":
            v = self.tokens(H, m)[0][:, 0]
        elif self.kind == "gru":
            v = self.r(self.inp(H))[1][0]
        elif self.kind == "conv":
            z = self.inp(H).transpose(1, 2)
            z = F.relu(self.c2(F.relu(self.c1(z)))) * m[:, None]
            v = z.sum(2) / m.sum(1, keepdim=True).clamp(min=1)
        else:
            z = torch.tanh(self.inp(H))
            k = (self.q(z)[..., 0] + self.pos).masked_fill(m == 0, -1e9)
            self.att = torch.softmax(k, 1) * m
            v = (self.att[..., None] * z).sum(1)
        return v[:n], v[n:]


class Match(nn.Module):
    """Past fights weighted by likeness of that opponent to today's opponent; a learned null takes the rest."""

    def __init__(self, i, k, d, drop):
        super().__init__()
        self.v, self.k = nn.Sequential(nn.Linear(i, d), nn.Tanh(), nn.Dropout(drop)), nn.Linear(k, 8, bias=False)
        self.g, self.null, self.age, self.d = (
            nn.Linear(d, 1),
            nn.Parameter(torch.zeros(1)),
            nn.Parameter(torch.zeros(1)),
            d,
        )

    def one(self, H, O, q):
        z = self.v(H)
        ko = self.k(O[..., :-1])
        dist = ((ko - self.k(q)[:, None]) ** 2).mean(-1) * O[..., -1]
        e = (-dist + self.g(z)[..., 0] + self.age * H[..., 36]).masked_fill(H[..., -1] == 0, -1e9)
        a = torch.softmax(torch.cat([e, self.null.expand(len(H), 1)], 1), 1)
        self.att = a
        return (a[:, :-1, None] * z).sum(1)

    def forward(self, HA, HB, OA, OB, qa, qb):
        return self.one(HA, OA, qb), self.one(HB, OB, qa)


class Net(nn.Module):
    def __init__(self, kind, d, drop, head, static, wide, ns, aux, sty=22):
        super().__init__()
        self.head, self.static, self.kind, self.wide = head, static, kind, wide
        self.enc = Match(38, sty, d, drop) if kind == "match" else Pool(kind, 38, d, drop)
        v = d * (2 if kind == "cross" else 1)
        self.drop = nn.Dropout(drop)
        if static:
            self.se, self.lin = nn.Sequential(nn.Linear(ns, d), nn.ReLU()), nn.Linear(63, 1, bias=False)
            v += d
            nn.init.zeros_(self.lin.weight)
        self.h = nn.Sequential(
            nn.Linear(v * (2 if head == "pair" else 1), d),
            nn.ReLU(),
            nn.Dropout(drop),
            nn.Linear(d, 1, bias=head == "pair"),
        )
        if wide:
            nn.init.zeros_(self.h[-1].weight)
        if aux:
            self.ad, self.af = nn.Linear(v, 4, bias=False), nn.Linear(v, 1)

    def forward(self, b):
        va, vb = (
            self.enc(b["HA"], b["HB"], b["OA"], b["OB"], b["qa"], b["qb"])
            if self.kind == "match"
            else self.enc(b["HA"], b["HB"])
        )
        if self.static:
            va, vb = torch.cat([va, self.se(b["A"])], 1), torch.cat([vb, self.se(b["B"])], 1)
        va, vb = self.drop(va), self.drop(vb)
        self.va, self.vb = va, vb
        z = (
            self.h(torch.cat([va, vb], 1)) - self.h(torch.cat([vb, va], 1))
            if self.head == "pair"
            else self.h(va) - self.h(vb)
        )
        if self.static:
            z = z + self.lin(b["X"])
        return z[:, 0] + b["off"]

    def extra(self):
        return self.ad(self.va - self.vb), self.af(self.va + self.vb)[:, 0]


def _aux_loss(pd_, pf, Y, ok, w):
    return (
        (
            F.smooth_l1_loss(pd_, Y[:, :4], reduction="none").mean(1)
            + F.binary_cross_entropy_with_logits(pf, Y[:, 4], reduction="none")
        )
        * w
        * ok
    ).mean()


def fit(
    D,
    tr,
    te,
    w,
    seeds=(0, 1, 2),
    kind="gru",
    d=32,
    drop=0.3,
    head="siam",
    static=False,
    wide=False,
    aux=0.0,
    epochs=10,
    lr=2e-3,
    wd=0.05,
    bs=128,
    ratings=True,
    curve=False,
    hook=None,
):
    B = dict(HA=D["HA"], HB=D["HB"], off=_t(v3_logit(D, tr, w)) if wide else torch.zeros(len(D["y"])))
    if not ratings:
        B["HA"], B["HB"] = B["HA"].clone(), B["HB"].clone()
        B["HA"][..., OPP] = 0
        B["HB"][..., OPP] = 0
    if static:
        B["A"], B["B"] = _std(D, tr, "AB")
        s = D["X"][tr].std(0)
        s[s == 0] = 1
        B["X"] = _t(D["X"] / s)
    if kind == "match":
        p = np.concatenate([D["SA"][tr], D["SB"][tr]])
        s = p.std(0)
        B["qa"], B["qb"] = _t(D["SA"] / s), _t(D["SB"] / s)
        s = np.r_[s, 1]
        B["OA"], B["OB"] = _t(D["OA"] / s), _t(D["OB"] / s)
    y, wt = D["y"], torch.zeros(len(D["y"]))
    wt[tr] = _t(w / w.mean())
    tr, te = torch.as_tensor(tr), torch.as_tensor(te)
    out = np.zeros((epochs, len(te)))
    for sd in seeds:
        torch.manual_seed(sd)
        net = Net(kind, d, drop, head, static, wide, D["A"].shape[1], aux)
        opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
        for e in range(epochs):
            net.train()
            for i in tr[torch.randperm(len(tr))].split(bs):
                l = (
                    F.binary_cross_entropy_with_logits(net({k: v[i] for k, v in B.items()}), y[i], reduction="none")
                    * wt[i]
                ).mean()
                if aux:
                    l = l + aux * _aux_loss(*net.extra(), D["aux"][i], D["auxok"][i], wt[i])
                opt.zero_grad()
                l.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
            if curve or e == epochs - 1:
                net.eval()
                with torch.no_grad():
                    out[e] += net({k: v[te] for k, v in B.items()}).numpy() / len(seeds)
        if hook:
            hook(net, {k: v[te] for k, v in B.items()}, sd)
    return out if curve else out[-1]


def gru(*a, **k):
    return fit(*a, kind="gru", **k)


def transformer(*a, **k):
    return fit(*a, kind="trf", **k)


def cross(*a, **k):
    return fit(*a, kind="cross", **k)


def conv(*a, **k):
    return fit(*a, kind="conv", **k)


def attnpool(*a, **k):
    return fit(*a, kind="attn", **k)


def opp_match(*a, **k):
    return fit(*a, kind="match", **k)


class SLin(nn.Module):
    """One linear layer per seed, run side by side."""

    def __init__(self, S, i, o, zero=False, bias=True, gain=1.0):
        super().__init__()
        self.w = nn.Parameter(
            torch.zeros(S, i, o) if zero else (torch.rand(S, i, o) * 2 - 1) * gain * (3 / i) ** 0.5 * 0.6
        )
        self.b = nn.Parameter(torch.zeros(S, 1, o)) if bias else None

    def forward(self, x):
        z = torch.matmul(x, self.w)
        return z if self.b is None else z + self.b


class FighterState(nn.Module):
    def __init__(self, S, d, drop, head, wide, nx, opp, msg=32):
        super().__init__()
        self.S, self.d, self.head, self.opp = S, d, head, opp
        self.h0 = nn.Parameter(torch.zeros(S, 1, d))
        self.m = SLin(S, msg + d + d, d)
        self.g = SLin(S, 2 * d + 2, 2 * d)
        self.c = SLin(S, 2 * d + 2, d)
        self.o = SLin(S, d, d)
        self.h1 = SLin(S, (d + 2) * (2 if head == "pair" else 1), d)
        self.h2 = SLin(S, d, 1, zero=wide, bias=False)
        self.dr = nn.Dropout(drop)
        self.ad, self.af = SLin(S, d, 4, bias=False), SLin(S, d, 1)
        self.lin = SLin(S, nx, 1, zero=True, bias=False) if nx else None

    def update(self, h, ho, x, e):
        """New state from own state h, opponent's pre-fight state ho, fight record x, time gap e."""
        S = self.S
        x = x.expand(S, -1, -1)
        e = e.expand(S, -1, -1)
        ho = self.o(ho) * self.opp
        m = torch.tanh(self.m(self.dr(torch.cat([x, h, ho], 2))))
        z = torch.cat([m, h, e], 2)
        r, u = torch.sigmoid(self.g(z)).chunk(2, 2)
        return (1 - u) * h + u * torch.tanh(self.c(torch.cat([m, r * h, e], 2)))

    def strength(self, a, b, ea, eb):
        S = self.S
        A, B = torch.cat([self.dr(a), ea.expand(S, -1, -1)], 2), torch.cat([self.dr(b), eb.expand(S, -1, -1)], 2)

        def f(v):
            return self.h2(self.dr(torch.relu(self.h1(v))))[..., 0]

        return f(torch.cat([A, B], 2)) - f(torch.cat([B, A], 2)) if self.head == "pair" else f(A) - f(B)


def fighter_state(
    D,
    tr,
    te,
    w,
    seeds=(0, 1, 2),
    d=32,
    drop=0.2,
    head="siam",
    static=False,
    wide=False,
    aux=0.0,
    epochs=30,
    lr=3e-3,
    wd=0.05,
    window=40,
    opp=1.0,
    curve=False,
    every=5,
    init=None,
    keep=None,
    hook=None,
):
    """Fighter states carried through the timeline. Weights learn from rows tr only; states keep updating up to the day before each fight.
    init: state dict to start from (e.g. last year's net), keep: list that receives the fitted state dict. curve: a row per `every` epochs.
    """
    S, n = len(seeds), len(D["y"])
    torch.manual_seed(1000 + seeds[0])
    y = D["y"]
    wt = torch.zeros(n)
    wt[tr] = _t(w / w.mean())
    off = _t(v3_logit(D, tr, w)) if wide else torch.zeros(n)
    X = None
    if static:
        s_ = D["X"][tr].std(0)
        s_[s_ == 0] = 1
        X = _t(D["X"] / s_)
    net = FighterState(S, d, drop, head, wide, 63 if static else 0, opp)
    if init is not None:
        net.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr, weight_decay=wd)
    st = D["steps"]
    seen = np.zeros(n, bool)
    seen[tr] = True
    lastday = max(st[i]["t"] for i in range(len(st)) if seen[st[i]["p"]].any())
    ntr = sum(s["t"] <= lastday for s in st)
    want = np.zeros(n, bool)
    want[te] = True
    nte = max(i for i in range(len(st)) if want[st[i]["p"]].any()) + 1

    def run(H, block, train):
        """H (S, all fighters, d) detached. Returns loss, predictions, new H."""
        ids = np.unique(
            np.concatenate(
                [np.concatenate([s["a"], s["b"]] + [u[0] for u in s["up"]] + [u[1] for u in s["up"]]) for s in block]
            ).astype(int)
        )
        pos = np.full(D["nf"], -1)
        pos[ids] = np.arange(len(ids))
        h, fresh = H[:, ids], fr[ids]
        h = torch.where(_t(fresh)[None, :, None] > 0, net.h0.expand(-1, len(ids), -1), h)
        loss, tot, pred = 0.0, 0.0, []
        for s in block:
            if len(s["p"]):
                a, b = h[:, pos[s["a"]]], h[:, pos[s["b"]]]
                z = net.strength(a, b, s["ea"], s["eb"]) + off[s["p"]]
                if X is not None:
                    z = z + net.lin(X[s["p"]].expand(S, -1, -1))[..., 0]
                if train:
                    v = wt[s["p"]]
                    Y = y[s["p"]].expand(S, -1)
                    loss = loss + (F.binary_cross_entropy_with_logits(z, Y, reduction="none") * v).sum()
                    tot += float(v.sum())
                    if aux:
                        q = D["aux"][s["p"]]
                        k = v * D["auxok"][s["p"]]
                        pdif, pf = net.ad(a - b), net.af(a + b)[..., 0]
                        loss = (
                            loss
                            + aux
                            * (
                                (
                                    F.smooth_l1_loss(pdif, q[:, :4].expand(S, -1, -1), reduction="none").mean(2)
                                    + F.binary_cross_entropy_with_logits(pf, q[:, 4].expand(S, -1), reduction="none")
                                )
                                * k
                            ).sum()
                        )
                else:
                    pred.append((s["p"], z.mean(0).numpy()))
                    net.pre.append((s["p"], a.numpy(), b.numpy()))  # states before the fight
            for me, op, x, e in s["up"]:
                i = torch.as_tensor(pos[me])
                h = h.index_copy(1, i, net.update(h[:, i], h[:, pos[op]], x, e))
        fr[np.unique(np.concatenate([u[0] for s in block for u in s["up"]] + [np.zeros(0, int)]).astype(int))] = 0
        H = H.clone()
        H[:, ids] = h.detach()
        return loss / max(tot, 1.0), pred, H

    def evaluate():
        net.eval()
        net.pre = []
        fr[:] = 1
        H = torch.zeros(S, D["nf"], d)
        z = np.full(n, np.nan)
        with torch.no_grad():
            for i in range(0, nte, 40):
                _, p, H = run(H, st[i : min(i + 40, nte)], False)
                for r, v in p:
                    z[r] = v
        if hook:
            hook(net, H, z)
        return z[te]

    fr, out = np.ones(D["nf"]), []
    for e in range(epochs):
        net.train()
        fr[:] = 1
        H = torch.zeros(S, D["nf"], d)
        first = int(torch.randint(window // 2, window + 1, (1,)))
        cuts = [0] + list(range(first, ntr, window)) + [ntr]
        for i, j in zip(cuts, cuts[1:]):
            if i == j:
                continue
            l, _, H = run(H, st[i:j], True)
            if torch.is_tensor(l) and l.requires_grad and float(l) > 0:
                opt.zero_grad()
                (l * S).backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0 * S**0.5)
                opt.step()
        if curve and (e + 1) % every == 0:
            out.append(evaluate())
    if keep is not None:
        keep.append({k: v.detach().clone() for k, v in net.state_dict().items()})
    return np.array(out) if curve else evaluate()
