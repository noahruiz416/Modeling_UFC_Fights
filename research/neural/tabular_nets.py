"""Networks with the same features as Version 3. Each one computes f(fight) - f(fight with the fighters swapped), so a
swap gives exactly the opposite log-odds. All seeds are trained side by side: every weight has a leading seed axis.

predict(arch, params, Z, y, yr, dates, train_idx, test_idx, weights, seeds) -> log-odds for the test rows

arch: logreg (Version 3 itself, as a check), mlp (difference network), siamese (separate strengths), pair, resnet, gated,
      ftt (small transformer), nam (additive network), cross, widedeep (a correction to Version 3)
params, all optional:
  inp        diff: a minus b | siam: one fighter at a time | raw: a, b, corner | mix: a minus b, corner, a plus b
  sty, flag  add the 22 style rates, add flags for missing values
  width, depth, drop, idrop, wd, lr, bs, epochs, act, heads, rank
  emb        None, plr or ple: how each number is expanded before the first layer (nb: size, sig: scale)
  aux, auxw  also predict how and when the fight ends
  wide       None, in or oof: start from Version 3's forecast (oof: training rows use out-of-fold forecasts)
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

torch.set_num_threads(1)
DEF = dict(
    inp="diff",
    sty=0,
    flag=0,
    width=32,
    depth=1,
    drop=0.2,
    idrop=0.0,
    wd=0.1,
    lr=1e-3,
    bs=256,
    epochs=20,
    act="silu",
    emb=None,
    nb=6,
    sig=0.3,
    rank=4,
    aux=None,
    auxw=0.3,
    wide=None,
    heads=2,
)
ARCH = dict(
    logreg={},
    mlp={},
    siamese=dict(inp="siam"),
    pair=dict(inp="raw"),
    resnet=dict(depth=2),
    gated=dict(depth=2),
    ftt=dict(inp="tok", width=8),
    nam=dict(width=16),
    cross=dict(inp="raw"),
    widedeep=dict(inp="mix", wide="in"),
)


# ---------- inputs ----------
def inputs(Z, tr, p):
    """-> u+, u- (n,p) and corner columns c (n,3), scaled with training rows only"""
    X = Z["X"]
    s = X[tr].std(0)
    s[s == 0] = 1
    x = X / s
    c = x[:, -3:]

    def pairz(A, B):
        t = np.r_[A[tr], B[tr]]
        m = np.nanmean(t, 0)
        s = np.nanstd(t, 0)
        s[s == 0] = 1
        return [np.nan_to_num(np.clip((v - m) / s, -6, 6)) for v in (A, B)]

    a, b = pairz(Z["A"], Z["B"])
    if p["sty"]:
        sa, sb = pairz(Z["SA"], Z["SB"])
        a, b = np.c_[a, sa], np.c_[b, sb]
    if p["flag"]:
        j = np.isnan(Z["A"][tr]).mean(0) > 0.005
        a, b = np.c_[a, np.isnan(Z["A"])[:, j]], np.c_[b, np.isnan(Z["B"])[:, j]]
    k = p["inp"]
    if k == "diff":
        if p["sty"]:
            d = Z["SA"] - Z["SB"]
            x = np.c_[x[:, :-3], np.nan_to_num(d / np.nanstd(d[tr], 0)), c]
        u, v = x, -x
    elif k == "siam":
        u, v = a, b
    elif k in ("raw", "tok"):
        u, v = np.c_[a, b, c], np.c_[b, a, -c]
    elif k == "mix":
        u, v = np.c_[(a - b) / 2**0.5, c, (a + b) / 2**0.5], np.c_[(b - a) / 2**0.5, -c, (a + b) / 2**0.5]
    return [torch.tensor(np.ascontiguousarray(q), dtype=torch.float32) for q in (u, v, c)]


def v3fit(Z, y, tr, w, C=0.01):
    X = Z["X"]
    s = X[tr].std(0)
    s[s == 0] = 1
    return (
        LogisticRegression(C=C, fit_intercept=False, max_iter=3000).fit(X[tr] / s, y[tr], sample_weight=w).coef_[0] / s
    )


def offset(Z, y, tr, te, w, kind, seed=0):
    o = np.zeros(len(y))
    o[te] = Z["X"][te] @ v3fit(Z, y, tr, w)
    if kind == "in":
        o[tr] = Z["X"][tr] @ v3fit(Z, y, tr, w)
    else:
        f = np.random.default_rng(seed).integers(0, 10, len(tr))
        for i in range(10):
            o[tr[f == i]] = Z["X"][tr[f == i]] @ v3fit(Z, y, tr[f != i], w[f != i])
    return torch.tensor(o, dtype=torch.float32)


# ---------- layers with a seed axis K ----------
class Lin(nn.Module):
    def __init__(self, K, i, o, bias=True, zero=False):
        super().__init__()
        r = 1 / math.sqrt(i)
        self.W = nn.Parameter(torch.zeros(K, i, o) if zero else torch.empty(K, i, o).uniform_(-r, r))
        self.b = nn.Parameter(torch.zeros(K, 1, o) if zero else torch.empty(K, 1, o).uniform_(-r, r)) if bias else None

    def forward(self, x):
        h = x.shape
        x = x.reshape(h[0], -1, h[-1])
        x = x @ self.W
        if self.b is not None:
            x = x + self.b
        return x.reshape(*h[:-1], -1)


class Norm(nn.Module):
    def __init__(self, K, d):
        super().__init__()
        self.g = nn.Parameter(torch.ones(K, 1, d))
        self.b = nn.Parameter(torch.zeros(K, 1, d))

    def forward(self, x):
        h = x.shape
        x = F.layer_norm(x, h[-1:]).reshape(h[0], -1, h[-1])
        return (x * self.g + self.b).reshape(h)


class PLR(nn.Module):  # periodic -> per-feature linear -> relu
    def __init__(self, K, p, d, sig, k=6):
        super().__init__()
        self.f = nn.Parameter(torch.randn(K, 1, p, k) * sig)
        r = 1 / math.sqrt(2 * k)
        self.W = nn.Parameter(torch.empty(K, p, 2 * k, d).uniform_(-r, r))
        self.b = nn.Parameter(torch.empty(K, 1, p, d).uniform_(-r, r))

    def forward(self, x):
        z = 2 * math.pi * x[..., None] * self.f
        z = torch.cat([z.sin(), z.cos()], -1)
        return F.relu(torch.einsum("knpi,kpid->knpd", z, self.W) + self.b).flatten(2)


class PLE(nn.Module):  # piecewise-linear encoding, quantile bins (symmetric in the swap)
    def __init__(self, edges):
        super().__init__()
        self.register_buffer("e", edges)  # (p,T+1)

    def forward(self, x):
        lo, hi = self.e[:, :-1], self.e[:, 1:]
        d = hi - lo
        z = (x[..., None] - lo) / d.clamp_min(1e-6)
        z = torch.where(d > 1e-6, z, torch.zeros(()))
        T = z.shape[-1]
        first = torch.arange(T) == 0
        last = torch.arange(T) == T - 1
        z = torch.where(first, z.clamp_max(1), torch.where(last, z.clamp_min(0), z.clamp(0, 1)))
        return z.flatten(2)


class Net(nn.Module):
    def __init__(self, arch, p, K, d, edges):
        super().__init__()
        self.a, self.p = arch, p
        w = p["width"]
        self.o = o = {None: 1, "head": 1 + 6, "six": 3}[p["aux"]]
        z = bool(p["wide"])
        A = dict(silu=F.silu, relu=F.relu, gelu=F.gelu, tanh=torch.tanh)
        self.act = A[p["act"]]
        self.emb = None
        q = d
        if p["emb"] == "plr":
            self.emb = PLR(K, d, p["nb"], p["sig"])
            q = d * p["nb"]
        if p["emb"] == "ple":
            self.emb = PLE(edges)
            q = d * (edges.shape[1] - 1)
        self.corner = nn.Parameter(torch.zeros(K, 1, 3)) if p["inp"] == "siam" else None
        if arch == "logreg":
            self.out = Lin(K, q, 1, bias=False, zero=True)
        elif arch in ("mlp", "siamese", "pair", "widedeep"):
            self.L = nn.ModuleList(Lin(K, q if i == 0 else w, w) for i in range(p["depth"]))
            self.out = Lin(K, w, o, zero=z)
        elif arch in ("resnet", "gated"):
            self.i = Lin(K, q, w)
            n = p["depth"]
            self.N = nn.ModuleList(Norm(K, w) for _ in range(n))
            self.L1 = nn.ModuleList(Lin(K, w, 2 * w) for _ in range(n))
            self.L2 = nn.ModuleList(Lin(K, 2 * w, 2 * w if arch == "gated" else w) for _ in range(n))
            self.n = Norm(K, w)
            self.out = Lin(K, w, o, zero=z)
        elif arch == "nam":
            self.W = nn.Parameter(torch.randn(K, 1, d, w))
            self.b = nn.Parameter(torch.randn(K, 1, d, w) * 1.5)
            self.V = nn.Parameter(torch.zeros(K, 1, d, w))
        elif arch == "cross":  # linear + low-rank products; A'MB and A'MA-B'MB terms survive the swap difference
            self.out = Lin(K, q, 1, zero=True)
            self.P = Lin(K, q, p["rank"], bias=False)
            self.Q = Lin(K, q, p["rank"], bias=False)
            self.R = nn.Parameter(torch.zeros(K, 1, p["rank"]))
        elif arch == "ftt":
            self.m = (d - 3) // 2
            T = self.m + 3
            self.wa, self.wb, self.t = [
                nn.Parameter(torch.empty(K, 1, T, w).uniform_(-1 / w**0.5, 1 / w**0.5)) for _ in range(3)
            ]
            self.cls = nn.Parameter(torch.empty(K, 1, 1, w).uniform_(-1 / w**0.5, 1 / w**0.5))
            n = p["depth"]
            self.N = nn.ModuleList(Norm(K, w) for _ in range(2 * n))
            self.QKV = nn.ModuleList(Lin(K, w, 3 * w) for _ in range(n))
            self.PR = nn.ModuleList(Lin(K, w, w) for _ in range(n))
            self.L1 = nn.ModuleList(Lin(K, w, 2 * w) for _ in range(n))
            self.L2 = nn.ModuleList(Lin(K, 2 * w, w) for _ in range(n))
            self.n = Norm(K, w)
            self.out = Lin(K, w, o, zero=z)

    def dr(self, x):
        return F.dropout(x, self.p["drop"], self.training)

    def f(self, u):
        a = self.a
        if a == "nam":
            return (self.V * torch.tanh(u[..., None] * self.W + self.b)).sum((-1, -2), keepdim=False)[..., None]
        if a == "ftt":
            m = self.m
            A, B, c = u[..., :m], u[..., m : 2 * m], u[..., 2 * m :]
            x = (
                torch.cat([A, c], -1)[..., None] * self.wa
                + torch.cat([B, torch.zeros_like(c)], -1)[..., None] * self.wb
                + self.t
            )
            x = torch.cat([self.cls.expand(-1, x.shape[1], -1, -1), x], 2)
            K, n, T, w = x.shape
            H = self.p["heads"]
            for i in range(self.p["depth"]):
                q = self.QKV[i](self.N[2 * i](x)).reshape(K * n, T, 3, H, w // H).permute(2, 0, 3, 1, 4)
                h = (
                    F.scaled_dot_product_attention(q[0], q[1], q[2], dropout_p=self.p["drop"] if self.training else 0)
                    .transpose(1, 2)
                    .reshape(K, n, T, w)
                )
                x = x + self.dr(self.PR[i](h))
                x = x + self.dr(self.L2[i](F.gelu(self.L1[i](self.N[2 * i + 1](x)))))
            return self.out(F.relu(self.n(x[:, :, 0])))
        if self.emb is not None:
            u = self.emb(u)
        if a == "logreg":
            return self.out(u) / 2
        if a == "cross":
            return self.out(u) + (self.dr(self.P(u) * self.Q(u)) * self.R).sum(-1, keepdim=True)
        if a in ("resnet", "gated"):
            h = self.i(u)
            for N, L1, L2 in zip(self.N, self.L1, self.L2):
                r = L2(self.dr(self.act(L1(N(h)))))
                h = h + self.dr(F.glu(r, -1) if a == "gated" else r)
            return self.out(self.act(self.n(h)))
        for L in self.L:
            u = self.dr(self.act(L(u)))
        return self.out(u)

    def forward(self, u, v, c, off):
        """-> win logit (K,n), aux logits"""
        if self.training and self.p["idrop"]:
            m = F.dropout(torch.ones_like(u), self.p["idrop"])
            if self.p["inp"] in ("raw", "tok"):
                h = (u.shape[-1] - 3) // 2
                m[..., h : 2 * h] = m[..., :h]  # hide an input for both fighters
            u, v = u * m, v * m
        K, n = u.shape[:2]
        r = self.f(torch.cat([u, v], 1))
        p, q = r[:, :n], r[:, n:]
        aux = None
        cz = (c * self.corner).sum(-1) if self.corner is not None else 0.0
        if self.p["aux"] == "six":
            t = (cz + off) / 2 if self.corner is not None or self.p["wide"] else torch.zeros(K, n)
            six = torch.cat([p + t[..., None], q - t[..., None]], -1)
            return torch.logsumexp(six[..., :3], -1) - torch.logsumexp(six[..., 3:], -1), six
        if self.p["aux"] == "head":
            aux = p[..., 1:] + q[..., 1:]
        return p[..., 0] - q[..., 0] + cz + off, aux


# ---------- training ----------
def fit(arch, params, Z, y, tr, w, seeds, te=None, epochs=None, hook=None):
    """hook(epoch, net, evaluate) after each epoch; returns (net, evaluate) with evaluate(idx)->(K,len(idx)) logits"""
    p = {**DEF, **ARCH[arch], **params}
    K = len(seeds)
    torch.manual_seed(1000003 * seeds[0] + K)
    tr = np.asarray(tr)
    w = np.asarray(w)
    u, v, c = inputs(Z, tr, p)
    off = (
        offset(Z, y, tr, np.arange(len(y)) if te is None else te, w, p["wide"], seeds[0])
        if p["wide"]
        else torch.zeros(len(y))
    )
    edges = None
    if p["emb"] == "ple":
        t = torch.cat([u[tr], v[tr]]).numpy()
        e = np.quantile(t, np.linspace(0, 1, p["nb"] + 1), 0).T
        edges = torch.tensor(e, dtype=torch.float32)
    net = Net(arch, p, K, u.shape[1], edges)
    T = torch.tensor(tr)
    ty = torch.tensor(y, dtype=torch.float32)
    tw = torch.zeros(len(y))
    tw[T] = torch.tensor(w / w.mean(), dtype=torch.float32)
    if p["aux"]:
        tm = torch.tensor(Z["method"]).long()
        rd = torch.tensor(Z["round"]).long()

    def ev(idx):
        net.eval()
        idx = torch.as_tensor(idx)
        o = []
        with torch.no_grad():
            for j in idx.split(1024):
                o.append(
                    net(u[j].expand(K, -1, -1), v[j].expand(K, -1, -1), c[j].expand(K, -1, -1), off[j].expand(K, -1))[0]
                )
        net.train()
        return torch.cat(o, 1).numpy().astype(float)

    if arch == "logreg":  # full batch, same objective as Version 3: sum w*loss + |beta|^2/(2C)
        opt = torch.optim.LBFGS(
            net.parameters(), lr=1, max_iter=300, line_search_fn="strong_wolfe", tolerance_change=1e-10
        )
        W = torch.tensor(w, dtype=torch.float32)

        def cl():
            opt.zero_grad()
            l = (
                W
                * F.binary_cross_entropy_with_logits(
                    net(u[T].expand(K, -1, -1), v[T].expand(K, -1, -1), c[T], off[T])[0],
                    ty[T].expand(K, -1),
                    reduction="none",
                )
            ).sum() + (net.out.W**2).sum() / (2 * p.get("C", 0.01))
            l.backward()
            return l

        opt.step(cl)
        return net, ev
    dec = [q for n, q in net.named_parameters() if q.dim() >= 3 and not n.endswith(".b") and n not in ("b", "corner")]
    ids = {id(q) for q in dec}
    opt = torch.optim.AdamW(
        [
            dict(params=dec, weight_decay=p["wd"]),
            dict(params=[q for q in net.parameters() if id(q) not in ids], weight_decay=0),
        ],
        lr=p["lr"],
    )
    n = len(tr)
    bs = p["bs"]
    net.train()
    for e in range(1, (epochs or p["epochs"]) + 1):
        P = T[torch.stack([torch.randperm(n) for _ in range(K)])]
        for i in range(0, n - bs // 2, bs):
            j = P[:, i : i + bs]
            z, aux = net(u[j], v[j], c[j], off[j])
            W = tw[j]
            if p["aux"] == "six":
                ok = tm[j] >= 0
                t = tm[j].clamp_min(0) + 3 * (1 - ty[j].long())
                ce = F.cross_entropy(aux.flatten(0, 1), t.flatten(), reduction="none").view(t.shape)
                b = F.binary_cross_entropy_with_logits(z, ty[j], reduction="none")
                l = torch.where(ok, p["auxw"] * ce + (1 - p["auxw"]) * b, b)
            else:
                l = F.binary_cross_entropy_with_logits(z, ty[j], reduction="none")
                if p["aux"] == "head":
                    l = l + p["auxw"] * sum(
                        F.cross_entropy(
                            aux[..., 3 * k : 3 * k + 3].flatten(0, 1), t[j].flatten(), reduction="none", ignore_index=-1
                        ).view(j.shape)
                        for k, t in ((0, tm), (1, rd))
                    )
            l = (W * l).mean(1).sum()
            opt.zero_grad()
            l.backward()
            opt.step()
        if hook:
            hook(e, net, ev)
    return net, ev


def predict(arch, params, Z, y, yr, dates, train_idx, test_idx, weights, seeds, all_seeds=False):
    y = np.asarray(y).astype(int)
    net, ev = fit(arch, params, Z, y, train_idx, weights, list(seeds), te=np.asarray(test_idx))
    z = ev(np.asarray(test_idx))
    return z if all_seeds else z.mean(0)


def targets(df):
    """aux targets from the fight table: method and round class"""
    m = df.target_method.map({"Decision": 0, "KO/TKO": 1, "Submission": 2}).fillna(-1).astype(int).values
    return m, np.minimum(df.target_round.values, 3).astype(int) - 1
