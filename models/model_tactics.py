"""
Pre-match model: history average x GNN correction.

    prediction = formation average x level x opponent history x own defensive history x correction

The first four parts are `HistoryModel`: a weighted average whose weights are learned.
The correction comes from `Encoder`, a GNN over 25 position slots and 12 zones, and
starts at exactly x1. Every rung of the comparison ladder is this file with switches off.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from preprocessing.build_match_graphs import LI, P, PI, Z
from preprocessing.tactics_data import FULL, OUTPUTS, Graphs, Stats, family, spell_counts

HIDDEN = 48
GROUP_OF = {"zone_press": 0, "zone_lost": 0, "zone_box": 0, "pos_press": 1, "pos_box": 1,
            "team_box": 2, "link_n": 3, "link_fail": 3}          # which history weights an output uses
OI = {k: i for i, k in enumerate(OUTPUTS)}
SHAPE = {"zone_press": (Z,), "zone_lost": (Z,), "zone_box": (Z,), "pos_press": (P,), "pos_box": (P,),
         "team_box": (1,), "link_n": (P, P), "link_fail": (P, P)}
HIDE_POS, HIDE_ZONE = [6, 7, 8], [3, 4, 5]                       # box entries, shots, xG
RECEIVED = 1                                                     # column of log(1 + received per 90)


@dataclass(frozen=True)
class Config:
    history: bool = True        # use the attacking team's earlier matches
    defence: bool = True        # use what teams did against the opponent
    weights: str = "learned"    # "equal", "strict" (same formation only) or "learned"
    gnn: bool = True            # correction on or off
    messages: bool = True       # False = same network with no message passing
    dropout: float = 0.3
    lr: float = 2e-3
    weight_decay: float = 1e-2
    epochs: int = 12
    danger_weight: float = 0.3
    n_groups: int = 0           # size of the optional group label (league, style, ...)


LADDER = {
    "formation average": Config(history=False, defence=False, weights="equal", gnn=False),
    "team history": Config(defence=False, weights="equal", gnn=False),
    "+ your defence": Config(weights="equal", gnn=False),
    "strict formation": Config(weights="strict", gnn=False),
    "learned weights": Config(gnn=False),
    "no message passing": Config(messages=False),
    "full GNN": Config(),
}


class Tensors:
    """All past graphs on the device, scaled with training-period statistics."""

    def __init__(self, g: Graphs, stats: Stats, device):
        t = lambda a, d=torch.float32: torch.as_tensor(np.asarray(a), dtype=d, device=device)
        self.g, self.stats, self.device = g, stats, device
        self.mask = t(g.mask, torch.bool)
        self.pos_mu, self.pos_sd = t(stats.pos_mu), t(stats.pos_sd)
        self.x_pos = (t(g.x_pos) - self.pos_mu) / self.pos_sd * self.mask[..., None]
        self.x_zone = (t(g.x_zone) - t(stats.zone_mu)) / t(stats.zone_sd)
        n = g.link[..., LI["attempts"]]
        self.link90 = t(g.link90)
        feats = [(n - g.link[..., LI["failed"]] + 5 * .78) / (n + 5) - .78,
                 (g.link[..., LI["pressed"]] + 5 * .15) / (n + 5) - .15,
                 (g.link[..., LI["length"]] + 5 * 20) / (n + 5) / 20 - 1]
        self.edge = t(np.stack(feats, 1))                        # S x 3 x 25 x 25
        total = np.maximum(g.touch.sum(-1, keepdims=True), 1)
        self.touch = t(g.touch / total)                          # share of a position's touches per zone
        self.minutes = t(g.minutes)
        self.pos_share = self.minutes[:, None] / t(g.pos[..., PI["minutes"]]).clamp(min=1)   # spell / position minutes
        self.formation = np.array(g.formation)
        self.form_id = t([stats.formation_id(f) for f in g.formation], torch.long)
        self.home = t([g.rows[r]["home"] for r in g.row_of], torch.long)
        self.fam = [family(f) for f in g.formation]
        counts = spell_counts(g)
        self.mean = {k: t(v) for k, v in stats.mean.items()}
        self.home_rate = {k: t(v) for k, v in stats.home.items()}
        self.fail = t(stats.fail)
        self.y = {k: t(v) for k, v in counts.items()}
        self.e = {}
        for k in counts:
            scale = self.minutes / FULL * self.home_rate[k][self.home]
            self.e[k] = self.mean[k][self.form_id] * scale.view(-1, *[1] * len(SHAPE[k]))
        d2 = ((stats.spot[:, None] - stats.spot[None]) ** 2).sum(-1)
        near = np.exp(-d2 / (2 * 12.0 ** 2)) * stats.seen[:, None] * stats.seen[None]
        np.fill_diagonal(near, 0)
        self.near = t(near)                                      # how alike two roles are, by where they play

    def batch(self, samples, formations, mode, groups=None):
        """Pre-match description of fixtures. `formations`: the attacking formation assumed for each."""
        spells, days = {}, {}
        for side in ("attack", "defend"):
            rows = [[(s, smp["day"] - self._day(r)) for r in smp[side] for s in self.g.spells_of[r]] for smp in samples]
            k = max(map(len, rows))
            spells[side] = np.array([[s for s, _ in r] + [-1] * (k - len(r)) for r in rows])
            days[side] = np.array([[d for _, d in r] + [0] * (k - len(r)) for r in rows], np.float32)
        out = {"form": [self.stats.formation_id(f) for f in formations], "mode": mode,
               "home": [s["home"] for s in samples], "group": groups if groups is not None else [-1] * len(samples)}
        out = {k: torch.as_tensor(np.asarray(v), dtype=torch.long, device=self.device) for k, v in out.items()}
        for side, idx in spells.items():
            rel = np.full(idx.shape, 2)
            for b, f in enumerate(formations):
                for j, s in enumerate(idx[b]):
                    if s >= 0:
                        rel[b, j] = 0 if self.formation[s] == f else 1 if self.fam[s] == family(f) else 2
            out[side] = torch.as_tensor(idx, device=self.device)
            out[side + "_days"] = torch.as_tensor(days[side], device=self.device)
            out[side + "_rel"] = torch.as_tensor(rel, device=self.device)
        return out

    def _day(self, r):
        from datetime import date
        return date.fromisoformat(self.g.rows[r]["date"]).toordinal()


def take(batch, idx):
    return {k: v[idx] for k, v in batch.items()}


# ---------------------------------------------------------------- learned history average

class HistoryModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        n = len(OUTPUTS)
        self.form = nn.Parameter(torch.tensor([0.5, -0.5]).repeat(2, 2, 4, 1))   # side x mode x group x (similar, different)
        self.fade = nn.Parameter(torch.full((2, 4), -2.5))                    # recency, per 30 days
        self.venue = nn.Parameter(torch.full((2, 4), 2.0))
        self.role = nn.Parameter(torch.full((2, 4), -2.0))                    # how much nearby roles lend
        self.trust = nn.Parameter(torch.full((2, n), 1.6))                    # log of prior strength, in matches
        self.power = nn.Parameter(torch.ones(2, n))
        self.mix = nn.Parameter(torch.ones(n, 2))                             # formation vs overall average, per mode
        self.level = nn.Parameter(torch.zeros(max(cfg.n_groups, 1), n))

    def weights(self, batch, side):
        """fixture x group x past graph. Minutes are not included here."""
        s = 0 if side == "attack" else 1
        idx, rel = batch[side], batch[side + "_rel"]
        real = (idx >= 0).float()[:, None]
        if self.cfg.weights == "equal":
            return real.expand(-1, 4, -1)
        if self.cfg.weights == "strict":
            return (real * (rel == 0).float()[:, None]).expand(-1, 4, -1)
        other = torch.sigmoid(self.form[s][batch["mode"]])               # fixture x group x 2; a guess is trusted less
        table = torch.cat([torch.ones_like(other[..., :1]), other], -1)
        w = table.gather(2, rel[:, None].expand(-1, 4, -1))
        w = w * torch.exp(-F.softplus(self.fade[s])[None, :, None] * batch[side + "_days"][:, None] / 30)
        away = batch["_home"][side] != batch["home"][:, None]
        return real * w * torch.where(away[:, None], torch.sigmoid(self.venue[s])[None, :, None], 1.0)

    def lend(self, a, grp, s, near):
        if self.cfg.weights != "learned" or grp not in (1, 3):
            return a
        mat = torch.eye(P, device=a.device) + torch.sigmoid(self.role[s, grp]) * near
        return a @ mat.T if grp == 1 else mat @ a @ mat.T

    def forward(self, t: Tensors, batch):
        """log-mean (logit for link_fail) per output, plus the log-ratios fed to the correction."""
        batch = dict(batch, _home={s: t.home[batch[s].clamp(min=0)] for s in ("attack", "defend")})
        w = {s: self.weights(batch, s) for s in ("attack", "defend")}
        used = [s for s, on in (("attack", self.cfg.history), ("defend", self.cfg.defence)) if on]
        out, ratios = {}, {}
        for k in OUTPUTS:
            o, grp, dims = OI[k], GROUP_OF[k], [1] * len(SHAPE[k])
            view = lambda v: v.view(-1, *dims)
            if k == "link_fail":
                base = torch.logit(t.fail)[None].expand(len(batch["home"]), -1, -1)
            else:
                m = view(torch.sigmoid(self.mix[o][batch["mode"]]))
                prior = m * t.mean[k][batch["form"]] + (1 - m) * t.mean[k][-1]
                base = torch.log(prior * view(t.home_rate[k][batch["home"]]))
            total, rs = base, []
            for side in ("attack", "defend"):
                if side not in used:
                    rs.append(torch.zeros_like(base)); continue
                s, idx = 0 if side == "attack" else 1, batch[side].clamp(min=0)
                ws, strength = w[side][:, grp], torch.exp(self.trust[s, o])
                pool = lambda a: self.lend(torch.einsum("bk,bk...->b...", ws, a[idx]), grp, s, t.near)
                if k == "link_fail":
                    rate = (pool(t.y["link_fail"]) + strength * t.fail) / (pool(t.y["link_n"]) + strength)
                    r = torch.logit(rate.clamp(1e-4, 1 - 1e-4)) - base
                else:
                    b = t.mean[k][batch["form"]]
                    r = torch.log((pool(t.y[k]) + strength * b) / (pool(t.e[k]) + strength * b))
                total = total + self.power[s, o] * r
                rs.append(r)
            if self.cfg.n_groups:
                known = (batch["group"] >= 0).float()
                total = total + view(self.level[batch["group"].clamp(min=0), o] * known)
            out[k], ratios[k] = total, torch.stack(rs, -1)
        return out, ratios, w


# ---------------------------------------------------------------- message passing

def zone_neighbours():
    a = torch.zeros(Z, Z)
    for z in range(Z):
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            c, r = z // 3 + d[0], z % 3 + d[1]
            if 0 <= c < 4 and 0 <= r < 3:
                a[z, c * 3 + r] = 1
    return a / a.sum(1, keepdim=True)


class Round(nn.Module):
    """
    One round of message passing, five message types with their own weights.
    A pass-link message is (passes per 90 / 20) x a network of the neighbour's vector whose
    parts are scaled by the link's completion, pressure share and length.
    """

    def __init__(self, dropout):
        super().__init__()
        lin = lambda: nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.own_p, self.own_z = nn.Linear(HIDDEN, HIDDEN), nn.Linear(HIDDEN, HIDDEN)
        self.supply, self.outlet = nn.ModuleList(lin() for _ in range(4)), nn.ModuleList(lin() for _ in range(4))
        self.location, self.occupancy, self.spill = lin(), lin(), lin()
        self.norm_p, self.norm_z, self.drop = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN), nn.Dropout(dropout)

    def forward(self, p, z, link, edge, touch, near, messages):
        mp, mz = self.own_p(p), self.own_z(z)
        if messages:
            sp, sz = F.gelu(p), F.gelu(z)
            a = link / 20
            mats = [a] + [a * edge[:, i] for i in range(3)]
            for m, s, o in zip(mats, self.supply, self.outlet):
                mp = mp + m.transpose(1, 2) @ s(sp) + m @ o(sp)
            mp = mp + touch @ self.location(sz)
            mz = mz + touch.transpose(1, 2) @ self.occupancy(sp) + near @ self.spill(sz)
        return self.norm_p(p + self.drop(F.gelu(mp))), self.norm_z(z + self.drop(F.gelu(mz)))


class Encoder(nn.Module):
    def __init__(self, dropout, messages=True):
        super().__init__()
        self.messages = messages
        self.in_p, self.in_z = nn.Linear(19, HIDDEN), nn.Linear(6, HIDDEN)
        self.role, self.area = nn.Parameter(torch.randn(P, HIDDEN) * .1), nn.Parameter(torch.randn(Z, HIDDEN) * .1)
        self.rounds = nn.ModuleList(Round(dropout) for _ in range(2))
        self.register_buffer("near", zone_neighbours())

    def forward(self, x_pos, x_zone, link, edge, touch, mask):
        on = mask[..., None].float()
        link = link * on * on.transpose(1, 2)
        touch = touch * on
        p, z = (self.in_p(x_pos) + self.role) * on, self.in_z(x_zone) + self.area
        for r in self.rounds:
            p, z = r(p, z, link, edge, touch, self.near, self.messages)
            p = p * on
        return p, z


def mlp(i, o, dropout, zero=True):
    last = nn.Linear(HIDDEN, o)
    if zero:
        nn.init.zeros_(last.weight); nn.init.zeros_(last.bias)
    return nn.Sequential(nn.Linear(i, HIDDEN), nn.GELU(), nn.Dropout(dropout), last)


class TacticsModel(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.history = HistoryModel(cfg)
        if cfg.gnn:
            d = cfg.dropout
            self.encoder = Encoder(d, cfg.messages)
            self.zone_head = mlp(4 * HIDDEN + 6, 3, d)
            self.pos_head = mlp(4 * HIDDEN + 4, 2, d)
            self.team_head = mlp(2 * HIDDEN + 2, 1, d)
            self.ends = nn.Linear(2 * HIDDEN, 16)
            self.link_head = mlp(32 + 4, 2, d)
            self.danger_head = mlp(2 * HIDDEN, 1, d, zero=False)

    def encode(self, t: Tensors, spells, hide=False, link=None, x_pos=None):
        xp, xz = (t.x_pos[spells] if x_pos is None else x_pos), t.x_zone[spells]
        if hide:
            xp, xz = xp.clone(), xz.clone()
            xp[..., HIDE_POS] = 0; xz[..., HIDE_ZONE] = 0
        return self.encoder(xp, xz, t.link90[spells] if link is None else link, t.edge[spells], t.touch[spells], t.mask[spells])

    def forward(self, t: Tensors, batch, correction=None):
        out, ratio, w = self.history(t, batch)
        if not self.cfg.gnn:
            return out
        c = self.correction(t, batch, ratio, w)
        return {k: out[k] + c[k] for k in OUTPUTS}

    def correction(self, t, batch, ratio, w):
        spells, inverse = torch.unique(torch.cat([batch["attack"].clamp(min=0).flatten(), batch["defend"].clamp(min=0).flatten()]), return_inverse=True)
        hp, hz = self.encode(t, spells)
        on, mins = t.mask[spells].float(), t.minutes[spells] / FULL
        cut = batch["attack"].numel()
        pos, zone, team = [], [], []
        for s, (side, inv) in enumerate((("attack", inverse[:cut]), ("defend", inverse[cut:]))):
            idx = inv.view(batch[side].shape)
            wp, wz = w[side][:, 1] * mins[idx], w[side][:, 0] * mins[idx]
            top = self.history.lend(torch.einsum("bk,bkp,bkph->bhp", wp, on[idx], hp[idx]), 1, s, t.near)
            low = self.history.lend(torch.einsum("bk,bkp->bp", wp, on[idx]), 1, s, t.near)
            p = (top / (low[:, None] + .5)).transpose(1, 2)
            z = torch.einsum("bk,bkzh->bzh", wz, hz[idx]) / (wz.sum(1)[:, None, None] + .5)
            pos.append(p); zone.append(z)
            team.append((p * low[..., None]).sum(1) / (low.sum(1)[:, None] + .5) + z.mean(1))
        whole = torch.cat(team, -1)
        wide = lambda n: whole[:, None].expand(-1, n, -1)
        zc = self.zone_head(torch.cat([*zone, wide(Z), *(ratio[k] for k in OUTPUTS[:3])], -1))
        pc = self.pos_head(torch.cat([*pos, wide(P), ratio["pos_press"], ratio["pos_box"]], -1))
        tc = self.team_head(torch.cat([whole, ratio["team_box"][:, 0]], -1))
        e = self.ends(torch.cat(pos, -1))
        pair = torch.cat([e[:, :, None].expand(-1, -1, P, -1), e[:, None].expand(-1, P, -1, -1), ratio["link_n"], ratio["link_fail"]], -1)
        lc = self.link_head(pair)
        return {"zone_press": zc[..., 0], "zone_lost": zc[..., 1], "zone_box": zc[..., 2], "pos_press": pc[..., 0],
                "pos_box": pc[..., 1], "team_box": tc, "link_n": lc[..., 0], "link_fail": lc[..., 1]}

    # ---- danger head and link cutting -------------------------------------------------

    def danger(self, t: Tensors, spells, link=None, x_pos=None):
        """log box entries per FULL minutes read off a graph's shape, with box, shot and xG inputs hidden."""
        p, z = self.encode(t, spells, hide=True, link=link, x_pos=x_pos)
        on = t.mask[spells].float()[..., None]
        whole = torch.cat([(p * on).sum(1) / on.sum(1).clamp(min=1), z.mean(1)], -1)
        return self.danger_head(whole)[:, 0] + torch.log(t.mean["team_box"][-1])

    @torch.no_grad()
    def cut_link(self, t: Tensors, batch, fixture, links, chunk=1500):
        """
        What if these links were shut down? For each (passer, receiver) slot pair, removes the
        link from the opponent's past graphs, shares its passes among the passer's other links
        and reads danger again. Returns (danger now, array of danger after each cut), both in
        box entries per match, weighted over past graphs like team danger is.
        """
        self.eval()
        one = take(batch, torch.tensor([fixture], device=t.device))
        _, _, w = self.history(t, one)
        spells = one["attack"][0]
        ok = spells >= 0
        spells, weight = spells[ok], (w["attack"][0, 2][ok] * t.minutes[spells[ok]])
        weight = weight / weight.sum()
        now = float((self.danger(t, spells).exp() * weight).sum())
        jobs, after = [], []
        for i, j in links:
            jobs.append(cut_graphs(t, spells, i, j))
        per = max(1, chunk // len(spells))
        for a in range(0, len(jobs), per):
            part = jobs[a:a + per]
            d = self.danger(t, spells.repeat(len(part)), torch.cat([x[0] for x in part]), torch.cat([x[1] for x in part]))
            after += (d.exp().view(len(part), -1) * weight).sum(1).tolist()
        return now, np.array(after)


def cut_graphs(t: Tensors, spells, i, j):
    """
    Links and node inputs of graphs with link i -> j removed and its passes rerouted.
    The passer's total stays the same; receivers' "received" follows, counting completed passes only.
    """
    on = t.mask[spells].float()
    link = t.link90[spells] * on[:, :, None] * on[:, None]
    lost = link[:, i, j].clone()
    link[:, i, j] = 0
    rest = link[:, i].sum(1, keepdim=True)
    extra = link[:, i] / rest.clamp(min=1e-6) * lost[:, None]
    link[:, i] += extra
    change = extra.clone(); change[:, j] -= lost
    done = change * (t.edge[spells][:, 0, i] + .78) * t.pos_share[spells]
    x = t.x_pos[spells].clone()
    raw = torch.expm1(x[..., RECEIVED] * t.pos_sd[RECEIVED] + t.pos_mu[RECEIVED])
    new = (torch.log1p((raw + done).clamp(min=0)) - t.pos_mu[RECEIVED]) / t.pos_sd[RECEIVED]
    x[..., RECEIVED] = torch.where((done != 0) & t.mask[spells], new, x[..., RECEIVED])
    return link, x


# ---------------------------------------------------------------- losses

def deviance(k, pred, y):
    """Per-fixture deviance (lower is better). Fractional counts are fine."""
    if k == "link_fail":
        n, bad = y["link_n"], y["link_fail"]
        q = (bad / n.clamp(min=1e-6)).clamp(0, 1)
        d = 2 * n * (torch.xlogy(q, q) + torch.xlogy(1 - q, 1 - q) - q * F.logsigmoid(pred) - (1 - q) * F.logsigmoid(-pred))
        return d.flatten(1).sum(1)
    v = y[k]
    d = 2 * (torch.xlogy(v, v) - v * pred - v + pred.exp())
    if k == "zone_lost":
        d = d[:, :6]                                             # own half only
    if k == "link_n":
        d = d * (1 - torch.eye(P, device=d.device))
    return d.flatten(1).sum(1)
