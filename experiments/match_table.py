"""
Past matches as one flat table, for the algorithms in experiments/other_models.py that can't read a passing network.

Every row is one zone, position or team of one fixture: its learned weighted history (`off`, the log of
the expected count) and the stats behind it (`x`). An algorithm predicts a correction to `off`.
"""

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from preprocessing.build_match_graphs import P, Z
from models.model_tactics import take
from preprocessing.tactics_data import FULL, OUTPUTS
from models.train_tactics import DEVICE as DEV

POS = ["passes", "received", "carries", "touches", "pressured", "lost", "box entries", "shots", "xG", "completion",
       "completion under pressure", "pass length", "forward share", "average x", "average y", "spread x", "spread y",
       "minutes", "passes under pressure"]
ZONE = ["touches", "pressured", "lost", "box entries", "shots", "xG"]
SIDES = ("opponent", "allowed by us")
ZONE_OUT, POS_OUT = OUTPUTS[:3], OUTPUTS[3:5]


def chunks(batch, size=384):
    return [take(batch, i) for i in torch.arange(len(batch["home"]), device=batch["home"].device).split(size)]


def _pooled(t, hist, batch, w, s, side):
    """Weighted sums of position stats over past graphs, and the weights: fixture x slot x stat, fixture x slot x 1."""
    idx = batch[side].clamp(min=0)
    on, wp = t.mask[idx].float(), w[side][:, 1] * t.minutes[idx] / FULL
    top = hist.lend(torch.einsum("bk,bkp,bkpf->bfp", wp, on, t.x_pos[idx]), 1, s, t.near).transpose(1, 2)
    return top, hist.lend(torch.einsum("bk,bkp->bp", wp, on), 1, s, t.near)[..., None]


@torch.no_grad()
def typical(t, hist, batch):
    """Average stats of each slot over these fixtures' past graphs, per side. Compute it on TRAINING fixtures."""
    sums = [[0., 0.], [0., 0.]]
    for part in chunks(batch):
        w = hist(t, part)[2]
        for s, side in enumerate(("attack", "defend")):
            for i, v in enumerate(_pooled(t, hist, part, w, s, side)):
                sums[s][i] = sums[s][i] + v.sum(0)
    return torch.stack([top / low.clamp(min=1e-6) for top, low in sums])


@torch.no_grad()
def table(t, hist, batch, k, usual):
    """
    For output k: (expected log-count, features fixture x slot x F, their names).
    `usual`: typical() of the training fixtures; stands in for slots a team has not used.
    """
    base, ratio, w = hist(t, batch)
    pos, zone, team = [], [], []
    for s, side in enumerate(("attack", "defend")):
        idx = batch[side].clamp(min=0)
        wz = w[side][:, 0] * t.minutes[idx] / FULL
        top, low = _pooled(t, hist, batch, w, s, side)
        pos.append((top + .5 * usual[s]) / (low + .5))
        z = torch.einsum("bk,bkzf->bzf", wz, t.x_zone[idx]) / wz.sum(1).clamp(min=1e-6)[:, None, None]
        zone.append(z)
        team.append(torch.cat([top.sum(1) / low.sum(1).clamp(min=1e-6), z.mean(1)], -1))
    team = torch.cat([*team, ratio["team_box"][:, 0], batch["home"][:, None].float()], -1)
    names = [f"{s}: team {n}" for s in SIDES for n in POS + [f"zone {q}" for q in ZONE]]
    names += [f"{s}: box-entry ratio" for s in SIDES] + ["opponent at home"]
    pair = lambda q: [f"{s}: {q} ratio" for s in SIDES]
    if k == "team_box":
        return base[k], torch.cat([ratio[k], team[:, None, :-3], team[:, None, -1:]], -1), pair(k) + names[:-3] + names[-1:]
    group, own, slots, stats, what = (ZONE_OUT, zone, Z, ZONE, "in this zone") if k in ZONE_OUT else (POS_OUT, pos, P, POS, "by this position")
    first = [k] + [q for q in group if q != k]
    return base[k], torch.cat([*(ratio[q] for q in first), *own, team[:, None].expand(-1, slots, -1)], -1), \
        sum(map(pair, first), []) + [f"{s}: {n} {what}" for s in SIDES for n in stats] + names


class Rows:
    """One output as a flat table: x, off, slot, y. Both formation modes stacked. scale: (mean, sd) from the training rows."""

    def __init__(self, k, t, history, fixtures, usual, scale=None):
        _, batches, y = fixtures
        whole = [[table(t, history, c, k, usual) for c in chunks(b)] for b in batches.values()]
        self.k, self.names = k, whole[0][0][2]
        self.base = torch.stack([torch.cat([p[0] for p in parts]) for parts in whole])          # mode x fixture x slot
        self.S = self.base.shape[-1]
        self.off = self.base.flatten()
        self.y = y[k].flatten(1)[None].expand(len(whole), -1, -1).flatten()
        self.slot = torch.arange(self.S, device=DEV).expand_as(self.base).flatten()
        x = torch.cat([p[1].flatten(0, 1) for parts in whole for p in parts])
        if scale is None:
            n = torch.zeros(self.S, device=DEV).index_add_(0, self.slot, torch.ones(len(x), device=DEV)).clamp(min=1)
            mu = torch.zeros(self.S, x.shape[-1], device=DEV).index_add_(0, self.slot, x) / n[:, None]   # centred per slot
            scale = mu, (x - mu[self.slot]).pow(2).mean(0).sqrt() + 1e-6
        self.scale = scale
        self.x = x.sub_(scale[0][self.slot]).div_(scale[1]).clamp_(-6, 6)

    def predict(self, f):
        """Log-counts per mode, given a correction for every row."""
        return self.base + f.view_as(self.base).to(self.base.dtype)


# ---------------------------------------------------------------- boosted trees

def tree_table(r):
    return torch.cat([r.x, r.off[:, None], r.slot[:, None].float()], -1).cpu().numpy()


def fit_trees(r, leaves, leaf_rows, rounds):
    """Poisson deviance of y against mu x exp(f) equals that of y / mu weighted by mu, which gives the trees an offset."""
    mu = r.off.exp()
    keep = (mu > 1e-6).cpu().numpy()
    mu = mu.double().cpu().numpy()[keep]
    m = HistGradientBoostingRegressor(loss="poisson", learning_rate=.05, max_iter=rounds, max_leaf_nodes=leaves,
                                      min_samples_leaf=leaf_rows, l2_regularization=10., early_stopping=False, random_state=0)
    return m.fit(tree_table(r)[keep], r.y.double().cpu().numpy()[keep] / mu, sample_weight=mu)


def as_correction(ratio):
    return torch.as_tensor(np.log(ratio), dtype=torch.float32, device=DEV)
