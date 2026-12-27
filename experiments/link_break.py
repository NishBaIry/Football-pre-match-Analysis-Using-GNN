"""
Do passing links carry information about danger, and does "which link to break" hold up?

Declared before any run (tuning weeks only; the test weeks are never requested):

PART 1. Predict a graph's box entries from passing structure only: which roles are on the
pitch and how many passes each link carried per 90. Everything else (location, zones,
pressure, touches, shots) is hidden. Fitted on training-period graphs, scored on
tuning-period graphs. Number of epochs / ridge strength come from an inner split of the
training period, never from the tuning weeks.
    controls   average | total passes | pass totals per role | link volumes (Poisson ridge)
               network, roles only | network, roles + pass totals (no messages)
    attempts   1 sum messages (the current design)  2 attention over links  3 link-to-link
    All three attempts see the same node inputs as the "no messages" network, so the only
    difference is the messages.

PART 2. For each held-out team-match, every method ranks the same usual links using earlier
matches only. A link is quiet when it carries fewer passes than its past rate predicts, after
scaling to the team's total passes that day.
    primary    Poisson regression of box entries on log(top-5 links' passes / usual), with the
               history model's prediction as offset and the pass total as control.
               Reported as the change in box entries when the top 5 run at half their usual.
    secondary  box entries when a top-5 link is quiet (<= 50% of usual) against normal (75-125%).
    power check: the same on training weeks, each league scored by models fitted on the other three.
Ranges are 95% intervals from resampling whole matches.

Run from the project root:  ./venv/bin/python -m experiments.link_break
"""

import json
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent

from preprocessing.build_match_graphs import LI, P, PI                                             # noqa: E402
from models.model_tactics import LADDER, cut_graphs, take                                    # noqa: E402
from preprocessing.tactics_data import FULL, TRAIN_END, TUNE_END                                    # noqa: E402
from models.train_tactics import DEVICE, LEAGUES, danger_graphs, data, fixtures, run, tensors   # noqa: E402

OUT = HERE / "results" / "link_break.json"
SEEDS = (0, 1, 2, 3, 4)
INNER = TRAIN_END - 42                        # last six training weeks choose epochs and ridge strength
H, TOP, MIN_USUAL, BOOT = 48, 5, 3.0, 2000


# ---------------------------------------------------------------- structure-only models

def totals(link, on):
    """Per-role log pass totals out and in, scaled to roughly unit size."""
    return torch.stack([torch.log1p(link.sum(2)) / 4, torch.log1p(link.sum(1)) / 4], -1) * on[..., None]


class Net(nn.Module):
    """kind: roles, totals (no messages), sum, attention, linkline."""

    def __init__(self, kind, drop=.3, heads=4):
        super().__init__()
        self.kind, self.heads = kind, heads
        self.role, self.inp = nn.Parameter(torch.randn(P, H) * .1), nn.Linear(2, H)
        self.own = nn.ModuleList(nn.Linear(H, H) for _ in range(2))
        self.norm = nn.ModuleList(nn.LayerNorm(H) for _ in range(2))
        self.drop = nn.Dropout(drop)
        lin = lambda i=H, o=H: nn.ModuleList(nn.Linear(i, o, bias=False) for _ in range(4))   # 2 rounds x (in, out)
        if kind == "sum":
            self.msg = lin()
        if kind == "attention":
            self.q, self.k, self.v = lin(), lin(), lin()
            self.vol = nn.Parameter(torch.ones(4, heads)); self.gate = nn.Parameter(torch.zeros(4, heads))
        if kind == "linkline":
            self.start = nn.Linear(2 * H, H)
            self.feed, self.lead, self.keep = nn.Linear(H, H, bias=False), nn.Linear(H, H, bias=False), nn.Linear(H, H)
            self.link_norm = nn.LayerNorm(H)
            self.msg = lin()
        self.head = nn.Sequential(nn.Linear(2 * H, H), nn.GELU(), nn.Dropout(drop), nn.Linear(H, 1))

    def attend(self, n, p, a, on):
        """Messages into each role from the links in a (receiver x sender)."""
        b, hs = len(p), H // self.heads
        s = lambda m: m(p).view(b, P, self.heads, hs)
        score = torch.einsum("bihd,bjhd->bhij", s(self.q[n]), s(self.k[n])) / hs ** .5
        lv = torch.log1p(a)[:, None]
        score = (score + self.vol[n][:, None, None] * lv).masked_fill(a[:, None] <= 0, -1e9)
        w = torch.softmax(score, -1) * (a[:, None] > 0) * (1 + self.gate[n][:, None, None] * lv)
        return torch.einsum("bhij,bjhd->bihd", w, s(self.v[n])).reshape(b, P, H)

    def forward(self, link, on):
        on = on.float()
        a = link / 20
        p = self.role * on[..., None]
        if self.kind != "roles":
            p = p + self.inp(totals(link, on)) * on[..., None]
        for r in range(2):
            m = self.own[r](p)
            s = F.gelu(p)
            if self.kind == "sum":
                m = m + a.transpose(1, 2) @ self.msg[2 * r](s) + a @ self.msg[2 * r + 1](s)
            elif self.kind == "attention":
                m = m + self.attend(2 * r, p, link.transpose(1, 2), on) + self.attend(2 * r + 1, p, link, on)
            elif self.kind == "linkline":
                e = F.gelu(self.start(torch.cat([p[:, :, None].expand(-1, -1, P, -1), p[:, None].expand(-1, P, -1, -1)], -1)))
                w = a[..., None] * e
                back = w.transpose(1, 2)                              # j -> i, left out so nothing bounces back
                into = w.sum(1)[:, :, None] - back                    # links feeding the passer
                onto = w.sum(2)[:, None] - back                       # links leaving the receiver
                e = self.link_norm(e + self.drop(F.gelu(self.keep(e) + self.feed(into) + self.lead(onto))))
                w = a[..., None] * e
                m = m + self.msg[2 * r](w.sum(1)) + self.msg[2 * r + 1](w.sum(2))
            p = self.norm[r](p + self.drop(F.gelu(m))) * on[..., None]
        return self.head(torch.cat([p.sum(1) / on.sum(1, keepdim=True).clamp(min=1), p.sum(1) / 11], -1))[:, 0]


class Linear(nn.Module):
    """Poisson ridge on total passes, role totals or link volumes."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        n = {"total": 1, "role totals": 2 * P + P, "links": P * P + P}[kind]
        self.w, self.b = nn.Parameter(torch.zeros(n)), nn.Parameter(torch.zeros(1))
        self.register_buffer("mu", torch.zeros(n)); self.register_buffer("sd", torch.ones(n))

    def feats(self, link, on):
        if self.kind == "total":
            return torch.log1p(link.sum((1, 2)))[:, None]
        x = totals(link, on.float()).flatten(1) if self.kind == "role totals" else torch.log1p(link).flatten(1)
        return torch.cat([x, on.float()], 1)

    def forward(self, link, on):
        return ((self.feats(link, on) - self.mu) / self.sd) @ self.w + self.b


def poisson_dev(lograte, y, mins):
    r = lograte + torch.log(mins / FULL)
    return 2 * (torch.xlogy(y, y) - y * r - y + r.exp())


class Graph:
    """Structure-only view of the past graphs of a Tensors object."""

    def __init__(self, t):
        self.t, on = t, t.mask.float()
        self.link, self.on = t.link90 * on[:, :, None] * on[:, None], t.mask
        self.y, self.mins, self.base = t.y["team_box"][:, 0], t.minutes, torch.log(t.mean["team_box"][-1])[0]

    def dev(self, model, s):
        return poisson_dev(model(self.link[s], self.on[s]) + self.base, self.y[s], self.mins[s])


def fit_linear(g, idx, kind, lam):
    m = Linear(kind).to(DEVICE)
    x = m.feats(g.link[idx], g.on[idx])
    m.mu, m.sd = x.mean(0), x.std(0) + .05
    opt = torch.optim.LBFGS(m.parameters(), max_iter=300, line_search_fn="strong_wolfe")

    def step():
        opt.zero_grad()
        loss = g.dev(m, idx).mean() + lam * m.w.pow(2).sum()
        loss.backward()
        return loss
    opt.step(step)
    return m.eval()


def fit_net(g, idx, kind, seed, epochs, check=None):
    """Returns the model, or the deviance on `check` after every epoch."""
    torch.manual_seed(seed)
    m = Net(kind).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=2e-3, weight_decay=1e-2)
    path = []
    for _ in range(epochs):
        m.train()
        for b in idx[torch.randperm(len(idx), device=DEVICE)].split(128):
            loss = g.dev(m, b).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.)
            opt.step()
        if check is not None:
            m.eval()
            with torch.no_grad():
                path.append(float(g.dev(m, check).mean()))
    return path if check is not None else m.eval()


NETS = {"network, roles only": "roles", "network, no messages": "totals", "sum messages": "sum",
        "attention": "attention", "link-to-link": "linkline"}
LINEARS = {"total passes": "total", "role totals": "role totals", "link volumes": "links"}
MESSAGE = ("sum messages", "attention", "link-to-link")


def choose(g, leagues):
    """Epochs and ridge strengths from the last six training weeks."""
    a, b = danger_graphs(g.t, leagues, 0, INNER), danger_graphs(g.t, leagues, INNER, TRAIN_END)
    pick = {}
    for name, kind in LINEARS.items():
        grid = [.003, .01, .03, .1, .3, 1., 3.]
        score = [float(g.dev(fit_linear(g, a, kind, lam), b).mean().detach()) for lam in grid]
        pick[name] = grid[int(np.argmin(score))]
    for name, kind in NETS.items():
        path = np.mean([fit_net(g, a, kind, s, 60, b) for s in (0, 1, 2)], 0)
        smooth = np.convolve(np.pad(path, 2, mode="edge"), np.ones(5) / 5, "valid")
        pick[name] = int(np.argmin(smooth)) + 1
    return pick


def fit_all(g, leagues, pick, seeds, names):
    idx = danger_graphs(g.t, leagues, 0, TRAIN_END)
    return {n: [fit_linear(g, idx, LINEARS[n], pick[n])] if n in LINEARS else
            [fit_net(g, idx, NETS[n], s, pick[n]) for s in seeds] for n in names}


# ---------------------------------------------------------------- resampling whole matches

def match_ids(rows):
    r = data().history.rows
    return np.unique([r[i]["match_id"] for i in rows], return_inverse=True)[1]


def draws(ids, n=BOOT, seed=0):
    k = ids.max() + 1
    return np.random.default_rng(seed).multinomial(k, np.full(k, 1 / k), n).astype(float)


def rng(x):
    return [round(float(v), 3) for v in np.percentile(x, [2.5, 97.5])]


def part1(g):
    pick = choose(g, LEAGUES)
    models = fit_all(g, LEAGUES, pick, SEEDS, [*LINEARS, *NETS])
    s = danger_graphs(g.t, LEAGUES, TRAIN_END, TUNE_END)
    ids = match_ids(g.t.g.row_of[s.cpu().numpy()])
    w = draws(ids)
    per = lambda d: np.bincount(ids, d)
    with torch.no_grad():
        null = per(poisson_dev(torch.zeros(len(s), device=DEVICE) + g.base, g.y[s], g.mins[s]).cpu().numpy())
        each = {n: np.stack([per(g.dev(m, s).cpu().numpy()) for m in ms]) for n, ms in models.items()}
    out = {"graphs": len(s), "matches": int(ids.max() + 1), "chosen": pick, "gain": {}, "differences": {}}
    for n, d in each.items():
        out["gain"][n] = {"mean": round(100 * (1 - d.sum(1).mean() / null.sum()), 2),
                          "seeds": [round(100 * (1 - x / null.sum()), 2) for x in d.sum(1)],
                          "range": rng(100 * (1 - (w @ d.mean(0)) / (w @ null)))}
    pairs = [(m, c) for m in MESSAGE for c in ("network, no messages", "link volumes", "role totals")]
    pairs += [("link volumes", "role totals"), ("network, no messages", "network, roles only"), ("link volumes", "total passes")]
    for a, b in pairs:
        d = each[b].mean(0) - each[a].mean(0)
        out["differences"][f"{a} minus {b}"] = [round(100 * d.sum() / null.sum(), 2), *rng(100 * (w @ d) / (w @ null))]
    print(json.dumps(out, indent=1), flush=True)
    return out, models, pick


# ---------------------------------------------------------------- rankings from earlier matches

@torch.no_grad()
def rank_links(g, nets, danger_nets, hist, leagues, split, n_random=50):
    """One record per team-match: usual links, how busy they were, and each method's scores."""
    t, rows, raw = g.t, data().history.rows, data().graphs
    samples, batches, y = fixtures(t, split, leagues)
    batch, recs = batches["guessed"], []
    gen = np.random.default_rng(0)
    together = lambda s: np.minimum(raw.pos[s][:, :, None, PI["minutes"]], raw.pos[s][:, None, :, PI["minutes"]])
    for b in torch.arange(len(samples), device=DEVICE).split(256):
        logmu, _, w = hist.history(t, take(batch, b))
        for q, f in enumerate(b.tolist()):
            smp, spells = samples[f], batch["attack"][f]
            assert all(data().history.day[r] < smp["day"] for r in smp["attack"])
            ok = spells >= 0
            spells = spells[ok]
            past, now = spells.cpu().numpy(), np.array(raw.spells_of[smp["row"]])
            n_past, with_past = raw.link[past][..., LI["attempts"]], together(past)
            n_now, with_now = raw.link[now][..., LI["attempts"]].sum(0), together(now).sum(0)
            rate = n_past.sum(0) / np.maximum(with_past.sum(0), 1)
            scale = n_now.sum() / (n_past.sum() / raw.minutes[past].sum() * raw.minutes[now].sum())
            usual = rate * with_now * scale
            can = (usual >= MIN_USUAL) & (with_past.sum(0) >= 150) & (with_now >= 30) & ~np.eye(P, dtype=bool)
            i, j = np.nonzero(can)
            if len(i) < 2 * TOP:
                continue
            wt = w["attack"][q, 2][ok] * t.minutes[spells]
            wt = wt / wt.sum()
            k, n = len(spells), len(i)
            cut = [cut_graphs(t, spells, a, c) for a, c in zip(i.tolist(), j.tolist())]
            link, x = torch.cat([c[0] for c in cut]), torch.cat([c[1] for c in cut])
            rep = spells.repeat(n)
            on = t.mask[rep]
            score = {}
            for name, ms in nets.items():
                score[name] = np.stack([((wt * m(g.link[spells], on[:k]).exp()).sum()
                                         - (m(link, on).exp().view(n, k) * wt).sum(1)).cpu().numpy() for m in ms])
            if danger_nets:
                score["current danger head"] = np.stack([((wt * m.danger(t, spells).exp()).sum()
                                                          - (m.danger(t, rep, link, x).exp().view(n, k) * wt).sum(1)).cpu().numpy()
                                                         / float(t.mean["team_box"][-1]) for m in danger_nets])
            wn, avg = wt.cpu().numpy(), g.link[spells].cpu().numpy()
            vol = np.einsum("s,sij->ij", wn, avg)
            net = nx.DiGraph()
            net.add_weighted_edges_from([(a, c, 1 / vol[a, c]) for a, c in zip(*np.nonzero(vol > .5))], weight="distance")
            bc = nx.edge_betweenness_centrality(net, weight="distance")
            score["betweenness"] = np.array([[bc.get((a, c), 0.) for a, c in zip(i.tolist(), j.tolist())]])
            score["link volume"] = vol[i, j][None]
            box = np.einsum("s,si->i", wn, raw.pos[past][..., PI["box"]] / raw.minutes[past][:, None] * 90)
            share = box / max(box.sum(), 1e-6)
            score["volume x box entries of the pair"] = (vol[i, j] * (share[i] + share[j]))[None]
            score["random"] = gen.random((n_random, n))
            recs.append({"row": smp["row"], "y": float(y["team_box"][f, 0]), "mu": float(logmu["team_box"][q, 0].exp()),
                         "scale": float(scale), "n": n_now[i, j], "e": usual[i, j], "score": score})
    return recs


def tops(recs, name, seed=None):
    """Top-5 link indices per match; seed None averages a learned method's runs."""
    return [np.argsort(-(r["score"][name].mean(0) if seed is None else r["score"][name][seed]), kind="stable")[:TOP] for r in recs]


def poisson_boot(y, off, x, w):
    """Poisson coefficients for each row of match weights w. x: n x p."""
    beta = np.zeros((len(w), x.shape[1]))
    xx = np.einsum("ni,nj->nij", x, x).reshape(len(x), -1)
    for _ in range(12):
        mu = np.exp(np.clip(beta @ x.T + off, -10, 10))
        grad = (w * (y - mu)) @ x
        hess = ((w * mu) @ xx).reshape(len(w), x.shape[1], -1)
        step = np.linalg.solve(hess + 1e-6 * np.eye(x.shape[1]), grad[..., None])[..., 0]
        beta += step
        if np.abs(step).max() < 1e-7:
            break
    return beta


def outcome_check(recs, names):
    """Did box entries fall more when a method's top links were quiet?"""
    ids = match_ids([r["row"] for r in recs])
    w = np.vstack([np.ones(ids.max() + 1), draws(ids)])[:, ids]          # first row = the data itself
    y, off = np.array([r["y"] for r in recs]), np.log([r["mu"] for r in recs])
    ls = np.log([r["scale"] for r in recs])
    base = poisson_boot(y, off, np.stack([np.ones(len(y)), ls], 1), w[:1])[0]
    adj = np.exp(off + base[0] + base[1] * ls)                           # expected box entries given the pass total

    def halving(top):
        q = np.log([(r["n"][k].sum() + 1) / (r["e"][k].sum() + 1) for r, k in zip(recs, top)])
        c = poisson_boot(y, off, np.stack([np.ones(len(y)), ls, q], 1), w)[:, 2]
        return 100 * (np.exp(-c * np.log(2)) - 1), 100 * (np.exp(-c * q.std()) - 1), q.std()

    def event(top):
        a = np.zeros((4, len(recs)))
        for m, (r, k) in enumerate(zip(recs, top)):
            ratio = r["n"][k] / r["e"][k]
            quiet, normal = (ratio <= .5).sum(), ((ratio >= .75) & (ratio <= 1.25)).sum()
            a[:, m] = quiet * y[m], quiet * adj[m], normal * y[m], normal * adj[m]
        s = w @ a.T
        return 100 * ((s[:, 0] / s[:, 1]) / (s[:, 2] / s[:, 3]) - 1), int(sum((r["n"][k] <= .5 * r["e"][k]).sum() for r, k in zip(recs, top)))

    rand = [halving(tops(recs, "random", s)) for s in range(len(recs[0]["score"]["random"]))]
    rh, rs = np.mean([r[0] for r in rand], 0), np.mean([r[1] for r in rand], 0)
    re = np.mean([event(tops(recs, "random", s))[0] for s in range(20)], 0)
    show = lambda v: [round(float(v[0]), 2), *rng(v[1:])]
    out = {"team_matches": len(recs), "links_per_match": round(float(np.mean([len(r["n"]) for r in recs])), 1),
           "pass_total_effect": round(float(base[1]), 3), "methods": {}}
    for n in names:
        if n == "random":
            h, sd, spread, (e, cnt) = rh, rs, np.mean([r[2] for r in rand]), (re, None)
        else:
            h, sd, spread = halving(tops(recs, n)); e, cnt = event(tops(recs, n))
        out["methods"][n] = {"halved_top5_pct": show(h), "minus_random": show(h - rh), "per_sd_pct": show(sd),
                             "per_sd_minus_random": show(sd - rs), "sd_log_ratio": round(float(spread), 3),
                             "quiet_vs_normal_pct": show(e), "quiet_minus_random": show(e - re), "quiet_cases": cnt}
        if n != "random" and len(recs[0]["score"][n]) > 1:
            out["methods"][n]["halved_top5_by_seed"] = [round(float(halving(tops(recs, n, s))[0][0]), 2) for s in range(len(recs[0]["score"][n]))]
    return out


def agreement(recs, names):
    out = {}
    rho = lambda a, b: np.nan_to_num(spearmanr(a, b)[0])
    for n in names:
        s = [r["score"][n] for r in recs]
        row = {"rank_corr_with_volume": round(float(np.mean([rho(x.mean(0), r["score"]["link volume"][0]) for x, r in zip(s, recs)])), 3)}
        k = len(s[0])
        if n != "random" and k > 1:
            pairs = [(a, b) for a in range(k) for b in range(a)]
            c = np.array([[rho(x[a], x[b]) for a, b in pairs] for x in s]).mean(0)
            o = np.array([[len(set(np.argsort(-x[a])[:TOP]) & set(np.argsort(-x[b])[:TOP])) for a, b in pairs] for x in s]).mean(0)
            row.update(seed_rank_corr=round(float(c.mean()), 3), seed_rank_corr_lowest=round(float(c.min()), 3),
                       shared_top5=round(float(o.mean()), 2))
        if n in NETS or n in LINEARS or n == "current danger head":
            allc = np.concatenate([x.mean(0) for x in s])
            row.update(cuts_that_lower_danger=round(float((allc > 0).mean()), 3), mean_abs_change_pct=round(float(100 * np.abs(allc).mean()), 2))
        out[n] = row
    return out


LEARNED = [*MESSAGE, "link volumes"]
METHODS = [*LEARNED, "current danger head", "betweenness", "link volume", "volume x box entries of the pair", "random"]


def main():
    t0 = time.time()
    g = Graph(tensors(LEAGUES))
    res = {"note": "Tuning weeks 2016-02-15 to 2016-03-24. Test weeks never used."}
    res["part1"], models, pick = part1(g)
    print(f"part 1 done {time.time() - t0:.0f}s", flush=True)
    full = run(LADDER["full GNN"], SEEDS)
    recs = rank_links(g, {n: models[n] for n in LEARNED}, full["models"], full["models"][0], LEAGUES, "tune")
    res["part2_tuning"] = outcome_check(recs, METHODS)
    res["agreement"] = agreement(recs, METHODS)
    print(json.dumps({k: res[k] for k in ("part2_tuning", "agreement")}, indent=1), flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"part 2 tuning done {time.time() - t0:.0f}s", flush=True)
    recs = []
    for league in LEAGUES:                                               # more matches, still out of sample
        rest = tuple(l for l in LEAGUES if l != league)
        h = Graph(tensors(rest))
        ms = fit_all(h, rest, pick, (0, 1, 2), LEARNED)
        f = run(LADDER["full GNN"], (0, 1, 2), train_leagues=rest, eval_leagues=(league,))
        recs += rank_links(h, ms, f["models"], f["models"][0], (league,), "train")
        print(f"{league} {time.time() - t0:.0f}s", flush=True)
    res["part2_training_weeks_other_leagues"] = outcome_check(recs, METHODS)
    print(json.dumps(res["part2_training_weeks_other_leagues"], indent=1), flush=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(f"done {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
