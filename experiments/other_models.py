"""
Does another algorithm beat the GNN on the three predictions the Game Plan tab shows?

Same test as evaluation/evaluate_tactics.py: La Liga 2015/16 in 10 groups of 38 matches, each hidden once. Every
algorithm here corrects the same learned weighted history from the same inputs as one flat table (experiments/match_table.py):
prediction = weighted history x exp(correction).

    random forest | boosted trees | support vectors | nearest neighbours | plain network
    transformer          one token per position, zone and team; all three outputs at once

Rules, fixed before any score was seen:
  1. Settings are chosen on a group inside the training matches, never on the hidden group.
  2. Per feature, the new algorithm with the best deviance gain on groups 1-5 is the challenger.
  3. It replaces the GNN only if, on groups 6-10, the 95% range of its lead is above zero AND the coach's measure is no worse.
  4. It must also not be worse than the GNN on the 56 examples from 2016/17.
  Everything is judged with the guessed (most used) formation, as the dashboard preselects;
  the correct formation is shown next to it.

    fold 0 1 ...   predict these groups          future      predict 2016/17
    shuffled       trained on shuffled results   report      compare and apply the rules

Run from the project root:  ./venv/bin/python -W ignore -m experiments.other_models <step>
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import json
import pickle
import sys
import time


import numpy as np
import torch
import torch.nn as nn
from sklearn.ensemble import RandomForestRegressor

from evaluation import evaluate_tactics as E
from models import train_tactics as T
from experiments.match_table import Rows, as_correction, chunks, fit_trees, table, tree_table, typical
from models.model_tactics import deviance, take
from models.next_season import history_model, next_rows, to_link
from preprocessing.tactics_data import labels

torch.set_num_threads(4)
DEV, MODES = T.DEVICE, T.MODES
KEYS = ("team_box", "zone_box", "pos_box")
NEW = ("random forest", "boosted trees", "support vectors", "nearest neighbours", "plain network", "transformer")
COACH = {"team_box": "average miss", "zone_box": "top 3 zones", "pos_box": "top 2 players"}
JOBS = 6


def loss(r, f):
    """Mean Poisson deviance of a correction; lower is better."""
    p = r.off + f
    return float(2 * (torch.xlogy(r.y, r.y) - r.y * p - r.y + p.exp()).mean())


def ratio(num, low=.05, high=20.):
    return torch.log(torch.as_tensor(num, dtype=torch.float32, device=DEV).clamp(low, high))


# ---------------------------------------------------------------- one function per algorithm
# each: (training rows, only=setting or None for all) -> {setting: function(rows) -> correction}

def forest(r, only=None):
    mu = r.off.exp()
    keep = (mu > 1e-6).cpu().numpy()
    x, y, w = tree_table(r)[keep], (r.y / mu).cpu().numpy()[keep], mu.cpu().numpy()[keep]
    out = {}
    for leaf in ((.002, .01) if only is None else (only,)):
        m = RandomForestRegressor(120, min_samples_leaf=leaf, max_features=.33, n_jobs=JOBS, random_state=0,
                                  max_samples=1. if r.k == "team_box" else .3).fit(x, y, sample_weight=w)
        out[leaf] = lambda q, m=m: ratio(m.predict(tree_table(q)))
    return out


def boosted(r, only=None):
    out = {}
    for s in (((3, 200, n) for n in (20, 60, 160)) if only is None else (only,)):
        m = fit_trees(r, *s)
        out[s] = lambda q, m=m: as_correction(m.predict(tree_table(q)))
    if only is None:
        for n in (20, 60, 160):
            m = fit_trees(r, 8, 200, n)
            out[8, 200, n] = lambda q, m=m: as_correction(m.predict(tree_table(q)))
    return out


def support_vectors(r, only=None, landmarks=600):
    """Epsilon-insensitive regression with a Gaussian kernel (Nystrom approximation) on standardised misses."""
    g = torch.Generator(DEV).manual_seed(0)
    hot = lambda q: torch.cat([q.x / q.x.shape[1] ** .5, nn.functional.one_hot(q.slot, q.S) * 1., q.off[:, None] / 2], 1)
    mu = r.off.exp()
    use = torch.nonzero(mu > .05)[:, 0]
    x, z = hot(r)[use], ((r.y - mu) / mu.sqrt())[use].clamp(-6, 6)
    pts = x[torch.randperm(len(x), generator=g, device=DEV)[:landmarks]]
    out = {}
    for gamma, c in (((a, b) for a in (.3, 1.) for b in (1., 10.)) if only is None else (only,)):
        k = lambda a: torch.exp(-gamma * torch.cdist(a, pts) ** 2)
        val, vec = torch.linalg.eigh(k(pts).double())
        half = (vec / val.clamp(min=1e-4).sqrt()).float()
        phi = torch.cat([k(part) @ half for part in x.split(50_000)])
        beta = torch.zeros(phi.shape[1] + 1, device=DEV, requires_grad=True)
        opt = torch.optim.Adam([beta], lr=.02)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 400)
        for _ in range(400):
            miss = (phi @ beta[:-1] + beta[-1] - z).abs()
            value = (miss - .1).clamp(min=0).mean() + beta[:-1].pow(2).sum() / (2 * c * 1000)
            opt.zero_grad(); value.backward(); opt.step(); sched.step()
        b = beta.detach()

        def raw(q, b=b, k=k, half=half):
            m = q.off.exp()
            f = torch.cat([k(p) @ half for p in hot(q).split(50_000)]) @ b[:-1] + b[-1]
            return torch.where(m > .05, (1 + f / m.sqrt()).clamp(.05, 20), torch.ones_like(m))
        fit = raw(r) * mu                                      # it aims at the median: put each slot's level back
        level = torch.zeros(r.S, device=DEV).index_add_(0, r.slot, r.y) / torch.zeros(r.S, device=DEV).index_add_(0, r.slot, fit).clamp(min=1e-6)
        out[gamma, c] = lambda q, raw=raw, level=level: torch.log(raw(q) * level.clamp(.2, 5)[q.slot])
    return out


def neighbours(r, only=None):
    """What happened in the most similar matchups, compared with what was expected there."""
    first = {"team_box": 2, "zone_box": 6, "pos_box": 4}[r.k]
    mu, out = r.off.exp(), {}
    sets = [(k, a, c) for k in (50, 200, 600) for a in (30., 150.) for c in (first, r.x.shape[1])] if only is None else [only]
    for k, prior, cols in sets:
        def predict(q, k=k, prior=prior, cols=cols):
            f = torch.zeros_like(q.off)
            for s in range(r.S):
                a, b = torch.nonzero(r.slot == s)[:, 0], torch.nonzero(q.slot == s)[:, 0]
                if len(a) and len(b):
                    near = torch.cdist(q.x[b][:, :cols], r.x[a][:, :cols]).topk(min(k, len(a)), largest=False).indices
                    f[b] = torch.log((r.y[a][near].sum(1) + prior) / (mu[a][near].sum(1) + prior))
            return f
        out[k, prior, cols] = predict
    return out


class Plain(nn.Module):
    def __init__(self, f, slots):
        super().__init__()
        self.slot = nn.Embedding(slots, 8)
        self.net = nn.Sequential(nn.Linear(f + 9, 64), nn.SiLU(), nn.Dropout(.3), nn.Linear(64, 64), nn.SiLU(), nn.Dropout(.3), nn.Linear(64, 1))
        nn.init.zeros_(self.net[-1].weight); nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, slot, off):
        return self.net(torch.cat([x, self.slot(slot), off[:, None] / 3], 1))[:, 0]


def network(r, only=None, seeds=(0, 1)):
    kept, epochs = {}, (3, 6, 12, 24)
    size = 256 if r.k == "team_box" else 2048
    for wd in ((.01, .3) if only is None else (only[0],)):
        last = max(epochs) if only is None else only[1]
        for seed in seeds:
            torch.manual_seed(seed)
            m = Plain(r.x.shape[1], r.S).to(DEV)
            opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=wd)
            for e in range(1, last + 1):
                m.train()
                for i in torch.randperm(len(r.y), device=DEV).split(size):
                    p = r.off[i] + m(r.x[i], r.slot[i], r.off[i])
                    value = (p.exp() - r.y[i] * p).mean() / r.y.mean()
                    opt.zero_grad(); value.backward(); opt.step()
                if e in epochs or e == last:
                    kept.setdefault((wd, e), []).append({k: v.detach().clone() for k, v in m.state_dict().items()})

    def predictor(states):
        def predict(q):
            out = []
            for s in states:
                m = Plain(r.x.shape[1], r.S).to(DEV); m.load_state_dict(s); m.eval()
                with torch.no_grad():
                    out.append(m(q.x, q.slot, q.off).exp())
            return torch.stack(out).mean(0).log()
        return predict
    return {s: predictor(v) for s, v in kept.items() if only is None or s == only}


ROW_MODELS = {"random forest": forest, "boosted trees": boosted, "support vectors": support_vectors,
              "nearest neighbours": neighbours, "plain network": network}


# ---------------------------------------------------------------- transformer

@torch.no_grad()
def tokens(t, hist, fix, usual, scale=None):
    """{output: (expected log-mean, inputs)} with both formation modes stacked."""
    out, new = {}, {}
    for k in KEYS:
        parts = [table(t, hist, c, k, usual) for m in MODES for c in chunks(fix[1][m])]
        base, x = torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        base, x = base.view(len(x), -1), x.view(len(x), -1, x.shape[-1])
        new[k] = scale[k] if scale else (x.mean(0), (x - x.mean(0)).pow(2).mean((0, 1)).sqrt() + 1e-6)
        out[k] = base, ((x - new[k][0]) / new[k][1]).clamp(-6, 6)
    return out, new


class Positions(nn.Module):
    def __init__(self, sizes, d=64):
        super().__init__()
        self.enter = nn.ModuleDict({k: nn.Linear(f + 1, d) for k, (_, f) in sizes.items()})
        self.name = nn.ParameterDict({k: nn.Parameter(torch.randn(s, d) * .02) for k, (s, _) in sizes.items()})
        layer = nn.TransformerEncoderLayer(d, 4, 2 * d, .3, "gelu", batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.leave = nn.ModuleDict({k: nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1)) for k in sizes})
        for m in self.leave.values():
            nn.init.zeros_(m[1].weight); nn.init.zeros_(m[1].bias)

    def forward(self, tok):
        h = [self.enter[k](torch.cat([x, b[..., None] / 3], -1)) + self.name[k] for k, (b, x) in tok.items()]
        h = self.body(torch.cat(h, 1)).split([v.shape[1] for v in h], 1)
        return {k: tok[k][0] + self.leave[k](v)[..., 0] for k, v in zip(tok, h)}


def transformer(tok, y, epochs, wd, seeds=(0, 1)):
    """[{epoch: weights}] per seed."""
    n, out = len(tok["team_box"][0]), []
    y = {k: y[k].view(len(y[k]), -1).repeat(len(MODES), 1) for k in KEYS}
    with torch.no_grad():
        size = {k: deviance(k, tok[k][0], y).mean() for k in KEYS}
    for seed in seeds:
        torch.manual_seed(seed)
        m = Positions({k: x.shape[1:] for k, (_, x) in tok.items()}).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), 5e-4, weight_decay=wd)
        kept = {}
        for e in range(1, max(epochs) + 1):
            m.train()
            for i in torch.randperm(n, device=DEV).split(128):
                p = m({k: (b[i], x[i]) for k, (b, x) in tok.items()})
                value = sum(deviance(k, p[k], {k: y[k][i]}).mean() / size[k] for k in KEYS)
                opt.zero_grad(); value.backward()
                nn.utils.clip_grad_norm_(m.parameters(), 1.)
                opt.step()
            if e in epochs:
                kept[e] = {k: v.detach().clone() for k, v in m.state_dict().items()}
        out.append(kept)
    return out


@torch.no_grad()
def run_transformer(states, tok, k):
    m, out = Positions({q: x.shape[1:] for q, (_, x) in tok.items()}).to(DEV).eval(), []
    for s in states:
        m.load_state_dict(s)
        out.append(m(tok)[k].exp())
    return torch.stack(out).mean(0)


# ---------------------------------------------------------------- steps

def predict_all(hide, inner, key, samples, rows=None, shuffle=False):
    t0, h = time.time(), T.data().history
    t_in, fit_on = E.world(hide | inner)
    val_on = E.fixtures(t_in, [h.season_sample(i, hide | inner) for i, r in enumerate(h.rows) if r["match_id"] in inner])
    t, full = E.world(hide)
    if shuffle:
        mix = lambda y: take(y, torch.randperm(len(y["team_box"]), generator=torch.Generator().manual_seed(0)).to(DEV))
        fit_on, full = (*fit_on[:2], mix(fit_on[2])), (*full[:2], mix(full[2]))
    ev = E.fixtures(t, samples, rows)
    seen = {h.rows[s["row"]]["match_id"] for s in full[0]} | {h.rows[i]["match_id"] for s in full[0] + (samples if rows is None else []) for i in s["attack"] + s["defend"]}
    assert not seen & hide and not {h.rows[s["row"]]["match_id"] for s in fit_on[0]} & (hide | inner)
    a, b = E.history_model(t_in, fit_on, (key, "in")), E.history_model(t, full, (key, "full"))
    ua, ub = typical(t_in, a, fit_on[1]["guessed"]), typical(t, b, full[1]["guessed"])
    print(key, f"inputs ready {time.time() - t0:.0f}s", flush=True)
    rates, picked = {m: {n: {} for n in NEW} for m in MODES}, {n: {} for n in NEW}
    for k in KEYS:
        fit = Rows(k, t_in, a, fit_on, ua); val = Rows(k, t_in, a, val_on, ua, fit.scale)
        whole = Rows(k, t, b, full, ub); out = Rows(k, t, b, ev, ub, whole.scale)
        for n, make in ROW_MODELS.items():
            t1 = time.time()
            tries = {s: loss(val, p(val)) for s, p in make(fit).items()}
            best = min(tries, key=tries.get)
            p = out.predict(make(whole, best)[best](out))
            for m, q in zip(MODES, p):
                rates[m][n][k] = q.exp().view(len(samples), -1).cpu().numpy()
            picked[n][k] = str(best)
            print(key, k, n, best, f"inner gain {100 * (1 - tries[best] / loss(val, torch.zeros_like(val.off))):.2f}%  {time.time() - t1:.0f}s", flush=True)
        del fit, val, whole, out
        torch.cuda.empty_cache()
    t1, epochs = time.time(), (4, 8, 15, 25)
    tok, sc = tokens(t_in, a, fit_on, ua); tv, _ = tokens(t_in, a, val_on, ua, sc)
    vy = {k: val_on[2][k].view(len(val_on[0]), -1).repeat(2, 1) for k in KEYS}
    tries = {k: {} for k in KEYS}
    for wd in (.01, .3):
        kept = transformer(tok, fit_on[2], epochs, wd)
        for e in epochs:
            for k in KEYS:
                tries[k][wd, e] = float(deviance(k, run_transformer([s[e] for s in kept], tv, k).log(), vy).mean())
    best = {k: min(v, key=v.get) for k, v in tries.items()}
    tok, sc = tokens(t, b, full, ub); te, _ = tokens(t, b, ev, ub, sc)
    for wd in {w for w, _ in best.values()}:
        mine = {k: e for k, (w, e) in best.items() if w == wd}
        kept = transformer(tok, full[2], sorted(set(mine.values())), wd)
        for k, e in mine.items():
            for m, q in zip(MODES, run_transformer([s[e] for s in kept], te, k).chunk(2)):
                rates[m]["transformer"][k] = q.cpu().numpy()
            picked["transformer"][k] = str(best[k])
    print(key, "transformer", best, f"{time.time() - t1:.0f}s   total {time.time() - t0:.0f}s", flush=True)
    return {"rates": rates, "picked": picked, "rows": [s["row"] for s in samples]}


def _save(name, out):
    with open(f"{E.SEASON}/{name}.pkl", "wb") as f:
        pickle.dump(out, f)


def fold(*which):
    h, parts = T.data().history, E.groups()
    others = {g: E.groups(g) for g in E.ALL if g != "LaLiga"}
    for f in map(int, which):
        nxt = (f + 1) % E.FOLDS
        inner = parts[nxt].union(*(others[g][nxt] for g in others))
        _save(f"other_{f}", predict_all(parts[f], inner, f"group {f}", [h.season_sample(i, parts[f]) for i, r in enumerate(h.rows) if r["match_id"] in parts[f]]))
        T._fits.clear(); torch.cuda.empty_cache()


def future():
    inner = frozenset().union(*(E.groups(g)[0] for g in E.ALL))
    _save("other_future", predict_all(frozenset(), inner, "2016/17", E.load_all(["future"])["samples"], next_rows()))


def coach(k, p, y):
    if k == "team_box":
        return -np.abs(p - y).ravel()                          # higher is better, like the other two
    return E.hits(p, y, 3 if k == "zone_box" else 2)


def load(names):
    d, out = E.load_all(names), {m: {} for m in MODES}
    more = [pickle.load(open(f"{E.SEASON}/{n.replace('fold', 'other').replace('future', 'other_future')}.pkl", "rb")) for n in names]
    assert [s["row"] for s in d["samples"]] == sum((m["rows"] for m in more), [])
    for m in MODES:
        out[m] = {n: {k: d["rates"][m][n][k].reshape(len(d["samples"]), -1) for k in KEYS} for n in ("formation", E.HISTORY, E.GNN)}
        out[m] |= {n: {k: np.concatenate([q["rates"][m][n][k] for q in more]) for k in KEYS} for n in NEW}
    return d, out


def compare(d, rates, rows, use):
    """Gains over formation averages, leads over the GNN and the coach's measure, for these examples."""
    match, pick = resample_rows([rows[s["row"]]["match_id"] for s, u in zip(d["samples"], use) if u])
    out = {}
    for k in KEYS:
        y = d["real"][k].reshape(len(use), -1)[use]
        yt = {k: torch.as_tensor(y, dtype=torch.float32)}
        dev = {n: deviance(k, to_link(k, torch.as_tensor(v[k][use])), yt).numpy() for n, v in rates.items()}
        base, now = dev["formation"], E.GNN
        side = {n: coach(k, v[k][use], y) for n, v in rates.items()}
        s = pick @ np.bincount(match, base)
        out[k] = {}
        for n in rates:
            lead = np.bincount(match, dev[now] - dev[n])
            c = np.bincount(match, side[n] - side[now]); size = np.bincount(match)
            out[k][n] = {"gain": round(float(100 * (1 - dev[n].sum() / base.sum())), 2),
                         "lead": [round(float(x), 2) for x in (100 * lead.sum() / base.sum(), *np.percentile(100 * (pick @ lead) / s, [2.5, 97.5]))],
                         "coach": round(float(abs(side[n].mean())), 2),
                         "coach lead": [round(float(x), 2) for x in (c.sum() / size.sum(), *np.percentile((pick @ c) / (pick @ size), [2.5, 97.5]))]}
    return out


def resample_rows(ids, n=4000, seed=0):
    _, match = np.unique(ids, return_inverse=True)
    m = match.max() + 1
    return match, np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), n)


def report():
    names = [f"fold_{f}" for f in range(E.FOLDS)]
    d, rates = load(names)
    rows, first = T.data().history.rows, d["part"] < 5
    fd, frates = load(["future"])
    out = {}
    for m in MODES:
        out[m] = {"all": compare(d, rates[m], rows, first | True), "groups 1-5": compare(d, rates[m], rows, first),
                  "groups 6-10": compare(d, rates[m], rows, ~first), "2016/17": compare(fd, frates[m], next_rows(), np.ones(len(fd["samples"]), bool))}
    g, out["decision"] = out["guessed"], {}
    for k in KEYS:
        best = max(NEW, key=lambda n: g["groups 1-5"][k][n]["gain"])
        c, n17 = g["groups 6-10"][k][best], g["2016/17"][k]
        passed = {"clearly better in groups 6-10": c["lead"][1] > 0, "coach's measure no worse": c["coach lead"][0] >= 0,
                  "not worse in 2016/17": n17[best]["gain"] >= n17[E.GNN]["gain"]}
        out["decision"][k] = {"challenger": best, **passed, "use": best if all(passed.values()) else E.GNN}
    for m in MODES:
        for k in KEYS:
            print(f"\n{k} ({m} formation), compared with the GNN\n{'':28s}   all: gain  lead [range]            {COACH[k]:14s} | 1-5 gain | 6-10: gain, lead [range], coach lead | 2016/17 gain, coach")
            for n in rates[m]:
                a, b, c, f = (out[m][p][k][n] for p in ("all", "groups 1-5", "groups 6-10", "2016/17"))
                print(f"{n:28s} {a['gain']:9.2f}  {str(a['lead']):24s} {a['coach']:8.2f}       | {b['gain']:6.2f}   | {c['gain']:6.2f} {str(c['lead']):24s} {c['coach lead'][0]:+.2f} | {f['gain']:6.2f} {f['coach']:6.2f}")
    print("\n", json.dumps(out["decision"], indent=1))
    with open(f"{E.RESULTS}/other_models.json", "w") as f:
        json.dump(out, f, indent=1)


def shuffled():
    """
    Trained on shuffled results, nothing here may clearly beat "the same number for every match".
    (That constant itself beats the formation averages for expected danger, so those are the wrong yardstick.)
    """
    h, parts = T.data().history, E.groups()
    inner = parts[1].union(*(E.groups(g)[1] for g in E.ALL if g != "LaLiga"))
    s = [h.season_sample(i, parts[0]) for i, r in enumerate(h.rows) if r["match_id"] in parts[0]]
    out = predict_all(parts[0], inner, "shuffled", s, shuffle=True)
    d, train = E.load_all(["fold_0"]), [labels(r) for r in h.rows if r["match_id"] not in parts[0]]
    for k in KEYS:
        same = np.broadcast_to(np.mean([v[k] for v in train], 0).ravel(), (len(s), np.size(train[0][k]))).astype(np.float32).copy()
        y = {k: torch.as_tensor(d["real"][k].reshape(len(s), -1), dtype=torch.float32)}
        dev = lambda p: float(deviance(k, to_link(k, torch.as_tensor(p.reshape(len(s), -1))), y).sum())
        base = dev(d["rates"]["guessed"]["formation"][k])
        print(k, "same for every match", round(100 * (1 - dev(same) / base), 2), {n: round(100 * (1 - dev(out["rates"]["guessed"][n][k]) / base), 2) for n in NEW})


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
