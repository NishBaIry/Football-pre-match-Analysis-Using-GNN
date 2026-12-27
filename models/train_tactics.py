"""
Training and comparison harness for the pre-match model.

    from models.train_tactics import run, compare
    from models.model_tactics import LADDER, Config

    a = run(LADDER["learned weights"])                     # tuning weeks, 3 seeds, all four leagues
    b = run(LADDER["full GNN"])
    b["gain"]["team_box"]["guessed"]["all"]                # % deviance improvement over the formation average
    b["gain"]["team_box"]["guessed"]["league"]["LaLiga"]   # same, one league
    compare(b, a)["team_box"]["guessed"]                   # (extra points of b over a, low, high), 95% paired bootstrap

Options of run():
    seeds          iterable of ints
    train_leagues, eval_leagues   tuples out of LEAGUES; averages and scaling use train_leagues only
    group          array, one int per row of data().history.rows: a label for that row's ATTACKING team
                   (league id, style cluster, ...); -1 = unknown. Set Config(n_groups=...). Hidden for 15% of
                   training fixtures. Must be computed from matches before each row's date.
    fixture_weight array, one float per row: weight of that fixture in the training loss only
    split          "tune" (default), "test" or a (first day, day after the last) pair of ordinals.
                   Anything after the tuning weeks raises unless final=True: the test weeks run once.
    train_end      ordinal; training, averages and scaling use matches before it (default 15 Feb 2016)
    shuffle        True trains on shuffled labels (sanity check; gains must vanish)

Result: {"gain", "dev", "base", "rows", "danger", "models", "tensors", "samples"}
    gain[output][mode] = {"all", "seeds", "league"}; dev[output][mode] = seeds x fixtures; base[output][mode] = fixtures;
    rows = row index of each fixture; modes are "guessed" and "correct" (attacking formation).

Run from the project root to print the ladder:  ./venv/bin/python -m models.train_tactics
"""

import time
from dataclasses import dataclass

import numpy as np
import torch

from models.model_tactics import LADDER, Config, HistoryModel, TacticsModel, Tensors, deviance, take
from preprocessing.tactics_data import OUTPUTS, TRAIN_END, TUNE_END, Graphs, History, Stats, labels, load, split_samples

LEAGUES = ("PL", "LaLiga", "SerieA", "Ligue1")
MODES = ("guessed", "correct")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HIST_EPOCHS, HIST_LR, BATCH = 100, 0.1, 128


@dataclass
class Data:
    history: History
    graphs: Graphs


_data = None
_tensors, _fits, _sets = {}, {}, {}


def data():
    global _data
    if _data is None:
        rows = load()
        _data = Data(History(rows), Graphs(rows))
    return _data


def tensors(train_leagues, train_end=TRAIN_END):
    key = tuple(sorted(train_leagues)), train_end
    if key not in _tensors:
        g = data().graphs
        _tensors[key] = Tensors(g, Stats(g, key[0], before=train_end), DEVICE)
    return _tensors[key]


def fixtures(t, split, leagues, final=False):
    """(samples, {mode: batch}, labels) with groups left unknown."""
    key = (id(t), split, tuple(sorted(leagues)))
    if key not in _sets:
        _sets[key] = as_fixtures(t, split_samples(data().history, split, leagues, final))
    elif not final and (split == "test" or (isinstance(split, tuple) and split[1] > TUNE_END)):
        raise PermissionError("Pass final=True to use the test weeks.")
    return _sets[key]


def as_fixtures(t, samples, rows=None):
    """(samples, {mode: batch}, labels). `rows` holds the matches that samples' "row" points at."""
    rows = data().history.rows if rows is None else rows
    batches = {m: t.batch(samples, [s["formation" if m == "guessed" else "actual_formation"] for s in samples],
                          [i] * len(samples)) for i, m in enumerate(MODES)}
    ys = [labels(rows[s["row"]]) for s in samples]
    return samples, batches, {k: torch.as_tensor(np.stack([v[k] for v in ys]), dtype=torch.float32, device=DEVICE)
                              for k in OUTPUTS}


def mixed(batches, idx):
    """Half the fixtures with the guessed formation, half with the correct one."""
    pick = torch.rand(len(idx), device=DEVICE) < .5
    a, b = take(batches["guessed"], idx), take(batches["correct"], idx)
    return {k: torch.where(pick.view(-1, *[1] * (v.dim() - 1)), v, b[k]) for k, v in a.items()}


def hide_groups(batch, p=.15):
    g = batch["group"]
    return dict(batch, group=torch.where(torch.rand(len(g), device=DEVICE) < p, torch.full_like(g, -1), g))


def loss_of(pred, y, scale, w):
    return sum((deviance(k, pred[k], y) * w).mean() / scale[k] for k in OUTPUTS)


def fit_history(cfg, t, train, weight, key):
    """Stage 1: the few parameters of the weighted average. Deterministic and cached."""
    if key in _fits:
        return _fits[key]
    torch.manual_seed(0)
    _, batches, y = train
    model = HistoryModel(cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=HIST_LR)
    n = len(y["team_box"])
    steps = HIST_EPOCHS * (n // 512 + 1)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    with torch.no_grad():
        parts = []
        for idx in torch.arange(n, device=DEVICE).split(512):
            first = model(t, take(batches["guessed"], idx))[0]
            parts.append({k: deviance(k, first[k], take(y, idx)) for k in OUTPUTS})
        scale = {k: torch.cat([p[k] for p in parts]).mean() for k in OUTPUTS}
    done = 0
    while done < steps:
        for idx in torch.randperm(n, device=DEVICE).split(512):
            pred, _, _ = model(t, hide_groups(mixed(batches, idx)))
            loss = loss_of(pred, take(y, idx), scale, weight[idx]) + 0.5 * model.level.pow(2).sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            done += 1
            if done == steps:
                break
    _fits[key] = {k: v.detach().clone() for k, v in model.state_dict().items()}, scale
    return _fits[key]


def danger_graphs(t, leagues, lo, hi):
    g, day = t.g, data().history.day
    keep = [s for s, r in enumerate(g.row_of) if lo <= day[r] < hi and g.rows[r]["league"] in leagues and g.minutes[s] >= 30
            and g.rows[r]["match_id"] not in t.stats.hide]
    return torch.tensor(keep, device=DEVICE)


def danger_loss(model, t, spells):
    rate = model.danger(t, spells) + torch.log(t.minutes[spells] / 95)
    y = t.y["team_box"][spells, 0]
    return 2 * (torch.xlogy(y, y) - y * rate - y + rate.exp())


def train_model(cfg, seed, t, train, weight, key, train_leagues, train_end=TRAIN_END):
    state, scale = fit_history(cfg, t, train, weight, key)
    torch.manual_seed(seed)
    model = TacticsModel(cfg).to(DEVICE)
    model.history.load_state_dict(state)
    if not cfg.gnn:
        return model.eval()
    # Stage 2: the history part stays fixed, so the GNN can only add to it.
    model.history.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    _, batches, y = train
    n = len(y["team_box"])
    graphs = danger_graphs(t, train_leagues, 0, train_end)
    steps = cfg.epochs * -(-n // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg.lr, total_steps=steps, pct_start=.2)
    model.train()
    for _ in range(cfg.epochs):
        for idx in torch.randperm(n, device=DEVICE).split(BATCH):
            loss = loss_of(model(t, hide_groups(mixed(batches, idx))), take(y, idx), scale, weight[idx])
            pick = graphs[torch.randint(len(graphs), (256,), device=DEVICE)]
            loss = loss + cfg.danger_weight * danger_loss(model, t, pick).mean() / scale["team_box"]
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
    return model.eval()


@torch.no_grad()
def evaluate(model, t, evals):
    _, batches, y = evals
    n, out = len(y["team_box"]), {k: {} for k in OUTPUTS}
    for m in MODES:
        parts = []
        for idx in torch.arange(n, device=DEVICE).split(256):
            pred = model(t, take(batches[m], idx))
            parts.append({k: deviance(k, pred[k], take(y, idx)) for k in OUTPUTS})
        for k in OUTPUTS:
            out[k][m] = torch.cat([p[k] for p in parts]).cpu().numpy()
    return out


def with_groups(fix, group):
    if group is None:
        return fix
    samples, batches, y = fix
    g = torch.as_tensor(np.asarray(group)[[s["row"] for s in samples]], dtype=torch.long, device=DEVICE)
    return samples, {m: dict(b, group=g) for m, b in batches.items()}, y


def run(cfg: Config, seeds=(0, 1, 2), train_leagues=LEAGUES, eval_leagues=LEAGUES, group=None,
        fixture_weight=None, split="tune", final=False, shuffle=False, train_end=TRAIN_END):
    train_span = "train" if train_end == TRAIN_END else (0, train_end)
    lo, hi = {"tune": (TRAIN_END, TUNE_END), "test": (TUNE_END, 10 ** 9)}.get(split, split)
    if lo < train_end:
        raise ValueError("Evaluation starts before training ends")
    if group is not None and not cfg.n_groups:
        raise ValueError("Set Config(n_groups=...) to use group labels")
    t = tensors(train_leagues, train_end)
    fit_on = fixtures(t, train_span, train_leagues, final)
    train = with_groups(fit_on, group)
    evals = with_groups(fixtures(t, split, eval_leagues, final), group)
    samples = evals[0]
    w = np.ones(len(train[0])) if fixture_weight is None else np.asarray(fixture_weight, float)[[s["row"] for s in train[0]]]
    weight = torch.as_tensor(w / w.mean(), dtype=torch.float32, device=DEVICE)
    if shuffle:
        perm = torch.randperm(len(w), generator=torch.Generator().manual_seed(0)).to(DEVICE)
        train = train[0], train[1], take(train[2], perm)
    tag = (tuple(sorted(train_leagues)), train_end, None if group is None else np.asarray(group).tobytes(), w.tobytes(), shuffle)
    part = (cfg.history, cfg.defence, cfg.weights, cfg.n_groups)

    plain = LADDER["formation average"]
    base = evaluate(train_model(plain, 0, t, fit_on, torch.ones_like(weight), (tag[:2], "base"), train_leagues), t, evals)
    models = [train_model(cfg, s, t, train, weight, (tag, part), train_leagues, train_end)
              for s in (seeds if cfg.gnn else (0,))]
    each = [evaluate(m, t, evals) for m in models]
    dev = {k: {m: np.stack([e[k][m] for e in each]) for m in MODES} for k in OUTPUTS}
    league = np.array([s["league"] for s in samples])
    gain = lambda d, b, keep: 100 * (1 - d[..., keep].sum(-1) / b[keep].sum())
    every = np.ones(len(samples), bool)
    res = {"dev": dev, "base": base, "rows": np.array([s["row"] for s in samples]), "models": models,
           "tensors": t, "samples": samples, "gain": {k: {m: {
               "all": float(gain(dev[k][m], base[k][m], every).mean()),
               "seeds": gain(dev[k][m], base[k][m], every).tolist(),
               "league": {g: float(gain(dev[k][m], base[k][m], league == g).mean()) for g in sorted(set(league))}}
               for m in MODES} for k in OUTPUTS}}
    if cfg.gnn:
        g = danger_graphs(t, eval_leagues, lo, hi)
        y, avg = t.y["team_box"][g, 0], t.mean["team_box"][-1] * t.minutes[g] / 95
        null = (2 * (torch.xlogy(y, y) - y * avg.log() - y + avg)).sum()
        with torch.no_grad():
            res["danger"] = [float(100 * (1 - danger_loss(m, t, g).sum() / null)) for m in models]
    return res


def compare(a, b, n=4000, seed=0):
    """Extra % points of a over b (seed-averaged), with a 95% interval from resampling whole matches."""
    assert np.array_equal(a["rows"], b["rows"]), "runs cover different fixtures"
    rows = data().history.rows
    _, match = np.unique([rows[r]["match_id"] for r in a["rows"]], return_inverse=True)
    pick = np.random.default_rng(seed).multinomial(match.max() + 1, np.full(match.max() + 1, 1 / (match.max() + 1)), n)
    out = {}
    for k in OUTPUTS:
        out[k] = {}
        for m in MODES:
            d = np.bincount(match, b["dev"][k][m].mean(0) - a["dev"][k][m].mean(0))
            s = np.bincount(match, b["base"][k][m])
            boot = 100 * (pick @ d) / (pick @ s)
            out[k][m] = (100 * d.sum() / s.sum(), *np.percentile(boot, [2.5, 97.5]))
    return out


def ladder(seeds=(0, 1, 2), configs=None, mode="guessed"):
    configs = configs or LADDER
    res = {}
    print(f"\n{mode} formation, tuning weeks: % better than the formation average")
    print(f"{'':20s}" + "".join(f"{k:>11s}" for k in OUTPUTS))
    for name, cfg in configs.items():
        t0 = time.time()
        r = res[name] = run(cfg, seeds)
        print(f"{name:20s}" + "".join(f"{r['gain'][k][mode]['all']:11.2f}" for k in OUTPUTS) + f"   {time.time() - t0:.0f}s"
              + (f"  danger {np.mean(r['danger']):.1f}" if "danger" in r else ""), flush=True)
    return res


if __name__ == "__main__":
    r = ladder()
    for a, b in (("learned weights", "+ your defence"), ("full GNN", "learned weights"), ("full GNN", "no message passing")):
        for mode in MODES:
            c = compare(r[a], r[b])
            print(f"\n{a} minus {b} ({mode}): " + ", ".join(f"{k} {c[k][mode][0]:+.2f} [{c[k][mode][1]:+.2f}, {c[k][mode][2]:+.2f}]" for k in OUTPUTS))
