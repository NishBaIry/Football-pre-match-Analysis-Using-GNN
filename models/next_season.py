"""
Next-season game plan: learn La Liga 2015/16, plan the first match of 2016/17.

    leagues   La Liga only, or all four leagues? Decided on 15 Feb to 24 Mar 2016: four leagues.
    check     Train on matchdays 1-34, test on La Liga matchdays 35-38. Takes "four" or "liga"; then
    report    prints the scores of both. These are the test weeks: run once.
    final     Train on the whole of 2015/16 and save the GNN.
    plan      Matchday 1 of 2016/17 from 2015/16 only, next to what happened (Barcelona's matches).

Run from the project root:  ./venv/bin/python -m models.next_season <step>
"""

import json
import os
import pickle
import sys
from dataclasses import replace
from datetime import date

import numpy as np
import torch

from models import train_tactics as T
from preprocessing.build_match_graphs import build
from models.model_tactics import LADDER, HistoryModel, TacticsModel, Tensors, deviance, take
from preprocessing.tactics_data import OUTPUTS, TRAIN_END, TUNE_END, Graphs, Stats

LIGA, ALL = ("LaLiga",), T.LEAGUES
DAY = lambda *d: date(*d).toordinal()
MD35 = DAY(2016, 4, 22)                                    # first day of La Liga matchday 35
SEASON_END, ALL_END = DAY(2016, 5, 16), DAY(2016, 5, 18)   # day after the last match: La Liga, all four leagues
SEEDS = (0, 1, 2, 3, 4)
GNN, HISTORY = "GNN", "Weighted history"
MODELS = ("Formation average", HISTORY, GNN)
NEXT_PKL = "./processed/match_graphs_1617.pkl"
RESULTS = "./experiments/results"
SAVED = "./checkpoints/{}_season1516.{}"


# ---------------------------------------------------------------- training

def history_model(t, fixtures, key, name="learned weights"):
    cfg = LADDER[name]
    h = HistoryModel(cfg).to(T.DEVICE)
    h.load_state_dict(T.fit_history(cfg, t, fixtures, torch.ones(len(fixtures[0]), device=T.DEVICE), key)[0])
    return h.requires_grad_(False).eval()


def train_all(leagues, end, epochs=None, final=False):
    """Every model on matches before `end`. Returns (tensors, {name: list of models})."""
    t = T.tensors(leagues, end)
    full = T.fixtures(t, (0, end), leagues, final)
    key = (leagues, end)
    out = {"Formation average": [history_model(t, full, (key, "average"), "formation average")],
           HISTORY: [history_model(t, full, (key, "learned"))]}
    cfg = LADDER["full GNN"]
    if epochs:
        cfg = replace(cfg, epochs=epochs)
    ones = torch.ones(len(full[0]), device=T.DEVICE)
    out[GNN] = [T.train_model(cfg, s, t, full, ones, (key, "learned"), leagues, end) for s in SEEDS]
    return t, out


@torch.no_grad()
def predict(model, t, batch):
    p = model(t, batch)
    return p[0] if isinstance(p, tuple) else p


def mean_prediction(models, t, batch):
    """Average of the seeds, as counts (failure rate for link_fail)."""
    ps = [predict(m, t, batch) for m in models]
    return {k: torch.stack([torch.sigmoid(p[k]) if k == "link_fail" else p[k].exp() for p in ps]).mean(0) for k in OUTPUTS}


def to_link(k, p):
    return torch.logit(p.clamp(1e-6, 1 - 1e-6)) if k == "link_fail" else torch.log(p.clamp(min=1e-9))


# ---------------------------------------------------------------- scoring

def top(p, y, n):
    a, b = (np.argsort(-q.reshape(len(q), -1), 1)[:, :n] for q in (p, y))
    return 100 * np.array([len(set(i) & set(j)) / n for i, j in zip(a, b)])


def judge(models, t, evals, mode="guessed"):
    """{name: {"dev": {output: per example}, "coach": {question: per example}}} for the seed-averaged prediction."""
    _, batches, y = evals
    yn, res = {k: v.cpu().numpy() for k, v in y.items()}, {}
    for name, ms in models.items():
        p = mean_prediction(ms, t, batches[mode])
        dev = {k: deviance(k, to_link(k, p[k]), y).cpu().numpy() for k in OUTPUTS}
        q = {k: v.cpu().numpy() for k, v in p.items()}
        miss = np.abs(q["team_box"] - yn["team_box"]).ravel()
        coach = {"top 3 pressured zones": top(q["zone_press"], yn["zone_press"], 3),
                 "top 3 pressured positions": top(q["pos_press"], yn["pos_press"], 3),
                 "top 3 box-entry zones": top(q["zone_box"], yn["zone_box"], 3),
                 "top 3 box-entry positions": top(q["pos_box"], yn["pos_box"], 3),
                 "10 busiest links": top(q["link_n"], yn["link_n"], 10),
                 "box entries, average miss": miss, "box entries within 3 (%)": 100. * (miss <= 3)}
        res[name] = {"dev": dev, "coach": coach}
    return res


def resample(evals, rows, n=4000, seed=0):
    _, match = np.unique([rows[s["row"]]["match_id"] for s in evals[0]], return_inverse=True)
    m = match.max() + 1
    return match, np.random.default_rng(seed).multinomial(m, np.full(m, 1 / m), n)


def gains(res, base):
    """% better than `base` (per-example deviances) for each output, and the average over the 8 outputs."""
    g = {n: {k: float(100 * (1 - r["dev"][k].sum() / base[k].sum())) for k in OUTPUTS} for n, r in res.items()}
    return {n: v | {"average": float(np.mean(list(v.values())))} for n, v in g.items()}


def gap(a, b, base, match, pick):
    """a minus b in points: {output or average: (value, low, high)}, resampling whole matches."""
    out, boots = {}, []
    for k in OUTPUTS:
        d, s = np.bincount(match, b[k] - a[k]), np.bincount(match, base[k])
        boots.append(100 * (pick @ d) / (pick @ s))
        out[k] = [100 * d.sum() / s.sum(), *np.percentile(boots[-1], [2.5, 97.5])]
    out["average"] = [np.mean([out[k][0] for k in OUTPUTS]), *np.percentile(np.mean(boots, 0), [2.5, 97.5])]
    return {k: [round(float(x), 3) for x in v] for k, v in out.items()}


def show(g):
    print(f"{'':42s}" + "".join(f"{k:>11s}" for k in (*OUTPUTS, "average")))
    for n, v in g.items():
        print(f"{n:42s}" + "".join(f"{v[k]:11.2f}" for k in (*OUTPUTS, "average")), flush=True)


# ---------------------------------------------------------------- step 0

def leagues():
    """La Liga only against all four leagues, both predicting La Liga from 15 Feb to 24 Mar."""
    span, runs, base = (TRAIN_END, TUNE_END), {}, None
    for tag, which, epochs in (("four leagues", ALL, None), ("La Liga", LIGA, None), ("La Liga, longer GNN", LIGA, 40)):
        t, models = train_all(which, TRAIN_END, epochs)
        if tag.endswith("GNN"):
            models = {GNN: models[GNN]}
        evals = T.fixtures(t, span, LIGA)
        for n, r in judge(models, t, evals).items():
            runs[f"{n} | {tag}"] = r
        base = base or runs["Formation average | four leagues"]["dev"]
    show(gains(runs, base))
    match, pick = resample(evals, T.data().history.rows)
    for n in (HISTORY, GNN):
        for tag in ("La Liga", *(["La Liga, longer GNN"] if n == GNN else [])):
            d = gap(runs[f"{n} | {tag}"]["dev"], runs[f"{n} | four leagues"]["dev"], base, match, pick)
            print(f"{n}: {tag} minus four leagues: " + ", ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in d.items()))


# ---------------------------------------------------------------- step 1

def check(which="four"):
    path = f"{RESULTS}/check_{which}.pkl"
    if os.path.exists(path):
        raise SystemExit(f"{path} exists: the test weeks were already used. Run 'report' to read the scores.")
    t, models = train_all({"four": ALL, "liga": LIGA}[which], MD35, final=True)
    train, evals = T.fixtures(t, (0, MD35), t.stats.leagues, True), T.fixtures(t, (MD35, ALL_END), LIGA, True)
    last = max(s["day"] for s in train[0])
    assert last < MD35 and t.stats.last_day < MD35
    out = {"res": {m: judge(models, t, evals, m) for m in T.MODES}, "rows": [s["row"] for s in evals[0]],
           "samples": evals[0], "n_train": len(train[0]), "last_training_day": str(date.fromordinal(int(last)))}
    with open(path, "wb") as f:
        pickle.dump(out, f)
    print(which, len(train[0]), "training examples up to", out["last_training_day"], "|", len(evals[0]), "test examples")


def report():
    runs = {}
    for which in ("four", "liga"):
        with open(f"{RESULTS}/check_{which}.pkl", "rb") as f:
            runs[which] = pickle.load(f)
    assert runs["four"]["rows"] == runs["liga"]["rows"]
    rows, out = T.data().history.rows, {}
    match, pick = resample((runs["four"]["samples"],), rows)
    for mode in T.MODES:
        base = runs["four"]["res"][mode]["Formation average"]["dev"]
        res = {f"{n} | {w}": r for w in runs for n, r in runs[w]["res"][mode].items() if n in MODELS}
        g = gains(res, base)
        print(f"\n{mode} formation, {len(match)} examples: % better than the formation average"); show(g)
        gaps = {}
        d = gaps[f"{GNN} minus {HISTORY}"] = gap(res[f"{GNN} | four"]["dev"], res[f"{HISTORY} | four"]["dev"], base, match, pick)
        print(f"{GNN} minus {HISTORY}: " + ", ".join(f"{k} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}]" for k, v in d.items()))
        d = gaps[f"{GNN}: liga minus four"] = gap(res[f"{GNN} | liga"]["dev"], res[f"{GNN} | four"]["dev"], base, match, pick)
        print(f"{GNN}: La Liga only minus four leagues, average {d['average']}")
        coach = {n: {q: round(float(v.mean()), 2) for q, v in r["coach"].items()} for n, r in res.items()}
        for q in next(iter(coach.values())):
            print(f"  {q:28s}" + "  ".join(f"{n} {coach[n + ' | four'][q]:.1f}" for n in MODELS))
        out[mode] = {"gain": g, "gaps": gaps, "coach": coach}
    out |= {w: {k: runs[w][k] for k in ("n_train", "last_training_day")} for w in runs}
    with open(f"{RESULTS}/next_season_check.json", "w") as f:
        json.dump(out, f, indent=1)


# ---------------------------------------------------------------- step 2

def final():
    t, models = train_all(ALL, ALL_END, final=True)
    torch.save({"cfg": models[GNN][0].cfg.__dict__, "leagues": ALL, "end": ALL_END,
                "states": [m.state_dict() for m in models[GNN]]}, SAVED.format("tactics", "pt"))
    t2, again = load_models()
    batch = T.fixtures(t, (0, ALL_END), ALL, True)[1]["guessed"]
    batch = take(batch, torch.arange(64, device=T.DEVICE))
    for n in again:
        a, b = mean_prediction(models[n], t, batch), mean_prediction(again[n], t2, batch)
        assert all(torch.allclose(a[k], b[k], rtol=1e-5, atol=1e-7) for k in OUTPUTS), n
    print("trained on", len(T.fixtures(t, (0, ALL_END), ALL, True)[0]), "examples; the saved GNN gives the same predictions after loading")


def load_models():
    """(tensors, {name: models}) from the saved file. Needs only the 2015/16 graphs."""
    c = torch.load(SAVED.format("tactics", "pt"), map_location=T.DEVICE, weights_only=True)
    t, cfg, nets = T.tensors(tuple(c["leagues"]), c["end"]), type(LADDER["full GNN"])(**c["cfg"]), []
    for state in c["states"]:
        m = TacticsModel(cfg).to(T.DEVICE)
        m.load_state_dict(state)
        nets.append(m.eval())
    return t, {GNN: nets}


# ---------------------------------------------------------------- step 3

def opener(team, opp, home):
    """How `team` will attack against `opp` on matchday 1. Days count from the end of last season, not over the summer."""
    return T.data().history.inputs("LaLiga", team, opp, SEASON_END, int(home))


def next_rows():
    if not os.path.exists(NEXT_PKL):
        rows = build({"LaLiga1617": (11, 2)})
        with open(NEXT_PKL, "wb") as f:
            pickle.dump(rows, f)
    with open(NEXT_PKL, "rb") as f:
        return pickle.load(f)


def usual(t):
    """La Liga 2015/16 averages per team and match, for "x times usual"."""
    ys = [T.labels(r) for r in T.data().history.rows if r["league"] == "LaLiga"]
    return {k: np.mean([y[k] for y in ys], 0) for k in ("zone_press", "zone_lost", "zone_box", "team_box")}


def plan():
    from dashboard.constants import position_abbr
    t, models = load_models()
    rows, samples = next_rows(), []
    known = {r["team"] for r in T.data().history.rows if r["league"] == "LaLiga"}
    for i, r in enumerate(rows):
        if {r["team"], r["opp"]} <= known:
            samples.append(opener(r["team"], r["opp"], r["home"]) | {"row": i, "actual_formation": max(r["spells"], key=lambda q: q[1])[0]})
    evals = T.as_fixtures(t, samples, rows)
    avg = HistoryModel(LADDER["formation average"]).to(T.DEVICE).eval()
    learned = models[GNN][0].history                       # fitted first, then kept fixed while the GNN trained
    models = {"Formation average": [avg], HISTORY: [learned]} | models
    res = judge(models, t, evals)
    base = res["Formation average"]["dev"]
    print(f"{len(samples)} examples from {len(samples) // 2} matches of 2016/17, predicted from 2015/16 only")
    g = gains(res, base); show(g)
    match, pick = resample(evals, rows)
    gaps = {f"{a} minus {b}": gap(res[a]["dev"], res[b]["dev"], base, match, pick) for a, b in ((GNN, HISTORY), (GNN, "Formation average"))}
    for n, d in gaps.items():
        print(n, {k: v for k, v in d.items() if k in ("average", "zone_press", "team_box")})
    coach = {n: {q: round(float(v.mean()), 2) for q, v in r["coach"].items()} for n, r in res.items()}
    for q in coach[GNN]:
        print(f"  {q:28s}" + "  ".join(f"{n} {coach[n][q]:.1f}" for n in MODELS))

    # the opening match, both sides
    line = ("own box end", "own half", "attacking half", "final quarter")
    zones = [f"{x}, {y}" for x in line for y in ("left", "centre", "right")]
    norm, brief = usual(t), {}
    first = rows[0]["match_id"]
    names = {217: "Barcelona", 218: "Real Betis"}
    for j, s in enumerate(samples):
        if rows[s["row"]]["match_id"] != first:
            continue
        one = take(evals[1]["guessed"], torch.tensor([j], device=T.DEVICE))
        real = {k: v[j].cpu().numpy() for k, v in evals[2].items()}
        print(f"\n=== {names.get(s['team'], s['team'])} attacking; formation guessed {s['formation']}, played {s['actual_formation']} ===")
        out = brief[names.get(s["team"], str(s["team"]))] = {}
        for n in (GNN,):
            p = {k: v[0].cpu().numpy() for k, v in mean_prediction(models[n], t, one).items()}
            order = lambda k: np.argsort(-p[k])[:3]
            out[n] = {"box entries": round(float(p["team_box"][0]), 1),
                      "pressured": [f"{zones[z]} {p['zone_press'][z]:.0f} (x{p['zone_press'][z] / norm['zone_press'][z]:.2f})" for z in order("zone_press")],
                      "loses it, own half": [f"{zones[z]} {p['zone_lost'][z]:.1f} (x{p['zone_lost'][z] / norm['zone_lost'][z]:.2f})" for z in np.argsort(-p["zone_lost"][:6])[:3]],
                      "box entries from": [f"{zones[z]} {p['zone_box'][z]:.1f} (x{p['zone_box'][z] / norm['zone_box'][z]:.2f})" for z in order("zone_box")],
                      "pressured positions": [f"{position_abbr(q + 1)} {p['pos_press'][q]:.0f}" for q in order("pos_press")],
                      "box-entry positions": [f"{position_abbr(q + 1)} {p['pos_box'][q]:.1f}" for q in order("pos_box")]}
        top3 = lambda k, names_, n=None: [f"{names_(z)} {real[k][z]:.0f}" for z in np.argsort(-real[k][:n])[:3]]
        out["real"] = {"box entries": float(real["team_box"][0]), "pressured": top3("zone_press", zones.__getitem__),
                       "loses it, own half": top3("zone_lost", zones.__getitem__, 6), "box entries from": top3("zone_box", zones.__getitem__),
                       "pressured positions": top3("pos_press", lambda q: position_abbr(q + 1)), "box-entry positions": top3("pos_box", lambda q: position_abbr(q + 1))}
        for q in out[GNN]:
            print(f"{q}:"); [print(f"   {n:24s} {out[n][q]}") for n in (GNN, "real")]
    with open(f"{RESULTS}/next_season_plan.json", "w") as f:
        json.dump({"gain": g, "gaps": gaps, "coach": coach, "opener": brief}, f, indent=1)


if __name__ == "__main__":
    os.makedirs(RESULTS, exist_ok=True)
    {"leagues": leagues, "check": check, "report": report, "final": final, "plan": plan}[sys.argv[1]](*sys.argv[2:])
