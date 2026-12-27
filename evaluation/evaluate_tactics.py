"""
How good is the model, used the way the dashboard uses it? Pick two teams, take their whole-season
graphs, give advice, compare with a match that was never seen.

La Liga 2015/16 is split into 10 groups of 38 matches. Each group in turn is hidden completely (from
training, season graphs and averages) and predicted from the rest. The other three leagues only help training.

    fold 0 1 ...   hide these groups, train, save the predictions
    future         train on the whole season, save the GNN, predict Barcelona's 2016/17 matches
    check          no leakage, shuffled results give nothing, the rebuilt dashboard advice equals the live one
    report         score everything

One small exception to "completely": the receiver formula that shares out unnamed failed passes was
fitted once on matches before 15 Feb. It only touches link failures, which are not scored here.

Run from the project root:  ./venv/bin/python -m evaluation.evaluate_tactics <step>
"""

import json
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from multiprocessing import get_context


import numpy as np
import torch

from models import train_tactics as T
from preprocessing.build_match_graphs import DATA_ROOT, PI
from models.model_tactics import LADDER, HistoryModel, Tensors, take
from models.next_season import (ALL, ALL_END, GNN, HISTORY, RESULTS, gains, gap, history_model, mean_prediction, next_rows,
                         resample, to_link)
from preprocessing.tactics_data import OUTPUTS, Stats, labels

FOLDS, SEEDS = 10, (0, 1)
SEASON = f"{RESULTS}/season"
SAVED = "./checkpoints/{}_season.{}"
USUAL, SIMPLE = "The usual places", "Season averages"
NAMES = (USUAL, SIMPLE, HISTORY, GNN)


# ---------------------------------------------------------------- data

def groups(league="LaLiga", seed=0):
    ids = sorted({r["match_id"] for r in T.data().history.rows if r["league"] == league})
    return [frozenset(int(i) for i in part) for part in np.array_split(np.random.default_rng(seed).permutation(ids), FOLDS)]


def fixtures(t, samples, rows=None):
    """Like train_tactics.as_fixtures; every match of the season counts the same, however old."""
    s, batches, y = T.as_fixtures(t, samples, rows)
    for b in batches.values():
        b["attack_days"], b["defend_days"] = torch.zeros_like(b["attack_days"]), torch.zeros_like(b["defend_days"])
    return s, batches, y


def world(hide):
    """Averages, scaling and training examples with the hidden matches gone."""
    h, g = T.data().history, T.data().graphs
    t = Tensors(g, Stats(g, tuple(sorted(ALL)), before=ALL_END, hide=hide), T.DEVICE)
    return t, fixtures(t, [h.season_sample(i, hide) for i, r in enumerate(h.rows) if r["match_id"] not in hide])


def train(hide, key, seeds=SEEDS, shuffle=False):
    """The models, trained without `hide`."""
    t0 = time.time()
    t, full = world(hide)
    if shuffle:
        full = full[0], full[1], take(full[2], torch.randperm(len(full[0]), generator=torch.Generator().manual_seed(0)).to(T.DEVICE))
    models = {HISTORY: [history_model(t, full, (key, "learned"))]}
    print(key, len(full[0]), "training examples", flush=True)
    ones = torch.ones(len(full[0]), device=T.DEVICE)
    models[GNN] = [T.train_model(LADDER["full GNN"], s, t, full, ones, (key, "learned"), ALL, ALL_END) for s in seeds]
    print(key, f"GNN ready {time.time() - t0:.0f}s", flush=True)
    return t, models


# ---------------------------------------------------------------- advice without a model

def without_model(samples, hide, mode):
    """The usual places (same zones every time; the usual positions of that formation), and plain season averages."""
    h = T.data().history
    season = [labels(r) | {"spells": r["spells"], "pos_s": r["pos"]} for r in h.rows]
    liga = [i for i, r in enumerate(h.rows) if r["league"] == "LaLiga" and r["match_id"] not in hide]
    mean = lambda k, idx: np.mean([season[i][k] for i in idx], 0)
    usual = {k: mean(k, liga) for k in ("zone_press", "zone_lost", "zone_box", "team_box")}

    def by_position(idx, f):
        """Per-match pressured / box / involvement for each position in formation f (all formations if never used)."""
        tot, mins = np.zeros((25, 3)), 0.
        for f_only in (True, False):
            for i in idx:
                for n, (g, m) in enumerate(season[i]["spells"]):
                    if g == f or not f_only:
                        p = season[i]["pos_s"][n]
                        tot += np.stack([p[:, PI["pressured"]], p[:, PI["box"]], p[:, PI["completed"]] + p[:, PI["received"]]], 1)
                        mins += m
            if mins > 0:
                return tot / mins * 95
        return tot
    cache, out = {}, {USUAL: defaultdict(list), SIMPLE: defaultdict(list)}
    for s in samples:
        f = s["formation" if mode == "guessed" else "actual_formation"]
        if f not in cache:
            cache[f] = by_position(liga, f)
        own = by_position(s["attack"], f)
        for k in usual:
            out[USUAL][k].append(usual[k])
            out[SIMPLE][k].append((mean(k, s["attack"]) + mean(k, s["defend"])) / 2)
        for n, a in ((USUAL, cache[f]), (SIMPLE, own)):
            for j, k in enumerate(("pos_press", "pos_box", "involved")):
                out[n][k].append(a[:, j])
    return {n: {k: np.array(v, np.float32) for k, v in d.items()} for n, d in out.items()}, usual


def advice(t, models, samples, hide, rows=None):
    """Every model's predictions for these matches, both formation modes, plus what happened."""
    ev = fixtures(t, samples, rows)
    rows = T.data().history.rows if rows is None else rows
    avg = HistoryModel(LADDER["formation average"]).to(T.DEVICE).eval()
    out = {"samples": samples, "pred": {}, "rates": {}}
    for mode in T.MODES:
        plain, usual = without_model(samples, hide, mode)
        res = {n: {k: v.cpu().numpy() for k, v in mean_prediction(m, t, ev[1][mode]).items()} for n, m in (models | {"formation": [avg]}).items()}
        out["rates"][mode] = res                                      # all 8 outputs, for the statistical score
        out["pred"][mode] = plain | {n: {k: res[n][k] for k in ("zone_press", "zone_lost", "zone_box", "pos_press", "pos_box", "team_box")}
                                     | {"involved": res[n]["link_n"].sum(1) + res[n]["link_n"].sum(2)} for n in models}
    out["usual"] = usual
    real = {k: v.cpu().numpy() for k, v in ev[2].items()}
    pos = np.stack([rows[s["row"]]["pos"].sum(0) for s in samples])
    out["real"] = real | {"involved": pos[..., PI["completed"]] + pos[..., PI["received"]], "xg": pos[..., PI["xg"]]}
    return out


# ---------------------------------------------------------------- steps

def fold(*which):
    os.makedirs(SEASON, exist_ok=True)
    h, parts = T.data().history, groups()
    for f in map(int, which):
        hide = parts[f]
        t, models = train(hide, f"group {f}")
        samples = [h.season_sample(i, hide) for i, r in enumerate(h.rows) if r["match_id"] in hide]
        assert not any(h.rows[i]["match_id"] in hide for s in samples for i in s["attack"] + s["defend"])
        with open(f"{SEASON}/fold_{f}.pkl", "wb") as out:
            pickle.dump(advice(t, models, samples, hide), out)
        del t, models
        T._fits.clear(); torch.cuda.empty_cache()


def future():
    """Whole 2015/16 season graphs, then Barcelona's 2016/17 matches against teams that stayed up. Saves the GNN."""
    os.makedirs(SEASON, exist_ok=True)
    h, none = T.data().history, frozenset()
    t, models = train(none, "whole season")
    torch.save({"cfg": models[GNN][0].cfg.__dict__, "leagues": ALL, "end": ALL_END,
                "states": [m.state_dict() for m in models[GNN]]}, SAVED.format("tactics", "pt"))
    rows, known = next_rows(), {r["team"] for r in h.rows if r["league"] == "LaLiga"}
    samples = [h.season_inputs("LaLiga", r["team"], r["opp"], r["home"]) |
               {"row": i, "actual_formation": max(r["spells"], key=lambda q: q[1])[0]}
               for i, r in enumerate(rows) if {r["team"], r["opp"]} <= known]
    with open(f"{SEASON}/future.pkl", "wb") as out:
        pickle.dump(advice(t, models, samples, none, rows), out)
    print(len(samples), "examples from 2016/17")


# ---------------------------------------------------------------- what the dashboard shows now

def _raw(job):
    """Per team: starting formation, minutes, completed passes between positions, open-play threat."""
    from preprocessing import data_prep
    order, mid, sides = job
    with open(os.path.join(DATA_ROOT, "events", f"{mid}.json")) as f:
        events = json.load(f)
    out = []
    for team, name in sides:
        start = next((e for e in events[:5] if e["type"]["name"] == "Starting XI" and e["team"]["name"] == name), None)
        lineup = start["tactics"]["lineup"]
        where = data_prep._build_player_pos_dict(lineup)
        passes, threat, secs = Counter(), defaultdict(lambda: [0, 0.]), 0.
        for e in events:
            if e.get("team", {}).get("name") != name:
                continue
            kind, pos = e["type"]["name"], e.get("position", {}).get("id")
            if kind == "Pass" and e["pass"].get("outcome") is None:
                passes[pos, where.get(e["pass"].get("recipient", {}).get("id"))] += 1
            elif kind == "Shot" and e["shot"]["type"]["name"] == "Open Play":
                threat[pos][0] += e["shot"]["outcome"]["name"] == "Goal"
                threat[pos][1] += e["shot"].get("statsbomb_xg", 0.) or 0.
            elif kind == "Half End":
                a, b, c = e["timestamp"].split(":")
                secs += int(a) * 3600 + int(b) * 60 + float(c)
        out.append({"order": order, "match_id": mid, "team": team, "formation": str(start["tactics"]["formation"]),
                    "slots": [p["position"]["id"] for p in lineup], "minutes": secs / 60, "passes": dict(passes), "threat": dict(threat)})
    return out


def raw_season():
    path = f"{SEASON}/dashboard_raw.pkl"
    if not os.path.exists(path):
        with open(os.path.join(DATA_ROOT, "matches", "11", "27.json")) as f:
            jobs = [(n, m["match_id"], [(m[q][f"{q}_id"], m[q][f"{q}_name"]) for q in ("home_team", "away_team")])
                    for n, m in enumerate(json.load(f))]
        with get_context("spawn").Pool(3) as pool:
            rows = [r for pair in pool.imap(_raw, jobs, chunksize=8) for r in pair]
        with open(path, "wb") as f:
            pickle.dump(rows, f)
    with open(path, "rb") as f:
        return pickle.load(f)


def dashboard_graph(rows):
    """Key positions and goal threats (position ids) of one team + formation, as the dashboard computes them."""
    from dashboard.graph_metrics import critical_node_indices, striker_threat_scores
    slots = rows[0]["slots"]                                  # the first match sets the positions, as in data_prep
    at, mins = {p: i for i, p in enumerate(slots)}, sum(r["minutes"] for r in rows)
    adj = [[0.] * len(slots) for _ in slots]
    threat = defaultdict(lambda: {"goals": 0, "xg": 0.})
    for r in rows:
        for (i, j), n in r["passes"].items():
            if i in at and j in at:
                adj[at[i]][at[j]] += n / mins
        for p, (g, x) in r["threat"].items():
            if p in at:
                threat[at[p]]["goals"] += g; threat[at[p]]["xg"] += x
    score = striker_threat_scores(threat, len(slots), {i for i, p in enumerate(slots) if p >= 9})
    best = sorted((i for i in range(len(slots)) if score[i] > 0), key=lambda i: score[i], reverse=True)[:2]
    return [slots[i] for i in critical_node_indices(adj, k=2)], [slots[i] for i in best]


def dashboard_advice(raw, hide=frozenset()):
    """{team: default formation (most matches), key positions, goal threats}"""
    teams = defaultdict(list)
    for r in raw:
        if r["match_id"] not in hide:
            teams[r["team"]].append(r)
    out = {}
    for team, rows in teams.items():
        f = Counter(r["formation"] for r in rows).most_common(1)[0][0]
        key, threat = dashboard_graph([r for r in rows if r["formation"] == f])
        out[team] = {"formation": f, "key": key, "threat": threat}
    return out


# ---------------------------------------------------------------- scoring

# Declared before any score was seen. A question is
#   "good"     when the model clearly beats the usual places AND its more-than-usual calls are right at least 65%
#              of the time and clearly more often than for any zone;
#   "warning"  when only one of the two holds;
#   "leave out" when neither does.
CALL_RIGHT = 65.
QUESTIONS = {"where to press": ("zone_lost", 6, 3), "who to press": ("pos_press", 25, 3),
             "where the danger is": ("zone_box", 12, 3), "who to stop": ("pos_box", 25, 2)}


def hits(p, y, n):
    """% of the n advised items in the real top n. Real ties share the remaining places."""
    out = []
    for a, b in zip(np.argsort(-p, 1, kind="stable")[:, :n], y):
        cut = np.sort(b)[-n]
        w = (b > cut) + (b == cut) * (n - (b > cut).sum()) / (b == cut).sum()
        out.append(100 * w[a].sum() / n)
    return np.array(out)


def spread(x, match, pick):
    """Mean over examples with a 95% range from resampling whole matches; nan = not counted."""
    ok = ~np.isnan(x)
    s, n = np.bincount(match, np.where(ok, x, 0)), np.bincount(match, ok)
    b = (pick @ s) / np.maximum(pick @ n, 1)
    return [round(float(v), 2) for v in (s.sum() / n.sum(), *np.percentile(b, [2.5, 97.5]))]


def calls(p, y, usual, match, pick, step=.15):
    """Items predicted at least 15% above (below) usual: how many, and how often the match agreed."""
    out, live = {}, usual > .5                                # skip places where it practically never happens
    for name, said, right in (("busier", p >= usual * (1 + step), y > usual), ("quieter", p <= usual * (1 - step), y < usual)):
        said = said & live
        h, n = np.bincount(match, (said & right).sum(1)), np.bincount(match, said.sum(1))
        b = 100 * (pick @ h) / np.maximum(pick @ n, 1)
        out[name] = {"calls": int(n.sum()), "right": round(float(100 * h.sum() / max(n.sum(), 1)), 1),
                     "range": np.percentile(b, [2.5, 97.5]).round(1).tolist(), "any": round(100 * float(right[live].mean()), 1),
                     "said x usual": round(float(p[said].sum() / usual[said].sum()), 2), "was x usual": round(float(y[said].sum() / usual[said].sum()), 2)}
    return out


def ceiling(mu, y, n=None, draws=20, seed=0):
    """
    Roughly what a perfect model would score: it knows each match's true rates, and only chance is left.
    Rates vary around the prediction as much as the results do beyond pure (Poisson) chance.
    """
    rng = np.random.default_rng(seed)
    if n:                                                     # for rankings only the split between places matters
        mu = mu * (y.sum(1, keepdims=True) / mu.sum(1, keepdims=True))
    extra = max(((y - mu) ** 2 - mu).sum() / (mu ** 2).sum(), 1e-3)
    got = []
    for _ in range(draws):
        rate = mu * rng.gamma(1 / extra, extra, mu.shape)
        z = rng.poisson(rate)
        got.append(hits(rate, z, n).mean() if n else np.abs(rate - z).mean())
    return round(float(np.mean(got)), 2)


def load_all(which):
    parts = []
    for name in which:
        with open(f"{SEASON}/{name}.pkl", "rb") as f:
            parts.append(pickle.load(f))
    cat = lambda *path: np.concatenate([_dig(p, path) for p in parts])
    first = parts[0]
    d = {"samples": sum((p["samples"] for p in parts), []), "part": np.concatenate([[i] * len(p["samples"]) for i, p in enumerate(parts)]),
         "real": {k: cat("real", k) for k in first["real"]}}
    for z in ("pred", "rates"):
        d[z] = {m: {n: {k: cat(z, m, n, k) for k in v} for n, v in first[z][m].items()} for m in T.MODES}
    return d


def _dig(p, path):
    for k in path:
        p = p[k]
    return p


def league_table():
    pts, names, score = Counter(), {}, {}
    with open(os.path.join(DATA_ROOT, "matches", "11", "27.json")) as f:
        for m in json.load(f):
            a, b, x, y = m["home_team"]["home_team_id"], m["away_team"]["away_team_id"], m["home_score"], m["away_score"]
            names[a], names[b] = m["home_team"]["home_team_name"], m["away_team"]["away_team_name"]
            pts[a] += 3 * (x > y) + (x == y); pts[b] += 3 * (y > x) + (x == y)
            score[m["match_id"]] = f"{names[a]} {x}-{y} {names[b]}"
    return [t for t, _ in pts.most_common()], names, score


def score_set(which, rows, raw, hidden):
    """Everything about one set of predictions. hidden: match ids hidden per part, for the dashboard's own advice."""
    d = load_all(which)
    real, samples = d["real"], d["samples"]
    match, pick = resample((samples,), rows)
    out = {"examples": len(samples), "matches": int(match.max() + 1), "questions": {}, "box entries": {}, "calls": {}, "gaps": {}}
    dash = [dashboard_advice(raw, h) for h in hidden]
    mine = [dash[p][s["team"]] for p, s in zip(d["part"], samples)]
    per = {m: {} for m in T.MODES}

    def chosen(key, width=25):                                # advised positions as a 0/1 score row
        x = np.zeros((len(samples), width))
        for i, a in enumerate(mine):
            x[i, [p - 1 for p in a[key]]] = 1
        return x
    extra = {"who to press": chosen("key"), "who to stop": chosen("threat")}
    for mode in T.MODES:
        pred, box = d["pred"][mode], real["team_box"].ravel()
        for q, (k, width, n) in QUESTIONS.items():
            y = real[k][:, :width]
            score = {m: hits(pred[m][k][:, :width], y, n) for m in NAMES}
            if q in extra and mode == "guessed":
                score["Dashboard now"] = hits(extra[q], y, n)
            per[mode][q] = score
            o = out["questions"].setdefault(q, {})[mode] = {m: spread(v, match, pick) for m, v in score.items()}
            o["perfect model"] = ceiling(pred[GNN][k][:, :width], y, n)
            o["minus usual"] = {m: spread(v - score[USUAL], match, pick) for m, v in score.items() if m != USUAL}
            out["calls"].setdefault(q, {})[mode] = {m: calls(pred[m][k][:, :width], y, pred[USUAL][k][:, :width], match, pick) for m in (SIMPLE, HISTORY, GNN)}
        o = out["box entries"][mode] = {}
        pairs = [np.flatnonzero(match == m) for m in range(match.max() + 1)]
        for m in NAMES:
            p = pred[m]["team_box"].ravel()
            more = np.full(len(p), np.nan)
            for i, j in pairs:
                if box[i] != box[j] and m != USUAL:
                    more[[i, j]] = 100. * ((p[i] > p[j]) == (box[i] > box[j]))
            fifth = np.argsort(np.argsort(p, kind="stable"), kind="stable") * 5 // len(p)
            o[m] = {"miss": spread(np.abs(p - box), match, pick), "better than usual by": spread(np.abs(pred[USUAL]["team_box"].ravel() - box) - np.abs(p - box), match, pick),
                    "within 3": spread(100. * (np.abs(p - box) <= 3), match, pick), "bias": round(float((p - box).mean()), 2)}
            if m != USUAL:
                o[m] |= {"correlation": round(float(np.corrcoef(p, box)[0, 1]), 2), "picks the team with more": spread(more, match, pick),
                         "predicted / actual, five groups": [[round(float(p[fifth == g].mean()), 1), round(float(box[fifth == g].mean()), 1)] for g in range(5)]}
        o["perfect model"] = {"miss": ceiling(pred[GNN]["team_box"], real["team_box"])}
        y = {k: torch.as_tensor(real[k], dtype=torch.float32) for k in OUTPUTS}
        res = {n: {"dev": {k: T.deviance(k, to_link(k, torch.as_tensor(v[k])), y).numpy() for k in OUTPUTS}} for n, v in d["rates"][mode].items() if n in ("formation", *NAMES)}
        base = res["formation"]["dev"]
        out["gaps"][mode] = {"gain": gains(res, base)} | {f"{a} minus {b}": gap(res[a]["dev"], res[b]["dev"], base, match, pick)
                                                          for a, b in ((GNN, HISTORY), (GNN, "formation"))}
    out["verdict"] = {GNN: verdicts(out, GNN)}
    return d, out, per, mine, match, pick


def grade(*passed):
    return ("leave out", "warning", "good")[sum(bool(p) for p in passed)]


def verdicts(out, m):
    v = {}
    for q in QUESTIONS:
        c = out["calls"][q]["guessed"][m]["busier"]
        v[q] = grade(out["questions"][q]["guessed"]["minus usual"][m][1] > 0, c["right"] >= CALL_RIGHT and c["range"][0] > c["any"])
    b = out["box entries"]["guessed"][m]
    v["how much danger"] = grade(b["better than usual by"][1] > 0, b["picks the team with more"][0] >= CALL_RIGHT and b["picks the team with more"][1] > 50)
    return v


def dashboard_own_terms(d, mine, hidden, match, pick):
    """Does the current dashboard's advice hold up on what it claims itself?"""
    n, out = len(mine), {}
    real, pred = d["real"], d["pred"]["guessed"]
    key, threat = np.zeros((n, 25)), np.zeros((n, 25))
    usual_xg = np.zeros((n, 25))
    cache = {}
    for i, (a, s) in enumerate(zip(mine, d["samples"])):
        key[i, [p - 1 for p in a["key"]]] = 1; threat[i, [p - 1 for p in a["threat"]]] = 1
        k = d["part"][i], s["formation"]
        if k not in cache:
            cache[k] = sum((r["pos"][g][:, PI["xg"]] for r in T.data().history.rows if r["league"] == "LaLiga" and r["match_id"] not in hidden[k[0]]
                            for g, (f, _) in enumerate(r["spells"]) if f == k[1]), np.zeros(25))
        usual_xg[i] = cache[k]
    top2 = lambda x: (np.argsort(np.argsort(-x, 1, kind="stable"), 1, kind="stable") < 2)
    out["key positions among the 2 most involved"] = {"dashboard": spread(hits(key, real["involved"], 2), match, pick)} | {
        m: spread(hits(pred[m]["involved"], real["involved"], 2), match, pick) for m in (USUAL, SIMPLE, GNN)}
    share = lambda w: np.where(real["xg"].sum(1) > 0, 100 * (real["xg"] * w).sum(1) / np.maximum(real["xg"].sum(1), 1e-9), np.nan)
    out["share of the team's xG from its 2 goal threats"] = {"dashboard": spread(share(threat), match, pick), "usual 2 for that formation": spread(share(top2(usual_xg)), match, pick)}
    return out


def report():
    rows, raw = T.data().history.rows, raw_season()
    hidden = groups()
    d, out, per, mine, match, pick = score_set([f"fold_{f}" for f in range(FOLDS)], rows, raw, hidden)
    seen = Counter(rows[s["row"]]["match_id"] for s in d["samples"])
    assert len(seen) == 380 and set(seen.values()) == {2}, "every match must be tested exactly once"
    out["dashboard on its own terms"] = dashboard_own_terms(d, mine, hidden, match, pick)

    table, names, score = league_table()
    rank = np.array([table.index(s["team"]) for s in d["samples"]])
    right = np.array([s["formation"] == s["actual_formation"] for s in d["samples"]])
    out["splits"] = {}
    for name, keep in (("strong opponent (1-6)", rank < 6), ("middle opponent (7-14)", (rank >= 6) & (rank < 14)), ("weak opponent (15-20)", rank >= 14),
                       ("formation guessed right", right), ("formation guessed wrong", ~right)):
        out["splits"][name] = {"examples": int(keep.sum())}
        for q, v in per["guessed"].items():
            out["splits"][name][q] = {m: round(float(v[m][keep].mean()), 1) for m in (USUAL, GNN)}
        box = d["real"]["team_box"].ravel()
        out["splits"][name]["box entries miss"] = {m: round(float(np.abs(d["pred"]["guessed"][m]["team_box"].ravel() - box)[keep].mean()), 2) for m in (USUAL, GNN)}
    mean = np.mean([per["guessed"][q][GNN] for q in QUESTIONS], 0)
    order = np.argsort(-mean, kind="stable")
    tell = lambda i: {"match": score[rows[d["samples"][i]["row"]]["match_id"]], "opponent": names[d["samples"][i]["team"]], "average right": round(float(mean[i]), 1),
                      "box entries said / was": [round(float(d["pred"]["guessed"][GNN]["team_box"][i, 0]), 1), float(d["real"]["team_box"][i, 0])],
                      "formation said / was": [d["samples"][i]["formation"], d["samples"][i]["actual_formation"]]} | {q: round(float(per["guessed"][q][GNN][i]), 0) for q in QUESTIONS}
    out["most right"], out["most wrong"] = [tell(i) for i in order[:3]], [tell(i) for i in order[-3:]]
    if os.path.exists(f"{SEASON}/future.pkl"):
        out["2016/17"] = score_set(["future"], next_rows(), raw, [frozenset()])[1]
    with open(f"{RESULTS}/evaluation.json", "w") as f:
        json.dump(out, f, indent=1)
    for name, o in (("LA LIGA 2015/16, every match hidden once", out), ("2016/17", out.get("2016/17"))):
        if o:
            show_scores(name, o)
    for k in ("dashboard on its own terms", "splits", "most right", "most wrong"):
        print(f"\n{k}"); [print("  ", x if isinstance(out[k], list) else f"{x}: {out[k][x]}") for x in out[k]]


def show_scores(name, o):
    print(f"\n===== {name}: {o['examples']} examples, {o['matches']} matches =====")
    for mode in T.MODES:
        for q, v in o["questions"].items():
            print(f"{mode:8s} {q:20s} " + "  ".join(f"{m} {v[mode][m][0]:.1f}" for m in (*NAMES, "Dashboard now") if m in v[mode]) + f"  | perfect {v[mode]['perfect model']:.1f}"
                  + f" | GNN minus usual {v[mode]['minus usual'][GNN]}")
        for m, v in o["box entries"][mode].items():
            print(f"{mode:8s} box entries {m}: {v}")
        for a, v in o["gaps"][mode].items():
            print(f"{mode:8s} {a}: " + (str({n: round(x['average'], 2) for n, x in v.items()}) if a == "gain" else str(v["average"])))
    for q, v in o["calls"].items():
        for m in (SIMPLE, GNN):
            print(f"calls {q:20s} {m:24s} {v['guessed'][m]}")
    print("verdict", o["verdict"])


# ---------------------------------------------------------------- checks

def check():
    from evaluation.test_no_leakage import equal, vars_of
    from preprocessing.tactics_data import Graphs, History
    raw, hide = raw_season(), groups()[0]
    with open("./dashboard/data/dashboard_season27.json") as f:
        graphs = json.load(f)["graphs"]
    wrong = 0
    for g in graphs.values():
        got = dashboard_graph([r for r in raw if r["team"] == g["team_id"] and r["formation"] == g["formation"]])
        want = [{n["pos_id"] for n in g["nodes"] if n[k]} for k in ("is_critical", "is_threat")]
        wrong += [set(x) for x in got] != want
    print(f"rebuilt key positions and goal threats differ from the dashboard's for {wrong} of {len(graphs)} graphs")

    clean = T.data()
    rows = clean.history.rows
    bad = [dict(r, spells=[("999", m) for _, m in r["spells"]], **{k: r[k] * 0 + 7 for k in ("pos", "zone", "link", "touch")})
           if r["match_id"] in hide else r for r in rows]
    seen = []
    for source in (rows, bad):
        T._data = T.Data(History(source), Graphs(source))
        h = T.data().history
        t, full = world(hide)
        test = [h.season_sample(i, hide) for i, r in enumerate(rows) if r["match_id"] in hide]
        ev = fixtures(t, [dict(s, actual_formation=s["formation"]) for s in test])
        used = torch.cat([b[k].flatten() for b in (*full[1].values(), *ev[1].values()) for k in ("attack", "defend")]).unique()
        used = used[used >= 0]
        plain = without_model([dict(s, actual_formation=s["formation"]) for s in test], hide, "guessed")[0]
        seen.append((vars_of(t), full[1]["guessed"] | {f"c_{k}": v for k, v in full[1]["correct"].items()} | full[2], ev[1]["guessed"],
                     {n: getattr(t, n)[used] for n in ("x_pos", "x_zone", "link90", "edge", "touch", "minutes")},
                     {f"{n} {k}": torch.as_tensor(v) for n, p in plain.items() for k, v in p.items()}))
        assert not any(rows[t.g.row_of[s]]["match_id"] in hide for s in used.tolist())
        assert not any(rows[t.g.row_of[s]]["match_id"] in hide for s in T.danger_graphs(t, ALL, 0, ALL_END).tolist())
    T._data = clean
    assert all(equal(a, b) for a, b in zip(*seen)), "hidden matches changed something the models see"
    print(f"with the {len(hide)} hidden matches corrupted: averages, scaling, {len(full[0])} training examples and the inputs for all {len(test)} predictions are identical")


def shuffled():
    """Trained on shuffled results, the models must not beat the usual places."""
    h, hide = T.data().history, groups()[0]
    t, models = train(hide, "shuffled", seeds=(0,), shuffle=True)
    out = advice(t, models, [h.season_sample(i, hide) for i, r in enumerate(h.rows) if r["match_id"] in hide], hide)
    for q, (k, width, n) in QUESTIONS.items():
        print(q, {m: round(float(hits(out["pred"]["guessed"][m][k][:, :width], out["real"][k][:, :width], n).mean()), 1) for m in (USUAL, GNN)})
    print("box entries miss", {m: round(float(np.abs(out["pred"]["guessed"][m]["team_box"] - out["real"]["team_box"]).mean()), 2) for m in (USUAL, GNN)})


if __name__ == "__main__":
    globals()[sys.argv[1]](*sys.argv[2:])
