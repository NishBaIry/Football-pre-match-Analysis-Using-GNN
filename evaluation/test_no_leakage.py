"""
Leakage test, on training and tuning weeks only (the test weeks are dropped on loading).
1. Inputs: deletes, then corrupts, every match on or after each fixture's date. Inputs must not change.
2. Training: corrupts everything from the first tuning day on. Averages, scaling and training data must not change.
3. Predictions: a trained model predicts fixtures again with everything from their date on corrupted.
Run from the project root:  ./venv/bin/python -m evaluation.test_no_leakage
"""

import copy
from datetime import date

import numpy as np
import torch

from models import train_tactics as T
from models.model_tactics import LADDER, Tensors
from preprocessing.tactics_data import OUTPUTS, TRAIN_END, TUNE_END, Graphs, History, Stats, labels, load, split_samples


def snapshot(rows, league, team, opp, day, home):
    h = History(rows)
    s = h.inputs(league, team, opp, day, home)
    if s is None:
        return None
    used = {}
    for side in ("attack", "defend"):
        part = [rows[i] for i in s[side]]
        assert all(h.day[i] < day for i in s[side]), "used a match that is not strictly earlier"
        g = Graphs(part)
        used[side] = ([(r["match_id"], r["team"]) for r in part], g.x_pos, g.x_zone, g.link, g.touch, g.formation)
    return s["formation"], used


def same(a, b):
    if a is None or b is None:
        return a is b
    ok = a[0] == b[0]
    for side in a[1]:
        for u, v in zip(a[1][side], b[1][side]):
            ok &= np.array_equal(u, v) if isinstance(u, np.ndarray) else u == v
    return ok


def corrupt(rows, days, start):
    """Garbage in every number and formation of matches dated start or later."""
    out = []
    for q, d in zip(rows, days):
        if d >= start:
            q = dict(q, spells=[("999", m) for _, m in q["spells"]], **{k: q[k] * 0 + 7 for k in ("pos", "zone", "link", "touch")})
        out.append(q)
    return out


def world(rows):
    """Everything the model sees, built from scratch from these rows."""
    g = Graphs(rows)
    return History(rows), Tensors(g, Stats(g, T.LEAGUES), "cpu")


def equal(a, b):
    return all(torch.equal(a[k], b[k]) for k in a)


def check_model(rows, n_days=6):
    T._data = T.Data(History(rows), Graphs(rows))
    days = T.data().history.day
    model = T.run(LADDER["full GNN"], seeds=(0,))["models"][0].cpu()
    clean_h, clean = world(rows)
    guess = lambda h, t, s: t.batch(s, [x["formation"] for x in s], [0] * len(s))

    late_h, late = world(corrupt(rows, days, TRAIN_END))
    assert equal(vars_of(clean), vars_of(late)), "averages or scaling use matches after the training period"
    a, b = split_samples(clean_h, "train"), split_samples(late_h, "train")
    assert equal(guess(clean_h, clean, a), guess(late_h, late, b)), "training inputs use later matches"
    assert all(np.array_equal(labels(clean_h.rows[x["row"]])[k], labels(late_h.rows[y["row"]])[k])
               for x, y in zip(a, b) for k in OUTPUTS), "training labels changed"

    samples = split_samples(clean_h, "tune")
    dates = np.unique([s["day"] for s in samples])
    count = 0
    for day in dates[np.linspace(0, len(dates) - 1, n_days).astype(int)]:
        rows_today = [s["row"] for s in samples if s["day"] == day]
        pred = []
        for start in (None, day, day - 14):                      # untouched, future corrupted, past corrupted
            h, t = (clean_h, clean) if start is None else world(corrupt(rows, days, start))
            with torch.no_grad():
                pred.append(model(t, guess(h, t, [h.inputs(rows[i]["league"], rows[i]["team"], rows[i]["opp"], day, rows[i]["home"]) for i in rows_today])))
        assert equal(pred[0], pred[1]), f"predictions changed when {date.fromordinal(int(day))} onwards was corrupted"
        assert not equal(pred[0], pred[2]), "test is blind: corrupting past matches did not change predictions"
        count += len(rows_today)
    print(f"PASS  averages, scaling and {len(a)} training fixtures identical with everything after training corrupted")
    print(f"PASS  {count} tuning fixtures on {n_days} dates: predictions bit-identical with their date onwards corrupted")


def vars_of(t):
    return {"pos_mu": t.pos_mu, "pos_sd": t.pos_sd, "fail": t.fail, "near": t.near,
            **{f"mean_{k}": v for k, v in t.mean.items()}, **{f"home_{k}": v for k, v in t.home_rate.items()}}


def main(n=150, seed=0):
    rows = [r for r in load() if date.fromisoformat(r["date"]).toordinal() < TUNE_END]
    full, rng = History(rows), np.random.default_rng(seed)
    usable = checked = 0
    for i in rng.choice(len(rows), n, replace=False):
        r, day = rows[i], full.day[i]
        args = (r["league"], r["team"], r["opp"], day, r["home"])
        base = snapshot(rows, *args)
        past = [q for q, d in zip(rows, full.day) if d < day]
        assert same(base, snapshot(past, *args)), f"inputs changed when the future was deleted: {r['match_id']}"
        future = []
        for q, d in zip(rows, full.day):
            if d >= day and q["league"] == r["league"]:
                q = copy.copy(q)
                q["pos"], q["zone"], q["link"] = q["pos"] * 0 + 999, q["zone"] * 0 + 999, q["link"] * 0 + 999
                q["spells"] = [("999", m) for _, m in q["spells"]]
            future.append(q)
        assert same(base, snapshot(future, *args)), f"inputs changed when the future was corrupted: {r['match_id']}"
        checked += 1
        usable += base is not None
    # Prove the test can fail: corrupting the most recent PAST match must change the inputs.
    s = next(s for s in (full.sample(i) for i in range(len(rows) - 1, 0, -1)) if s)
    bad = list(rows); q = copy.copy(bad[s["attack"][-1]]); q["pos"] = q["pos"] * 0 + 999; bad[s["attack"][-1]] = q
    a = (s["league"], s["team"], s["opp"], s["day"], s["home"])
    assert not same(snapshot(rows, *a), snapshot(bad, *a)), "test is blind: it missed a changed input"
    print(f"PASS  {checked} fixtures ({usable} with enough history): inputs identical with the future deleted or corrupted")
    check_model(rows)


if __name__ == "__main__":
    main()
