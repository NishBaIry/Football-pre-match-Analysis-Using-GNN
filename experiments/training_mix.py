"""
Does weighting training fixtures by the attacking team's level help?

Level as of each fixture: box-entry difference per match over strictly earlier matches, ranked within the
league (1-4 elite, 5-10 strong, the rest weaker). Weights make the training shares exactly 40/35/25 (user's
mix) or halfway to that from equal (milder). Tuning fixtures are never reweighted.

    ./venv/bin/python -m experiments.training_mix
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from models.model_tactics import LADDER, take
from preprocessing.tactics_data import OUTPUTS, ZI
from models.train_tactics import DEVICE, LEAGUES, MODES, compare, data, fixtures, run, tensors

LEVELS = ("elite", "strong", "weaker")
MIX = np.array([.40, .35, .25])
SEEDS = (0, 1, 2, 3, 4)
NETS = {"full GNN": "full GNN", "network, no messages": "no message passing"}


def levels(column):
    """0 elite, 1 strong, 2 weaker for every row, from matches strictly before its date. -1 = no earlier match."""
    h = data().history
    made = np.array([r["zone"][..., ZI[column]].sum() for r in h.rows], float)
    diff = {}
    for (league, team), mine in h.by_team.items():
        faced = h.by_opp[league, team]
        diff.setdefault(league, {})[team] = (h.day[mine], made[mine], h.day[faced], made[faced])
    out, cache = np.full(len(h.rows), -1), {}
    for i, r in enumerate(h.rows):
        key = r["league"], h.day[i]
        if key not in cache:
            score = {t: a[da < key[1]].mean() - b[db < key[1]].mean()
                     for t, (da, a, db, b) in diff[key[0]].items() if (da < key[1]).any() and (db < key[1]).any()}
            cache[key] = {t: n for n, t in enumerate(sorted(score, key=lambda t: (-score[t], t)))}
        rank = cache[key].get(r["team"])
        if rank is not None:
            out[i] = 0 if rank < 4 else 1 if rank < 10 else 2
    return out


def subset(r, keep):
    return {"rows": r["rows"][keep], "dev": {k: {m: r["dev"][k][m][:, keep] for m in MODES} for k in OUTPUTS},
            "base": {k: {m: r["base"][k][m][keep] for m in MODES} for k in OUTPUTS}}


@torch.no_grad()
def box_entries(r, mode="guessed"):
    """Seed-averaged predicted box entries, and the actual ones, per tuning fixture."""
    _, batches, y = fixtures(r["tensors"], "tune", LEAGUES)
    n = len(y["team_box"])
    pred = [torch.cat([m(r["tensors"], take(batches[mode], i))["team_box"][:, 0].exp()
                       for i in torch.arange(n, device=DEVICE).split(256)]).cpu().numpy() for m in r["models"]]
    return np.mean(pred, 0), y["team_box"][:, 0].cpu().numpy()


def bias(r, lev, n=4000):
    """Actual over predicted box entries by level, 95% interval from resampling whole matches. Above 1 = underestimated."""
    pred, real = box_entries(r)
    rows = data().history.rows
    _, match = np.unique([rows[i]["match_id"] for i in r["rows"]], return_inverse=True)
    m = match.max() + 1
    pick = np.random.default_rng(0).multinomial(m, np.full(m, 1 / m), n)
    out = {}
    for g, name in [(None, "all"), *enumerate(LEVELS)]:
        on = np.ones(len(pred), bool) if g is None else lev[r["rows"]] == g
        a, p = np.bincount(match, real * on, m), np.bincount(match, pred * on, m)
        lo, hi = np.percentile((pick @ a) / (pick @ p), [2.5, 97.5])
        out[name] = dict(fixtures=int(on.sum()), predicted=float(pred[on].mean()), actual=float(real[on].mean()),
                         ratio=float(a.sum() / p.sum()), low=float(lo), high=float(hi))
    return out


def main():
    lev, lev_xg = levels("box"), levels("xg")
    t = tensors(LEAGUES)
    train = np.array([s["row"] for s in fixtures(t, "train", LEAGUES)[0]])
    tune = np.array([s["row"] for s in fixtures(t, "tune", LEAGUES)[0]])
    assert (lev[train] >= 0).all() and (lev[tune] >= 0).all()
    share = np.bincount(lev[train], minlength=3) / len(train)
    factors = {"equal": np.ones(3), "40/35/25": MIX / share, "milder": (MIX / share + 1) / 2}
    out = {"train_share": share.tolist(), "tune_fixtures": np.bincount(lev[tune]).tolist(),
           "level_agreement_with_xg": float((lev[tune] == lev_xg[tune]).mean()),
           "factors": {k: v.tolist() for k, v in factors.items()},
           "effective_fixtures": {k: float(v[lev[train]].sum() ** 2 / (v[lev[train]] ** 2).sum()) for k, v in factors.items()},
           "gain": {}, "diff": {}, "seed_diff": {}, "bias": {}, "bias_xg_levels": {}}
    print(json.dumps({k: out[k] for k in list(out)[:5]}, indent=1))

    def report(name, new, old):
        out["diff"][name], out["seed_diff"][name] = {}, {}
        for g, where in [(None, "all"), *enumerate(LEVELS)]:
            keep = np.ones(len(tune), bool) if g is None else lev[old["rows"]] == g
            c = compare(subset(new, keep), subset(old, keep))
            out["diff"][name][where] = c
            for m in MODES:
                print(f"{name:42s}{where:7s}{m:8s}" + " ".join(
                    f"{c[k][m][0]:+5.2f}[{c[k][m][1]:+5.2f},{c[k][m][2]:+5.2f}]" + ("*" if c[k][m][1] * c[k][m][2] > 0 else " ")
                    for k in OUTPUTS))
        for k in OUTPUTS:
            out["seed_diff"][name][k] = {m: (np.array(new["gain"][k][m]["seeds"]) - old["gain"][k][m]["seeds"]).tolist() for m in MODES}

    print(f"{'':57s}" + " ".join(f"{k:20s}" for k in OUTPUTS))
    for net, cfg in NETS.items():
        res = {}
        for mix, f in factors.items():
            t0 = time.time()
            weight = None if mix == "equal" else np.where(lev >= 0, f[lev], 1.0)
            r = res[mix] = run(LADDER[cfg], SEEDS, fixture_weight=weight)
            tag = f"{net}: {mix}"
            out["gain"][tag] = r["gain"]
            out["bias"][tag], out["bias_xg_levels"][tag] = bias(r, lev), bias(r, lev_xg)
            print(f"{tag:42s} {time.time() - t0:.0f}s", {k: round(r["gain"][k]["guessed"]["all"], 2) for k in OUTPUTS}, flush=True)
        for mix in ("40/35/25", "milder"):
            report(f"{net}: {mix} - equal", res[mix], res["equal"])
        # Noise floor: the same equal-weight model with other seeds.
        report(f"{net}: other seeds - equal", run(LADDER[cfg], tuple(s + 5 for s in SEEDS)), res["equal"])
    r = run(LADDER["learned weights"])
    out["bias"]["learned weights: equal"], out["bias_xg_levels"]["learned weights: equal"] = bias(r, lev), bias(r, lev_xg)

    for kind in ("bias", "bias_xg_levels"):
        print("\n" + kind)
        for tag, b in out[kind].items():
            print(f"{tag:42s}" + "  ".join(f"{g} n={v['fixtures']} {v['predicted']:.1f}/{v['actual']:.1f} "
                                           f"x{v['ratio']:.3f}[{v['low']:.3f},{v['high']:.3f}]" for g, v in b.items()))
    path = Path(__file__).parent / "results" / "training_mix.json"
    path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
