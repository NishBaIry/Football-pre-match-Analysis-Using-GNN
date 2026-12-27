"""
Does telling the model which league a team plays in help? Tuning weeks only; the test weeks are never used.

  main     train before 15 Feb 2016, evaluate 15 Feb to 24 Mar (the usual tuning weeks)
  earlier  train before 1 Jan 2016, evaluate 1 Jan to 14 Feb: the same comparison on a second window
  unseen   train on three leagues, evaluate on the fourth with its label unknown

Every number is label minus no label, in % points of deviance improvement, with a 95% range from
resampling whole matches. "Clear" means that range excludes zero.

Run from the project root:  ./venv/bin/python -m experiments.league_label
"""

import json
import sys
import time
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

from preprocessing import tactics_data
from models import train_tactics as tt
from models.model_tactics import LADDER
from preprocessing.tactics_data import OUTPUTS

SEEDS = (0, 1, 2, 3, 4)
MODELS = ("learned weights", "no message passing")   # full GNN results in the JSON are from an earlier version of this list
EARLY = date(2016, 1, 1).toordinal()


def use_window(start, end):
    """Move the train/tune boundary at run time. Averages, scaling and training all stop at `start`."""
    assert end <= date(2016, 3, 25).toordinal(), "would reach the test weeks"
    for module in (tactics_data, tt):
        module.TRAIN_END, module.TUNE_END = start, end
    tactics_data.Stats.__init__.__defaults__ = (start,)
    for cache in (tt._tensors, tt._fits, tt._sets):
        cache.clear()


def subset(r, keep):
    cut = lambda d: {k: {m: v[..., keep] for m, v in d[k].items()} for k in OUTPUTS}
    return {"rows": r["rows"][keep], "dev": cut(r["dev"]), "base": cut(r["base"])}


def pool(parts):
    join = lambda n: {k: {m: np.concatenate([p[n][k][m] for p in parts], -1) for m in tt.MODES} for k in OUTPUTS}
    return {"rows": np.concatenate([p["rows"] for p in parts]), "dev": join("dev"), "base": join("base")}


def summary(label, plain):
    diff = tt.compare(label, plain)
    out = {}
    for k in OUTPUTS:
        out[k] = {}
        for m in tt.MODES:
            b = label["base"][k][m].sum()
            seeds = 100 * (plain["dev"][k][m].sum(-1) - label["dev"][k][m].sum(-1)) / b
            d, lo, hi = map(float, diff[k][m])
            out[k][m] = {"plain": float(100 * (1 - plain["dev"][k][m].sum(-1).mean() / b)),
                         "label": float(100 * (1 - label["dev"][k][m].sum(-1).mean() / b)),
                         "diff": d, "low": lo, "high": hi, "seeds": seeds.tolist(),
                         "clear": "better" if lo > 0 else "worse" if hi < 0 else ""}
    return out


def show(title, s):
    print(f"\n{title}")
    for k in OUTPUTS:
        print(f"  {k:11s}" + "".join(
            f"  {m}: {v['plain']:6.2f} -> {v['label']:6.2f}  {v['diff']:+.2f} [{v['low']:+.2f}, {v['high']:+.2f}] {v['clear']:6s}"
            for m, v in s[k].items()), flush=True)


def pair(name, group, **kw):
    cfg = LADDER[name]
    plain = tt.run(cfg, SEEDS, **kw)
    return tt.run(replace(cfg, n_groups=len(tt.LEAGUES)), SEEDS, group=group, **kw), plain


def main():
    t0 = time.time()
    league = np.array([r["league"] for r in tt.data().history.rows])
    ids = np.array([tt.LEAGUES.index(g) for g in league])
    path = HERE / "results" / "league_label.json"
    path.parent.mkdir(exist_ok=True)
    res = json.loads(path.read_text()) if path.exists() else {}      # keeps the full GNN results
    save = lambda: path.write_text(json.dumps(res, indent=1))
    res |= {"leagues": tt.LEAGUES, "seeds": SEEDS, "unit": "label minus no label, % points of deviance improvement"}
    first = tt.TRAIN_END, tt.TUNE_END

    for window, bounds in (("main", first), ("earlier", (EARLY, first[0]))):
        use_window(*bounds)
        for name in MODELS:
            a, b = pair(name, ids)
            days = tt.data().history.day[a["rows"]]
            assert bounds[0] <= days.min() and days.max() < bounds[1] and a["tensors"] is b["tensors"]
            part = res.setdefault(window, {"evaluated": len(a["rows"])})
            part["trained_on"] = len(tt.fixtures(a["tensors"], "train", tt.LEAGUES)[0])
            part[name] = summary(a, b)
            part[name + ", by league"] = {
                g: summary(subset(a, league[a["rows"]] == g), subset(b, league[a["rows"]] == g)) for g in tt.LEAGUES}
            part["level"] = {g: dict(zip(OUTPUTS, a["models"][0].history.level[i].tolist())) for i, g in enumerate(tt.LEAGUES)}
            save()
            show(f"{window}, {name}: trained on {part['trained_on']}, evaluated on {part['evaluated']}", part[name])

    use_window(*first)
    res["unseen"] = {}
    for name in MODELS:
        runs = {}
        for g in tt.LEAGUES:
            hidden = np.where(league == g, -1, ids)
            runs[g] = pair(name, hidden, train_leagues=tuple(x for x in tt.LEAGUES if x != g), eval_leagues=(g,))
        part = res["unseen"][name] = {g: summary(*r) for g, r in runs.items()}
        part["pooled"] = summary(pool([r[0] for r in runs.values()]), pool([r[1] for r in runs.values()]))
        save()
        for g, s in part.items():
            show(f"unseen {g}, {name}", s)

    print(f"\n{time.time() - t0:.0f}s, saved {path}")


if __name__ == "__main__":
    main()
