"""
Does grouping teams by playing style (k-means) improve the pre-match model?

Style = what a team did in its last 10 strictly earlier matches. Scaling and centres are fitted on training-period
fixtures only; each fixture's team is then assigned as of that fixture's date. Tuning weeks only.
Control: every team gets the group history of another random team, so group sizes are the same but meaningless.

Run from the project root:  ./venv/bin/python -m experiments.team_styles
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

HERE = Path(__file__).resolve().parent

from models import train_tactics as T                                              # noqa: E402
from preprocessing.build_match_graphs import DATA_ROOT, PI, ZI                       # noqa: E402
from models.model_tactics import LADDER, deviance, take                       # noqa: E402
from preprocessing.tactics_data import MIN_HISTORY, OUTPUTS, TRAIN_END, split_samples  # noqa: E402
from models.train_tactics import MODES, compare, data, run                    # noqa: E402

KS, SIDES, SEEDS = (3, 4, 6), ("attacking team", "defending team"), (0, 1, 2, 3, 4)
DRAWS = {"learned weights": 8, "no message passing": 2}                         # random-group controls per setting
TRIES = len(KS) * len(SIDES)
WIDEN = norm.ppf(1 - .05 / TRIES / 2) / norm.ppf(.975)                 # Bonferroni for the settings tried per model
COMPETITION = {"PL": 2, "LaLiga": 11, "SerieA": 12, "Ligue1": 7}
FEATURES = ["passes per 90", "completion", "pass length", "forward share", "box entries for", "box entries against",
            "pressure applied", "applied high share", "applied deep share", "back-three share"]


# ---------------------------------------------------------------- styles as of a date

def totals(row):
    """Sums of one team-match, so that several matches can be added up."""
    p, z = row["pos"].sum((0, 1)), row["zone"].sum(0)
    press = z[:, ZI["pressured"]].reshape(4, 3).sum(1)                 # by quarter of the pitch, own goal first
    minutes = sum(m for _, m in row["spells"])
    back3 = sum(m for f, m in row["spells"] if f[0] in "35")           # back five = back three with wing-backs
    return np.array([p[PI["passes"]], p[PI["completed"]], p[PI["length"]], p[PI["forward"]], z[:, ZI["box"]].sum(),
                     press.sum(), press[0], press[3], minutes, back3], float)


class Styles:
    def __init__(self):
        self.h = data().history
        self.tot = np.stack([totals(r) for r in self.h.rows])
        self.teams = sorted(self.h.by_team)
        self.cache = {}

    def vector(self, team, day):
        """Style of (league, team) from its last 10 matches before `day`; None with fewer than 3."""
        if (team, day) not in self.cache:
            own, against = self.h.before(self.h.by_team[team], day), self.h.before(self.h.by_opp[team], day)
            v = None
            if min(len(own), len(against)) >= MIN_HISTORY:
                a, b = self.tot[own].sum(0), self.tot[against].sum(0)
                v = np.array([a[0] / a[8] * 90, a[1] / a[0], a[2] / a[0], a[3] / a[0], a[4] / a[8] * 90, b[4] / b[8] * 90,
                              b[5] / b[8] * 90, b[6] / b[5], b[7] / b[5], a[9] / a[8]])
            self.cache[team, day] = v
        return self.cache[team, day]

    def fit(self):
        rows = [s["row"] for s in split_samples(self.h, "train")]
        assert max(self.h.day[rows]) < TRAIN_END
        self.train_teams = [(self.h.rows[i]["league"], self.h.rows[i]["team"]) for i in rows]
        x = np.stack([self.vector(t, self.h.day[i]) for t, i in zip(self.train_teams, rows)])
        self.mu, self.sd = x.mean(0), x.std(0)
        self.x = (x - self.mu) / self.sd
        self.centres = {}
        for k in KS:
            c = KMeans(k, n_init=20, random_state=0).fit(self.x).cluster_centers_
            self.centres[k] = c[np.argsort(-c[:, 0])]                  # group 0 passes the most
        return self

    def assign(self, k, team, day):
        v = self.vector(team, day)
        return -1 if v is None else int(((self.centres[k] - (v - self.mu) / self.sd) ** 2).sum(1).argmin())

    def groups(self, k, side, swap=None):
        """One id per history row. `swap` maps each team to the team whose group it borrows."""
        key = "team" if side == "attacking team" else "opp"
        out = []
        for r, d in zip(self.h.rows, self.h.day):
            t = (r["league"], r[key])
            out.append(self.assign(k, swap[t] if swap else t, d))
        return np.array(out)

    def shuffled(self, seed):
        return dict(zip(self.teams, [self.teams[i] for i in np.random.default_rng(1000 + seed).permutation(len(self.teams))]))


def names():
    out = {}
    for lg, c in COMPETITION.items():
        for m in json.loads(Path(DATA_ROOT, "matches", str(c), "27.json").read_text()):
            out[lg, m["home_team"]["home_team_id"]] = m["home_team"]["home_team_name"]
    return out


def describe(st):
    """Stability of the groups, their style and their typical teams."""
    name, out = names(), {}
    teams = [t for t in st.teams if st.vector(t, TRAIN_END) is not None]
    now = (np.stack([st.vector(t, TRAIN_END) for t in teams]) - st.mu) / st.sd
    owner = np.array([st.teams.index(t) for t in st.train_teams])
    for k in KS:
        ari = {}
        for label, n_init in (("one start", 1), ("best of 20 starts", 20)):
            runs = [KMeans(k, n_init=n_init, random_state=s).fit_predict(st.x) for s in range(1, 11)]
            v = [adjusted_rand_score(a, b) for i, a in enumerate(runs) for b in runs[:i]]
            ari[label] = {"mean": float(np.mean(v)), "min": float(np.min(v))}
        full = ((st.x[:, None] - st.centres[k]) ** 2).sum(-1).argmin(1)
        v = []
        for s in range(20):                                            # refit after resampling whole teams
            pick = np.random.default_rng(s).integers(len(st.teams), size=len(st.teams))
            sub = np.concatenate([np.flatnonzero(owner == j) for j in pick])
            v.append(adjusted_rand_score(full, KMeans(k, n_init=10, random_state=0).fit(st.x[sub]).predict(st.x)))
        ari["other teams resampled"] = {"mean": float(np.mean(v)), "min": float(np.min(v))}
        same = [np.bincount(full[owner == j]).max() / (owner == j).sum() for j in np.unique(owner)]
        g, dist = np.array([st.assign(k, t, TRAIN_END) for t in teams]), ((now[:, None] - st.centres[k]) ** 2).sum(-1)
        groups = []
        for j in range(k):
            who = np.flatnonzero(g == j)
            who = who[dist[who, j].argsort()]
            groups.append({"teams": len(who), "fixture share": float((full == j).mean()),
                           "leagues": {lg: int(sum(teams[i][0] == lg for i in who)) for lg in COMPETITION},
                           "closest to centre": [name[teams[i]] for i in who[:6]], "all": [name[teams[i]] for i in who],
                           "centre": dict(zip(FEATURES, (st.centres[k][j] * st.sd + st.mu).round(3).tolist())),
                           "centre in sd": dict(zip(FEATURES, st.centres[k][j].round(2).tolist()))})
        out[k] = {"adjusted rand index": ari, "silhouette": float(silhouette_score(st.x, full)),
                  "fixtures in a team's usual group": float(np.mean(same)), "groups": groups}
    return out


# ---------------------------------------------------------------- comparisons

def pooled(runs):
    """Average the per-fixture deviances of several runs (compare() averages over the first axis)."""
    dev = {o: {m: np.concatenate([r["dev"][o][m] for r in runs]) for m in MODES} for o in OUTPUTS}
    return {"dev": dev, "base": runs[0]["base"], "rows": runs[0]["rows"]}


def table(a, b):
    """compare(), plus the same range widened for the number of settings tried."""
    out = {}
    for o, by in compare(a, b).items():
        out[o] = {m: {"diff": d, "low": lo, "high": hi, "low_adj": d - (d - lo) * WIDEN, "high_adj": d + (hi - d) * WIDEN}
                  for m, (d, lo, hi) in by.items()}
    return out


def gains(r):
    return {o: {m: float(100 * (1 - r["dev"][o][m].mean(0).sum() / r["base"][o][m].sum())) for m in MODES} for o in OUTPUTS}


def verdict(vs_none, *controls):
    """Better = above zero after widening, against no groups and every control. Worse = below zero, plain 95%."""
    cells = [(o, m) for o in OUTPUTS for m in MODES]
    better = [f"{o} ({m})" for o, m in cells if vs_none[o][m]["low_adj"] > 0 and all(c[o][m]["low_adj"] > 0 for c in controls)]
    worse = [f"{o} ({m})" for o, m in cells if vs_none[o][m]["high"] < 0]
    return {"better": better, "worse": worse, "keep": bool(better) and not worse}


def judge(plain, real, fake, single=None):
    a, b = table(real, plain), table(real, pooled(fake))
    controls = [b] + ([table(real, single)] if single else [])
    chance = [gains(f) for f in fake]
    g = gains(real)
    return {"gain": g, "minus no groups": a, "minus random groups": b, **verdict(a, *controls),
            **({"minus one shared group": controls[1]} if single else {}),
            "random draws at least as good": {o: {m: float(np.mean([c[o][m] >= g[o][m] for c in chance])) for m in MODES} for o in OUTPUTS}}


def show(title, r):
    print(f"\n{title}   better: {r['better'] or '-'}   worse: {r['worse'] or '-'}")
    for what in ("minus no groups", "minus random groups", "minus one shared group"):
        if what not in r:
            continue
        print(f"  {what:24s}" + "  ".join(f"{o} {r[what][o]['guessed']['diff']:+.2f} [{r[what][o]['guessed']['low']:+.2f},{r[what][o]['guessed']['high']:+.2f}]" for o in OUTPUTS), flush=True)


# ---------------------------------------------------------------- second form: one factor per group AND per cell

@torch.no_grad()
def predict(res, batches, n):
    parts = [res["models"][0](res["tensors"], take(batches, i)) for i in torch.arange(n, device=T.DEVICE).split(256)]
    return {o: torch.cat([p[o] for p in parts]) for o in OUTPUTS}


def by_cell(plain, group, k, strength=50.):
    """
    The harness only lets a group scale an output as a whole. Here each group also gets its own factor for every
    zone, role or link: actual / predicted count over training fixtures, pulled towards 1 by `strength` counts.
    link_fail is left out (it is a rate, not a count).
    """
    t = plain["tensors"]
    sets = {s: T.fixtures(t, s, T.LEAGUES) for s in ("train", "tune")}
    gid = {s: torch.as_tensor(group[[x["row"] for x in sets[s][0]]], device=T.DEVICE) for s in sets}
    dev = {o: {} for o in OUTPUTS}
    for m in MODES:
        pred = {s: predict(plain, sets[s][1][m], len(sets[s][0])) for s in sets}
        for o in OUTPUTS:
            p, y = pred["tune"][o].clone(), sets["tune"][2]
            if o != "link_fail":
                for j in range(k):
                    tr, te = gid["train"] == j, gid["tune"] == j
                    f = (sets["train"][2][o][tr].sum(0) + strength) / (pred["train"][o][tr].exp().sum(0) + strength)
                    p[te] = p[te] + f.log()
            dev[o][m] = deviance(o, p, y).cpu().numpy()[None]
    return {"dev": dev, "base": plain["base"], "rows": plain["rows"]}


def main():
    t0 = time.time()
    st = Styles().fit()
    out = {"features": FEATURES, "settings tried per model": TRIES, "range widening": WIDEN, "seeds": SEEDS,
           "random draws": DRAWS, "clusters": describe(st), "models": {}, "by cell": {}}
    for k, d in out["clusters"].items():
        print(f"\nk={k}  silhouette {d['silhouette']:.2f}  stability", {a: (round(b['mean'], 2), round(b['min'], 2)) for a, b in d["adjusted rand index"].items()},
              f"usual group {d['fixtures in a team\'s usual group']:.2f}")
        for g in d["groups"]:
            print("  ", g["teams"], g["leagues"], ", ".join(g["closest to centre"]), g["centre in sd"])
    ids = {(k, side): st.groups(k, side) for k in KS for side in SIDES}
    fakes = {(k, side, s): st.groups(k, side, st.shuffled(s)) for k in KS for side in SIDES for s in range(max(DRAWS.values()))}
    print(f"\ngroups ready, {time.time() - t0:.0f}s", flush=True)

    path = HERE / "results" / "team_styles.json"
    path.parent.mkdir(exist_ok=True)
    save = lambda: path.write_text(json.dumps(out, indent=1))
    plain = {}
    for name, draws in DRAWS.items():
        cfg = LADDER[name]
        plain[name] = run(cfg, SEEDS)
        # Any group label also gives the model a free overall level. One group for everybody isolates that part.
        single = run(replace(cfg, n_groups=1), SEEDS, group=np.zeros(len(st.h.rows), int))
        res = out["models"][name] = {"no groups": gains(plain[name]), "one shared group minus no groups": table(single, plain[name])}
        print(f"\n===== {name}, no groups:", {o: round(v["guessed"], 2) for o, v in res["no groups"].items()})
        for k in KS:
            for side in SIDES:
                c = replace(cfg, n_groups=k)
                real = run(c, SEEDS, group=ids[k, side])
                fake = [run(c, SEEDS, group=fakes[k, side, s]) for s in range(draws)]
                r = res[f"k={k}, {side}"] = judge(plain[name], real, fake, single)
                r["learned factors"] = real["models"][0].history.level.exp().cpu().detach().numpy().round(3).tolist()
                show(f"{name}, k={k}, {side}  ({time.time() - t0:.0f}s)", r)
                save()

    lw = plain["learned weights"]
    one = by_cell(lw, np.zeros(len(st.h.rows), int), 1)                # same recalibration with a single group
    out["by cell"]["one group minus none"] = table(one, lw)
    for k in KS:
        for side in SIDES:
            r = judge(one, by_cell(lw, ids[k, side], k), [by_cell(lw, fakes[k, side, s], k) for s in range(DRAWS["learned weights"])])
            out["by cell"][f"k={k}, {side}"] = r
            show(f"factor per cell, k={k}, {side}", r)
    save()
    print(f"\nsaved {path}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
