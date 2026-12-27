"""
Pre-match samples: for one fixture, which earlier graphs may be used, and the labels.

The single rule that prevents leakage lives in `History.before`: a match can only be
used if its date is strictly earlier than the fixture's. Labels are read separately,
by `labels`, and never reach the inputs. evaluation/test_no_leakage.py checks both.
"""

import pickle
from collections import defaultdict
from datetime import date

import numpy as np

from preprocessing.build_match_graphs import LI, OUT_PATH, P, PI, Z, ZI

LAST_N = 10              # earlier matches per side
MIN_HISTORY = 3          # fixtures with fewer are left out
FULL = 95.0              # typical minutes including stoppage time
NODE_F = 19
OWN_HALF = np.arange(Z) < 6

# Same back line and same number of forwards count as "similar" formations.
def family(f: str) -> str:
    return f"{f[0]}-{min(int(f[-1]), 3)}" if f[0] in "45" else f"3-{min(int(f[-1]), 3)}"


def load(path=OUT_PATH):
    with open(path, "rb") as f:
        return pickle.load(f)


def _ratio(a, b, prior, k=5.0):
    return (a + k * prior) / (b + k)


class Graphs:
    """Every spell of every team-match, flattened into arrays."""

    def __init__(self, rows):
        self.rows = rows
        idx = [(r, k) for r, row in enumerate(rows) for k in range(len(row["spells"]))]
        self.row_of = np.array([r for r, _ in idx])
        self.spells_of = defaultdict(list)
        for s, (r, _) in enumerate(idx):
            self.spells_of[r].append(s)
        self.formation = [rows[r]["spells"][k][0] for r, k in idx]
        self.minutes = np.array([rows[r]["spells"][k][1] for r, k in idx], np.float32)
        self.pos = np.stack([rows[r]["pos"][k] for r, k in idx])
        self.zone = np.stack([rows[r]["zone"][k] for r, k in idx])
        self.link = np.stack([rows[r]["link"][k] for r, k in idx])
        self.touch = np.stack([rows[r]["touch"][k] for r, k in idx])
        self._features()

    def _features(self):
        p, z = self.pos, self.zone
        g = lambda n: p[..., PI[n]]
        mins = np.maximum(g("minutes"), 1.0)
        per90 = lambda n: g(n) * 90 / mins
        t = np.maximum(g("touches"), 1.0)
        mx, my = g("x") / t, g("y") / t
        sx = np.sqrt(np.maximum(g("x2") / t - mx ** 2, 0)); sy = np.sqrt(np.maximum(g("y2") / t - my ** 2, 0))
        self.mask = g("minutes") >= 10
        feats = [np.log1p(per90(n)) for n in ("passes", "received", "carries", "touches", "pressured", "lost", "box", "shots", "xg")]
        feats += [_ratio(g("completed"), g("passes"), .78), _ratio(g("press_completed"), g("press_passes"), .68),
                  _ratio(g("length"), g("passes"), 20.) / 50, _ratio(g("forward"), g("passes"), .4),
                  mx / 120, my / 80, sx / 40, sy / 30, g("minutes") / FULL, np.log1p(p[..., PI["press_passes"]])]
        self.x_pos = np.stack(feats, -1) * self.mask[..., None]
        m = self.minutes[:, None]
        zf = [np.log1p(z[..., ZI[n]] * 90 / m) for n in ("touches", "pressured", "lost", "box", "shots", "xg")]
        self.x_zone = np.stack(zf, -1)
        # columns that reveal danger directly; hidden from the danger head
        self.danger_cols_pos, self.danger_cols_zone = [6, 7, 8], [3, 4, 5]
        self.link90 = self.link[..., LI["attempts"]] * (90 / self.minutes)[:, None, None]


def labels(row):
    """What actually happened in a team-match. Used as training targets only."""
    z, p, l = row["zone"].sum(0), row["pos"].sum(0), row["link"].sum(0)
    return {
        "zone_press": z[:, ZI["pressured"]], "zone_lost": z[:, ZI["lost"]], "zone_box": z[:, ZI["box"]],
        "pos_press": p[:, PI["pressured"]], "pos_box": p[:, PI["box"]], "team_box": z[:, ZI["box"]].sum(keepdims=True),
        "link_n": l[..., LI["attempts"]], "link_fail": l[..., LI["failed"]],
    }


def spell_counts(g: Graphs):
    """The same quantities per past graph, for the weighted averages."""
    z, p = g.zone, g.pos
    return {
        "zone_press": z[..., ZI["pressured"]], "zone_lost": z[..., ZI["lost"]], "zone_box": z[..., ZI["box"]],
        "pos_press": p[..., PI["pressured"]], "pos_box": p[..., PI["box"]],
        "team_box": z[..., ZI["box"]].sum(-1, keepdims=True),
        "link_n": g.link[..., LI["attempts"]], "link_fail": g.link[..., LI["failed"]],
    }


class History:
    def __init__(self, rows):
        self.rows = rows
        self.day = np.array([date.fromisoformat(r["date"]).toordinal() for r in rows])
        self.by_team, self.by_opp = defaultdict(list), defaultdict(list)
        for i, r in enumerate(rows):
            self.by_team[r["league"], r["team"]].append(i)
            self.by_opp[r["league"], r["opp"]].append(i)

    def before(self, pool, day):
        return sorted((i for i in pool if self.day[i] < day), key=lambda i: self.day[i])[-LAST_N:]

    def expected_formation(self, past):
        """Most used formation recently: minutes played, fading 15% per match."""
        score = defaultdict(float)
        for age, i in enumerate(reversed(past)):
            for f, m in self.rows[i]["spells"]:
                score[f] += m * 0.85 ** age
        return max(score, key=score.get)

    def inputs(self, league, team, opp, day, home):
        """Everything known before the fixture. Takes no fixture row, so it cannot peek."""
        attack = self.before(self.by_team[league, team], day)
        defend = self.before(self.by_opp[league, opp], day)   # what teams did against this opponent
        if len(attack) < MIN_HISTORY or len(defend) < MIN_HISTORY:
            return None
        return {"league": league, "team": team, "opp": opp, "day": int(day), "home": home,
                "attack": attack, "defend": defend, "formation": self.expected_formation(attack)}

    def season_inputs(self, league, team, opp, home, hide=frozenset()):
        """The dashboard's view: ALL of both teams' matches of the season, except the match ids in `hide`."""
        keep = lambda pool: [i for i in pool if self.rows[i]["match_id"] not in hide]
        attack, defend = keep(self.by_team[league, team]), keep(self.by_opp[league, opp])
        used = defaultdict(float)
        for i in attack:
            for f, m in self.rows[i]["spells"]:
                used[f] += m
        return {"league": league, "team": team, "opp": opp, "day": 0, "home": home,
                "attack": attack, "defend": defend, "formation": max(used, key=used.get)}

    def season_sample(self, i, hide=frozenset()):
        """season_inputs for a played match, which is always left out of its own inputs."""
        r = self.rows[i]
        s = self.season_inputs(r["league"], r["team"], r["opp"], r["home"], hide | {r["match_id"]})
        return s | {"row": i, "actual_formation": max(r["spells"], key=lambda q: q[1])[0]}

    def sample(self, i):
        r = self.rows[i]
        s = self.inputs(r["league"], r["team"], r["opp"], self.day[i], r["home"])
        if s:
            s["row"] = i
            s["actual_formation"] = max(r["spells"], key=lambda q: q[1])[0]
        return s


# ---------------------------------------------------------------- date split

TRAIN_END, TUNE_END = date(2016, 2, 15).toordinal(), date(2016, 3, 25).toordinal()


def split_samples(history, split, leagues=None, final=False):
    """
    Fixtures of one period: "train" (< 15 Feb 2016), "tune" (< 25 Mar 2016), "test",
    or any (first day, day after the last) pair of ordinals.
    """
    lo, hi = {"train": (0, TRAIN_END), "tune": (TRAIN_END, TUNE_END), "test": (TUNE_END, 10 ** 9)}.get(split, split)
    if hi > TUNE_END and not final:
        raise PermissionError("The test weeks are run once, at the very end. Pass final=True if this is that run.")
    keep = [i for i in range(len(history.rows)) if lo <= history.day[i] < hi
            and (leagues is None or history.rows[i]["league"] in leagues)]
    return [s for s in map(history.sample, keep) if s]


# ---------------------------------------------------------------- averages and scaling

OUTPUTS = ["zone_press", "zone_lost", "zone_box", "pos_press", "pos_box", "team_box", "link_n", "link_fail"]


class Stats:
    """
    Averages and scaling, fitted on the training period of the given leagues only.
    mean[k][f] is the average team in formation f over FULL minutes; the last row is the
    overall average, used for formations never seen in training.
    """

    def __init__(self, g: Graphs, leagues, before=TRAIN_END, hide=frozenset()):
        day = np.array([date.fromisoformat(g.rows[r]["date"]).toordinal() for r in g.row_of])
        keep = np.array([g.rows[r]["league"] in leagues and g.rows[r]["match_id"] not in hide for r in g.row_of]) & (day < before)
        self.hide = hide                          # match ids no model may learn from
        self.leagues, self.last_day = tuple(leagues), int(day[keep].max())
        form, mins = np.array(g.formation), g.minutes
        home = np.array([g.rows[r]["home"] for r in g.row_of])
        self.formations = sorted(set(form[keep]))
        self.mean, self.home = {}, {}
        counts = spell_counts(g)
        for k, v in counts.items():
            avg = v[keep].sum(0) / mins[keep].sum() * FULL
            rows = [(v[keep & (form == f)].sum(0) + avg * 8) / (mins[keep & (form == f)].sum() / FULL + 8)
                    for f in self.formations]
            self.mean[k] = (np.stack(rows + [avg]) + 1e-3).astype(np.float32)
            rate = [v[keep & (home == h)].sum() / mins[keep & (home == h)].sum() for h in (0, 1)]
            self.home[k] = np.array(rate, np.float32) / (v[keep].sum() / mins[keep].sum())
        n, bad = counts["link_n"][keep].sum(0), counts["link_fail"][keep].sum(0)
        self.fail = ((bad + 20 * bad.sum() / n.sum()) / (n + 20)).astype(np.float32)
        t = np.maximum(g.pos[keep][..., PI["touches"]].sum(0), 1)
        self.spot = np.stack([g.pos[keep][..., PI["x"]].sum(0) / t, g.pos[keep][..., PI["y"]].sum(0) / t], -1)
        self.seen = g.pos[keep][..., PI["touches"]].sum(0) > 200
        xp = g.x_pos[keep][g.mask[keep]]
        self.pos_mu, self.pos_sd = xp.mean(0), xp.std(0) + 1e-4
        xz = g.x_zone[keep].reshape(-1, g.x_zone.shape[-1])
        self.zone_mu, self.zone_sd = xz.mean(0), xz.std(0) + 1e-4

    def formation_id(self, f):
        return self.formations.index(f) if f in self.formations else len(self.formations)
