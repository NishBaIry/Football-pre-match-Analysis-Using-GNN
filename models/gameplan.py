"""
Live pre-match prediction for the Game Plan tab: pick two teams, formations and the venue.

    plan = GamePlan()                                             # loads graphs and the GNN once
    plan.side(team=217, formation="433", opp=214, home=True)      # Barcelona's attack against Espanyol

Every prediction starts from both teams' whole 2015/16 season: what `team` does with the ball and
what `opp` allows. The GNN then corrects that. How good it is: evaluation/evaluate_tactics.py and experiments/other_models.py.
"""

import os
import sys
import threading


import numpy as np
import torch

from evaluation import evaluate_tactics as E
from models import train_tactics as T
from models.model_tactics import Config, TacticsModel, Tensors
from models.next_season import mean_prediction
from preprocessing.tactics_data import Stats

LEAGUE = "LaLiga"
OUTPUTS = ("team_box", "zone_box", "pos_box")
SHOWN = range(6, 12)               # the attacking half; box entries from further back are too rare to compare
CLEARLY = .15                      # the margin used in the tests for "more" and "less than usual"
PLAYERS = 2


def load_gnn():
    """One network per training seed; their predictions are averaged."""
    saved = torch.load(E.SAVED.format("tactics", "pt"), map_location=T.DEVICE, weights_only=True)
    nets = []
    for state in saved["states"]:
        net = TacticsModel(Config(**saved["cfg"])).to(T.DEVICE)
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets


class GamePlan:
    def __init__(self):
        d = T.data()
        self.history = d.history
        self.tensors = Tensors(d.graphs, Stats(d.graphs, tuple(sorted(E.ALL)), before=E.ALL_END), T.DEVICE)
        self.gnn = load_gnn()
        self.lock = threading.Lock()
        self.usual = self._usual()

    def inputs(self, team, formation, opp, home):
        return self.history.season_inputs(LEAGUE, team, opp, int(home)) | {"formation": formation, "actual_formation": formation, "row": 0}

    def _usual(self):
        """{formation: what an average La Liga side does}, per zone overall and per position in that formation."""
        rows = self.history.rows
        one = next(i for i, r in enumerate(rows) if r["league"] == LEAGUE)
        forms = sorted({f for r in rows if r["league"] == LEAGUE for f, _ in r["spells"]})
        u = E.without_model([{"formation": f, "attack": [one], "defend": [one]} for f in forms], frozenset(), "guessed")[0][E.USUAL]
        return {f: {k: u[k][i] for k in OUTPUTS} for i, f in enumerate(forms)}

    def rates(self, sample):
        batch = E.fixtures(self.tensors, [sample])[1]["guessed"]
        with torch.no_grad():
            p = mean_prediction(self.gnn, self.tensors, batch)
        return {k: p[k][0].cpu().numpy() for k in OUTPUTS}

    def side(self, team, formation, opp, home, positions=None):
        """`team` attacking `opp`. positions: StatsBomb ids in this formation (the players that can be named)."""
        s = self.inputs(team, formation, opp, home)
        with self.lock:
            p, u = self.rates(s), self.usual[formation]
        zones = []
        for z in SHOWN:
            x, y, now, typical = z // 3, z % 3, float(p["zone_box"][z]), float(u["zone_box"][z])
            word = "more" if now >= typical * (1 + CLEARLY) else "less" if now <= typical * (1 - CLEARLY) else "usual"
            zones.append({"x0": x * 30, "x1": x * 30 + 30, "y0": round(y * 80 / 3, 2), "y1": round((y + 1) * 80 / 3, 2),
                          "expected": round(now, 1), "usual": round(typical, 1), "times": round(now / typical, 2), "word": word})
        ids = np.array(positions or range(1, 26))
        best = ids[np.argsort(-p["pos_box"][ids - 1], kind="stable")[:PLAYERS]]
        return {"box_entries": round(float(p["team_box"][0]), 1), "usual": round(float(u["team_box"][0]), 1), "zones": zones,
                "players": [{"pos_id": int(i), "expected": round(float(p["pos_box"][i - 1]), 1), "usual": round(float(u["pos_box"][i - 1]), 1)} for i in best]}
