"""
FastAPI app for the Tactical Intelligence Dashboard.

Loads the precomputed season-27 JSON into memory at startup and serves it (no DB).
Only the Game Plan tab runs models: they load in the background at
startup, and the other tabs work even if they can't be loaded.

Run from the project root:
    uvicorn dashboard.main:app --reload
"""

import json
import os
import threading
from functools import lru_cache
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .graph_metrics import dominance_zones

HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "data")
STATIC_DIR = os.path.join(HERE, "static")

with open(os.path.join(DATA_DIR, "dashboard_season27.json")) as f:
    DASH = json.load(f)

GRAPHS = DASH["graphs"]

app = FastAPI(title="Football Tactical Intelligence Dashboard")

_plan_lock = threading.Lock()
_plan = None


def _gameplan():
    """The prediction models, loaded once. Raises if they can't be; the next call tries again."""
    global _plan
    with _plan_lock:
        if _plan is None:
            os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")      # one matchup at a time: quicker without the GPU
            from models.gameplan import GamePlan
            import torch
            torch.set_num_threads(4)                               # tiny batches: more threads are slower
            _plan = GamePlan()
    return _plan


def _warm_up():
    try:
        _gameplan()
    except Exception as e:                     # the tab itself explains what to do
        print(f"Game Plan is not available yet: {type(e).__name__}: {e}")


threading.Thread(target=_warm_up, daemon=True).start()


def _graph(team_id: str, formation: str) -> dict:
    g = GRAPHS.get(f"{team_id}-{formation}")
    if g is None:
        raise HTTPException(status_code=404, detail=f"No graph for team {team_id} / formation {formation}")
    return g


@app.get("/api/teams")
def teams():
    """Team + available-formation index that drives the dropdowns."""
    return DASH["teams"]


@app.get("/api/network/{team_id}/{formation}")
def network(team_id: str, formation: str):
    """Feature 1 — opponent passing network.

    Carries both the combined edges and the home/away split (with per-edge
    home_weight/away_weight/tag) so the frontend's Both/Home/Away/Compare venue
    filter runs entirely client-side off one response — no separate endpoint.
    """
    g = _graph(team_id, formation)
    return {
        "team_id": g["team_id"], "team_name": g["team_name"],
        "formation": g["formation"], "formation_label": g["formation_label"],
        "n_matches": g["n_matches"], "n_home": g["n_home"], "n_away": g["n_away"],
        "nodes": g["nodes"], "edges": g["edges_combined"],
        "home_away": g["home_away"],
    }


@app.get("/api/scout/{team_id}/{formation}")
def scout(team_id: str, formation: str):
    """Scout Report — the players to watch and how the team attacks, counted over the season."""
    g = _graph(team_id, formation)
    return {
        "team_id": g["team_id"], "team_name": g["team_name"],
        "formation": g["formation"], "formation_label": g["formation_label"],
        "n_matches": g["n_matches"], "nodes": g["nodes"], **g["scout"],
    }


@app.get("/api/dominance")
def dominance(team_a: str, form_a: str, team_b: str, form_b: str):
    """Feature 3 — overlay two teams and shade dominance zones (B is mirrored)."""
    ga = _graph(team_a, form_a)
    gb = _graph(team_b, form_b)
    zones = dominance_zones(ga["nodes"], ga["edges_combined"], gb["nodes"], gb["edges_combined"])
    return {
        "team_a": {"name": ga["team_name"], "formation_label": ga["formation_label"],
                   "nodes": ga["nodes"], "edges": ga["edges_combined"]},
        "team_b": {"name": gb["team_name"], "formation_label": gb["formation_label"],
                   "nodes": gb["nodes"], "edges": gb["edges_combined"]},
        "zones": zones,
    }


@lru_cache(maxsize=2048)
def _attack(team_id: str, formation: str, opp_id: str, home: bool) -> dict:
    """What `team` is expected to do with the ball against `opp`, plus its season's chance links."""
    g = _graph(team_id, formation)
    p = _gameplan().side(int(team_id), formation, int(opp_id), home, [n["pos_id"] for n in g["nodes"]])
    idx = {n["pos_id"]: n["idx"] for n in g["nodes"]}
    return {
        "team_id": g["team_id"], "name": g["team_name"], "formation_label": g["formation_label"], "n_matches": g["n_matches"],
        "nodes": g["nodes"], "links": g["chance_links"],
        **p, "players": [{**q, "idx": idx[q["pos_id"]]} for q in p["players"]],
    }


@app.get("/api/gameplan")
def gameplan(team: str, form: str, opp: str, opp_form: str, venue: Literal["home", "away"] = "home"):
    """Pre-match prediction for both sides. `venue` is where `team` plays. Predictions are made on request."""
    _graph(team, form), _graph(opp, opp_form)
    if team == opp:
        raise HTTPException(status_code=422, detail="Pick two different teams.")
    try:
        return {"venue": venue, "you": _attack(team, form, opp, venue == "home"),
                "opponent": _attack(opp, opp_form, team, venue == "away")}
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=(
            f"Game Plan needs {os.path.basename(e.filename or 'a data file')}, which isn't there yet. From the project folder, "
            "run: python -m preprocessing.build_match_graphs. Then try again."))
    except ImportError as e:
        raise HTTPException(status_code=503, detail=f"Game Plan needs {e.name}. Run: pip install -r requirements.txt, then restart the server.")


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
