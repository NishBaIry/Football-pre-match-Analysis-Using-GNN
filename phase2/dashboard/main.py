"""
FastAPI app for the Tactical Intelligence Dashboard.

Loads the precomputed season-27 JSON into memory at startup and serves it (no DB,
no torch at request time). Feature 4 is served from a separate JSON via its own
endpoint, fully isolated from Features 1-3.

Run from the project root:
    uvicorn phase2.dashboard.main:app --reload
"""

import json
import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .graph_metrics import dominance_zones

HERE = os.path.dirname(__file__)
DATA_DIR = os.path.join(HERE, "data")
STATIC_DIR = os.path.join(HERE, "static")

with open(os.path.join(DATA_DIR, "dashboard_season27.json")) as f:
    DASH = json.load(f)
with open(os.path.join(DATA_DIR, "counterpress_season27.json")) as f:
    COUNTERPRESS = json.load(f)

GRAPHS = DASH["graphs"]

app = FastAPI(title="Football Tactical Intelligence Dashboard")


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
    """Feature 1 — opponent passing network + GNN style prediction."""
    g = _graph(team_id, formation)
    return {
        "team_id": g["team_id"], "team_name": g["team_name"],
        "formation": g["formation"], "formation_label": g["formation_label"],
        "n_matches": g["n_matches"],
        "nodes": g["nodes"], "edges": g["edges_combined"],
        "match_stats": g["match_stats"],
        "predicted_style": g["predicted_style"],
        "insight": g["insight"],
    }


@app.get("/api/home-away/{team_id}/{formation}")
def home_away(team_id: str, formation: str):
    """Feature 2 — home vs away passing structure for the same formation."""
    g = _graph(team_id, formation)
    return {
        "team_name": g["team_name"], "formation_label": g["formation_label"],
        "n_home": g["n_home"], "n_away": g["n_away"],
        "nodes": g["nodes"], "edges": g["home_away"],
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


@app.get("/api/counterpress/{team_id}")
def counterpress(team_id: str):
    """Feature 4 — per-zone settle-time press map (isolated module)."""
    t = COUNTERPRESS["teams"].get(str(team_id))
    if t is None:
        raise HTTPException(status_code=404, detail=f"No counter-press data for team {team_id}")
    return t


@app.get("/")
def index():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
