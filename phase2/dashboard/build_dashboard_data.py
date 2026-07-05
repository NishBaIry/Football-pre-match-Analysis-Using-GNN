"""
One-time builder: turns the season-27 graphs into the JSON the dashboard serves.

Run from the project root:
    python -m phase2.dashboard.build_dashboard_data

- Combined graphs come straight from phase2/processed/graphs_test.pkl (the same
  aggregation the GNN was evaluated on -> Feature 1 + prediction are consistent).
- Home/away split adjacency is computed fresh from raw events (not in the pickle).
- GNN style prediction is baked in here so the web server needs no torch.
"""

import json
import os
import pickle
from collections import Counter, defaultdict

import torch

from phase2 import data_prep
from phase2.model import TacticalGNN
from phase2.label_utils import LABEL_NAMES

from .constants import (
    position_name, position_abbr, format_formation, layout_for_formation,
)
from .graph_metrics import (
    edges_from_adj, importance_scores, critical_node_indices, tag_home_away,
    striker_threat_scores,
)

HERE = os.path.dirname(__file__)
PICKLE_PATH = os.path.join(HERE, "..", "processed", "graphs_test.pkl")
CHECKPOINT_PATH = os.path.join(HERE, "..", "checkpoints", "best_model.pt")
MATCHES_PATH = os.path.join(data_prep.MATCHES_DIR, "11", "27.json")
LINEUPS_DIR = os.path.join(data_prep.DATA_ROOT, "lineups")
OUT_PATH = os.path.join(HERE, "data", "dashboard_season27.json")

SEASON_ID = 27
MIN_MATCHES = 3        # skip (team, formation) combos with too little data
EDGE_MIN_WEIGHT = 0.02  # passes/min; drop negligible links to cut clutter
THREAT_MIN_POS_ID = 9   # midfield + forwards only; defender/GK goals are set-piece noise
THREAT_TOP_K = 2        # man-mark the top-K attacking nodes by threat

# --- GNN feature construction (mirrors phase2/dataset.py; replicated to avoid a
# fragile cross-import of dataset.py, which imports label_utils at top level) ---
STATSBOMB_POSITION_IDS = list(range(1, 26))  # 1..25
POS_ID_TO_ONE_HOT_IDX = {pid: i for i, pid in enumerate(STATSBOMB_POSITION_IDS)}
NUM_POSITIONS = len(STATSBOMB_POSITION_IDS)
PASS_LENGTH_NORM = 50.0


def _one_hot(pos_id: int) -> list:
    vec = [0.0] * NUM_POSITIONS
    idx = POS_ID_TO_ONE_HOT_IDX.get(pos_id, -1)
    if idx >= 0:
        vec[idx] = 1.0
    return vec


def _graph_to_tensors(graph: dict):
    """dict graph -> (x, edge_index, edge_weight) like TacticalDataset, no label filter."""
    position_to_idx = graph["position_to_idx"]
    idx_to_pos = {v: k for k, v in position_to_idx.items()}
    n = len(position_to_idx)
    node_feats = graph["node_features"]
    adj = graph["adj_mat"]

    x_rows = []
    for i in range(n):
        comp, zone, avg_len = node_feats[i]
        x_rows.append(_one_hot(idx_to_pos[i]) + [comp, zone, avg_len / PASS_LENGTH_NORM])

    src, dst, w = [], [], []
    for i in range(n):
        for j in range(n):
            if adj[i][j] > 0:
                src.append(i); dst.append(j); w.append(adj[i][j])

    x = torch.tensor(x_rows, dtype=torch.float)
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_weight = torch.tensor(w, dtype=torch.float)
    return x, edge_index, edge_weight


def _load_model():
    model = TacticalGNN()
    model.load_state_dict(torch.load(CHECKPOINT_PATH, map_location="cpu"))
    model.eval()
    return model


@torch.no_grad()
def _predict_style(model, graph: dict) -> dict:
    x, edge_index, edge_weight = _graph_to_tensors(graph)
    batch = torch.zeros(x.size(0), dtype=torch.long)
    logits = model(x, edge_index, batch, edge_weight)
    probs = torch.softmax(logits, dim=1).squeeze(0)
    pred = int(probs.argmax())
    return {
        "label": LABEL_NAMES[pred],
        "confidence": round(float(probs[pred]), 3),
        "probs": {LABEL_NAMES[i]: round(float(probs[i]), 3) for i in range(len(LABEL_NAMES))},
    }


def _load_player_short_names(match_ids: list) -> dict:
    """{player_id: short display name}, e.g. 'Lionel Messi' -> 'Messi'. Display only."""
    names = {}
    for mid in match_ids:
        path = os.path.join(LINEUPS_DIR, f"{mid}.json")
        if not os.path.exists(path):
            continue
        with open(path) as f:
            for team in json.load(f):
                for pl in team.get("lineup", []):
                    nick = pl.get("player_nickname") or pl.get("player_name") or ""
                    if nick:
                        names[pl["player_id"]] = nick.split()[-1]
    return names


def _adj_for_matches(team_name: str, match_list: list, position_to_idx: dict):
    """
    Passes-per-minute adjacency for a subset of matches, in a FIXED idx space.
    Also tallies which player started each position (for display names).
    Returns (adj, pos_player_counts) where pos_player_counts[pos_id] = Counter(player_id).
    """
    n = len(position_to_idx)
    raw = [[0] * n for _ in range(n)]
    pos_player_counts = defaultdict(Counter)
    total_seconds = 0.0
    n_matches = 0

    for entry in match_list:
        ev_path = os.path.join(data_prep.EVENTS_DIR, f"{entry['match_id']}.json")
        if not os.path.exists(ev_path):
            continue
        with open(ev_path) as f:
            events = json.load(f)

        player_pos_dict = {}
        for event in events[:5]:
            if event["type"]["name"] == "Starting XI" and event["team"]["name"] == team_name:
                player_pos_dict = data_prep._build_player_pos_dict(event["tactics"]["lineup"])
                break
        if not player_pos_dict:
            continue

        for pid, posid in player_pos_dict.items():
            if posid in position_to_idx:
                pos_player_counts[posid][pid] += 1

        match_duration = 0.0
        for event in events:
            if event.get("team", {}).get("name") != team_name:
                continue
            etype = event["type"]["name"]
            if etype == "Pass" and event.get("pass", {}).get("outcome") is None:
                pos_id = event.get("position", {}).get("id")
                recipient_id = event.get("pass", {}).get("recipient", {}).get("id")
                recipient_pos_id = player_pos_dict.get(recipient_id)
                if pos_id in position_to_idx and recipient_pos_id in position_to_idx:
                    raw[position_to_idx[pos_id]][position_to_idx[recipient_pos_id]] += 1
            elif etype == "Half End":
                ts = event.get("timestamp", "00:00:00.000").split(":")
                match_duration += int(ts[0]) * 3600 + int(ts[1]) * 60 + float(ts[2])

        if match_duration < 1:
            match_duration = 90 * 60
        total_seconds += match_duration
        n_matches += 1

    if n_matches == 0 or total_seconds == 0:
        return [[0.0] * n for _ in range(n)], pos_player_counts
    minutes = total_seconds / 60.0
    adj = [[raw[i][j] / minutes for j in range(n)] for i in range(n)]
    return adj, pos_player_counts


def _threat_for_matches(team_name: str, match_list: list, position_to_idx: dict) -> dict:
    """
    Open-play shot threat per matrix idx over a team+formation's matches.
    Returns {idx: {"goals": int, "xg": float, "shots": int}}. Only Open Play shots
    count (drops penalties / free-kicks / corners), so this measures threat the
    manager can defend by man-marking, not set-piece noise.
    """
    threat = defaultdict(lambda: {"goals": 0, "xg": 0.0, "shots": 0})
    for entry in match_list:
        ev_path = os.path.join(data_prep.EVENTS_DIR, f"{entry['match_id']}.json")
        if not os.path.exists(ev_path):
            continue
        with open(ev_path) as f:
            events = json.load(f)
        for event in events:
            if event.get("team", {}).get("name") != team_name:
                continue
            if event["type"]["name"] != "Shot":
                continue
            shot = event.get("shot", {})
            if shot.get("type", {}).get("name") != "Open Play":
                continue
            pos_id = event.get("position", {}).get("id")
            if pos_id not in position_to_idx:
                continue
            idx = position_to_idx[pos_id]
            threat[idx]["shots"] += 1
            threat[idx]["xg"] += shot.get("statsbomb_xg", 0.0) or 0.0
            if shot.get("outcome", {}).get("name") == "Goal":
                threat[idx]["goals"] += 1
    return threat


def _build_nodes(graph: dict, pos_player_name: dict, threat_by_idx: dict) -> list:
    position_to_idx = graph["position_to_idx"]
    idx_to_pos = {v: k for k, v in position_to_idx.items()}
    n = len(position_to_idx)
    pos_ids = [idx_to_pos[i] for i in range(n)]

    coords = layout_for_formation(graph["formation"], pos_ids)
    imp = importance_scores(graph["adj_mat"])
    max_imp = max(imp) or 1.0
    critical = set(critical_node_indices(graph["adj_mat"], k=2))

    # Striker threat: open-play goals + xG, attacking positions only (id >= 9)
    attacking_idxs = {i for i in range(n) if pos_ids[i] >= THREAT_MIN_POS_ID}
    threat_raw = striker_threat_scores(threat_by_idx, n, attacking_idxs)
    max_threat = max(threat_raw) or 1.0
    ranked = sorted((i for i in range(n) if threat_raw[i] > 0),
                    key=lambda i: threat_raw[i], reverse=True)
    threat_set = set(ranked[:THREAT_TOP_K])

    nodes = []
    for i in range(n):
        td = threat_by_idx.get(i, {})
        nodes.append({
            "idx": i,
            "pos_id": pos_ids[i],
            "name": position_name(pos_ids[i]),
            "abbr": position_abbr(pos_ids[i]),
            "player": pos_player_name.get(pos_ids[i], ""),  # display only; GNN ignores
            "x": coords[i][0],
            "y": coords[i][1],
            "importance": round(imp[i] / max_imp, 3),  # 0..1 for node sizing
            "is_critical": i in critical,
            "threat_score": round(threat_raw[i] / max_threat, 3),  # 0..1 goal threat
            "open_play_goals": td.get("goals", 0),
            "xg": round(td.get("xg", 0.0), 2),
            "is_threat": i in threat_set,
        })
    return nodes


def _insight_text(team_name: str, nodes: list, predicted: dict) -> str:
    crit = [nd["name"] for nd in nodes if nd["is_critical"]]
    style = predicted["label"]
    if crit:
        crit_str = " and ".join(crit)
        text = (f"{team_name} play a {style} style. Build-up flows through their "
                f"{crit_str} — press there early to disrupt their structure.")
    else:
        text = f"{team_name} play a {style} style."

    threats = [nd for nd in nodes if nd["is_threat"]]
    if threats:
        t = max(threats, key=lambda nd: nd["threat_score"])
        text += (f" Man-mark their {t['name']} — {t['open_play_goals']} open-play "
                 f"goals, {t['xg']} xG.")
    return text


def build():
    with open(PICKLE_PATH, "rb") as f:
        combined_graphs = pickle.load(f)

    teams_index = data_prep._build_teams_index(data_prep.LALIGA, SEASON_ID)  # {team_id: {name, formations}}

    with open(MATCHES_PATH) as f:
        matches_meta = json.load(f)
    team_names = {}
    for m in matches_meta:
        team_names[m["home_team"]["home_team_id"]] = m["home_team"]["home_team_name"]
        team_names[m["away_team"]["away_team_id"]] = m["away_team"]["away_team_name"]

    player_short = _load_player_short_names([m["match_id"] for m in matches_meta])
    model = _load_model()

    graphs_out = {}
    teams_out = {}  # team_id -> {name, formations: [...]}

    for g in combined_graphs:
        if g.get("n_matches", 0) < MIN_MATCHES:
            continue
        team_id = g["team_id"]
        formation = g["formation"]
        team_name = team_names.get(team_id) or teams_index.get(team_id, {}).get("name", f"Team {team_id}")

        match_list = teams_index.get(team_id, {}).get("formations", {}).get(formation, [])
        home_matches = [m for m in match_list if m["is_home"]]
        away_matches = [m for m in match_list if not m["is_home"]]

        position_to_idx = g["position_to_idx"]
        home_adj, home_pc = _adj_for_matches(team_name, home_matches, position_to_idx)
        away_adj, away_pc = _adj_for_matches(team_name, away_matches, position_to_idx)

        # Most frequent starter per position (across home + away) -> short name
        merged_pc = defaultdict(Counter)
        for pc in (home_pc, away_pc):
            for pos_id, counter in pc.items():
                merged_pc[pos_id] += counter
        pos_player_name = {
            pos_id: player_short.get(counter.most_common(1)[0][0], "")
            for pos_id, counter in merged_pc.items() if counter
        }

        threat_by_idx = _threat_for_matches(team_name, match_list, position_to_idx)
        nodes = _build_nodes(g, pos_player_name, threat_by_idx)
        edges_combined = edges_from_adj(g["adj_mat"], EDGE_MIN_WEIGHT)
        home_away = tag_home_away(
            edges_from_adj(home_adj, EDGE_MIN_WEIGHT),
            edges_from_adj(away_adj, EDGE_MIN_WEIGHT),
        )
        predicted = _predict_style(model, g)

        key = f"{team_id}-{formation}"
        graphs_out[key] = {
            "team_id": team_id,
            "team_name": team_name,
            "formation": formation,
            "formation_label": format_formation(formation),
            "n_matches": g["n_matches"],
            "n_home": len(home_matches),
            "n_away": len(away_matches),
            "nodes": nodes,
            "edges_combined": edges_combined,
            "home_away": home_away,
            "match_stats": {k: round(v, 3) for k, v in g["match_stats"].items()},
            "predicted_style": predicted,
            "insight": _insight_text(team_name, nodes, predicted),
        }

        teams_out.setdefault(team_id, {"team_id": team_id, "name": team_name, "formations": []})
        teams_out[team_id]["formations"].append({
            "code": formation,
            "label": format_formation(formation),
            "n_matches": g["n_matches"],
            "position_ids": [nd["pos_id"] for nd in nodes],
        })

    # Sort teams alphabetically, formations by usage (most-played first = default)
    teams_list = sorted(teams_out.values(), key=lambda t: t["name"])
    for t in teams_list:
        t["formations"].sort(key=lambda fobj: fobj["n_matches"], reverse=True)

    out = {"season": SEASON_ID, "teams": teams_list, "graphs": graphs_out}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f)

    print(f"Teams: {len(teams_list)} | (team,formation) graphs: {len(graphs_out)}")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    build()
