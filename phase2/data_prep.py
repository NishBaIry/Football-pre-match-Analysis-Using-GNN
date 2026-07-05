"""
Extracts formation-aggregated passing graphs from StatsBomb data.
One graph per (team, formation, season) — mirrors the extract.py approach.
Run from the project root: python phase2/data_prep.py

Training data spans La Liga + Premier League (the model is position-based and
inductive, so cross-league data is the intended payoff of the design). Val and
test stay La Liga-only so the dashboard's graphs_test.pkl is unaffected.
"""

import json
import os
import pickle

DATA_ROOT = "./open-data/data"
EVENTS_DIR = os.path.join(DATA_ROOT, "events")
MATCHES_DIR = os.path.join(DATA_ROOT, "matches")
OUT_DIR = "./phase2/processed"

# Splits are lists of (competition_id, season_id) pairs.
LALIGA, PREM = 11, 2
TRAIN = [(LALIGA, s) for s in [37, 38, 39, 40, 41, 26, 25, 23]] + [(PREM, 27), (PREM, 44)]
VAL = [(LALIGA, 24)]
TEST = [(LALIGA, 27)]  # frontend/test season — unchanged

STATSBOMB_PITCH_LENGTH = 120.0  # yards


def _build_player_pos_dict(lineup: list) -> dict:
    return {p["player"]["id"]: p["position"]["id"] for p in lineup}


def _build_teams_index(competition_id: int, season_id: int) -> dict:
    """
    Returns {team_id: {"name": str, "formations": {formation: [{"match_id", "is_home"}]}}}
    Reads only the first 5 events per match to extract formations (like extract.py).
    """
    path = os.path.join(MATCHES_DIR, f"{competition_id}/{season_id}.json")
    if not os.path.exists(path):
        return {}

    with open(path) as f:
        matches = json.load(f)

    teams = {}

    for m in matches:
        match_id = m["match_id"]
        home_id = m["home_team"]["home_team_id"]
        home_name = m["home_team"]["home_team_name"]
        away_id = m["away_team"]["away_team_id"]
        away_name = m["away_team"]["away_team_name"]

        ev_path = os.path.join(EVENTS_DIR, f"{match_id}.json")
        if not os.path.exists(ev_path):
            continue

        with open(ev_path) as f:
            events_head = json.load(f)

        home_formation = away_formation = None
        for event in events_head[:5]:
            if event["type"]["name"] != "Starting XI":
                continue
            formation = str(event["tactics"]["formation"])
            if event["team"]["name"] == home_name:
                home_formation = formation
            elif event["team"]["name"] == away_name:
                away_formation = formation

        if home_formation:
            if home_id not in teams:
                teams[home_id] = {"name": home_name, "formations": {}}
            teams[home_id]["formations"].setdefault(home_formation, []).append(
                {"match_id": match_id, "is_home": True}
            )

        if away_formation:
            if away_id not in teams:
                teams[away_id] = {"name": away_name, "formations": {}}
            teams[away_id]["formations"].setdefault(away_formation, []).append(
                {"match_id": match_id, "is_home": False}
            )

    return teams


def _aggregate_group(
    team_id: int,
    team_name: str,
    formation: str,
    match_list: list,
    competition_id: int,
    season_id: int,
) -> dict | None:
    """
    Aggregates all matches in a (team, formation) group into one graph.
    adj_mat is normalized by total minutes across all matches.
    match_stats are per-match averages so label thresholds still apply.
    """
    position_to_idx = None
    adj_mat_raw = None

    total_passes = 0
    successful_passes = 0
    total_pass_length = 0.0
    def_touches = 0
    total_touches = 0
    total_duration_seconds = 0.0

    node_pass_attempts = None
    node_pass_success = None
    node_pass_length_sum = None
    node_zone_sum = None
    node_zone_count = None

    n_matches = 0

    for entry in match_list:
        match_id = entry["match_id"]
        ev_path = os.path.join(EVENTS_DIR, f"{match_id}.json")
        if not os.path.exists(ev_path):
            continue

        with open(ev_path) as f:
            events = json.load(f)

        player_pos_dict = {}
        match_pos_to_idx = {}
        for event in events[:5]:
            if event["type"]["name"] == "Starting XI" and event["team"]["name"] == team_name:
                lineup = event["tactics"]["lineup"]
                player_pos_dict = _build_player_pos_dict(lineup)
                for idx, player in enumerate(lineup):
                    match_pos_to_idx[player["position"]["id"]] = idx
                break

        if not match_pos_to_idx:
            continue

        # First valid match sets the position map for the whole group
        if position_to_idx is None:
            position_to_idx = match_pos_to_idx
            n = len(position_to_idx)
            adj_mat_raw = [[0] * n for _ in range(n)]
            node_pass_attempts = [0] * n
            node_pass_success = [0] * n
            node_pass_length_sum = [0.0] * n
            node_zone_sum = [0.0] * n
            node_zone_count = [0] * n

        match_duration = 0.0

        for event in events:
            if event.get("team", {}).get("name") != team_name:
                continue

            etype = event["type"]["name"]
            pos_id = event.get("position", {}).get("id")

            if etype in ("Pass", "Ball Receipt*", "Carry", "Shot", "Dribble"):
                loc = event.get("location")
                if loc:
                    total_touches += 1
                    if loc[0] <= STATSBOMB_PITCH_LENGTH / 3:
                        def_touches += 1
                    if pos_id in position_to_idx:
                        idx = position_to_idx[pos_id]
                        zone = min(loc[0] / (STATSBOMB_PITCH_LENGTH / 3), 2.0) / 2.0
                        node_zone_sum[idx] += zone
                        node_zone_count[idx] += 1

            if etype == "Pass":
                total_passes += 1
                length = event.get("pass", {}).get("length", 0.0)
                total_pass_length += length
                outcome = event.get("pass", {}).get("outcome")
                recipient_id = event.get("pass", {}).get("recipient", {}).get("id")
                recipient_pos_id = player_pos_dict.get(recipient_id)

                if pos_id in position_to_idx:
                    node_pass_attempts[position_to_idx[pos_id]] += 1
                    node_pass_length_sum[position_to_idx[pos_id]] += length

                if outcome is None:
                    successful_passes += 1
                    if pos_id in position_to_idx:
                        node_pass_success[position_to_idx[pos_id]] += 1
                    if (pos_id in position_to_idx
                            and recipient_pos_id is not None
                            and recipient_pos_id in position_to_idx):
                        i = position_to_idx[pos_id]
                        j = position_to_idx[recipient_pos_id]
                        adj_mat_raw[i][j] += 1

            if etype == "Half End":
                ts = event.get("timestamp", "00:00:00.000")
                parts = ts.split(":")
                secs = int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
                match_duration += secs

        if match_duration < 1:
            match_duration = 90 * 60
        total_duration_seconds += match_duration
        n_matches += 1

    if position_to_idx is None or n_matches == 0:
        return None

    n = len(position_to_idx)
    total_minutes = total_duration_seconds / 60.0
    adj_mat = [[adj_mat_raw[i][j] / total_minutes for j in range(n)] for i in range(n)]

    # Per-match averages so label_utils thresholds still apply directly
    match_stats = {
        "total_passes": total_passes / n_matches,
        "completion_pct": successful_passes / total_passes if total_passes > 0 else 0.0,
        "avg_pass_length": total_pass_length / total_passes if total_passes > 0 else 0.0,
        "defensive_third_touch_pct": def_touches / total_touches if total_touches > 0 else 0.0,
    }

    # Per-node average pass length (yards). Lets the GNN distinguish Counter (long
    # passes) from Defensive (short, deep touches) — the two classes that bleed
    # together when avg_pass_length is absent. Normalized to ~0-1 in dataset.py.
    node_features = []
    for idx in range(n):
        comp = node_pass_success[idx] / node_pass_attempts[idx] if node_pass_attempts[idx] > 0 else 0.0
        zone = node_zone_sum[idx] / node_zone_count[idx] if node_zone_count[idx] > 0 else 0.5
        avg_len = node_pass_length_sum[idx] / node_pass_attempts[idx] if node_pass_attempts[idx] > 0 else 0.0
        node_features.append([comp, zone, avg_len])

    return {
        "adj_mat": adj_mat,
        "node_features": node_features,
        "match_stats": match_stats,
        "position_to_idx": position_to_idx,
        "team_id": team_id,
        "formation": formation,
        "competition_id": competition_id,
        "season_id": season_id,
        "n_matches": n_matches,
    }


def _load_season_graphs(competition_id: int, season_id: int) -> list:
    print(f"  Indexing competition {competition_id}, season {season_id}...")
    teams = _build_teams_index(competition_id, season_id)

    graphs = []
    for team_id, info in teams.items():
        for formation, match_list in info["formations"].items():
            g = _aggregate_group(
                team_id, info["name"], formation, match_list, competition_id, season_id
            )
            if g is not None:
                graphs.append(g)

    return graphs


def build_split(pairs: list, name: str):
    all_graphs = []
    for comp, s in pairs:
        gs = _load_season_graphs(comp, s)
        all_graphs.extend(gs)
        print(f"    → competition {comp}, season {s}: {len(gs)} (team, formation) graphs")

    out_path = os.path.join(OUT_DIR, f"graphs_{name}.pkl")
    with open(out_path, "wb") as f:
        pickle.dump(all_graphs, f)
    print(f"Saved {len(all_graphs)} graphs to {out_path}\n")
    return all_graphs


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Building train split...")
    build_split(TRAIN, "train")
    print("Building val split...")
    build_split(VAL, "val")
    print("Building test split...")
    build_split(TEST, "test")
    print("Done.")
