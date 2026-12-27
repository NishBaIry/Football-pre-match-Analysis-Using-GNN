"""
One-time builder: turns the season-27 graphs into the JSON the dashboard serves.

Run from the project root:
    python -m dashboard.build_dashboard_data

- Combined graphs come straight from processed/graphs_test.pkl.
- Home/away split adjacency is computed fresh from raw events (not in the pickle).
- The Scout Report's player counts come from scouting.py.
- No model runs here; only the Game Plan tab predicts, and it does so live.
"""

import json
import os
import pickle
from collections import Counter, defaultdict
from multiprocessing import Pool

from preprocessing import data_prep

from . import scouting
from .constants import (
    position_name, position_abbr, format_formation, layout_for_formation,
)
from .graph_metrics import (
    edges_from_adj, importance_scores, critical_node_indices, tag_home_away,
    striker_threat_scores,
)

HERE = os.path.dirname(__file__)
PICKLE_PATH = os.path.join(HERE, "..", "processed", "graphs_test.pkl")
MATCHES_PATH = os.path.join(data_prep.MATCHES_DIR, "11", "27.json")
LINEUPS_DIR = os.path.join(data_prep.DATA_ROOT, "lineups")
OUT_PATH = os.path.join(HERE, "data", "dashboard_season27.json")

SEASON_ID = 27
WORKERS = 6            # event files are read in parallel
MIN_MATCHES = 3        # skip (team, formation) combos with too little data
EDGE_MIN_WEIGHT = 0.02  # passes/min; drop negligible links to cut clutter
THREAT_MIN_POS_ID = 9   # midfield + forwards only; defender/GK goals are set-piece noise
CHANCE_LINKS = 3        # links shown as "made the most shots"
THREAT_TOP_K = 2        # man-mark the top-K attacking nodes by threat

def _load_player_names(match_ids: list) -> dict:
    """{player_id: (full, short)}, e.g. ('Lionel Messi', 'Messi'). Display only."""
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
                        names[pl["player_id"]] = (nick, nick.split()[-1])
    return names


def _usual_starters(pos_player_counts: dict) -> dict:
    """{pos_id: player_id}: the most frequent starter there, naming each player once per formation."""
    out, used = {}, set()
    for n, pos_id, player in sorted(((n, p, i) for p, c in pos_player_counts.items() for i, n in c.items()),
                                    key=lambda q: (-q[0], q[1], q[2])):
        if pos_id not in out and player not in used:
            out[pos_id] = player
            used.add(player)
    for pos_id, c in pos_player_counts.items():          # everyone who played here is already placed elsewhere
        if pos_id not in out and c:
            out[pos_id] = c.most_common(1)[0][0]
    return out


def _venue_split_and_threat(team_name: str, match_list: list, position_to_idx: dict):
    """
    ONE pass over a team+formation's matches -- reads each event file exactly once
    and computes everything the merged Passing Network tab needs, together:
      - home_adj / away_adj : passes-per-minute adjacency, split by venue (fixed idx space)
      - threat_by_idx       : {idx: {goals, xg, shots}} open-play shot threat (both venues)
      - pos_player_counts   : {pos_id: Counter(player_id)} for display names
      - chance_links        : the links whose open-play passes led to the most shots

    This replaces the old two-scan approach (_adj_for_matches for home, again for
    away, then _threat_for_matches over all matches), which opened each event file
    twice. Only open-play shots count toward threat (drops penalties / free-kicks /
    corners), so it stays defendable-by-man-marking rather than set-piece noise.
    """
    n = len(position_to_idx)
    raw = {True: [[0] * n for _ in range(n)], False: [[0] * n for _ in range(n)]}
    seconds = {True: 0.0, False: 0.0}
    pos_player_counts = defaultdict(Counter)
    threat = defaultdict(lambda: {"goals": 0, "xg": 0.0, "shots": 0})
    chances = defaultdict(lambda: {"shots": 0, "goals": 0, "into_box": 0})

    # Visit home matches first, then away (stable within each) so the modal-starter
    # tie-break for display names is identical to the old home-then-away two-scan.
    for entry in sorted(match_list, key=lambda e: not e["is_home"]):
        ev_path = os.path.join(data_prep.EVENTS_DIR, f"{entry['match_id']}.json")
        if not os.path.exists(ev_path):
            continue
        with open(ev_path) as f:
            events = json.load(f)

        is_home = bool(entry["is_home"])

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
        now = dict(player_pos_dict)              # who plays where right now, for the chance links
        for event in events:
            if event.get("team", {}).get("name") != team_name:
                continue
            etype = event["type"]["name"]
            if etype == "Tactical Shift":
                now = data_prep._build_player_pos_dict(event["tactics"]["lineup"])
            elif etype == "Substitution" and event["player"]["id"] in now:
                now[event["substitution"]["replacement"]["id"]] = now.pop(event["player"]["id"])
            if etype == "Pass" and event.get("pass", {}).get("outcome") is None:
                pos_id = event.get("position", {}).get("id")
                recipient_id = event.get("pass", {}).get("recipient", {}).get("id")
                recipient_pos_id = player_pos_dict.get(recipient_id)
                if pos_id in position_to_idx and recipient_pos_id in position_to_idx:
                    raw[is_home][position_to_idx[pos_id]][position_to_idx[recipient_pos_id]] += 1
                to = now.get(recipient_id)
                set_piece = event["pass"].get("type", {}).get("name") in scouting.SET_PIECES
                if pos_id in position_to_idx and to in position_to_idx and to != pos_id and not set_piece:
                    p, link = event["pass"], chances[position_to_idx[pos_id], position_to_idx[to]]
                    link["shots"] += bool(p.get("shot_assist") or p.get("goal_assist"))
                    link["goals"] += bool(p.get("goal_assist"))
                    link["into_box"] += scouting.in_box(p["end_location"]) and not scouting.in_box(event["location"])
            elif etype == "Shot":
                shot = event.get("shot", {})
                if shot.get("type", {}).get("name") == "Open Play":
                    pos_id = event.get("position", {}).get("id")
                    if pos_id in position_to_idx:
                        idx = position_to_idx[pos_id]
                        threat[idx]["shots"] += 1
                        threat[idx]["xg"] += shot.get("statsbomb_xg", 0.0) or 0.0
                        if shot.get("outcome", {}).get("name") == "Goal":
                            threat[idx]["goals"] += 1
            elif etype == "Half End":
                ts = event.get("timestamp", "00:00:00.000").split(":")
                match_duration += int(ts[0]) * 3600 + int(ts[1]) * 60 + float(ts[2])

        if match_duration < 1:
            match_duration = 90 * 60
        seconds[is_home] += match_duration

    def to_adj(is_home: bool):
        minutes = seconds[is_home] / 60.0
        if minutes == 0:
            return [[0.0] * n for _ in range(n)]
        r = raw[is_home]
        return [[r[i][j] / minutes for j in range(n)] for i in range(n)]

    # Links whose passes led straight to a shot, most shots first
    chance_links = [{"src_idx": i, "dst_idx": j, **c} for (i, j), c in
                    sorted(chances.items(), key=lambda q: (-q[1]["shots"], -q[1]["goals"], -q[1]["into_box"], q[0])) if c["shots"]]
    return to_adj(True), to_adj(False), dict(threat), pos_player_counts, chance_links[:CHANCE_LINKS]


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
            "player": pos_player_name.get(pos_ids[i], ""),  # display only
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

    player_names = _load_player_names([m["match_id"] for m in matches_meta])

    # One job per (team, formation) and one per match, all read-only.
    groups = [g for g in combined_graphs if g.get("n_matches", 0) >= MIN_MATCHES]
    name_of = lambda t: team_names.get(t) or teams_index.get(t, {}).get("name", f"Team {t}")
    matches_of = lambda g: teams_index.get(g["team_id"], {}).get("formations", {}).get(g["formation"], [])
    ids = [m["match_id"] for m in matches_meta]
    with Pool(WORKERS) as pool:
        split = pool.starmap_async(_venue_split_and_threat,
                                   [(name_of(g["team_id"]), matches_of(g), g["position_to_idx"]) for g in groups], chunksize=1)
        scans = dict(zip(ids, pool.map(scouting.scan, ids, chunksize=4)))
        split = split.get()
    league = scouting.league_average(scans)

    graphs_out = {}
    teams_out = {}  # team_id -> {name, formations: [...]}

    for g, (home_adj, away_adj, threat_by_idx, merged_pc, chance_links) in zip(groups, split):
        team_id = g["team_id"]
        formation = g["formation"]
        team_name = name_of(team_id)

        match_list = matches_of(g)
        home_matches = [m for m in match_list if m["is_home"]]
        away_matches = [m for m in match_list if not m["is_home"]]

        # Most frequent starter per position (across home + away) -> short name
        starters = _usual_starters(merged_pc)
        pos_player_name = {pos_id: player_names.get(player, ("", ""))[1] for pos_id, player in starters.items()}
        nodes = _build_nodes(g, pos_player_name, threat_by_idx)
        edges_combined = edges_from_adj(g["adj_mat"], EDGE_MIN_WEIGHT)
        home_away = tag_home_away(
            edges_from_adj(home_adj, EDGE_MIN_WEIGHT),
            edges_from_adj(away_adj, EDGE_MIN_WEIGHT),
        )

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
            "chance_links": chance_links,
            "scout": scouting.report(scans, league, team_id, [m["match_id"] for m in match_list],
                                     g["position_to_idx"], starters, player_names),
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
