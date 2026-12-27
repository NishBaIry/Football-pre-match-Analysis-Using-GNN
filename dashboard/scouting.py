"""
Counts behind the Scout Report: who scores, who creates and who moves the ball forward,
plus how the team attacks next to the La Liga average.

Everything is counted from the raw events for the PLAYER who did it, not for a position.
These are facts about the season, not predictions.
"""

import json
import os
from collections import Counter, defaultdict
from math import hypot

from preprocessing import data_prep

TOP = 3                      # players listed per role
GOALKEEPER = 1
CLOSER = 0.75                # a pass forward leaves at most this share of the distance to goal
GOAL = (120.0, 40.0)
SET_PIECES = {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}
TEAM = ("shots", "into_box", "possession", "pass_length")


def in_box(loc) -> bool:
    return loc[0] >= 102 and 18 <= loc[1] <= 62


def _to_goal(loc) -> float:
    return hypot(GOAL[0] - loc[0], GOAL[1] - loc[1])


def scan(match_id: int) -> dict:
    """{team_id: {"team": Counter, "players": {player_id: Counter}, "spots": {player_id: Counter(pos_id)}}} for one match."""
    with open(os.path.join(data_prep.EVENTS_DIR, f"{match_id}.json")) as f:
        events = json.load(f)
    out = {}
    for e in events:
        team, player, kind = e.get("team", {}).get("id"), e.get("player", {}).get("id"), e["type"]["name"]
        if team is None or player is None:
            continue
        side = out.setdefault(team, {"team": Counter(), "players": defaultdict(Counter), "spots": defaultdict(Counter)})
        total, own = side["team"], side["players"][player]
        if "position" in e:
            side["spots"][player][e["position"]["id"]] += 1
        if kind == "Shot":
            total["shots"] += 1
            if e["shot"]["type"]["name"] != "Penalty":
                own["shots"] += 1
                own["xg"] += e["shot"].get("statsbomb_xg") or 0.0
                own["goals"] += e["shot"]["outcome"]["name"] == "Goal"
        elif kind == "Pass":
            p, start, stop = e["pass"], e["location"], e["pass"]["end_location"]
            set_piece = p.get("type", {}).get("name") in SET_PIECES
            total["passes"] += 1
            total["length"] += p.get("length", 0.0)
            own["passes"] += 1
            if "outcome" in p:                         # only passes that didn't reach a team-mate have one
                continue
            own["completed"] += 1
            if in_box(stop) and not in_box(start):
                total["into_box"] += 1
                own["into_box"] += 1
            if p.get("shot_assist") or p.get("goal_assist"):
                own["chances"] += 1
                own["chances_set"] += set_piece
                own["assists"] += bool(p.get("goal_assist"))
            if not set_piece and _to_goal(stop) <= CLOSER * _to_goal(start):
                own["forward"] += 1
    return {t: {"team": s["team"], "players": dict(s["players"]), "spots": dict(s["spots"])} for t, s in out.items()}


def _per_match(scans: dict, team_matches: list) -> dict:
    """Average per match over [(match_id, team_id)]."""
    rows = []
    for match_id, team in team_matches:
        us = scans[match_id][team]["team"]
        everyone = sum(s["team"]["passes"] for s in scans[match_id].values())
        rows.append((us["shots"], us["into_box"], us["passes"] / everyone, us["length"] / us["passes"]))
    return {k: sum(r[i] for r in rows) / len(rows) for i, k in enumerate(TEAM)}


def league_average(scans: dict) -> dict:
    return _per_match(scans, [(m, t) for m, sides in scans.items() for t in sides])


def report(scans: dict, league: dict, team_id: int, match_ids: list, slots: dict, starters: dict, names: dict) -> dict:
    """
    slots: {pos_id: node idx} of the formation; starters: {pos_id: player_id} as named on the other tabs;
    names: {player_id: (full, short)}.
    """
    total, spots = defaultdict(Counter), defaultdict(Counter)
    for m in match_ids:
        side = scans[m][team_id]
        for player, c in side["players"].items():
            total[player].update(c)
        for player, c in side["spots"].items():
            spots[player].update(c)
    home = {player: pos for pos, player in starters.items()}

    def entry(player, **numbers):
        pos = home.get(player) or next((p for p, _ in spots[player].most_common() if p in slots), None)
        full, short = names[player]
        return {"idx": slots.get(pos), "player": full, "short": short, **numbers}

    keepers = {p for p, c in spots.items() if c.most_common(1)[0][0] == GOALKEEPER}      # their long kicks aren't build-up

    def best(score, need, skip=()):
        rank = sorted((p for p in total if p not in skip and need(total[p])), key=lambda p: (score(total[p]), -p), reverse=True)
        return [(p, total[p]) for p in rank[:TOP]]

    mine = _per_match(scans, [(m, team_id) for m in match_ids])
    return {
        "scorers": [entry(p, goals=c["goals"], shots=c["shots"], xg=round(c["xg"], 1))
                    for p, c in best(lambda c: c["goals"] + c["xg"], lambda c: c["shots"])],
        "creators": [entry(p, chances=c["chances"], set_pieces=c["chances_set"], assists=c["assists"], into_box=c["into_box"])
                     for p, c in best(lambda c: (c["chances"], c["into_box"]), lambda c: c["chances"])],
        "builders": [entry(p, forward=c["forward"], completion=round(c["completed"] / c["passes"], 3))
                     for p, c in best(lambda c: c["forward"], lambda c: c["forward"], skip=keepers)],
        "attack": {k: {"value": round(mine[k], 3), "league": round(league[k], 3)} for k in TEAM},
    }
