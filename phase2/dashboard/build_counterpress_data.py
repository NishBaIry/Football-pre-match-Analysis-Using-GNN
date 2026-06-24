"""
Feature 4 builder (ISOLATED — adds files only, touches nothing in Features 1-3).

Counter-Press Window Detector: per team, per pitch zone, how long the team takes
to settle (make its first successful pass) AFTER it wins the ball. A possession
where the team is slow to find a pass is a vulnerable moment -> press them there
(green). Where they settle quickly -> don't press (red).

We use StatsBomb's `possession` / `possession_team` to mark when a team wins the
ball, the location where the possession starts, and the time to its first
successful pass within that possession. Zones are classified RELATIVE to each
team's own median settle time, so the heatmap is meaningful per team.

Run from the project root:
    python -m phase2.dashboard.build_counterpress_data
"""

import json
import os
from collections import defaultdict
from statistics import median

from phase2 import data_prep

HERE = os.path.dirname(__file__)
MATCHES_PATH = os.path.join(data_prep.MATCHES_DIR, "11", "27.json")
OUT_PATH = os.path.join(HERE, "data", "counterpress_season27.json")

SEASON_ID = 27
GRID_COLS = 4   # along pitch length (x)
GRID_ROWS = 3   # across pitch width (y)
SETTLE_CAP = 30.0   # seconds; ignore possessions that drag past this (stoppages)

PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
CELL_W = PITCH_LENGTH / GRID_COLS
CELL_H = PITCH_WIDTH / GRID_ROWS

# Zones are classified relative to the team's median; these are the +/- bands.
PRESS_FACTOR = 1.12   # >= median * factor -> slow -> press here (green)
AVOID_FACTOR = 0.88   # <= median * factor -> fast -> don't press (red)


def _secs(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _zone_of(x: float, y: float):
    col = min(int(x / CELL_W), GRID_COLS - 1)
    row = min(int(y / CELL_H), GRID_ROWS - 1)
    return row, col


def _accumulate_match(events: list, team_name: str, sums, counts):
    """
    For one team in one match, add per-possession settle times into sums/counts.
    A possession contributes if it is owned by the team, has a start location, and
    contains a successful pass by the team.
    """
    poss = {}  # possession_id -> {team, start_secs, start_loc, first_pass_secs}
    for e in events:
        pid = e.get("possession")
        if pid is None:
            continue
        owner = e.get("possession_team", {}).get("name")
        secs = _secs(e.get("timestamp", "00:00:00.000"))
        info = poss.get(pid)
        if info is None:
            info = poss[pid] = {
                "team": owner, "start_secs": secs,
                "start_loc": e.get("location"), "first_pass_secs": None,
            }
        if info["start_loc"] is None and e.get("location"):
            info["start_loc"] = e["location"]
        if (info["first_pass_secs"] is None
                and e["type"]["name"] == "Pass"
                and e.get("team", {}).get("name") == info["team"]
                and e.get("pass", {}).get("outcome") is None):
            info["first_pass_secs"] = secs

    for info in poss.values():
        if info["team"] != team_name or info["start_loc"] is None or info["first_pass_secs"] is None:
            continue
        settle = info["first_pass_secs"] - info["start_secs"]
        if 0 <= settle <= SETTLE_CAP:
            r, c = _zone_of(info["start_loc"][0], info["start_loc"][1])
            sums[r][c] += settle
            counts[r][c] += 1


def build():
    with open(MATCHES_PATH) as f:
        matches = json.load(f)

    # team_id -> (name, sums grid, counts grid)
    team_sums = defaultdict(lambda: [[0.0] * GRID_COLS for _ in range(GRID_ROWS)])
    team_counts = defaultdict(lambda: [[0] * GRID_COLS for _ in range(GRID_ROWS)])
    team_name = {}

    n_processed = 0
    for m in matches:
        ev_path = os.path.join(data_prep.EVENTS_DIR, f"{m['match_id']}.json")
        if not os.path.exists(ev_path):
            continue
        with open(ev_path) as f:
            events = json.load(f)

        for side in ("home_team", "away_team"):
            tid = m[side][f"{side}_id"]
            tname = m[side][f"{side}_name"]
            team_name[tid] = tname
            _accumulate_match(events, tname, team_sums[tid], team_counts[tid])
        n_processed += 1

    teams_out = {}
    for tid, sums in team_sums.items():
        counts = team_counts[tid]
        averages = {}
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                if counts[r][c] > 0:
                    averages[(r, c)] = sums[r][c] / counts[r][c]

        med = median(averages.values()) if averages else 0.0

        def classify(avg):
            if med <= 0:
                return "none"
            if avg >= med * PRESS_FACTOR:
                return "press"     # slow settle -> green
            if avg <= med * AVOID_FACTOR:
                return "avoid"     # fast settle -> red
            return "neutral"       # yellow

        zones = []
        for r in range(GRID_ROWS):
            for c in range(GRID_COLS):
                avg = averages.get((r, c))
                zones.append({
                    "row": r, "col": c,
                    "x0": round(c * CELL_W, 1), "y0": round(r * CELL_H, 1),
                    "x1": round((c + 1) * CELL_W, 1), "y1": round((r + 1) * CELL_H, 1),
                    "avg_settle": round(avg, 2) if avg is not None else None,
                    "n": counts[r][c],
                    "press": classify(avg) if avg is not None else "none",
                })
        teams_out[str(tid)] = {
            "team_id": tid,
            "name": team_name[tid],
            "grid_cols": GRID_COLS,
            "grid_rows": GRID_ROWS,
            "median_settle": round(med, 2),
            "zones": zones,
        }

    out = {"season": SEASON_ID, "teams": teams_out}
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f)

    print(f"Processed {n_processed} matches | teams: {len(teams_out)}")
    print(f"Saved {OUT_PATH}")


if __name__ == "__main__":
    build()
