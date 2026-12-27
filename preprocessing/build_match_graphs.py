"""
Build one graph per team per match from StatsBomb events (step 1 of the pre-match model).

If a team changes formation during a match, every spell of MIN_SPELL+ minutes becomes
its own graph; shorter spells are folded into the neighbouring one. Every action
counts for the position held AT THAT MOMENT (tactical shifts and substitutions
included), not for the starting position. Shoot-outs are ignored.

A failed pass that names no receiver is shared over the likely ones by probability
(preprocessing/receiver_model.py); LINK "inferred" holds the shared part of "attempts".

Coordinates are StatsBomb's own (attacking left -> right, y = 0 is the left touchline).
Run from the project root:  ./venv/bin/python -m preprocessing.build_match_graphs
"""

import json
import os
import pickle
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

from preprocessing.receiver_model import describe, load_params, probabilities, usual_spots

DATA_ROOT = "./open-data/data"
OUT_PATH = "./processed/match_graphs.pkl"
LEAGUES = {"PL": (2, 27), "SerieA": (12, 27), "Ligue1": (7, 27), "LaLiga": (11, 27)}

P, Z = 25, 12            # position ids 1..25 -> 0..24; zones on a 4 x 3 grid
MIN_SPELL = 15.0         # minutes
POS = ["passes", "completed", "press_passes", "press_completed", "length", "forward", "received",
       "carries", "touches", "x", "y", "x2", "y2", "shots", "xg", "box", "pressured", "lost", "minutes"]
ZONE = ["touches", "pressured", "lost", "box", "shots", "xg"]
LINK = ["attempts", "failed", "pressed", "length", "inferred"]
PI, ZI, LI = ({n: i for i, n in enumerate(names)} for names in (POS, ZONE, LINK))

ON_BALL = {"Pass", "Carry", "Dribble", "Miscontrol", "Dispossessed", "Shot"}


def zone_of(loc) -> int:
    return min(int(loc[0] / 30), 3) * 3 + min(int(loc[1] / (80 / 3)), 2)


def in_box(loc) -> bool:
    return loc[0] >= 102 and 18 <= loc[1] <= 62


def _seconds(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + float(s)


def _spells(events, team, clock, end):
    """[(formation, start, stop)] in minutes, with short spells folded into a neighbour."""
    raw = []
    for e, t in zip(events, clock):
        if e["type"]["name"] in ("Starting XI", "Tactical Shift") and e["team"]["id"] == team:
            f = str(e["tactics"]["formation"])
            if not raw or raw[-1][0] != f:
                raw.append([f, 0.0 if not raw else t])
    spells = [[f, s, raw[i + 1][1] if i + 1 < len(raw) else end] for i, (f, s) in enumerate(raw)]
    while len(spells) > 1:
        i = min(range(len(spells)), key=lambda k: spells[k][2] - spells[k][1])
        if spells[i][2] - spells[i][1] >= MIN_SPELL:
            break
        j = i - 1 if i else 1
        spells[j][1], spells[j][2] = min(spells[i][1], spells[j][1]), max(spells[i][2], spells[j][2])
        del spells[i]
        merged = [spells[0]]                      # A-b-A leaves two A spells side by side
        for s in spells[1:]:
            if s[0] == merged[-1][0]:
                merged[-1][2] = s[2]
            else:
                merged.append(s)
        spells = merged
    return spells


_receiver = None


def receiver_params():
    global _receiver
    if _receiver is None:
        _receiver = load_params()
    return _receiver


def parse_match(job):
    league, match_id, date, home, away = job
    params = receiver_params()
    with open(os.path.join(DATA_ROOT, "events", f"{match_id}.json")) as f:
        events = [e for e in json.load(f) if e["period"] != 5]
    by_id = {e["id"]: e for e in events}

    length = defaultdict(float)
    for e in events:
        length[e["period"]] = max(length[e["period"]], _seconds(e["timestamp"]))
    offset, acc = {}, 0.0
    for p in sorted(length):
        offset[p], acc = acc, acc + length[p]
    clock = [(offset[e["period"]] + _seconds(e["timestamp"])) / 60 for e in events]
    end = acc / 60

    first = {}                                    # possession -> (period, minute, team)
    for e, t in zip(events, clock):
        first.setdefault(e["possession"], (e["period"], t, e["possession_team"]["id"]))

    out = []
    for team, opp, is_home in ((home, away, 1), (away, home, 0)):
        spells = _spells(events, team, clock, end)
        n = len(spells)
        pos, zone = np.zeros((n, P, len(POS)), np.float32), np.zeros((n, Z, len(ZONE)), np.float32)
        link, touch = np.zeros((n, P, P, len(LINK)), np.float32), np.zeros((n, P, Z), np.float32)
        now, orphans, received = {}, [], defaultdict(list)
        last_t = 0.0

        def tick(t):                              # credit minutes to the positions on the pitch
            nonlocal last_t
            for k, (_, a, b) in enumerate(spells):
                d = min(b, t) - max(a, last_t)
                if d > 0:
                    for q in set(now.values()):
                        pos[k, q, PI["minutes"]] += d
            last_t = max(last_t, t)

        for at, (e, t) in enumerate(zip(events, clock)):
            if e.get("team", {}).get("id") != team:
                continue
            kind = e["type"]["name"]
            if kind in ("Starting XI", "Tactical Shift"):
                tick(t)
                now = {q["player"]["id"]: q["position"]["id"] - 1 for q in e["tactics"]["lineup"]}
                continue
            player = e.get("player", {}).get("id")
            if kind == "Substitution":
                tick(t)
                if player in now:
                    now[e["substitution"]["replacement"]["id"]] = now.pop(player)
                continue
            loc = e.get("location")
            if kind not in ON_BALL or not loc or "position" not in e:
                continue

            k = next((i for i, s in enumerate(spells) if t < s[2]), n - 1)
            i, z = e["position"]["id"] - 1, zone_of(loc)
            pressed = bool(e.get("under_pressure"))
            ours = e["possession_team"]["id"] == team
            row, cell = pos[k, i], zone[k, z]
            row[[PI["touches"], PI["x"], PI["y"], PI["x2"], PI["y2"]]] += (1, loc[0], loc[1], loc[0] ** 2, loc[1] ** 2)
            cell[ZI["touches"]] += 1
            touch[k, i, z] += 1
            if pressed and ours and kind != "Shot":
                row[PI["pressured"]] += 1
                cell[ZI["pressured"]] += 1
            nxt = first.get(e["possession"] + 1)
            if (kind not in ("Carry", "Shot") and ours and nxt and nxt[2] != team
                    and nxt[0] == e["period"] and (nxt[1] - t) * 60 <= 5):
                row[PI["lost"]] += 1
                cell[ZI["lost"]] += 1

            if kind == "Carry":
                row[PI["carries"]] += 1
            elif kind == "Shot":
                xg = e["shot"].get("statsbomb_xg") or 0.0
                row[PI["shots"]] += 1; row[PI["xg"]] += xg
                cell[ZI["shots"]] += 1; cell[ZI["xg"]] += xg
            elif kind == "Pass":
                p = e["pass"]
                outcome, stop = p.get("outcome", {}).get("name"), p.get("end_location")
                done = outcome is None
                row[PI["passes"]] += 1
                row[PI["completed"]] += done
                row[PI["press_passes"]] += pressed
                row[PI["press_completed"]] += pressed and done
                row[PI["length"]] += p.get("length", 0.0)
                row[PI["forward"]] += bool(stop) and stop[0] - loc[0] > 5
                if done and stop and in_box(stop) and not in_box(loc):
                    row[PI["box"]] += 1
                    cell[ZI["box"]] += 1
                if not done and outcome not in ("Incomplete", "Out"):
                    continue                      # offside, injury clearance, unknown
                j = now.get(p.get("recipient", {}).get("id"))
                if j is None:
                    if stop and not done:
                        orphans.append((k, pressed, p.get("length", 0.0),
                                        describe(events, by_id, at, team, now.values())))
                    continue
                if j == i:
                    continue
                if done:
                    pos[k, j, PI["received"]] += 1
                    if stop:
                        received[j].append(stop[:2])
                link[k, i, j] += (1, not done, pressed, p.get("length", 0.0), 0)
        tick(end)

        # Failed passes that name no receiver: share each one over the likely receivers.
        orphans = [o for o in orphans if o[3][-1].any()]
        if orphans:
            spots = np.broadcast_to(usual_spots(received, params), (len(orphans), P, 2))
            for (k, pressed, dist, d), q in zip(orphans, probabilities([o[3] for o in orphans], spots, params)):
                link[k, d[0]] += q[:, None] * np.array((1, 1, pressed, dist, 1))

        out.append({
            "league": league, "match_id": match_id, "date": date, "team": team, "opp": opp, "home": is_home,
            "spells": [(f, float(b - a)) for f, a, b in spells],
            "pos": pos, "zone": zone, "link": link, "touch": touch, "minutes": end,
        })
    return out


def build(leagues=LEAGUES, workers=8):
    jobs = []
    for name, (comp, season) in leagues.items():
        with open(os.path.join(DATA_ROOT, "matches", str(comp), f"{season}.json")) as f:
            for m in json.load(f):
                jobs.append((name, m["match_id"], m["match_date"], m["home_team"]["home_team_id"],
                             m["away_team"]["away_team_id"]))
    jobs = [j for j in jobs if os.path.exists(os.path.join(DATA_ROOT, "events", f"{j[1]}.json"))]
    with Pool(workers) as pool:
        rows = [r for pair in pool.imap(parse_match, jobs, chunksize=8) for r in pair]
    rows.sort(key=lambda r: (r["date"], r["match_id"], -r["home"]))
    return rows


if __name__ == "__main__":
    rows = build()
    tmp = OUT_PATH + ".tmp"                       # swap in whole, so readers never see half a file
    with open(tmp, "wb") as f:
        pickle.dump(rows, f)
    os.replace(tmp, OUT_PATH)
    links = sum(r["link"][..., LI["attempts"]].sum() for r in rows)
    guess = sum(r["link"][..., LI["inferred"]].sum() for r in rows)
    print(f"{len(rows)} team-matches, {sum(len(r['spells']) for r in rows)} graphs -> {OUT_PATH} "
          f"({os.path.getsize(OUT_PATH) / 1e6:.0f} MB)")
    print(f"receiver estimated for {100 * guess / links:.1f}% of link attempts")
