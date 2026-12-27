"""
Who was a failed pass meant for? Probabilities over the passer's teammates on the pitch.

StatsBomb leaves the receiver blank on some failed passes. A 14-weight formula (a
conditional logit) scores each teammate from: how often this position aims at them,
where the pass ended, which opponent won the ball, how close they usually stand to the
line of the pass, its height and length, and whether it went out.

Learned from failed passes that DO name a receiver, in matches before CUTOFF only.
Run from the project root:  ./venv/bin/python -m preprocessing.receiver_model
"""

import json
import os
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

CUTOFF = "2016-02-15"
PARAMS_PATH = "./checkpoints/receiver.npz"
P, NOBODY = 25, 25                 # positions 0..24; 25 = no opponent found on the ball
WON_IT = {"Interception", "Ball Recovery", "Block", "Duel", "Clearance", "Ball Receipt*", "Goal Keeper"}
NEXT_ON_IT = (WON_IT - {"Ball Receipt*"}) | {"Pass", "Carry"}
FAILED = ("Incomplete", "Out")
CLUES = ["habit", "end_fit", "who_won_it", "distance", "distance2", "off_line", "beyond_end", "short_of_end",
         "out", "high", "length", "out_x_distance", "high_x_distance", "won_x_off_line"]


def ball_winner(events, by_id, n, team) -> int:
    """Position index of the opponent who won the ball after the pass at events[n]."""
    hit = None
    for ref in events[n].get("related_events", []):
        x = by_id.get(ref)
        if x and x.get("team", {}).get("id") != team and "position" in x and x["type"]["name"] in WON_IT:
            hit = x
    if hit is None:
        for x in events[n + 1:n + 7]:
            if x.get("team", {}).get("id") != team and "position" in x and x["type"]["name"] in NEXT_ON_IT:
                hit = x
                break
    return hit["position"]["id"] - 1 if hit else NOBODY


def describe(events, by_id, n, team, on_pitch) -> tuple:
    """What features() needs to know about the failed pass at events[n]."""
    e = events[n]
    p = e["pass"]
    i = e["position"]["id"] - 1
    mask = np.zeros(P, bool)
    mask[list(on_pitch)] = True
    mask[i] = False
    return (i, e["location"][:2], p["end_location"][:2], p["outcome"]["name"] == "Out",
            p.get("height", {}).get("id") == 3, ball_winner(events, by_id, n, team), mask)


def usual_spots(received, params):
    """(P, 2): where each position receives in this match, pulled towards its average."""
    out = params["spot"].copy()
    for j, pts in received.items():
        out[j] = (np.sum(pts, 0) + 5 * out[j]) / (len(pts) + 5)
    return out


def features(passes, spots, params):
    """passes: list of describe() tuples; spots: (N, P, 2). Returns (N, P, 14) and the mask."""
    i, start, end, out, high, won, mask = (np.array(c) for c in zip(*passes))
    start, end = start.astype(float), end.astype(float)
    line = end - start
    length = np.hypot(*line.T) + 1e-6
    u = (line / length[:, None])[:, None]
    v = spots - end[:, None]
    dist = np.hypot(v[..., 0], v[..., 1])
    along = (v * u).sum(-1)
    off = np.abs(v[..., 0] * u[..., 1] - v[..., 1] * u[..., 0])
    g = end[:, None] - params["end_mean"]
    fit = -0.5 * np.einsum("npa,pab,npb->np", g, params["end_prec"], g) - 0.5 * params["end_logdet"] + 6
    wide = lambda a: np.broadcast_to(np.asarray(a, float)[:, None], dist.shape)
    x = np.stack([params["habit"][i], fit, params["won"][:, won].T, dist / 20, (dist / 20) ** 2, off / 15,
                  np.maximum(along, 0) / 20, np.maximum(-along, 0) / 20, wide(out), wide(high), wide(length / 40),
                  wide(out) * dist / 20, wide(high) * dist / 20, wide(won < NOBODY) * off / 15], -1)
    return x, mask


def probabilities(passes, spots, params):
    """(N, P), each row sums to 1 over the teammates on the pitch."""
    x, mask = features(passes, spots, params)
    s = np.where(mask, x @ params["weights"], -np.inf)
    s = np.exp(s - s.max(1, keepdims=True))
    return s / s.sum(1, keepdims=True)


def load_params(path=PARAMS_PATH):
    with np.load(path) as f:
        return {k: f[k] for k in f.files}


# ---------------------------------------------------------------- learning

def _read(job):
    """Named failed passes and reception points from one match."""
    from preprocessing.build_match_graphs import DATA_ROOT
    league, match_id = job
    with open(os.path.join(DATA_ROOT, "events", f"{match_id}.json")) as f:
        events = [e for e in json.load(f) if e["period"] != 5]
    by_id = {e["id"]: e for e in events}
    now, got, passes = defaultdict(dict), defaultdict(lambda: defaultdict(list)), []
    pairs = np.zeros((P, P))
    for n, e in enumerate(events):
        kind, team, player = e["type"]["name"], e.get("team", {}).get("id"), e.get("player", {}).get("id")
        if kind in ("Starting XI", "Tactical Shift"):
            now[team] = {q["player"]["id"]: q["position"]["id"] - 1 for q in e["tactics"]["lineup"]}
        elif kind == "Substitution" and player in now[team]:
            now[team][e["substitution"]["replacement"]["id"]] = now[team].pop(player)
        elif kind == "Pass" and "position" in e and e["pass"].get("end_location"):
            p, i = e["pass"], e["position"]["id"] - 1
            outcome = p.get("outcome", {}).get("name")
            j = now[team].get(p.get("recipient", {}).get("id"))
            if j is None or j == i or (outcome is not None and outcome not in FAILED):
                continue
            if outcome is None:
                got[team][j].append(p["end_location"][:2])
            else:
                pairs[i, j] += 1          # habit of FAILED passes; completed ones follow another pattern
                passes.append((team, j, describe(events, by_id, n, team, now[team].values())))
    return league, passes, {t: dict(v) for t, v in got.items()}, pairs


def _table(matches, params):
    rows, spots, y = [], [], []
    for _, passes, got, _ in matches:
        where = {t: usual_spots(got.get(t, {}), params) for t in {p[0] for p in passes}}
        for t, j, d in passes:
            rows.append(d); spots.append(where[t]); y.append(j)
    x, mask = features(rows, np.stack(spots), params)
    return x, mask, np.array(y)


def fit(matches, epochs=20, seed=0):
    import torch
    pairs = 1 + sum(m[3] for m in matches)
    won, ends = np.ones((P, NOBODY + 1)), defaultdict(list)
    spot_sum, spot_n = np.zeros((P, 2)), np.zeros(P)
    for _, passes, got, _ in matches:
        for _, j, d in passes:
            won[j, d[5]] += 1
            ends[j].append(d[2])
        for by_pos in got.values():
            for j, pts in by_pos.items():
                spot_sum[j] += np.sum(pts, 0); spot_n[j] += len(pts)
    spot = spot_sum / np.maximum(spot_n, 1)[:, None]
    shared = np.cov(np.vstack([np.array(v) for v in ends.values()]).T)
    mean, prec, logdet = np.zeros((P, 2)), np.zeros((P, 2, 2)), np.zeros(P)
    for j in range(P):
        v = np.array(ends.get(j, [spot[j]]))
        n = len(v)
        mean[j] = (v.sum(0) + 20 * spot[j]) / (n + 20)
        cov = ((np.cov(v.T) if n > 2 else shared) * n + 30 * shared) / (n + 30)
        prec[j], logdet[j] = np.linalg.inv(cov), np.linalg.slogdet(cov)[1]
    params = {"habit": np.log(pairs / pairs.sum(1, keepdims=True)), "won": np.log(won / won.sum(1, keepdims=True)),
              "spot": spot, "end_mean": mean, "end_prec": prec, "end_logdet": logdet}

    x, mask, y = _table(matches, params)
    torch.manual_seed(seed)
    x, off, y = torch.tensor(x, dtype=torch.float32), ~torch.tensor(mask), torch.tensor(y)
    w = torch.zeros(len(CLUES), requires_grad=True)
    opt = torch.optim.AdamW([w], lr=5e-3, weight_decay=1e-3)
    for _ in range(epochs):
        for b in torch.randperm(len(y)).split(1024):
            loss = torch.nn.functional.cross_entropy((x[b] @ w).masked_fill(off[b], -1e9), y[b])
            opt.zero_grad(); loss.backward(); opt.step()
    params["weights"] = w.detach().numpy().astype(float)
    return params


def score(matches, params):
    x, mask, y = _table(matches, params)
    s = np.where(mask, x @ params["weights"], -np.inf)
    q = np.exp(s - s.max(1, keepdims=True)); q /= q.sum(1, keepdims=True)
    order, top = np.argsort(-q, 1), q.max(1)
    hit = order[:, 0] == y
    bins = np.minimum((top * 10).astype(int), 9)
    gaps = [(np.mean(bins == b), top[bins == b].mean(), hit[bins == b].mean()) for b in np.unique(bins)]
    return {"n": len(y), "first": hit.mean(), "top3": (order[:, :3] == y[:, None]).any(1).mean(),
            "logloss": -np.log(q[np.arange(len(y)), y] + 1e-12).mean(),
            "calibration": sum(w * abs(p - h) for w, p, h in gaps), "bins": gaps}


def main():
    from preprocessing.build_match_graphs import DATA_ROOT, LEAGUES
    jobs = []
    for name, (comp, season) in LEAGUES.items():
        with open(os.path.join(DATA_ROOT, "matches", str(comp), f"{season}.json")) as f:
            jobs += [(name, m["match_id"]) for m in json.load(f) if m["match_date"] < CUTOFF]
    with Pool(8) as pool:
        matches = pool.map(_read, jobs, chunksize=8)
    print(f"{len(matches)} matches before {CUTOFF}, {sum(len(m[1]) for m in matches)} failed passes with a named receiver")
    for held in LEAGUES:
        r = score([m for m in matches if m[0] == held], fit([m for m in matches if m[0] != held]))
        print(f"  unseen {held:8s} n={r['n']:6d}  first choice {100 * r['first']:.1f}%  top 3 {100 * r['top3']:.1f}%  "
              f"log loss {r['logloss']:.3f}  calibration error {100 * r['calibration']:.1f}%")
    print("  last league, share / said / true: " + "  ".join(f"{w:.2f}/{p:.2f}/{h:.2f}" for w, p, h in r["bins"]))
    params = fit(matches)
    np.savez_compressed(PARAMS_PATH, **params)
    print("weights: " + ", ".join(f"{n} {w:+.2f}" for n, w in zip(CLUES, params["weights"])))
    print(f"saved {PARAMS_PATH} ({os.path.getsize(PARAMS_PATH) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
