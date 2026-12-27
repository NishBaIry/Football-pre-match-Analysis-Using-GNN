"""
Pure graph-analysis helpers used by the dashboard builder. No I/O, no torch.

Conventions:
  adj            : n x n list of lists, adj[i][j] = passes/min from node i to node j
  edge list      : [{"src_idx", "dst_idx", "weight"}, ...]
  node list      : [{"idx", "x", "y", ...}, ...]  (x,y on a 120x80 pitch)
"""

import networkx as nx

from .constants import PITCH_LENGTH, PITCH_WIDTH


def edges_from_adj(adj: list, min_weight: float = 0.0) -> list:
    """Flatten an adjacency matrix into a directed edge list (drops near-zero edges)."""
    edges = []
    n = len(adj)
    for i in range(n):
        for j in range(n):
            w = adj[i][j]
            if i != j and w > min_weight:
                edges.append({"src_idx": i, "dst_idx": j, "weight": round(w, 4)})
    return edges


def importance_scores(adj: list) -> list:
    """Weighted degree (in + out passes/min) per node -> raw float per node index."""
    n = len(adj)
    scores = []
    for i in range(n):
        out_w = sum(adj[i][j] for j in range(n) if j != i)
        in_w = sum(adj[j][i] for j in range(n) if j != i)
        scores.append(round(out_w + in_w, 4))
    return scores


def striker_threat_scores(shot_data_by_idx: dict, n: int, attacking_idxs: set,
                          w_xg: float = 1.0) -> list:
    """
    Per-node goal threat = open-play goals + w_xg * open-play xG, scored only for
    attacking nodes (midfield + forwards; defenders/GK stay 0.0 since their goals
    are set-piece noise). This complements passing centrality, which structurally
    under-rates strikers -- the terminal node of an attack rather than a hub.

    shot_data_by_idx[idx] = {"goals": int, "xg": float, "shots": int}
    Returns raw per-node float; normalization to 0..1 happens in the build.
    """
    scores = [0.0] * n
    for idx in range(n):
        if idx not in attacking_idxs:
            continue
        d = shot_data_by_idx.get(idx)
        if not d:
            continue
        scores[idx] = round(d["goals"] + w_xg * d["xg"], 4)
    return scores


def critical_node_indices(adj: list, k: int = 2) -> list:
    """
    Top-k nodes by betweenness centrality on the weighted passing graph -- the
    positions most of the team's build-up routes through ("neutralize these").
    Stronger pass links = shorter distance, so distance = 1 / weight.
    """
    n = len(adj)
    G = nx.DiGraph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(n):
            if i != j and adj[i][j] > 0:
                G.add_edge(i, j, distance=1.0 / adj[i][j])

    if G.number_of_edges() == 0:
        return []

    bc = nx.betweenness_centrality(G, weight="distance", normalized=True)
    ranked = sorted(bc.items(), key=lambda kv: kv[1], reverse=True)
    # Keep only nodes that actually carry flow (betweenness > 0)
    return [idx for idx, score in ranked[:k] if score > 0]


def tag_home_away(edges_home: list, edges_away: list, threshold: float = 0.0) -> list:
    """
    Merge home and away edge lists, tagging each edge home_only / away_only / shared.
    threshold filters out negligible links before comparing.
    """
    def to_map(edges):
        return {
            (e["src_idx"], e["dst_idx"]): e["weight"]
            for e in edges
            if e["weight"] > threshold
        }

    home = to_map(edges_home)
    away = to_map(edges_away)

    merged = []
    for key in set(home) | set(away):
        in_home, in_away = key in home, key in away
        tag = "shared" if (in_home and in_away) else ("home_only" if in_home else "away_only")
        merged.append({
            "src_idx": key[0],
            "dst_idx": key[1],
            "home_weight": round(home.get(key, 0.0), 4),
            "away_weight": round(away.get(key, 0.0), 4),
            "weight": round(max(home.get(key, 0.0), away.get(key, 0.0)), 4),
            "tag": tag,
        })
    return merged


def dominance_zones(nodes_a: list, edges_a: list, nodes_b: list, edges_b: list,
                    grid: int = 3, margin: float = 1.2) -> list:
    """
    Split the pitch into a grid x grid set of zones and decide, per zone, which
    team has more passing presence. Team B attacks the other way, so it is turned
    around (x -> L - x, y -> W - y): its left side meets A's right side, and A's attacking third overlaps B's defensive third -- i.e. "where can A
    attack into B's weakness."

    owner: "a" (green, A dominates) / "b" (red, B dominates) / "contested" (yellow)
    """
    cell_w = PITCH_LENGTH / grid
    cell_h = PITCH_WIDTH / grid

    def zone_of(x, y):
        col = min(int(x / cell_w), grid - 1)
        row = min(int(y / cell_h), grid - 1)
        return row, col

    def accumulate(nodes, edges, mirror=False):
        pos = {nd["idx"]: (nd["x"], nd["y"]) for nd in nodes}
        strength = [[0.0] * grid for _ in range(grid)]
        for e in edges:
            if e["src_idx"] not in pos or e["dst_idx"] not in pos:
                continue
            x1, y1 = pos[e["src_idx"]]
            x2, y2 = pos[e["dst_idx"]]
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            if mirror:
                mx, my = PITCH_LENGTH - mx, PITCH_WIDTH - my
            r, c = zone_of(mx, my)
            strength[r][c] += e["weight"]
        return strength

    sa = accumulate(nodes_a, edges_a, mirror=False)
    sb = accumulate(nodes_b, edges_b, mirror=True)

    zones = []
    for r in range(grid):
        for c in range(grid):
            a, b = sa[r][c], sb[r][c]
            if a > margin * b:
                owner = "a"
            elif b > margin * a:
                owner = "b"
            else:
                owner = "contested"
            zones.append({
                "row": r, "col": c,
                "x0": round(c * cell_w, 1), "y0": round(r * cell_h, 1),
                "x1": round((c + 1) * cell_w, 1), "y1": round((r + 1) * cell_h, 1),
                "a_strength": round(a, 3), "b_strength": round(b, 3),
                "owner": owner,
            })
    return zones
