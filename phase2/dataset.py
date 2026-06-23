import pickle
import torch
from torch_geometric.data import Data, InMemoryDataset

from label_utils import assign_label

STATSBOMB_POSITION_IDS = [
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
    12, 13, 14, 15, 16, 17, 18, 19, 20,
    21, 22, 23, 24, 25,
]
POS_ID_TO_ONE_HOT_IDX = {pid: i for i, pid in enumerate(STATSBOMB_POSITION_IDS)}
NUM_POSITIONS = len(STATSBOMB_POSITION_IDS)  # 25
NODE_FEATURE_DIM = NUM_POSITIONS + 3  # 28: one-hot + completion_rate + avg_zone + avg_pass_length
PASS_LENGTH_NORM = 50.0  # yards; scales avg pass length (~17-33) to ~0-1, comparable to other feats


def _one_hot(pos_id: int) -> list:
    vec = [0.0] * NUM_POSITIONS
    idx = POS_ID_TO_ONE_HOT_IDX.get(pos_id, -1)
    if idx >= 0:
        vec[idx] = 1.0
    return vec


def _graph_to_data(graph: dict) -> Data | None:
    label = assign_label(graph["match_stats"])
    if label is None:
        return None

    position_to_idx = graph["position_to_idx"]
    idx_to_pos = {v: k for k, v in position_to_idx.items()}
    n = len(position_to_idx)
    node_feats = graph["node_features"]
    adj = graph["adj_mat"]

    x_rows = []
    for node_idx in range(n):
        pos_id = idx_to_pos[node_idx]
        oh = _one_hot(pos_id)
        comp_rate, avg_zone, avg_len = node_feats[node_idx]
        x_rows.append(oh + [comp_rate, avg_zone, avg_len / PASS_LENGTH_NORM])

    x = torch.tensor(x_rows, dtype=torch.float)

    src, dst, weights = [], [], []
    for i in range(n):
        for j in range(n):
            if adj[i][j] > 0:
                src.append(i)
                dst.append(j)
                weights.append(adj[i][j])

    if not src:
        return None

    edge_index = torch.tensor([src, dst], dtype=torch.long)
    edge_attr = torch.tensor(weights, dtype=torch.float).unsqueeze(1)
    y = torch.tensor([label], dtype=torch.long)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, y=y)


class TacticalDataset(InMemoryDataset):
    def __init__(self, pkl_path: str):
        super().__init__(root=None)
        with open(pkl_path, "rb") as f:
            raw_graphs = pickle.load(f)

        data_list = []
        for g in raw_graphs:
            d = _graph_to_data(g)
            if d is not None:
                data_list.append(d)

        self.data, self.slices = self.collate(data_list)

    def len(self):
        return self.slices["x"].size(0) - 1

    def get(self, idx):
        return super().get(idx)
