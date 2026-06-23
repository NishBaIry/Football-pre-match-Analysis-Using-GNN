import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GraphConv, global_mean_pool

NODE_FEATURE_DIM = 28  # 25 pos one-hot + completion + avg_zone + avg_pass_length
HIDDEN_DIM = 64
NUM_CLASSES = 3


class TacticalGNN(nn.Module):
    # GraphConv (Morris et al.) instead of SAGEConv: same inductive, message-passing
    # family — works on unseen graphs — but it accepts edge_weight, which SAGEConv
    # silently drops. The edge weights (passes-per-minute) are the core tactical
    # signal, so they MUST reach the convolutions.
    def __init__(self):
        super().__init__()
        self.conv1 = GraphConv(NODE_FEATURE_DIM, HIDDEN_DIM)
        self.conv2 = GraphConv(HIDDEN_DIM, HIDDEN_DIM)
        self.classifier = nn.Linear(HIDDEN_DIM, NUM_CLASSES)
        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x, edge_index, batch, edge_weight=None):
        x = self.conv1(x, edge_index, edge_weight)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.conv2(x, edge_index, edge_weight)
        x = F.relu(x)
        x = global_mean_pool(x, batch)
        x = self.dropout(x)
        return self.classifier(x)
