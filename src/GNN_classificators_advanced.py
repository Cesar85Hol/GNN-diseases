# gnn_models_advanced.py
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.nn import (
    GINConv, GINEConv, NNConv, RGCNConv,
    GCN2Conv, TransformerConv, global_mean_pool
)

# ---------------------------
# GIN
# ---------------------------
class GINGraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.4):
        super().__init__()
        mlp1 = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        mlp2 = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels, hidden_channels),
        )
        self.conv1 = GINConv(mlp1)
        self.conv2 = GINConv(mlp2)
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, **kwargs):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# ---------------------------
# GINE (edge_attr)
# ---------------------------
class GINEGraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim=1, dropout=0.4):
        super().__init__()
        nn1 = nn.Sequential(nn.Linear(in_channels, hidden_channels), nn.ReLU(),
                            nn.Linear(hidden_channels, hidden_channels))
        nn2 = nn.Sequential(nn.Linear(hidden_channels, hidden_channels), nn.ReLU(),
                            nn.Linear(hidden_channels, hidden_channels))
        self.conv1 = GINEConv(nn1, edge_dim=edge_dim)
        self.conv2 = GINEConv(nn2, edge_dim=edge_dim)
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, edge_attr=None, **kwargs):
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# ---------------------------
# GCNII (GCN2Conv)
# ---------------------------
class GCN2GraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_layers=2, alpha=0.1, theta=0.5, dropout=0.4):
        super().__init__()
        self.lin_in = nn.Linear(in_channels, hidden_channels)
        self.convs = nn.ModuleList([
            GCN2Conv(hidden_channels, alpha=alpha, theta=theta, layer=i+1)
            for i in range(num_layers)
        ])
        self.lin_out = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, edge_weight=None, **kwargs):
        x = F.relu(self.lin_in(x))
        x0 = x
        for conv in self.convs:
            x = conv(x, x0, edge_index, edge_weight=edge_weight)
            x = F.relu(x)
            x = F.dropout(x, self.dropout, training=self.training)
        x = global_mean_pool(x, batch)
        return self.lin_out(x)


# ---------------------------
# NNConv
# ---------------------------
class NNConvGraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, edge_dim=1, dropout=0.4):
        super().__init__()
        net = nn.Sequential(
            nn.Linear(edge_dim, hidden_channels * in_channels),
            nn.ReLU(),
            nn.Linear(hidden_channels * in_channels, hidden_channels * in_channels),
        )
        self.conv1 = NNConv(in_channels, hidden_channels, net)
        self.conv2 = NNConv(hidden_channels, hidden_channels, net)
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, edge_attr=None, **kwargs):
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# ---------------------------
# R-GCN
# ---------------------------
class RGCNGraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 num_relations=4, dropout=0.4):
        super().__init__()
        self.conv1 = RGCNConv(in_channels, hidden_channels, num_relations)
        self.conv2 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, edge_type=None, **kwargs):
        x = F.relu(self.conv1(x, edge_index, edge_type))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_type))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# ---------------------------
# GRNFormer (TransformerConv)
# ---------------------------
class GRNFormerGraphClassifier(nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels,
                 heads=4, edge_dim=1, dropout=0.4):
        super().__init__()
        self.conv1 = TransformerConv(
            in_channels, hidden_channels // heads,
            heads=heads, edge_dim=edge_dim, dropout=dropout
        )
        self.conv2 = TransformerConv(
            hidden_channels, hidden_channels // heads,
            heads=heads, edge_dim=edge_dim, dropout=dropout
        )
        self.lin = nn.Linear(hidden_channels, out_channels)
        self.dropout = dropout

    def forward(self, x, edge_index, batch, edge_attr=None, **kwargs):
        if edge_attr is not None and edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)
        x = F.relu(self.conv1(x, edge_index, edge_attr))
        x = F.dropout(x, self.dropout, training=self.training)
        x = F.relu(self.conv2(x, edge_index, edge_attr))
        x = global_mean_pool(x, batch)
        return self.lin(x)