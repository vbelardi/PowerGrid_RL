import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GATConv, global_mean_pool


class GAT(nn.Module):
    def __init__(self, node_feat_dim, edge_feat_dim, hidden_dim=64, n_layers=2, heads=4, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.dropout = dropout
        
        # First GAT layer
        self.first_conv = GATConv(
            node_feat_dim, 
            hidden_dim // heads, 
            heads=heads, 
            dropout=dropout,
            edge_dim=edge_feat_dim
        )
        self.first_norm = nn.LayerNorm(hidden_dim)
        
        # Additional GAT layers
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(n_layers - 1):
            self.convs.append(GATConv(
                hidden_dim, 
                hidden_dim // heads, 
                heads=heads, 
                dropout=dropout,
                edge_dim=edge_feat_dim
            ))
            self.norms.append(nn.LayerNorm(hidden_dim))
        
        # Edge feature encoding
        self.edge_enc = nn.Linear(edge_feat_dim, hidden_dim)
        self.edge_norm = nn.LayerNorm(hidden_dim)
        
        # Actor network for edge selection
        self.actor = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        
        # Critic network for value estimation
        self.critic = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, data: Data):
        x, edge_index, edge_attr, batch = (
            data.x,
            data.edge_index,
            data.edge_attr,
            data.batch,
        )
        
        # Node attention layers
        x = F.elu(self.first_norm(self.first_conv(x, edge_index, edge_attr)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        for conv, norm in zip(self.convs, self.norms):
            x = F.elu(norm(conv(x, edge_index, edge_attr)))
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Edge features
        e = F.elu(self.edge_norm(self.edge_enc(edge_attr)))
        
        # Edge representation for action selection
        src, dst = edge_index
        edge_repr = torch.cat([x[src], x[dst], e], dim=1)
        logits = self.actor(edge_repr).squeeze(-1)
        
        # Graph-level representation for critic
        graph_emb = global_mean_pool(x, batch)
        value = self.critic(graph_emb).squeeze(-1)
        
        return logits, value
