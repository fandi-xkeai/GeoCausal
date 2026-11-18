"""GCN predictor used in the paper's main experiments.

The backbone follows the registered-module implementation of NetDeconf.
The unused propensity head is retained to preserve initialization and checkpoint compatibility.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.linear = nn.Linear(input_dim, output_dim)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        return self.linear(torch.sparse.mm(adjacency, x))


class GeoCausalPredictor(nn.Module):


    def __init__(
        self, input_dim: int, hidden_dim: int = 100, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.gcn = nn.ModuleList(
            [
                GraphConvolution(input_dim, hidden_dim),
                GraphConvolution(hidden_dim, hidden_dim),
            ]
        )
        self.head0 = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(2)]
        )
        self.head1 = nn.ModuleList(
            [nn.Linear(hidden_dim, hidden_dim) for _ in range(2)]
        )
        self.pred0 = nn.Linear(hidden_dim, 1)
        self.pred1 = nn.Linear(hidden_dim, 1)
        self.propensity = nn.Linear(hidden_dim, 1)
        self.dropout = dropout

    def forward(
        self, x: torch.Tensor, adjacency: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        representation = x
        for layer in self.gcn:
            representation = F.relu(layer(representation, adjacency))
            representation = F.dropout(
                representation, self.dropout, training=self.training
            )
        y0_hidden = representation
        y1_hidden = representation
        for layer0, layer1 in zip(self.head0, self.head1):
            y0_hidden = F.dropout(
                F.relu(layer0(y0_hidden)), self.dropout, training=self.training
            )
            y1_hidden = F.dropout(
                F.relu(layer1(y1_hidden)), self.dropout, training=self.training
            )
        return {
            "representation": representation,
            "y0": self.pred0(y0_hidden).squeeze(-1),
            "y1": self.pred1(y1_hidden).squeeze(-1),
            "propensity": torch.sigmoid(self.propensity(representation)).squeeze(-1),
        }
