import torch
import torch.nn as nn

from transformer_encoder import TemporalEncoder
from graph_layer import GraphLayer
from diffusion import DiffusionModel


class QuantDiffusionModel(nn.Module):

    def __init__(self, feature_dim, assets):

        super().__init__()

        self.assets = assets

        self.encoder = TemporalEncoder(feature_dim)

        self.graph = GraphLayer(128)

        self.diffusion = DiffusionModel(128)

        self.head = nn.Linear(128, assets)

    def forward(self, price_seq, adj):

        B,T,A,F = price_seq.shape

        x = price_seq.reshape(B*A, T, F)

        h = self.encoder(x)

        h = h.reshape(B,A,128)

        h = self.graph(h,adj)

        h = h.mean(dim=1)

        h = self.diffusion(h)

        out = self.head(h)

        return out