import torch
import torch.nn as nn


class GraphLayer(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.linear = nn.Linear(dim, dim)

    def forward(self, x, adj):

        h = torch.matmul(adj, x)

        h = self.linear(h)

        return torch.relu(h)