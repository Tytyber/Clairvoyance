import torch
import torch.nn as nn


class TemporalEncoder(nn.Module):

    def __init__(self, feature_dim):

        super().__init__()

        self.embedding = nn.Linear(feature_dim,128)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=128,
            nhead=8,
            dim_feedforward=256,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=4
        )

    def forward(self,x):

        x = self.embedding(x)

        x = self.transformer(x)

        return x[:,-1]