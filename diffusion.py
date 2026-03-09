import torch
import torch.nn as nn


class DiffusionModel(nn.Module):

    def __init__(self, dim):

        super().__init__()

        self.net = nn.Sequential(

            nn.Linear(dim,256),
            nn.ReLU(),

            nn.Linear(256,256),
            nn.ReLU(),

            nn.Linear(256,dim)
        )

    def forward(self,x):

        return self.net(x)