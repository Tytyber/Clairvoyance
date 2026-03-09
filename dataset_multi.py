import torch
from torch.utils.data import Dataset
import numpy as np


class MultiAssetDataset(Dataset):

    def __init__(self, asset_data, seq_len):

        assets = list(asset_data.keys())

        arrays = []

        for a in assets:

            arrays.append(asset_data[a].values)

        data = np.stack(arrays, axis=1)

        self.X = []
        self.y = []

        for i in range(len(data) - seq_len - 1):

            seq = data[i:i+seq_len]

            target = data[i+seq_len]

            self.X.append(seq)
            self.y.append(target)

        self.X = torch.tensor(np.array(self.X), dtype=torch.float32)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32)

    def __len__(self):

        return len(self.X)

    def __getitem__(self, i):

        return self.X[i], self.y[i]