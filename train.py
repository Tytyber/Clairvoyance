import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import *

from data_loader import load_assets
from features import add_features
from dataset_multi import MultiAssetDataset
from model import QuantDiffusionModel


def build_graph(data):

    import numpy as np

    corr = np.corrcoef(data.T)

    corr[np.isnan(corr)] = 0

    return torch.tensor(corr,dtype=torch.float32)


def train():

    raw = load_assets(ASSETS)

    data = {}

    for k,v in raw.items():

        data[k] = add_features(v)

    dataset = MultiAssetDataset(data,SEQ_LEN)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True
    )

    feature_dim = list(data.values())[0].shape[1]

    model = QuantDiffusionModel(
        feature_dim,
        len(ASSETS)
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LR
    )

    adj = torch.eye(len(ASSETS)).to(DEVICE)

    for epoch in range(EPOCHS):

        total = 0

        for x,y in tqdm(loader):

            x = x.to(DEVICE)

            y = y[:,:,3].to(DEVICE)

            pred = model(x,adj)

            loss = ((pred - y)**2).mean()

            optimizer.zero_grad()

            loss.backward()

            optimizer.step()

            total += loss.item()

        print("epoch",epoch,"loss",total)

    torch.save(model.state_dict(),"model.pt")


if __name__ == "__main__":

    train()