import torch

from config import *
from data_loader import load_assets
from features import add_features
from model import QuantDiffusionModel


def predict():

    raw = load_assets(ASSETS)

    data = {}

    for k,v in raw.items():

        data[k] = add_features(v)

    arrays = []

    for a in ASSETS:

        arrays.append(data[a].values[-SEQ_LEN:])

    seq = torch.tensor(arrays).permute(1,0,2)

    seq = seq.unsqueeze(0).float()

    feature_dim = arrays[0].shape[1]

    model = QuantDiffusionModel(
        feature_dim,
        len(ASSETS)
    )

    model.load_state_dict(torch.load("model.pt"))

    adj = torch.eye(len(ASSETS))

    pred = model(seq,adj)

    print("predicted returns")

    for i,a in enumerate(ASSETS):

        print(a,pred[0,i].item())


if __name__ == "__main__":

    predict()