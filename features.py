import numpy as np


def add_features(df):

    df["log_return"] = np.log(df["Close"] / df["Close"].shift(1))

    df["ma10"] = df["Close"].rolling(10).mean()
    df["ma20"] = df["Close"].rolling(20).mean()

    df["volatility"] = df["log_return"].rolling(10).std()

    df = df.dropna()

    return df