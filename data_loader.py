import yfinance as yf
import pandas as pd


def load_assets(assets):

    data = {}

    for a in assets:

        df = yf.download(
            a,
            interval="1h",
            period="60d"
        )

        df = df.dropna()

        data[a] = df

    return data