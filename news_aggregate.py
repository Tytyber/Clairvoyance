import numpy as np
from datetime import timedelta


def aggregate_news(news, times):

    vectors = []

    for t in times:

        window = []

        for n in news:

            delta = abs((t - n["time"]).total_seconds())

            if delta < 86400:

                window.append(n)

        if len(window) == 0:

            vectors.append(np.zeros(384))

        else:

            embeddings = np.array([n["embedding"] for n in window])

            vectors.append(embeddings.mean(axis=0))

    return np.array(vectors)