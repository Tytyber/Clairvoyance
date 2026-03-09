from sentence_transformers import SentenceTransformer
from transformers import pipeline


embed_model = SentenceTransformer("all-MiniLM-L6-v2")

sentiment_model = pipeline(
    "sentiment-analysis",
    model="ProsusAI/finbert"
)


def process_news(news):

    texts = [n["title"] for n in news]

    embeddings = embed_model.encode(texts)

    sentiments = sentiment_model(texts)

    for i in range(len(news)):

        news[i]["embedding"] = embeddings[i]

        label = sentiments[i]["label"]

        if label == "positive":
            score = 1
        elif label == "negative":
            score = -1
        else:
            score = 0

        news[i]["sentiment"] = score

    return news