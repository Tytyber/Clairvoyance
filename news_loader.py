import feedparser
from datetime import datetime

RSS_FEEDS = [

    "https://cointelegraph.com/rss",
    "https://news.google.com/rss/search?q=crypto",
    "https://news.google.com/rss/search?q=stock+market"
]


def load_news():

    news = []

    for url in RSS_FEEDS:

        feed = feedparser.parse(url)

        for entry in feed.entries:

            news.append({

                "title": entry.title,
                "time": datetime(*entry.published_parsed[:6])

            })

    return news