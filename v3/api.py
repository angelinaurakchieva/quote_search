"""Точки подключения к веб-приложению. Вызывайте predict один раз на запрос."""
from functools import lru_cache
import re

from .search import Search, searchable, stub, supported, validate
from .topics import TopicSearch, topic_for, topic_words
from .emotions import EmotionSearch, normalize, topic


@lru_cache(maxsize=1)
def load_search():
    return Search("e5")


@lru_cache(maxsize=1)
def load_topics():
    return TopicSearch(load_search())


@lru_cache(maxsize=1)
def load_emotions():
    return EmotionSearch(load_search())


def predict(query: str, top_k: int) -> dict:
    query = validate(query, top_k)
    if not supported(query) or not searchable(query):
        return {"results": []}
    if topic_words(query) in {"совесть", "совести"}:
        return load_topics().predict(query, top_k, topic_for(query))
    if (re.match(r"^(где|кто|почему|когда|как|найди сцену|в какой главе)\b", query.casefold())
            and topic(query) == normalize(query)):
        return load_search().predict(query, top_k)
    return load_emotions().predict(query, top_k)


__all__ = ["predict", "stub"]
