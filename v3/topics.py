"""Расширение коротких запросов по тематическим полям."""
from dataclasses import dataclass
import re

from .data import words
from .search import Search, format_results

CANDIDATE_LIMIT = 30
SENTENCE_BREAK = re.compile(r"(?<=[.!?…])\s+")
TOPIC_PREFIXES = (("цитаты", "на", "тему"), ("цитата", "на", "тему"),
                  ("фрагменты", "про"), ("фрагменты", "о"), ("цитаты", "про"),
                  ("цитаты", "о"), ("цитаты", "об"), ("цитата", "про"),
                  ("цитата", "о"), ("цитата", "об"), ("про",), ("о",), ("об",))


@dataclass(frozen=True)
class Facet:
    keywords: str
    phrase: str


@dataclass(frozen=True)
class Topic:
    aliases: tuple[str, ...]
    facets: tuple[Facet, ...]
    direct: re.Pattern
    contextual: re.Pattern
    weak: re.Pattern
    exclude: re.Pattern | None = None


def patterns(*variants):
    return re.compile("|".join(f"(?:{variant})" for variant in variants), re.IGNORECASE)


HAPPINESS = Topic(
    aliases=("счастье", "счастьи", "счастии", "счастья", "радость", "радости",
             "тихая радость", "веселье", "весельи", "веселья", "ликование"),
    facets=(
        Facet("счастье радость восторг ликование веселье", "ликование"),
        Facet("свидание встреча объятия улыбка", "радость встречи"),
        Facet("довольство покой улыбка", "тихая радость"),
        Facet("облегчение легко плеч слетело", "камень с души упал"),
    ),
    direct=patterns(
        r"\b(?:безмерн\w*|бесконечн\w*|невыразим\w*|неописанн\w*)\s+(?:счаст\w*|радост\w*|восторг\w*)",
        r"\b(?:засвет\w*|сия\w*|блест\w*|заблест\w*)[^.!?;]{0,45}\b(?:счаст\w*|радост\w*)",
        r"\b(?:вздрогн\w*|вскрик\w*|подпрыгн\w*|заплак\w*|улыбн\w*)[^.!?;]{0,32}\bот\s+(?:радост\w*|счаст\w*|восторг\w*)",
        r"\b(?:был[аио]?|стал[аио]?)\s+(?:очень\s+)?(?:рад[аы]?|счастлив\w*)\b",
        r"\b(?:радость|радости|счастье|счастья)\s+(?:свидани\w*|встреч\w*|возвращени\w*)",
    ),
    contextual=patterns(
        r"\bвс[её]\s+с\s+плеч\s+(?:слет\w*|свал\w*)",
        r"\b(?:у\s+него|у\s+не[её]|на\s+душе|на\s+сердце)\b[^.!?;]{0,48}\b(?:стало\s+легко|отлегло|размягчилось\s+сердце)",
        r"\b(?:сердце|душа)\s+[^.!?;]{0,25}\b(?:ожил\w*|оттая\w*|размягч\w*)",
        r"\bс\s+(?:каким-то\s+|великим\s+)?(?:счастьем|радостью)\s+(?:глядел\w*|смотрел\w*|обнимал\w*|улыбал\w*|гляд\w*)",
    ),
    weak=patterns(
        r"\b(?:чувствовал\w*|испытал\w*|переживал\w*)[^.!?;]{0,37}\b(?:радост\w*|счаст\w*|восторг\w*)",
        r"\b(?:радост\w*|счаст\w*)[^.!?;]{0,40}\b(?:улыб\w*|обня\w*|обним\w*|смех\w*|заплак\w*)",
        r"\b(?:отлегло|полегчало)\b",
        r"\b(?:радовался|радовалась|ликовал\w*)\b",
    ),
    exclude=patterns(r"\b(?:только\s+бы|лишь\s+бы|если\s+бы|быть\s+бы)\b"),
)

CONSCIENCE = Topic(
    aliases=("совесть", "совести", "раскаяние", "раскаянии", "угрызения совести",
             "угрызениях совести", "муки совести", "муках совести"),
    facets=(
        Facet("совесть угрызения зазор", "угрызения совести"),
        Facet("раскаяние стыд мучиться виноват", "не простить себе"),
        Facet("совесть долг кровь право нравственный", "поступить по совести"),
        Facet("прощения простить виноват каяться", "загладить вину"),
    ),
    direct=patterns(
        r"\bугрызен\w*\s+совест\w*",
        r"\bсовест\w*[^.!?;]{0,28}\b(?:мучи\w*|щекот\w*|перешаг\w*|преступ\w*|разреш\w*)",
        r"\b(?:угрыза\w*|долг\w*|мучи\w*|кровь|перешаг\w*)[^.!?;]{0,30}\bсовест\w*",
        r"\b(?:глубоко|искренне|горько)\s+(?:раска\w*|ка[яюе]\w*)",
        r"\b(?:полном|искреннем|глубоком)\s+раскаяни\w*",
    ),
    contextual=patterns(
        r"\bне\s+прощу\s+себе\b",
        r"\b(?:мне|ему|ей|было|стало)\s+стыдно\s+(?:за|что)\b",
        r"\b(?:вспомин\w*|воспоминан\w*|помнил\w*)[^.!?;]{0,65}\b(?:гадок|стыд\w*|виноват\w*|низок)\b",
        r"\b(?:умоля\w*|молил\w*)[^.!?;]{0,45}\bпростить\b",
        r"\b(?:виноват\w*|вина|раска\w*)[^.!?;]{0,55}\b(?:простить|прощения)\b",
        r"\b(?:нравственн\w*\s+(?:запрет\w*|вопрос\w*)|нравственн\w*\s+разрешени\w*\s+вопрос\w*)",
    ),
    weak=patterns(
        r"\b(?:раскаяни\w*|раскаял\w*)\b",
        r"\b(?:человек\w*|право|по)\b[^.!?;]{0,12}\bсовест\w*",
        r"\bсовесть\b[^.!?;]{0,25}\b(?:спокойн\w*|покойн\w*)",
    ),
)

TOPICS = (HAPPINESS, CONSCIENCE)
TOPIC_BY_ALIAS = {alias: topic for topic in TOPICS for alias in topic.aliases}


def topic_words(query):
    tokens = tuple(words(query))
    for prefix in TOPIC_PREFIXES:
        if tokens[:len(prefix)] == prefix:
            tokens = tokens[len(prefix):]
            break
    return " ".join(tokens)


def topic_for(query):
    return TOPIC_BY_ALIAS.get(topic_words(query))


def context_strength(topic, text):
    # Проверяем соседство маркеров в предложении, а не во всём абзаце.
    sentences = SENTENCE_BREAK.split(text)
    if topic.exclude is not None:
        sentences = [sentence for sentence in sentences if not topic.exclude.search(sentence)]
    for strength, rule in ((3, topic.direct), (2, topic.contextual), (1, topic.weak)):
        if any(rule.search(sentence) for sentence in sentences):
            return strength
    return 0


class TopicSearch:
    def __init__(self, semantic):
        self.semantic = semantic
        self.lexical = Search("bm25", fragments=semantic.fragments)
        self.contexts = {
            topic.aliases[0]: [(fragment, strength) for fragment in semantic.fragments
                   if (strength := context_strength(topic, fragment["text"]))]
            for topic in TOPICS
        }

    def rank(self, query, top_k, topic):
        query = topic_words(query)
        lexical_queries = (query, *(facet.keywords for facet in topic.facets))
        semantic_queries = (query, *(facet.phrase for facet in topic.facets))
        lexical = self.best_ranks(self.lexical, lexical_queries)
        semantic = self.best_ranks(self.semantic, semantic_queries)
        ranked = []
        for fragment, strength in self.contexts[topic.aliases[0]]:
            candidate_id = fragment["id"]
            lexical_rank = lexical.get(candidate_id, 0.0)
            semantic_rank = semantic.get(candidate_id, 0.0)
            # Нерелевантное предложение не проходит из-за одного высокого сходства E5.
            if strength == 1 and not (lexical_rank or semantic_rank):
                continue
            score = 0.66 * (strength / 3) + 0.19 * lexical_rank + 0.15 * semantic_rank
            ranked.append((fragment, score))
        ranked.sort(key=lambda candidate: -candidate[1])
        return ranked[:top_k]

    @staticmethod
    def best_ranks(retriever, queries):
        scores = {}
        for query in queries:
            for rank, (fragment, _) in enumerate(retriever.rank(query, CANDIDATE_LIMIT), 1):
                candidate = fragment["id"]
                signal = 5 / (4 + rank)
                scores[candidate] = max(signal, scores.get(candidate, 0.0))
        return scores

    def predict(self, query, top_k, topic):
        return format_results(self.rank(query, top_k, topic))
