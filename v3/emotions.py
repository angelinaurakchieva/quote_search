import hashlib
import json
import re
from pathlib import Path

import numpy as np

from collections import Counter
from functools import cached_property
from tempfile import NamedTemporaryFile

from .data import words
from .search import MODEL_DIR, STEMMER, format_results
from .topics import HAPPINESS, context_strength


def fields():
    definitions = json.loads(Path(__file__).with_name("emotion_fields.json").read_text(encoding="utf-8"))
    # Ignore retired entries when upgrading a locally edited, older dictionary.
    return [{key: field[key] for key in ("id", "label", "words", "phrases")}
            for field in definitions]


def normalize(text):
    return " ".join(re.findall(r"[а-яa-z0-9]+", text.casefold().replace("ё", "е")))


def topic(text):
    short = re.sub(
        r"^(?:(?:найди|покажи|подбери|найти) )?(?:(?:мне )?(?:отрывки|цитаты|цитату|фрагменты|фрагмент|отрывок) )?(?:на тему |по теме |про |обо |об |о )",
        "", normalize(text),
    )
    return re.sub(
        r"^(?:(?:найди |покажи )?(?:цитаты|отрывок|фрагменты) )?(?:где|когда) (?:герой|героиня|герою|героине|человек|человеку) (?:испытывает |чувствует |было )?",
        "", short,
    )


INFLECTED = {
    "interest": "интересе", "amusement": "веселье", "pride": "гордости",
    "joy": "радости", "pleasure": "удовольствии", "contentment": "удовлетворенности",
    "admiration": "восхищении", "love": "любви", "relief": "облегчении",
    "compassion": "сострадании", "sadness": "печали", "guilt": "вине",
    "regret": "сожалении", "shame": "стыде", "disappointment": "разочаровании",
    "fear": "страхе", "disgust": "отвращении", "contempt": "презрении",
    "hate": "ненависти", "anger": "гневе",
}

# Optional evidence that a change has already taken place. A physical movement
# or an isolated word naming danger is insufficient. Embeddings score every row.
RELIEF_CHANGE = re.compile(
    r"\b(?:отлегло|полегчало|(?:стало|сделалось)\s+(?:(?:вдруг|гораздо|заметно|как бы|дышать|на душе|на сердце)\s+){0,3}(?:легче|спокойнее)"
    r"|(?:свободн\w*\s+вздохнул[аи]?|(?:перев[её]л[аи]?\s+дух|вздохнул[аи]?)\s+свободн\w*)"
    r"|(?:тяжесть|камень|груз|гора)\s+(?:словно\s+)?(?:свалил\w*|упал\w*|спал\w*)\s+с\s+(?:души|сердца|плеч)"
    r"|(?:вс[её]|тяжесть|груз)\s+с\s+плеч\s+(?:слетел\w*|свалил\w*|спал\w*)"
    r"|(?:камень|груз|тяжесть)\s+с\s+(?:души|сердца|плеч)\s+(?:упал\w*|свалил\w*|спал\w*)"
    r"|(?:отошло|отпустило)\s+(?:у\s+\w+\s+)?от\s+сердца"
    r"|(?:страх|тревога|напряжение|опасения)\s+(?:наконец\s+)?(?:прош[её]л\w*|прошл\w*|рассеял\w*|отступил\w*|отпустил\w*|спал\w*)"
    r"|(?:почувствовал[аи]?|испытал[аи]?|вздохнул[аи]?\s+с)\s+(?:больш\w*\s+|огромн\w*\s+)?облегчени\w*)\b",
    re.IGNORECASE,
)
RELIEF_UNREALIZED = re.compile(
    r"\b(?:если\s+бы|хоть\s+бы|лишь\s+бы|чтобы|надеял\w*|хотел\w*)\b[^,;:.!?]{0,45}$|\bне\s+(?:особенно\s+)?$",
    re.IGNORECASE,
)


NEGATION = re.compile(
    r"\b(?:не|нет|никогда|без|лиш\w*|отсутств\w*|исчез\w*|"
    r"прекратил\w*|больше\s+не)\b",
    re.IGNORECASE,
)
DOUBLE_NEGATION = re.compile(
    r"\b(?:нельзя|невозможно|не\s+мог(?:у|ла|ли|ло)?|"
    r"не\s+мож(?:ет|ем|ете|но))\s+не\b",
    re.IGNORECASE,
)
DOUBLE_NEGATION_SCOPE = re.compile(
    r"\b(?:нельзя|невозможно|не\s+мог(?:у|ла|ли|ло)?|"
    r"не\s+мож(?:ет|ем|ете|но))\s+не(?:\s+\w+){0,2}\s*$",
    re.IGNORECASE,
)
POSITIVE_IDIOM = re.compile(
    r"\bне\s+помнить\s+себя\s+от\s+(?:радости|счастья|восторга)\b",
    re.IGNORECASE,
)


def affirmative_content(text):
    """Remove a double-negative operator while keeping the affirmed emotion."""
    return DOUBLE_NEGATION.sub("", normalize(text), count=1).strip()


def has_negation(text):
    short = POSITIVE_IDIOM.sub("", affirmative_content(text))
    return bool(NEGATION.search(short))


def negated_fields(query, fields):
    result = set()
    for field in fields:
        if negation_evidence(query, field) == -1:
            result.add(field["id"])
    return result


def negation_evidence(text, field):
    """Return -1 for a negative/absence context, 1 for positive context, 0 otherwise."""
    for sentence in re.split(r"[.!?…]", text):
        normalized_sentence = normalize(sentence)
        terms = [field["label"], *field["words"], *field["phrases"]]
        inflected = INFLECTED.get(field["id"])
        if inflected:
            terms.append(inflected)

        for term in terms:
            normalized_term = normalize(term)
            if not normalized_term or normalized_term not in normalized_sentence:
                continue
            position = normalized_sentence.find(normalized_term)
            before = normalized_sentence[max(0, position - 32):position]
            after = normalized_sentence[
                position + len(normalized_term):
                position + len(normalized_term) + 20
            ]
            if DOUBLE_NEGATION_SCOPE.search(before):
                return 1
            negated_before = bool(re.search(
                r"(?:^|\s)(?:не|нет|никогда\s+не|без)\s*(?:\w+\s*){0,2}$",
                before,
            ))
            negated_after = bool(re.search(
                r"^\s+(?:не\s+(?:был[аои]?|стал[аои]?|чувствовал[аи]?|"
                r"испытывал[аи]?|знал[аи]?|станет|может)|больше\s+не)",
                after,
            ))
            if negated_before or negated_after:
                return -1
            return 1
    return 0


def has_relief_change(text):
    for match in RELIEF_CHANGE.finditer(text):
        before = text[max(0, match.start() - 50):match.start()]
        after = text[match.end():match.end() + 12]
        if not RELIEF_UNREALIZED.search(before) and not re.match(r"\s+(?:бы|ли)\b", after):
            return True
    return False


def word_evidence(encoder, rows, definitions, probes):
    """Embed a representative form of each Russian stem with the same ONNX model."""
    documents = [words(row["text"]) for row in rows]
    freq = Counter(w for doc in documents for w in doc if len(w) >= 3)
    forms = sorted(freq, key=lambda w: (-freq[w], w))
    roots = dict(zip(forms, STEMMER.stemWords(forms)))
    representatives = {}
    for word in forms:
        representatives.setdefault(roots[word], word)
    keys = list(representatives)
    positions = {key: i for i, key in enumerate(keys)}
    docs = []
    document_forms = []
    for document in documents:
        forms_by_root = {}
        for word in document:
            if word in roots:
                forms_by_root.setdefault(positions[roots[word]], word)
        document_forms.append(forms_by_root)
        docs.append(set(forms_by_root))
    document_freq = Counter(i for doc in docs for i in doc)
    result = np.zeros((len(docs), len(definitions)), dtype=np.float32)
    width = max((len(word) for word in forms), default=1)
    best_words = np.full((len(docs), len(definitions)), "", dtype=f"<U{width}")
    if not keys:
        return result, best_words
    vectors = encoder.encode(list(representatives.values()), "query")
    offset = 0
    for col, field in enumerate(definitions):
        terms = [field["label"], *field["words"]]
        chosen = [offset + i for i, term in enumerate(terms) if " " not in term
                  and not (field["id"] == "guilt" and term.casefold() == "вина")]
        offset += len(terms) + len(field["phrases"])
        if not chosen:
            continue
        similarities = (vectors @ probes[chosen].T).max(axis=1)
        for i, doc in enumerate(docs):
            ids = [j for j in doc if document_freq[j] <= max(4, len(docs) * 0.15)]
            if ids:
                best = np.sort(similarities[ids])[-2:]
                result[i, col] = 0.7 * best[-1] + 0.3 * best.mean()
                winner = max(ids, key=lambda j: similarities[j])
                best_words[i, col] = document_forms[i][winner]
    return result, best_words


class EmotionSearch:
    def __init__(self, semantic):
        self.encoder = semantic.e5
        self.rows = semantic.fragments
        self.passages = self.encoder.index
        self.fields = fields()
        self.field_ids = [field["id"] for field in self.fields]
        self.names = {}
        self.groups = {}
        expressions = []
        for field in self.fields:
            key = field["id"]
            terms = [field["label"], *field["words"], *field["phrases"]]
            self.groups[key] = slice(len(expressions), len(expressions) + len(terms))
            expressions.extend(terms)
            for term in [*terms, INFLECTED[key]]:
                self.names[normalize(term)] = key
        self.names.update({"совесть": "guilt", "совести": "guilt", "раскаянии": "guilt"})
        signature = json.dumps(self.fields, ensure_ascii=False) + self.encoder.fingerprint + "word-e5-v2"
        key = hashlib.sha256(signature.encode()).hexdigest()[:20]
        cache = MODEL_DIR / f"emotions-{key}.npz"
        if cache.is_file():
            with np.load(cache, allow_pickle=False) as data:
                self.probes = data["probes"]
                self.local_scores = data["local_scores"]
                self.local_words = data["local_words"]
        else:
            self.probes = self.encoder.encode(expressions, "query")
            self.local_scores, self.local_words = word_evidence(
                self.encoder, self.rows, self.fields, self.probes)
            with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as tmp:
                np.savez_compressed(tmp, probes=self.probes, local_scores=self.local_scores,
                                    local_words=self.local_words)
            Path(tmp.name).replace(cache)
        self.happiness_context = np.array([context_strength(HAPPINESS, r["text"]) for r in self.rows])
        self.background = self.passages @ self.probes.mean(axis=0)

    @cached_property
    def relief_expressions(self):
        return np.array([has_relief_change(row["text"]) for row in self.rows])

    def select(self, query, vector):
        short = affirmative_content(topic(query))
        if short in {"счастье", "счастья", "счастии", "счастьи"}:
            return {"joy": 0.75, "contentment": 0.15, "amusement": 0.10}
        if short in self.names:
            return {self.names[short]: 1.0}
        paired = short.split(" и ")
        if len(paired) > 1 and all(part in self.names for part in paired):
            keys = set(self.names[p] for p in paired)
            return {k: 1 / len(keys) for k in sorted(keys)}
        # Keep specific narrative queries and explicit negation intact.
        if (len(short.split()) > 12
            or re.search(r"\b(кто|почему|где|когда)\b", normalize(query))
            or negated_fields(query, self.fields)):
            return {}
        if len(short.split()) <= 8 and has_relief_change(short):
            return {"relief": 1.0}
        mentioned = {self.names[word] for word in short.split()
                     if word in self.names and len(word) >= 4 and word != "вина"}
        if len(mentioned) == 1 and len(short.split()) <= 6:
            return {mentioned.pop(): 1.0}
        affinities = self.probes @ vector
        ranked = []
        for key, group in self.groups.items():
            near = np.sort(affinities[group])[-3:]
            ranked.append((float(0.65 * near[-1] + 0.35 * near.mean()), key))
        ranked.sort(reverse=True)
        best, key = ranked[0]
        if best >= 0.85 and best - ranked[1][0] >= 0.008:
            return {key: 1.0}
        return {}

    def predict(self, query, top_k):
        short = topic(query)
        positive_content = affirmative_content(short or query)
        vector = self.encoder.encode([positive_content], "query")[0]
        selected = self.select(query, vector)
        if not selected and short != query:
            vector = self.encoder.encode([query], "query")[0]
        query_cosines = self.passages @ vector
        diagnostic_cosines = query_cosines
        scores = query_cosines.copy()
        negated = negated_fields(query, self.fields)
        if negated:
            negation_scores = np.zeros_like(scores)
            for row_index, row in enumerate(self.rows):
                evidence = sum(
                    negation_evidence(row["text"], field)
                    for field in self.fields
                    if field["id"] in negated
                )
                negation_scores[row_index] = evidence
            scores = scores - 2.5 * negation_scores
        if selected:
            field_scores = np.zeros_like(scores)
            for key, weight in selected.items():
                # Every field expression contributes; the strongest two allow
                # an individual scene to express one particular shade of feeling.
                similarities = self.passages @ self.probes[self.groups[key]].T
                strongest = np.partition(similarities, -2, axis=1)[:, -2:].mean(axis=1)
                field_scores += weight * (0.60 * strongest + 0.40 * similarities.mean(axis=1))
            diagnostic_cosines = field_scores
            # Suppress broadly similar passages and combine evidence on comparable scales.
            dense = 0.25 * scores + 0.75 * field_scores - 0.65 * self.background
            local = sum(w * self.local_scores[:, self.field_ids.index(k)] for k, w in selected.items())
            scores = (0.65 * (dense - dense.mean()) / max(float(dense.std()), 1e-6)
                      + 0.35 * (local - local.mean()) / max(float(local.std()), 1e-6))
            if "relief" in selected:
                scores += 4.0 * selected["relief"] * self.relief_expressions
            if short in {"счастье", "счастья", "счастии", "счастьи"}:
                scores += self.happiness_context * 1.25
        order = np.argsort(-scores, kind="stable")[:top_k]
        for i in order:
            print(
                f"cos={diagnostic_cosines[i]:.3f} | final_score={scores[i]:.3f} | "
                f"{self.rows[i]['text'][:120]}"
            )
        results = format_results([(self.rows[i], float(scores[i])) for i in order])
        if selected:
            for result, row_index in zip(results["results"], order):
                key = max(
                    selected,
                    key=lambda field_id: selected[field_id]
                    * self.local_scores[row_index, self.field_ids.index(field_id)],
                )
                word = self.local_words[row_index, self.field_ids.index(key)]
                result["matched_word"] = str(word) or None
        return results
