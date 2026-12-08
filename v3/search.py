"""Лексические ранжировщики и семантический поиск multilingual E5."""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from snowballstemmer import stemmer

from .data import DATA, read_json, words

MODEL = "intfloat/multilingual-e5-small"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
MODEL_FILE = "model_qint8_avx512_vnni.onnx"
TOKENIZER = "tokenizer.json"
MODEL_DIR = DATA / "e5"
ASSET_HASHES = Path("benchmark/model_assets.json")
METHODS = ("tfidf", "bm25", "e5")
K1, B = 1.5, 0.75
STEMMER = stemmer("russian")
SEED = 42
MAX_QUERY = 500
MAX_K = 20

def validate(query, top_k):
    if not isinstance(query, str):
        raise ValueError("query должен быть строкой")
    if type(top_k) is not int or not 1 <= top_k <= MAX_K:
        raise ValueError("top_k должен быть целым числом от 1 до 20")
    if len(query) > MAX_QUERY:
        raise ValueError("Длина query превышает 500 символов")
    return " ".join(query.split())


def supported(query):
    letters = [char for char in query if char.isalpha()]
    return bool(letters) and sum(bool(re.fullmatch(r"[а-яёА-ЯЁ]", c)) for c in letters) * 2 >= len(letters)


@lru_cache(maxsize=1)
def _known_stems():
    fragments = read_json(DATA / "fragments.json")
    vocabulary = {stem for fragment in fragments for stem in stems(fragment["text"])}
    for field in read_json(Path(__file__).with_name("emotion_fields.json")):
        terms = [field["label"], *field["words"], *field["phrases"]]
        vocabulary.update(stems(" ".join(terms)))
    return vocabulary


def is_gibberish(query):
    tokens = [word for word in words(query) if len(word) >= 3]
    if not tokens:
        return False
    vocabulary = _known_stems()
    known = sum(stem in vocabulary for stem in stems(" ".join(tokens)))
    unknown = len(tokens) - known
    if len(tokens) == 1:
        return len(tokens[0]) >= 8 and unknown > 0
    return sum(map(len, tokens)) >= 12 and unknown / len(tokens) >= 0.8


def searchable(query):
    return len(query) < 50 and not is_gibberish(query)


def stub(query, top_k):
    query = validate(query, top_k)
    return {"results": []} if not supported(query) or not searchable(query) else {"results": [{
        "text": "Демонстрационный фрагмент для проверки интерфейса.",
        "score": 0.0, "work": "Заглушка", "chapter": "Проверка подключения",
        "matched_word": None,
    }]}


def stems(text):
    return STEMMER.stemWords(words(text.replace("ё", "е").replace("Ё", "Е")))


def digest(path):
    with path.open("rb") as file:
        from hashlib import file_digest
        return file_digest(file, "sha256").hexdigest()


def prepare_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for name, expected in read_json(ASSET_HASHES).items():
        path = MODEL_DIR / name
        if not path.exists():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/onnx/{name}"
            request = Request(url, headers={"User-Agent": "V3QuoteSearchCourse/1.0"})
            with TemporaryDirectory(dir=MODEL_DIR) as temporary:
                downloaded = Path(temporary) / name
                with urlopen(request, timeout=120) as response, downloaded.open("wb") as output:
                    shutil.copyfileobj(response, output)
                if digest(downloaded) != expected:
                    raise ValueError(f"Неверная контрольная сумма: {name}")
                downloaded.replace(path)
        elif digest(path) != expected:
            raise ValueError(f"Локальный файл повреждён: {path}")


class E5:
    def __init__(self, fragments):
        from onnxruntime import InferenceSession, SessionOptions, set_seed
        from tokenizers import Tokenizer

        for name in (MODEL_FILE, TOKENIZER):
            if not (MODEL_DIR / name).is_file():
                raise FileNotFoundError("Сначала выполните python -m v3 prepare")
        set_seed(SEED)
        options = SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self.session = InferenceSession(str(MODEL_DIR / MODEL_FILE), options, providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / TOKENIZER))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=1, pad_token="<pad>")
        fingerprint = sha256(("\0".join(f["text"] for f in fragments)
                              + REVISION + MODEL_FILE + "mean-256-v1").encode()).hexdigest()[:20]
        self.fingerprint = fingerprint
        cache = MODEL_DIR / f"passages-{fingerprint}.npy"
        if cache.exists():
            self.index = np.load(cache, allow_pickle=False)
        else:
            self.index = self.encode([f["text"] for f in fragments], "passage")
            with NamedTemporaryFile(dir=MODEL_DIR, delete=False) as temporary:
                np.save(temporary, self.index, allow_pickle=False)
            Path(temporary.name).replace(cache)

    def encode(self, texts, prefix):
        ordered = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        batches = []
        for start in range(0, len(ordered), 16):
            batch = [f"{prefix}: {texts[i]}" for i in ordered[start:start + 16]]
            encoded = self.tokenizer.encode_batch(batch)
            inputs = {
                "input_ids": np.array([item.ids for item in encoded], dtype=np.int64),
                "attention_mask": np.array([item.attention_mask for item in encoded], dtype=np.int64),
                "token_type_ids": np.array([item.type_ids for item in encoded], dtype=np.int64),
            }
            output = self.session.run(None, {k: v for k, v in inputs.items() if k in self.input_names})[0]
            mask = inputs["attention_mask"][:, :, None]
            pooled = (output * mask).sum(1) / mask.sum(1)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            batches.append(pooled.astype("float32"))
        return np.concatenate(batches)[np.argsort(ordered)]

    def scores(self, query):
        encoded = self.encode([query], "query")[0]
        return np.clip(self.index @ encoded, -1.0, 1.0)


def format_results(ranked):
    return {"results": [{"text": fragment["text"], "score": round(score, 8),
                         "work": fragment["work"], "chapter": fragment["chapter"],
                         "matched_word": None}
                        for fragment, score in ranked]}


class Search:
    def __init__(self, method, *, fragments=None):
        self.fragments = (read_json(DATA / "fragments.json") if fragments is None else fragments)
        self.method = method
        texts = [item["text"] for item in self.fragments]
        if method == "tfidf":
            self.vectorizer = TfidfVectorizer(tokenizer=stems, token_pattern=None)
            self.index = self.vectorizer.fit_transform(texts)
        elif method == "bm25":
            self.bags = [Counter(stems(text)) for text in texts]
            freq = Counter(word for bag in self.bags for word in bag)
            self.idf = {word: np.log1p((len(self.bags) - count + 0.5) / (count + 0.5))
                        for word, count in freq.items()}
            lengths = np.array([sum(bag.values()) for bag in self.bags])
            self.penalty = K1 * (1 - B + B * lengths / lengths.mean())
        elif method == "e5":
            self.e5 = E5(self.fragments)
        else:
            raise ValueError(f"Неизвестный метод: {method}")

    def scores(self, query):
        if self.method == "tfidf":
            return (self.index @ self.vectorizer.transform([query]).T).toarray().ravel()
        if self.method == "bm25":
            scores = np.zeros(len(self.bags))
            for term in sorted(set(stems(query))):
                if term not in self.idf:
                    continue
                counts = np.array([bag.get(term, 0) for bag in self.bags])
                scores += self.idf[term] * counts * (K1 + 1) / (counts + self.penalty)
            return scores
        return self.e5.scores(query)

    def rank(self, query, top_k):
        scores = self.scores(query)
        order = np.argsort(-scores, kind="stable")

        if self.method != "e5":
            order = order[scores[order] > 0]

        return [(self.fragments[i], float(scores[i])) for i in order[:top_k]]

    def predict(self, query, top_k):
        query = validate(query, top_k)
        if not supported(query) or not searchable(query):
            return {"results": []}
        return format_results(self.rank(query, top_k))
