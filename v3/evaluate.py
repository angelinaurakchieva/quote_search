"""Сравнение на фиксированном наборе запросов и выгрузка результатов по каждому запросу."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import platform
from statistics import mean, median
from time import perf_counter, perf_counter_ns

import numpy as np

from .data import DATA, SPLITS, read_json, write_json
from .search import METHODS, SEED, Search

QUERIES = Path("benchmark/queries.tsv")
NEGATIVES = Path("benchmark/negative_pairs.tsv")
SELECTION = Path("benchmark/selected.json")
K = 5


def read_queries(fragments):
    parts = {f["id"]: f["section"].split("-")[0] for f in fragments}
    with QUERIES.open(encoding="utf-8") as source:
        queries = list(csv.DictReader(source, delimiter="\t"))
    query_ids = set()
    targets = set()
    for row in queries:
        row["relevant"] = row["relevant"].split(",")
        if row["id"] in query_ids:
            raise ValueError(f"Повтор ID запроса: {row['id']}")
        for fragment in row["relevant"]:
            if SPLITS[parts[fragment]] != row["split"] or fragment in targets:
                raise ValueError(f"Ошибка разбиения или повтор цели: {fragment}")
        targets.update(row["relevant"])
        query_ids.add(row["id"])
    return queries


def read_negatives(queries, fragments):
    reference = {q["id"]: set(q["relevant"]) for q in queries if q["split"] == "test"}
    negative = {qid: set() for qid in reference}
    ids = {f["id"] for f in fragments}
    if NEGATIVES.exists():
        with NEGATIVES.open(encoding="utf-8") as source:
            for row in csv.DictReader(source, delimiter="\t"):
                qid, fragment = row["query_id"], row["fragment_id"]
                if fragment not in ids or fragment in reference[qid]:
                    raise ValueError(f"Некорректное отрицательное суждение: {qid}, {fragment}")
                negative[qid].add(fragment)
    return negative


def evaluate(retriever, queries, negatives):
    cases, hit, reciprocal, times = [], [], [], []
    matrix = Counter({"tp": 0, "fp": 0, "tn": 0, "fn": 0, "unjudged_top": 0})
    for query in queries:
        start = perf_counter_ns()
        ranked = retriever.rank(query["query"], K)
        times.append((perf_counter_ns() - start) / 1_000_000)
        found = [f["id"] for f, _ in ranked]
        positive = set(query["relevant"])
        negative = negatives.get(query["id"], set())
        rank = next((i for i, fragment in enumerate(found, 1) if fragment in positive), None)
        hit.append(int(rank is not None))
        reciprocal.append(1 / rank if rank else 0.0)
        matrix["tp"] += len(set(found) & positive)
        matrix["fn"] += len(positive - set(found))
        matrix["fp"] += len(set(found) & negative)
        matrix["tn"] += len(negative - set(found))
        matrix["unjudged_top"] += len(set(found) - (positive | negative))
        cases.append({"id": query["id"], "query": query["query"], "expected": query["relevant"],
                      "top": [{"id": f["id"], "score": round(s, 8)} for f, s in ranked],
                      "first_known_relevant_rank": rank})
    counts = {"queries": len(queries), "hits": sum(hit), "hit_at_5": round(mean(hit), 6),
              "mrr_at_5": round(mean(reciprocal), 6), "search_median_ms": round(median(times), 3)}
    return {"metrics": counts, "matrix": dict(matrix), "cases": cases}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("pilot", "dev", "test"), required=True)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.split == "test" and not SELECTION.exists():
        parser.error("Сначала зафиксируйте выбор методом evaluate --split dev")
    np.random.seed(SEED)
    fragments = read_json(DATA / "fragments.json")
    all_queries = read_queries(fragments)
    negatives = read_negatives(all_queries, fragments)
    queries = [q for q in all_queries if q["split"] == args.split]
    report = {"split": args.split, "top_k": K, "seed": SEED, "python": platform.python_version(),
              "query_file_sha256": sha256(QUERIES.read_bytes()).hexdigest(),
              "versions": {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "lxml",
                                                   "snowballstemmer", "onnxruntime", "tokenizers")},
              "runs": {}}
    for method in args.methods:
        start = perf_counter()
        retriever = Search(method)
        setup = perf_counter() - start
        run = evaluate(retriever, queries, negatives)
        run["setup_s"] = round(setup, 3)
        report["runs"][method] = run
        print(method, run["metrics"], flush=True)
    if args.split == "dev" and set(args.methods) == set(METHODS):
        winner = max(METHODS, key=lambda m: (report["runs"][m]["metrics"]["hit_at_5"],
                                             report["runs"][m]["metrics"]["mrr_at_5"]))
        proposed = {"method": winner, "split": "dev", "selection": "hit_at_5, mrr_at_5, METHODS order"}
        if SELECTION.exists() and read_json(SELECTION) != proposed:
            raise ValueError("Репликация dev дала другой выбор; исследуйте расхождение")
        write_json(SELECTION, proposed)
    write_json(args.out or DATA / "runs" / f"{args.split}.json", report)


if __name__ == "__main__":
    main()
