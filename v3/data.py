"""Получение корпуса и сборка детерминированного индекса фрагментов."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import statistics
import time
import unicodedata
from urllib.parse import quote
from urllib.request import Request, urlopen

from lxml import html

DATA = Path("data")
SOURCES = Path("benchmark/source_revisions.json")
TITLE = "Преступление и наказание"
PAGE = "Преступление_и_наказание_(Достоевский)"
HOST = "https://ru.wikisource.org"
ROMAN = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII")
SECTIONS = [
    (f"{part}-{chapter}", f"{PAGE}/Часть_{ROMAN[part-1]}/Глава_{ROMAN[chapter-1]}")
    for part, count in enumerate((7, 7, 6, 6, 5, 8), 1)
    for chapter in range(1, count + 1)
] + [(f"E-{i}", f"{PAGE}/Эпилог/{ROMAN[i-1]}") for i in (1, 2)]
SPLITS = {"1": "pilot", "2": "pilot", "3": "dev", "4": "test",
          "5": "test", "6": "test", "E": "test"}
PUNCT = str.maketrans({"\u00ad": "", "\u200b": "", "\ufeff": "",
                       "\u2011": "-", "\u200c": "", "\u200d": ""})


def get(url):
    request = Request(url, headers={"User-Agent": "V3QuoteSearchCourse/1.0 (academic project)"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=35) as response:
                return response.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def chapter_page(section, title, fixed):
    cache = DATA / "chapters" / f"{section}.json"
    if cache.exists():
        chapter = read_json(cache)
        if fixed is None or chapter["revision"] == fixed["revision"]:
            return chapter
    url = f"{HOST}/wiki/{quote(title)}"
    if fixed:
        url = f'{HOST}/w/index.php?oldid={fixed["revision"]}'
    page = get(url)
    revision = int(re.search(rb'"wgRevisionId":(\d+)', page)[1])
    if fixed and revision != fixed["revision"]:
        raise ValueError(f"{section}: получена неожиданная редакция")
    tree = html.fromstring(page)
    paragraphs = tree.xpath(
        '//*[@id="mw-content-text"]//*[contains(concat(" ",normalize-space(@class)," ")," text ")]//p'
    )
    if len(paragraphs) < 8:
        raise ValueError(f"{section}: найдено только {len(paragraphs)} абзацев")
    for paragraph in paragraphs:
        for node in paragraph.xpath('.//sup[contains(@class,"reference")]'):
            node.drop_tree()
    result = {"section": section, "revision": revision,
              "paragraphs": [p.text_content().strip("\n") for p in paragraphs]}
    write_json(cache, result)
    return result


def canonical_hash(chapter):
    return sha256(json.dumps(chapter["paragraphs"], ensure_ascii=False).encode()).hexdigest()


def words(text):
    return re.findall(r"[а-яё]+", text.casefold())


def normalize(text, repairs):
    nfc = unicodedata.normalize("NFC", text)
    repairs["unicode_composition"] += text != nfc
    plain = nfc.translate(PUNCT)
    repairs["invisible_or_nonstandard_hyphen"] += plain != nfc
    repairs["typographic_spaces"] += any(c in plain for c in "\u00a0\u2002\u2003\u2009\u202f\u2007")
    repairs["line_breaks_tabs_repeated_spaces"] += bool(re.search(r"[\r\n\t]| {2,}", plain))
    return " ".join(plain.split())


def sections_from(paragraphs, repairs):
    current = []
    length = 0
    for raw in paragraphs:
        paragraph = normalize(raw, repairs)
        if not words(paragraph):
            repairs["empty_or_nonalphabetic"] += 1
            continue
        # Delimit very long paragraphs at sentence boundaries; cap a single long sentence separately.
        units = re.split(r'(?<=[.!?…])\s+(?=[А-ЯЁ«—])', paragraph) if len(paragraph) > 850 else [paragraph]
        for unit in units:
            while len(unit) > 850:
                boundary = unit.rfind(" ", 0, 850)
                boundary = boundary if boundary > 0 else 850
                piece, unit = unit[:boundary], unit[boundary:].lstrip()
                if current:
                    yield " ".join(current)
                    current, length = [], 0
                yield piece
            if current and length + len(unit) + 1 > 650:
                yield " ".join(current)
                current, length = [], 0
            current.append(unit)
            length += len(unit) + 1
            if length >= 310:
                yield " ".join(current)
                current, length = [], 0
    if current:
        yield " ".join(current)


def build(chapters):
    repairs, by_split, by_chapter = Counter(), Counter(), Counter()
    seen = set()
    fragments = []
    candidates = 0
    for chapter in chapters:
        section = chapter["section"]
        part, number = section.split("-")
        label = (f"Эпилог, {ROMAN[int(number)-1]}" if part == "E" else
                 f"Часть {ROMAN[int(part)-1]}, глава {ROMAN[int(number)-1]}")
        for index, text in enumerate(sections_from(chapter["paragraphs"], repairs), 1):
            candidates += 1
            key = tuple(words(text.replace("ё", "е").replace("Ё", "Е")))
            if key in seen:
                continue
            seen.add(key)
            by_split[SPLITS[part]] += 1
            by_chapter[section] += 1
            fragments.append({"id": f"{section}-{index:03}", "section": section,
                              "work": TITLE, "chapter": label, "text": text})
    lengths = [len(x["text"]) for x in fragments]
    stats = {"chapters": len(chapters), "raw_paragraphs": sum(len(x["paragraphs"]) for x in chapters),
             "candidate_fragments": candidates, "fragments": len(fragments),
             "duplicates": candidates-len(fragments), "duplicates_fraction": (candidates-len(fragments))/candidates,
             "normalization_counts": dict(repairs), "by_split": dict(by_split),
             "by_chapter": dict(by_chapter),
             "length_chars": {"min": min(lengths), "median": statistics.median(lengths),
                              "mean": round(statistics.mean(lengths), 1), "max": max(lengths)},
             "length_buckets": dict(Counter(f"{100*(n//100)}–{100*(n//100)+99}" for n in lengths))}
    write_json(DATA / "fragments.json", fragments)
    write_json(DATA / "stats.json", stats)
    print(json.dumps(stats, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pin-sources", action="store_true",
                        help="Снять новую версию корпуса (меняет эталонные ID при изменениях)")
    args = parser.parse_args()
    fixed = None if args.pin_sources else read_json(SOURCES)
    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(chapter_page, section, title, fixed and fixed[section])
                   for section, title in SECTIONS]
        chapters = [future.result() for future in futures]
    actual = {chapter["section"]: {"revision": chapter["revision"],
              "sha256_paragraphs": canonical_hash(chapter)} for chapter in chapters}
    if fixed is not None and fixed != actual:
        raise ValueError("Контрольные суммы разошлись с закреплённым корпусом")
    if args.pin_sources:
        write_json(SOURCES, actual)
    build(chapters)


if __name__ == "__main__":
    main()
