import unittest
from unittest.mock import patch

import numpy as np

from v3.api import load_emotions, predict
from v3.emotions import has_relief_change, normalize


class EmotionTests(unittest.TestCase):
    def test_each_label_selects_its_own_field(self):
        engine = load_emotions()
        self.assertEqual(len(engine.fields), 20)
        self.assertEqual(len(engine.probes), 214)
        for field in engine.fields:
            self.assertEqual(set(field), {"id", "label", "words", "phrases"})
            group = engine.groups[field["id"]]
            self.assertEqual(group.stop - group.start, 1 + len(field["words"]) + len(field["phrases"]))
        for field in engine.fields:
            with self.subTest(field=field["label"]):
                vector = engine.probes[engine.groups[field["id"]].start]
                self.assertEqual(engine.select(field["label"], vector), {field["id"]: 1.0})

    def test_combines_two_named_emotions(self):
        engine = load_emotions()
        vector = engine.encoder.encode(["стыд и вина"], "query")[0]
        self.assertEqual(engine.select("стыд и вина", vector), {"shame": 0.5, "guilt": 0.5})

    def test_emotion_search_encodes_only_the_submitted_label_after_indexing(self):
        engine = load_emotions()
        with patch.object(engine.encoder, "encode", wraps=engine.encoder.encode) as encode:
            for field in engine.fields:
                label = field["label"].casefold()
                with self.subTest(label=label):
                    encode.reset_mock()
                    engine.predict(label, 1)
                    encode.assert_called_once_with([normalize(label)], "query")

    def test_search_returns_passages_without_query_word(self):
        rows = predict("сочувствие", 5)["results"]
        self.assertEqual(len(rows), 5)
        self.assertTrue(any("сочувств" not in r["text"].lower() for r in rows))
        self.assertTrue(all(np.isfinite(r["score"]) for r in rows))
        for row in rows:
            with self.subTest(chapter=row["chapter"]):
                self.assertIsInstance(row["matched_word"], str)
                self.assertIn(row["matched_word"], row["text"].casefold())

    def test_relief_signals_require_an_actual_change(self):
        self.assertTrue(has_relief_change("После разговора напряжение наконец спало."))
        for text in ["Тревога не прошла.", "Ему не стало легче.",
                     "Если бы ей полегчало!", "С её плеч упало пальто."]:
            with self.subTest(text=text):
                self.assertFalse(has_relief_change(text))

    def test_relief_returns_easing_distress_for_paraphrases(self):
        ids = {r["text"]: r["id"] for r in load_emotions().rows}
        reviewed = {"1-1-035", "1-5-038", "2-1-034", "2-1-040", "6-5-065"}
        reported_errors = {"1-6-039", "1-7-014", "1-7-009"}
        for query in ["облегчение", "теперь можно выдохнуть", "тревога наконец отступила"]:
            with self.subTest(query=query):
                hits = [ids[r["text"]] for r in predict(query, 3)["results"]]
                self.assertEqual(len(hits), 3)
                self.assertFalse(reported_errors.intersection(hits))
                self.assertGreaterEqual(len(reviewed.intersection(hits)), 2)
