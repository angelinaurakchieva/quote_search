import unittest
from unittest.mock import Mock, patch

import numpy as np

from v3.api import load_emotions, predict
from v3.emotions import (
    EmotionSearch,
    has_negation,
    has_relief_change,
    negated_fields,
    negation_evidence,
    normalize,
)


class EmotionTests(unittest.TestCase):
    def test_selected_emotion_ranks_results_without_minimum_cosine(self):
        engine = EmotionSearch.__new__(EmotionSearch)
        engine.encoder = Mock()
        engine.encoder.encode.return_value = np.array([[1.0, 0.0]], dtype=np.float32)
        engine.passages = np.array([
            [0.34, 0.34],
            [0.35, 0.35],
            [0.70, 0.70],
        ], dtype=np.float32)
        engine.rows = [
            {"text": f"Фрагмент {i} со словом.", "work": "Тест", "chapter": "Глава"}
            for i in range(3)
        ]
        engine.fields = []
        engine.groups = {"joy": slice(0, 2)}
        engine.field_ids = ["joy"]
        engine.probes = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
        engine.background = np.zeros(3, dtype=np.float32)
        engine.local_scores = np.array([[0.1], [0.2], [0.9]], dtype=np.float32)
        engine.local_words = np.array([["слово"], ["слово"], ["слово"]])

        with patch.object(engine, "select", return_value={"joy": 1.0}):
            results = engine.predict("радость", 3)["results"]

        self.assertEqual([result["text"] for result in results], [
            "Фрагмент 2 со словом.",
            "Фрагмент 1 со словом.",
            "Фрагмент 0 со словом.",
        ])

    def test_negation_is_not_treated_as_positive_emotion(self):
        engine = load_emotions()
        self.assertTrue(has_negation("Он не счастлив"))
        self.assertTrue(has_negation("Без радости"))
        self.assertFalse(has_negation("Нельзя не радоваться"))

        joy = next(field for field in engine.fields if field["id"] == "joy")
        self.assertIn("joy", negated_fields("Он не счастлив", engine.fields))
        self.assertEqual(negation_evidence("Он не счастлив.", joy), -1)
        self.assertEqual(negation_evidence("Он счастлив.", joy), 1)
        self.assertEqual(
            negation_evidence("Нельзя не радоваться этой встрече.", joy),
            1,
        )
        self.assertEqual(
            negation_evidence("Он не испытывал радости.", joy),
            -1,
        )
        self.assertEqual(
            negation_evidence(
                "Она поняла, что больше нет сомнения в бесконечном счастье.",
                joy,
            ),
            1,
        )
        self.assertNotIn(
            "joy",
            negated_fields(
                "Она поняла, что больше нет сомнения в бесконечном счастье.",
                engine.fields,
            ),
        )

    def test_double_negation_selects_positive_emotion_field(self):
        engine = load_emotions()
        vector = engine.encoder.encode(["радоваться"], "query")[0]
        self.assertEqual(
            engine.select("нельзя не радоваться", vector),
            {"joy": 1.0},
        )
        self.assertEqual(
            engine.select("не могу не радоваться", vector),
            {"joy": 1.0},
        )
        result = predict("нельзя не радоваться", 1)["results"][0]
        self.assertIsInstance(result["matched_word"], str)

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
