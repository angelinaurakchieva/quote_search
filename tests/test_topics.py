import unittest
from unittest.mock import patch

from v3.api import load_search, predict
from v3.topics import CONSCIENCE, HAPPINESS, context_strength, topic_for


class TopicTests(unittest.TestCase):
    def test_short_topics_and_episode_routing(self):
        self.assertIs(topic_for("Цитаты о счастье!"), HAPPINESS)
        self.assertIs(topic_for("веселье"), HAPPINESS)
        self.assertIs(topic_for("цитаты об угрызениях совести"), CONSCIENCE)
        self.assertIsNone(topic_for("где герой рассуждает о совести"))
        self.assertIsNone(topic_for("цитаты о море"))

        episode = "Где герой целует землю перед признанием?"
        with patch("v3.api.load_topics", side_effect=AssertionError("Эпизод ушёл в тематический поиск")):
            actual = predict(episode, 3)
        self.assertEqual(load_search().method, "tfidf")
        self.assertEqual(actual, load_search().predict(episode, 3))

    def test_explicit_emotion_episode_queries_keep_emotion_search(self):
        expected = {"results": []}
        with patch("v3.api.load_search", side_effect=AssertionError("Эмоция ушла в TF-IDF")):
            with patch("v3.api.load_emotions") as emotions:
                emotions.return_value.predict.return_value = expected
                self.assertEqual(predict("Где герой испытывает страх?", 3), expected)
                emotions.return_value.predict.assert_called_once_with("Где герой испытывает страх?", 3)

    def test_context_filters_mere_mentions_and_accepts_implicit_meaning(self):
        self.assertEqual(context_strength(HAPPINESS, "Он весело сказал это соседу."), 0)
        self.assertEqual(context_strength(HAPPINESS, "Только бы они были счастливы."), 0)
        self.assertGreater(context_strength(HAPPINESS, "У неё всё с плеч свалилось."), 0)
        self.assertGreater(context_strength(CONSCIENCE, "Никогда не прощу себе этого!"), 0)

    def test_happiness_returns_examples_without_the_query_word(self):
        result = predict("счастье", 8)
        self.assertEqual(result, predict("Цитаты о счастье!", 8))
        rows = result["results"]
        self.assertTrue(rows)
        self.assertEqual(len(rows), len({row["text"] for row in rows}))
        self.assertEqual([row["score"] for row in rows],
                         sorted((row["score"] for row in rows), reverse=True))
        self.assertTrue(any("счасть" not in row["text"].casefold()
                            and "радост" in row["text"].casefold() for row in rows))
        for row in rows:
            self.assertEqual(set(row), {"text", "score", "work", "chapter", "matched_word"})
            self.assertIsInstance(row["matched_word"], str)
            self.assertIn(row["matched_word"], row["text"].casefold())

    def test_conscience_returns_context(self):
        rows = predict("совесть", 8)["results"]
        self.assertTrue(rows)
        self.assertTrue(all(context_strength(CONSCIENCE, row["text"]) for row in rows))


if __name__ == "__main__":
    unittest.main()
