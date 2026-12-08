import socket
import unittest
from unittest.mock import patch

import numpy as np

from v3.api import load_search, predict, stub
from v3.search import Search


class ContractTests(unittest.TestCase):
    def test_e5_rank_includes_results_without_minimum_cosine(self):
        search = Search.__new__(Search)
        search.method = "e5"
        search.fragments = [{"id": i} for i in range(3)]
        scores = np.array([0.34, 0.35, 0.7])

        with patch.object(Search, "scores", return_value=scores):
            ranked = search.rank("query", 3)

        self.assertEqual([fragment["id"] for fragment, _ in ranked], [2, 1, 0])
        self.assertEqual([score for _, score in ranked], [0.7, 0.35, 0.34])

    def test_rejects_invalid_inputs(self):
        for function in (predict, stub):
            for query, top_k in [(None, 5), ("б" * 501, 5), ("книга", True),
                                 ("книга", 0), ("книга", 21), ("книга", 2.5)]:
                with self.subTest(function=function.__name__, query=query, top_k=top_k):
                    with self.assertRaises(ValueError):
                        function(query, top_k)

    def test_empty_and_unsupported(self):
        for function in (predict, stub):
            for query in ("", "  \t ", "123!?", "where did the young man go?"):
                self.assertEqual(function(query, 5), {"results": []})

    def test_rejects_gibberish_and_queries_of_50_characters_or_more(self):
        for query in ("фывфывфыв", "абвгдёжзийклмнопрстуфхцчшщъыьэюя",
                      "облегчение " * 5):
            with self.subTest(query=query):
                self.assertEqual(predict(query, 1), {"results": []})
        self.assertTrue(predict("кринж", 1)["results"])

    def test_schema_and_offline_entry_points(self):
        load_search.cache_clear()
        with patch.object(socket.socket, "connect", side_effect=AssertionError("Нужна сеть")):
            live = predict("Где герой целует землю перед признанием?", 3)
            fixture = stub("Где герой целует землю перед признанием?", 3)
            semantic = Search("e5").predict("Герой требует прочесть про воскресение Лазаря", 3)
        for response in (live, fixture, semantic):
            self.assertEqual(set(response), {"results"})
            rows = response["results"]
            self.assertTrue(1 <= len(rows) <= 3)
            self.assertEqual([r["score"] for r in rows], sorted((r["score"] for r in rows), reverse=True))
            for item in rows:
                self.assertEqual(set(item), {"text", "score", "work", "chapter", "matched_word"})
                self.assertIsInstance(item["score"], float)
                self.assertTrue(item["matched_word"] is None or isinstance(item["matched_word"], str))
                for field in ("text", "work", "chapter"):
                    self.assertIsInstance(item[field], str)


if __name__ == "__main__":
    unittest.main()
