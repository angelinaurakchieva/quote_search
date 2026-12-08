import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from v3.api import predict
from v3.web import app


class WebsiteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_default_matches_model(self):
        response = self.client.post("/search", json={"query": "облегчение"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), predict("облегчение", 3))
        self.assertEqual(len(response.json()["results"]), 3)

    def test_fields(self):
        entries = self.client.get("/fields").json()
        self.assertEqual(len(entries), 20)
        for entry in entries:
            self.assertEqual(set(entry), {"id", "label", "words", "phrases"})

    def test_rejected_queries_have_specific_messages(self):
        for query, code, message in (
            ("фывфывфыв", "unsupported_language", "Введите запрос на русском языке."),
            ("а" * 50, "text_too_long", "Слишком длинный запрос."),
            ("облегчение " * 5, "text_too_long", "Слишком длинный запрос."),
        ):
            with self.subTest(query=query):
                response = self.client.post("/search", json={"query": query, "top_k": 1})
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json(), {"error": code, "message": message})

    def test_offline_site_and_docs(self):
        for path in ("/", "/static/site.js", "/static/dostoevsky.jpg",
                     "/static/swagger/swagger-ui-bundle.js", "/static/swagger/swagger-ui.css"):
            with self.subTest(path=path):
                self.assertEqual(self.client.get(path).status_code, 200)
        self.assertIn("/static/swagger/swagger-ui-bundle.js", self.client.get("/docs").text)
        self.assertIn("/search", self.client.get("/openapi.json").json()["paths"])

    def test_invalid_requests(self):
        for body, code in [
            ({"query": "  "}, "empty_text"),
            ({"query": "я" * 501}, "text_too_long"),
            ({"query": "relief"}, "unsupported_language"),
            ({"query": None}, "invalid_request"),
            ({"query": "страх", "top_k": 21}, "invalid_request"),
            ({"query": "страх", "top_k": True}, "invalid_request"),
        ]:
            with self.subTest(body=body):
                response = self.client.post("/search", json=body)
                self.assertEqual(response.status_code, 400)
                self.assertEqual(response.json()["error"], code)

    def test_missing_model(self):
        with patch("v3.web.predict", side_effect=FileNotFoundError), self.assertLogs("v3.web"):
            response = self.client.post("/search", json={"query": "страх"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["error"], "model_unavailable")
