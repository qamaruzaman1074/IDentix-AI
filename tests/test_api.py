import unittest

from fastapi.testclient import TestClient

from src.app import app


class ApiTests(unittest.TestCase):
    def test_health_exposes_loaded_model_threshold(self):
        with TestClient(app) as client:
            response = client.get("/health")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertTrue(body["model_loaded"])
        self.assertIsInstance(body["recognition_threshold"], float)


if __name__ == "__main__":
    unittest.main()
