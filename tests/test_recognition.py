import unittest

import numpy as np

from src.backend.recognition import FaceService


class StubGallery:
    def __init__(self, names, embeddings):
        self.names = names
        self.embeddings = embeddings

    def list_names(self):
        return self.names

    def get_embeddings(self, name):
        return self.embeddings.get(name)


class RecognitionTests(unittest.TestCase):
    def test_match_and_unknown_use_configured_distance_threshold(self):
        service = FaceService.__new__(FaceService)
        service.threshold = 0.25
        gallery = StubGallery(
            ["Alice"],
            {"Alice": np.asarray([[0.0, 0.0]], dtype=np.float32)},
        )

        match = service.recognize_embedding(
            np.asarray([0.1, 0.0], dtype=np.float32),
            gallery,
        )
        unknown = service.recognize_embedding(
            np.asarray([0.8, 0.0], dtype=np.float32),
            gallery,
        )

        self.assertEqual(match["identity"], "Alice")
        self.assertEqual(match["status"], "Recognized")
        self.assertEqual(unknown["identity"], "Unknown")
        self.assertEqual(unknown["status"], "Unknown")

    def test_zero_threshold_does_not_divide_by_zero(self):
        service = FaceService.__new__(FaceService)
        service.threshold = 0.0
        gallery = StubGallery(
            ["Alice"],
            {"Alice": np.asarray([[0.0, 0.0]], dtype=np.float32)},
        )
        result = service.recognize_embedding(np.asarray([0.0, 0.0]), gallery)
        self.assertEqual(result["status"], "Recognized")
        self.assertEqual(result["confidence"], 100.0)


if __name__ == "__main__":
    unittest.main()
