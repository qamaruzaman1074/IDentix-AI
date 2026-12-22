import unittest

import torch

from src.loss import triplet_loss
from src.mining import mine_triplets
from src.model import EmbeddingNetwork
from src.train import select_threshold


class ModelTests(unittest.TestCase):
    def test_embeddings_are_normalized(self):
        model = EmbeddingNetwork(embedding_dim=16).eval()
        with torch.inference_mode():
            embeddings = model(torch.rand(3, 3, 64, 64))
        self.assertEqual(tuple(embeddings.shape), (3, 16))
        torch.testing.assert_close(
            torch.linalg.vector_norm(embeddings, dim=1),
            torch.ones(3),
        )

    def test_triplet_loss_has_zero_and_positive_cases(self):
        anchor = torch.tensor([[0.0, 0.0], [0.0, 0.0]])
        positive = torch.tensor([[0.1, 0.0], [0.8, 0.0]])
        negative = torch.tensor([[0.8, 0.0], [0.1, 0.0]])
        losses = triplet_loss(anchor, positive, negative, margin=0.2, reduction="none")
        self.assertAlmostEqual(float(losses[0]), 0.0)
        self.assertGreater(float(losses[1]), 0.0)

    def test_mining_modes_select_expected_negative_distances(self):
        embeddings = torch.tensor([
            [0.0, 0.0],
            [0.2, 0.0],
            [0.1, 0.0],
            [0.45, 0.0],
            [0.8, 0.0],
        ])
        labels = torch.tensor([0, 0, 1, 1, 1])
        anchor = 0

        hard = mine_triplets(embeddings, labels, margin=0.4, strategy="hard")
        semi_hard = mine_triplets(
            embeddings, labels, margin=0.4, strategy="semi-hard"
        )
        easy = mine_triplets(embeddings, labels, margin=0.4, strategy="easy")

        hard_negative = hard[hard[:, 0] == anchor][0, 2]
        semi_negative = semi_hard[semi_hard[:, 0] == anchor][0, 2]
        easy_negative = easy[easy[:, 0] == anchor][0, 2]
        distances = torch.cdist(embeddings, embeddings)
        self.assertLess(float(distances[anchor, hard_negative]), 0.2)
        self.assertGreater(float(distances[anchor, semi_negative]), 0.2)
        self.assertLess(float(distances[anchor, semi_negative]), 0.6)
        self.assertGreaterEqual(float(distances[anchor, easy_negative]), 0.6)
        self.assertLessEqual(
            float(distances[anchor, hard_negative]),
            float(distances[anchor, hard[hard[:, 0] == anchor][0, 1]]),
        )

    def test_threshold_uses_both_validation_classes(self):
        threshold, balanced_accuracy = select_threshold(
            [0.1, 0.2, 0.8, 0.9],
            [1, 1, 0, 0],
        )
        self.assertAlmostEqual(threshold, 0.2)
        self.assertEqual(balanced_accuracy, 1.0)


if __name__ == "__main__":
    unittest.main()
