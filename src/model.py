import torch
import torch.nn as nn
import torch.nn.functional as F

from src.loss import TRIPLET_MARGIN, triplet_loss


class EmbeddingNetwork(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embedding = nn.Linear(128, embedding_dim)

    def forward(self, images):
        features = self.features(images).flatten(start_dim=1)
        embeddings = self.embedding(features)
        return F.normalize(embeddings, p=2, dim=1)