"""Metric-learning losses for face embeddings."""

import torch
import torch.nn.functional as F

TRIPLET_MARGIN = 0.2


def triplet_loss(anchor, positive, negative, margin=TRIPLET_MARGIN, reduction="mean"):
    """Compute Euclidean triplet loss for aligned embedding batches."""
    if anchor.shape != positive.shape or anchor.shape != negative.shape:
        raise ValueError("Anchor, positive, and negative batches must have equal shapes.")
    if anchor.ndim != 2:
        raise ValueError("Triplet embeddings must have shape (batch, embedding_dim).")
    if anchor.shape[0] == 0:
        return anchor.sum()
    distances_positive = torch.linalg.vector_norm(anchor - positive, dim=1)
    distances_negative = torch.linalg.vector_norm(anchor - negative, dim=1)
    losses = F.relu(distances_positive - distances_negative + margin)
    if reduction == "none":
        return losses
    if reduction == "sum":
        return losses.sum()
    if reduction != "mean":
        raise ValueError(f"Unsupported reduction: {reduction}")
    return losses.mean()
