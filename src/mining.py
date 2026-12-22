"""Online easy, semi-hard, and hard triplet mining."""

import torch


MINING_STRATEGIES = ("easy", "semi-hard", "hard")


def mine_triplets(embeddings, labels, margin=0.2, strategy="semi-hard"):
    """Return (anchor, positive, negative) row indices for a labeled batch.

    Semi-hard mining falls back to the nearest hard negative for an anchor
    when that batch contains no semi-hard negative. Easy mining omits anchors
    without a zero-loss negative.
    """
    if strategy not in MINING_STRATEGIES:
        raise ValueError(
            f"Unknown mining strategy {strategy!r}; expected one of "
            f"{', '.join(MINING_STRATEGIES)}."
        )
    if embeddings.ndim != 2 or labels.ndim != 1:
        raise ValueError("Expected embeddings shaped (batch, dim) and 1-D labels.")
    if embeddings.shape[0] != labels.shape[0]:
        raise ValueError("Embedding and label batch sizes must match.")
    if embeddings.shape[0] < 3:
        return torch.empty((0, 3), dtype=torch.long, device=embeddings.device)

    distances = torch.cdist(embeddings, embeddings, p=2)
    same_identity = labels[:, None] == labels[None, :]
    diagonal = torch.eye(len(labels), dtype=torch.bool, device=labels.device)
    positive_mask = same_identity & ~diagonal
    negative_mask = ~same_identity

    mined = []
    for anchor_index in range(len(labels)):
        positive_indices = torch.where(positive_mask[anchor_index])[0]
        negative_indices = torch.where(negative_mask[anchor_index])[0]
        if positive_indices.numel() == 0 or negative_indices.numel() == 0:
            continue

        positive_distances = distances[anchor_index, positive_indices]
        if strategy == "easy":
            positive_position = torch.argmin(positive_distances)
        else:
            positive_position = torch.argmax(positive_distances)
        positive_index = positive_indices[positive_position]
        positive_distance = distances[anchor_index, positive_index]
        negative_distances = distances[anchor_index, negative_indices]

        if strategy == "hard":
            eligible = negative_distances <= positive_distance
            if not torch.any(eligible):
                continue
            eligible_positions = torch.where(eligible)[0]
            negative_position = eligible_positions[
                torch.argmin(negative_distances[eligible_positions])
            ]
        elif strategy == "easy":
            eligible = negative_distances >= positive_distance + margin
            if not torch.any(eligible):
                continue
            eligible_positions = torch.where(eligible)[0]
            negative_position = eligible_positions[
                torch.argmax(negative_distances[eligible_positions])
            ]
        else:
            eligible = (
                (negative_distances > positive_distance)
                & (negative_distances < positive_distance + margin)
            )
            if torch.any(eligible):
                eligible_positions = torch.where(eligible)[0]
                negative_position = eligible_positions[
                    torch.argmin(negative_distances[eligible_positions])
                ]
            else:
                hard_candidates = torch.where(negative_distances <= positive_distance)[0]
                if hard_candidates.numel() == 0:
                    continue
                negative_position = hard_candidates[
                    torch.argmin(negative_distances[hard_candidates])
                ]

        mined.append(torch.stack((
            torch.tensor(anchor_index, device=embeddings.device),
            positive_index,
            negative_indices[negative_position],
        )))

    if not mined:
        return torch.empty((0, 3), dtype=torch.long, device=embeddings.device)
    return torch.stack(mined).to(dtype=torch.long)
