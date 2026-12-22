"""Train and validate the LFW face-embedding model."""

import argparse
import copy
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.dataset import (
    IdentityBatchSampler,
    LFWImageDataset,
    VerificationPairDataset,
    create_identity_verification_pairs,
    image_transform,
)
from src.loss import TRIPLET_MARGIN, triplet_loss
from src.mining import MINING_STRATEGIES, mine_triplets
from src.model import EmbeddingNetwork
from src.preprocessing import (
    IMAGE_DIR,
    SPLITS_DIR,
    prepare_identity_splits,
)

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
PLOTS_DIR = PROJECT_DIR / "results" / "plots"

EMBEDDING_DIM = 128
IMAGE_SIZE = 64
DEFAULT_EPOCHS = 10
DEFAULT_BATCH_IDENTITIES = 16
DEFAULT_IMAGES_PER_IDENTITY = 2
DEFAULT_STEPS_PER_EPOCH = 100
LEARNING_RATE = 0.001
VALIDATION_FRACTION = 0.1
SPLIT_SEED = 42


def select_threshold(distances, labels):
    """Choose the validation threshold that maximizes balanced accuracy."""
    if len(distances) != len(labels) or not distances:
        raise ValueError("Threshold selection requires equally sized non-empty inputs.")
    positives = sum(bool(label) for label in labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        raise ValueError("Threshold selection requires both match and mismatch pairs.")

    candidates = sorted({0.0, *(float(value) for value in distances)})
    best_threshold = candidates[0]
    best_balanced_accuracy = -1.0
    for threshold in candidates:
        predicted = [distance <= threshold for distance in distances]
        true_positive_rate = sum(
            prediction and bool(label)
            for prediction, label in zip(predicted, labels)
        ) / positives
        true_negative_rate = sum(
            not prediction and not bool(label)
            for prediction, label in zip(predicted, labels)
        ) / negatives
        balanced_accuracy = (true_positive_rate + true_negative_rate) / 2
        if (
            balanced_accuracy > best_balanced_accuracy
            or (
                balanced_accuracy == best_balanced_accuracy
                and threshold < best_threshold
            )
        ):
            best_threshold = threshold
            best_balanced_accuracy = balanced_accuracy
    return best_threshold, best_balanced_accuracy


def run_training_epoch(model, loader, device, optimizer, mining_strategy, margin):
    model.train()
    loss_total = 0.0
    triplet_total = 0
    correct_total = 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        embeddings = model(images)
        triplets = mine_triplets(
            embeddings,
            labels,
            margin=margin,
            strategy=mining_strategy,
        )
        if triplets.numel() == 0:
            continue
        anchor, positive, negative = embeddings[triplets].unbind(dim=1)
        loss = triplet_loss(anchor, positive, negative, margin=margin)
        loss.backward()
        optimizer.step()

        with torch.no_grad():
            positive_distances = torch.linalg.vector_norm(anchor - positive, dim=1)
            negative_distances = torch.linalg.vector_norm(anchor - negative, dim=1)
            triplet_count = len(triplets)
            loss_total += loss.item() * triplet_count
            correct_total += int(
                (negative_distances > positive_distances).sum().item()
            )
            triplet_total += triplet_count

    if not triplet_total:
        raise RuntimeError(
            f"No {mining_strategy} triplets were mined during the training epoch."
        )
    return loss_total / triplet_total, correct_total / triplet_total, triplet_total


def evaluate_pairs(model, loader, device):
    model.eval()
    distances = []
    labels = []
    with torch.inference_mode():
        for first_images, second_images, same_person in loader:
            first_embeddings = model(first_images.to(device))
            second_embeddings = model(second_images.to(device))
            distances.extend(torch.linalg.vector_norm(
                first_embeddings - second_embeddings,
                dim=1,
            ).cpu().tolist())
            labels.extend(same_person.tolist())
    return distances, labels


def save_loss_plot(training_losses, validation_aucs, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure, loss_axis = plt.subplots(figsize=(8, 5))
    epochs = range(1, len(training_losses) + 1)
    loss_axis.plot(epochs, training_losses, marker="o", label="Training triplet loss")
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Triplet loss")
    loss_axis.set_title("Training Loss and Validation ROC-AUC")
    auc_axis = loss_axis.twinx()
    auc_axis.plot(
        epochs,
        validation_aucs,
        color="tab:orange",
        marker="s",
        label="Validation ROC-AUC",
    )
    auc_axis.set_ylabel("Validation ROC-AUC")
    handles, labels = loss_axis.get_legend_handles_labels()
    auc_handles, auc_labels = auc_axis.get_legend_handles_labels()
    loss_axis.legend(handles + auc_handles, labels + auc_labels, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def build_argument_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=DEFAULT_STEPS_PER_EPOCH,
        help="Bound each epoch's random identity batches; use 0 for a full pass.",
    )
    parser.add_argument(
        "--mining-strategy",
        choices=MINING_STRATEGIES,
        default="semi-hard",
    )
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    return parser


def main(argv=None):
    args = build_argument_parser().parse_args(argv)
    if args.epochs < 1 or args.steps_per_epoch < 0:
        raise ValueError("Epochs must be positive and steps-per-epoch non-negative.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    print(f"Training device: {device}")

    people_train, people_validation, people_test = prepare_identity_splits(
        validation_fraction=VALIDATION_FRACTION,
        seed=args.seed,
    )
    train_ids = set(people_train["name"])
    validation_ids = set(people_validation["name"])
    test_ids = set(people_test["name"])
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Train, validation, and test identities must be disjoint.")
    print(
        "Identity counts - "
        f"train: {len(train_ids)}, validation: {len(validation_ids)}, "
        f"independent test: {len(test_ids)}"
    )

    train_dataset = LFWImageDataset(
        people_train,
        IMAGE_DIR,
        image_transform(IMAGE_SIZE, training=True),
    )
    validation_pairs = create_identity_verification_pairs(
        people_validation,
        IMAGE_DIR,
    )
    validation_dataset = VerificationPairDataset(
        validation_pairs,
        image_transform(IMAGE_SIZE),
    )
    steps = args.steps_per_epoch or None
    batch_sampler = IdentityBatchSampler(
        train_dataset,
        identities_per_batch=DEFAULT_BATCH_IDENTITIES,
        images_per_identity=DEFAULT_IMAGES_PER_IDENTITY,
        batches_per_epoch=steps,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=batch_sampler,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=0,
    )
    print(
        f"Training images: {len(train_dataset)}; "
        f"validation pairs: {len(validation_dataset)}; "
        f"batches per epoch: {len(batch_sampler)}"
    )

    model = EmbeddingNetwork(embedding_dim=EMBEDDING_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    training_losses = []
    training_accuracies = []
    validation_aucs = []
    best_auc = float("-inf")
    best_epoch = 0
    best_threshold = None
    best_balanced_accuracy = 0.0
    best_state = None

    for epoch in range(args.epochs):
        batch_sampler.set_epoch(epoch)
        train_loss, train_accuracy, mined_count = run_training_epoch(
            model,
            train_loader,
            device,
            optimizer,
            args.mining_strategy,
            TRIPLET_MARGIN,
        )
        distances, labels = evaluate_pairs(model, validation_loader, device)
        threshold, balanced_accuracy = select_threshold(distances, labels)
        validation_auc = roc_auc_score(labels, [-distance for distance in distances])
        training_losses.append(train_loss)
        training_accuracies.append(train_accuracy)
        validation_aucs.append(validation_auc)

        if validation_auc > best_auc:
            best_auc = validation_auc
            best_epoch = epoch + 1
            best_threshold = threshold
            best_balanced_accuracy = balanced_accuracy
            best_state = copy.deepcopy({
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            })
        print(
            f"Epoch {epoch + 1}/{args.epochs}: "
            f"loss={train_loss:.4f}, triplet_accuracy={train_accuracy:.3f}, "
            f"mined={mined_count}, validation_auc={validation_auc:.4f}, "
            f"validation_balanced_accuracy={balanced_accuracy:.4f}"
        )

    if best_state is None or best_threshold is None:
        raise RuntimeError("Training completed without a valid best model.")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODELS_DIR / "best_model.pth"
    config_path = MODELS_DIR / "config.json"
    temporary_weights = weights_path.with_suffix(".tmp")
    torch.save(best_state, temporary_weights)
    temporary_weights.replace(weights_path)

    config = {
        "architecture": "EmbeddingNetwork",
        "embedding_dim": EMBEDDING_DIM,
        "triplet_margin": TRIPLET_MARGIN,
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "color_mode": "RGB",
        "pixel_range": [0.0, 1.0],
        "embedding_normalization": "L2",
        "distance_metric": "euclidean",
        "recognition_threshold": best_threshold,
        "same_person_if_distance_at_most": best_threshold,
        "threshold_selection": "maximum validation balanced accuracy",
        "validation_pair_balanced_accuracy": best_balanced_accuracy,
        "best_validation_roc_auc": best_auc,
        "best_epoch": best_epoch,
        "training_split": "peopleTrain.csv, identity-wise holdout of peopleDevTrain.csv",
        "validation_split": "peopleValidation.csv, identity-wise holdout of peopleDevTrain.csv",
        "test_split": "peopleDevTest.csv and official DevTest verification pairs",
        "validation_fraction": VALIDATION_FRACTION,
        "split_random_state": args.seed,
        "epochs": args.epochs,
        "batch_size": DEFAULT_BATCH_IDENTITIES * DEFAULT_IMAGES_PER_IDENTITY,
        "mining_strategy": args.mining_strategy,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "training_losses": training_losses,
        "training_triplet_accuracies": training_accuracies,
        "validation_roc_aucs": validation_aucs,
    }
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)
    save_loss_plot(
        training_losses,
        validation_aucs,
        PLOTS_DIR / "training_loss.png",
    )

    reloaded = EmbeddingNetwork(embedding_dim=EMBEDDING_DIM).to(device)
    reloaded.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    reloaded.eval()
    print(
        f"Best epoch: {best_epoch}; validation ROC-AUC: {best_auc:.4f}; "
        f"threshold: {best_threshold:.6f}"
    )
    print(f"Saved weights: {weights_path}")
    print(f"Saved configuration: {config_path}")
    print(f"Saved training plot: {PLOTS_DIR / 'training_loss.png'}")


if __name__ == "__main__":
    main()
