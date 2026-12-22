"""Train the LFW embedding network and save validation artifacts."""

import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Resize, ToTensor

from model import EmbeddingNetwork, TRIPLET_MARGIN, triplet_loss

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "lfw-deepfunneled" / "lfw-deepfunneled"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

EMBEDDING_DIM = 128
IMAGE_SIZE = 64
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001
VALIDATION_FRACTION = 0.1
SPLIT_SEED = 42


def image_path(person, number):
    return IMAGE_DIR / person / f"{person}_{int(number):04d}.jpg"


def create_validation_pairs(people):
    eligible_people = [
        (person, int(count))
        for person, count in zip(people["name"], people["images"])
        if int(count) >= 2
    ]
    if len(eligible_people) < 2:
        raise ValueError("Validation needs at least two triplet-eligible identities.")

    pairs = []
    for index, (person, _) in enumerate(eligible_people):
        next_person = eligible_people[(index + 1) % len(eligible_people)][0]
        pairs.append((image_path(person, 1), image_path(person, 2), 1))
        pairs.append((image_path(person, 1), image_path(next_person, 1), 0))
    return pairs


class SplitTripletDataset(Dataset):
    """Make random triplets using identities from one split only."""

    def __init__(self, people, transform, fixed_triplets=False):
        self.images_by_person = {}
        self.transform = transform
        self.fixed_triplets = fixed_triplets

        for person, count in zip(people["name"], people["images"]):
            count = int(count)
            if count >= 2:
                self.images_by_person[person] = [
                    image_path(person, number)
                    for number in range(1, count + 1)
                ]

        self.people = list(self.images_by_person)
        if len(self.people) < 2:
            raise ValueError("A triplet dataset needs at least two identities.")

        self.anchors = [
            (person, path)
            for person, paths in self.images_by_person.items()
            for path in paths
        ]

    def __len__(self):
        return len(self.anchors)

    def load_image(self, path):
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))

    def __getitem__(self, index):
        anchor_person, anchor_path = self.anchors[index]
        rng = random.Random(index) if self.fixed_triplets else random

        positive_path = rng.choice([
            path
            for path in self.images_by_person[anchor_person]
            if path != anchor_path
        ])
        negative_person = rng.choice([
            person for person in self.people if person != anchor_person
        ])
        negative_path = rng.choice(self.images_by_person[negative_person])

        return (
            self.load_image(anchor_path),
            self.load_image(positive_path),
            self.load_image(negative_path),
        )


class VerificationPairDataset(Dataset):
    """Load same-person and different-person verification pairs."""

    def __init__(self, pairs, transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def load_image(self, path):
        with Image.open(path) as image:
            return self.transform(image.convert("RGB"))

    def __getitem__(self, index):
        first_path, second_path, same_person = self.pairs[index]
        return (
            self.load_image(first_path),
            self.load_image(second_path),
            same_person,
        )


def run_triplet_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    correct_triplets = 0
    total_triplets = 0

    for anchors, positives, negatives in loader:
        anchors = anchors.to(device)
        positives = positives.to(device)
        negatives = negatives.to(device)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            anchor_embeddings = model(anchors)
            positive_embeddings = model(positives)
            negative_embeddings = model(negatives)
            loss = triplet_loss(
                anchor_embeddings,
                positive_embeddings,
                negative_embeddings,
                TRIPLET_MARGIN,
            )

        if training:
            loss.backward()
            optimizer.step()

        batch_size = anchors.size(0)
        total_loss += loss.item() * batch_size
        with torch.no_grad():
            positive_distance = torch.linalg.vector_norm(
                anchor_embeddings - positive_embeddings, dim=1
            )
            negative_distance = torch.linalg.vector_norm(
                anchor_embeddings - negative_embeddings, dim=1
            )
            correct_triplets += int(
                (negative_distance > positive_distance + TRIPLET_MARGIN)
                .sum()
                .item()
            )
        total_triplets += batch_size

    return total_loss / total_triplets, correct_triplets / total_triplets


def get_pair_distances(model, loader, device):
    model.eval()
    distances = []
    labels = []

    with torch.no_grad():
        for first_images, second_images, same_person in loader:
            first_embeddings = model(first_images.to(device))
            second_embeddings = model(second_images.to(device))
            pair_distances = torch.linalg.vector_norm(
                first_embeddings - second_embeddings, dim=1
            )
            distances.extend(pair_distances.cpu().tolist())
            labels.extend(same_person.tolist())

    return distances, labels


def select_threshold(distances, labels):
    if not distances:
        raise ValueError("Cannot select a threshold without validation pairs.")

    best_threshold = None
    best_accuracy = -1.0
    for threshold in sorted(set(distances)):
        correct = sum(
            (distance <= threshold) == bool(label)
            for distance, label in zip(distances, labels)
        )
        accuracy = correct / len(labels)
        if accuracy > best_accuracy:
            best_threshold = threshold
            best_accuracy = accuracy

    return best_threshold, best_accuracy


def main():
    random.seed(SPLIT_SEED)
    torch.manual_seed(SPLIT_SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(4)
    print("Training device:", device)

    transform = Compose([
        Resize((IMAGE_SIZE, IMAGE_SIZE)),
        ToTensor(),
    ])

    people_pool = pd.read_csv(DATASET_DIR / "peopleDevTrain.csv")
    shuffled_people = people_pool.sample(
        frac=1,
        random_state=SPLIT_SEED,
    ).reset_index(drop=True)
    validation_size = max(1, int(len(shuffled_people) * VALIDATION_FRACTION))
    validation_people = shuffled_people.iloc[:validation_size].copy()
    train_people = shuffled_people.iloc[validation_size:].copy()
    test_people = pd.read_csv(DATASET_DIR / "peopleDevTest.csv")

    train_ids = set(train_people["name"])
    validation_ids = set(validation_people["name"])
    test_ids = set(test_people["name"])
    if (
        train_ids & validation_ids
        or train_ids & test_ids
        or validation_ids & test_ids
    ):
        raise ValueError("Training, validation, and test identities must be disjoint.")
    print("Training identities:", len(train_ids))
    print("Validation identities:", len(validation_ids))
    print("Test identities:", len(test_ids))

    train_dataset = SplitTripletDataset(train_people, transform)
    validation_dataset = SplitTripletDataset(
        validation_people,
        transform,
        fixed_triplets=True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    print("Training triplet anchors:", len(train_dataset))
    print("Validation triplet anchors:", len(validation_dataset))

    model = EmbeddingNetwork(embedding_dim=EMBEDDING_DIM).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    training_losses = []
    validation_losses = []

    for epoch in range(1, EPOCHS + 1):
        training_loss, training_accuracy = run_triplet_epoch(
            model, train_loader, device, optimizer
        )
        validation_loss, validation_accuracy = run_triplet_epoch(
            model, validation_loader, device
        )
        training_losses.append(training_loss)
        validation_losses.append(validation_loss)
        print(
            f"Epoch {epoch}/{EPOCHS} - "
            f"train loss: {training_loss:.4f}, "
            f"validation loss: {validation_loss:.4f}, "
            f"validation triplet accuracy: {validation_accuracy:.3f}"
        )

    validation_pairs = create_validation_pairs(validation_people)
    verification_dataset = VerificationPairDataset(validation_pairs, transform)
    verification_loader = DataLoader(
        verification_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    print("Validation threshold-calibration pairs:", len(verification_dataset))
    pair_distances, pair_labels = get_pair_distances(
        model, verification_loader, device
    )
    threshold, pair_accuracy = select_threshold(pair_distances, pair_labels)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    weights_path = MODELS_DIR / "identix_lfw_independent.pth"
    config_path = MODELS_DIR / "identix_lfw_independent_config.json"
    loss_plot_path = RESULTS_DIR / "training_validation_loss.png"

    torch.save(model.state_dict(), weights_path)

    config = {
        "architecture": "EmbeddingNetwork",
        "embedding_dim": EMBEDDING_DIM,
        "triplet_margin": TRIPLET_MARGIN,
        "input_size": [IMAGE_SIZE, IMAGE_SIZE],
        "color_mode": "RGB",
        "pixel_range": [0.0, 1.0],
        "embedding_normalization": "L2",
        "distance_metric": "euclidean",
        "recognition_threshold": threshold,
        "same_person_if_distance_at_most": threshold,
        "validation_pair_accuracy": pair_accuracy,
        "training_split": "peopleDevTrain.csv identities excluding validation holdout",
        "validation_split": "10% identity holdout from peopleDevTrain.csv",
        "test_split": "peopleDevTest.csv and DevTest verification pairs",
        "validation_fraction": VALIDATION_FRACTION,
        "split_random_state": SPLIT_SEED,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
    }
    with config_path.open("w", encoding="utf-8") as file:
        json.dump(config, file, indent=2)

    plt.figure()
    plt.plot(range(1, EPOCHS + 1), training_losses, label="Training loss")
    plt.plot(range(1, EPOCHS + 1), validation_losses, label="Validation loss")
    plt.xlabel("Epoch")
    plt.ylabel("Triplet loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(loss_plot_path)
    plt.close()

    loaded_model = EmbeddingNetwork(embedding_dim=EMBEDDING_DIM).to(device)
    loaded_model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    loaded_model.eval()

    print("Validation pair accuracy:", round(pair_accuracy, 4))
    print("Selected recognition threshold:", round(threshold, 4))
    print("Weights saved:", weights_path)
    print("Configuration saved:", config_path)
    print("Loss plot saved:", loss_plot_path)
    print("Saved weights reload check: passed")


if __name__ == "__main__":
    main()
