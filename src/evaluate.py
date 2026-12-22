"""Evaluate the saved LFW model on its independent DevTest pairs."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import Compose, Resize, ToTensor

from model import EmbeddingNetwork

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "dataset"
IMAGE_DIR = DATASET_DIR / "lfw-deepfunneled" / "lfw-deepfunneled"
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

WEIGHTS_PATH = MODELS_DIR / "identix_lfw_independent.pth"
CONFIG_PATH = MODELS_DIR / "identix_lfw_independent_config.json"


def image_path(person, number):
    return IMAGE_DIR / person / f"{person}_{int(number):04d}.jpg"


def load_test_pairs():
    pairs = []
    pair_identities = set()

    matched_file = DATASET_DIR / "matchpairsDevTest.csv"
    with matched_file.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file)
        next(rows)
        for person, first_number, second_number in rows:
            pairs.append((
                image_path(person, first_number),
                image_path(person, second_number),
                1,
            ))
            pair_identities.add(person)

    mismatched_file = DATASET_DIR / "mismatchpairsDevTest.csv"
    with mismatched_file.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.reader(file)
        next(rows)
        for first_person, first_number, second_person, second_number in rows:
            pairs.append((
                image_path(first_person, first_number),
                image_path(second_person, second_number),
                0,
            ))
            pair_identities.update((first_person, second_person))

    return pairs, pair_identities


class VerificationPairDataset(Dataset):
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


def verify_independent_test(pair_identities, config):
    people_pool = pd.read_csv(DATASET_DIR / "peopleDevTrain.csv")
    shuffled_people = people_pool.sample(
        frac=1,
        random_state=config["split_random_state"],
    ).reset_index(drop=True)
    validation_size = max(
        1,
        int(len(shuffled_people) * config["validation_fraction"]),
    )
    train_ids = set(shuffled_people.iloc[validation_size:]["name"])
    validation_ids = set(shuffled_people.iloc[:validation_size]["name"])
    test_ids = set(
        pd.read_csv(DATASET_DIR / "peopleDevTest.csv")["name"]
    )

    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Train, validation, and test identities are not independent.")
    if not pair_identities <= test_ids:
        raise ValueError("A DevTest pair identity is missing from peopleDevTest.csv.")
    if pair_identities & (train_ids | validation_ids):
        raise ValueError("A test-pair identity was used for training or validation.")


def main():
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    pairs, pair_identities = load_test_pairs()
    verify_independent_test(pair_identities, config)
    print("Independent test identity check: passed")
    print("Test pairs:", len(pairs))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EmbeddingNetwork(
        embedding_dim=config["embedding_dim"]
    ).to(device)
    model.load_state_dict(
        torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    )
    model.eval()

    transform = Compose([
        Resize(tuple(config["input_size"])),
        ToTensor(),
    ])
    pair_dataset = VerificationPairDataset(pairs, transform)
    pair_loader = DataLoader(
        pair_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    distances = []
    labels = []
    with torch.no_grad():
        for first_images, second_images, same_person in pair_loader:
            first_embeddings = model(first_images.to(device))
            second_embeddings = model(second_images.to(device))
            pair_distances = torch.linalg.vector_norm(
                first_embeddings - second_embeddings,
                dim=1,
            )
            distances.extend(pair_distances.cpu().tolist())
            labels.extend(same_person.tolist())

    threshold = config["recognition_threshold"]
    predictions = [
        int(distance <= threshold)
        for distance in distances
    ]
    scores = [-distance for distance in distances]

    accuracy = accuracy_score(labels, predictions)
    precision = precision_score(labels, predictions, zero_division=0)
    recall = recall_score(labels, predictions, zero_division=0)
    f1 = f1_score(labels, predictions, zero_division=0)
    roc_auc = roc_auc_score(labels, scores)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = {
        "test_split": "matchpairsDevTest.csv and mismatchpairsDevTest.csv",
        "test_pairs": len(labels),
        "test_identities": len(pair_identities),
        "threshold_from_config": threshold,
        "decision_rule": "recognized match if distance <= threshold; otherwise Unknown",
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "confusion_matrix_labels": ["Unknown/impostor", "Recognized/genuine"],
        "confusion_matrix": matrix.tolist(),
    }
    metrics_path = RESULTS_DIR / "part_c_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)

    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Unknown / impostor", "Recognized / genuine"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("LFW Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "part_c_confusion_matrix.png")
    plt.close()

    false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
    plt.figure()
    plt.plot(
        false_positive_rate,
        true_positive_rate,
        label=f"ROC-AUC = {roc_auc:.3f}",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title("LFW Test ROC Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "part_c_roc_curve.png")
    plt.close()

    genuine_distances = [
        distance for distance, label in zip(distances, labels) if label == 1
    ]
    impostor_distances = [
        distance for distance, label in zip(distances, labels) if label == 0
    ]
    plt.figure()
    plt.hist(genuine_distances, bins=30, alpha=0.6, label="Genuine")
    plt.hist(impostor_distances, bins=30, alpha=0.6, label="Impostor")
    plt.axvline(
        threshold,
        color="red",
        linestyle="--",
        label=f"Saved threshold = {threshold:.3f}",
    )
    plt.xlabel("Euclidean embedding distance")
    plt.ylabel("Number of pairs")
    plt.title("Genuine vs Impostor Distances")
    plt.legend()
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "part_c_distance_distributions.png")
    plt.close()

    print("Threshold (loaded; not retuned):", round(threshold, 4))
    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1-score:", round(f1, 4))
    print("ROC-AUC:", round(roc_auc, 4))
    print("Confusion matrix [Unknown, Recognized]:")
    print(matrix)
    print("Metrics saved:", metrics_path)
    print("Plots saved under:", RESULTS_DIR)


if __name__ == "__main__":
    main()
