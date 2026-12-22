"""Evaluate the saved model on the independent LFW DevTest identities."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src.dataset import (
    VerificationPairDataset,
    image_path,
    image_transform,
    load_lfw_verification_pairs,
)
from src.model import EmbeddingNetwork
from src.preprocessing import IMAGE_DIR, SPLITS_DIR, prepare_identity_splits

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"
WEIGHTS_PATH = MODELS_DIR / "best_model.pth"
CONFIG_PATH = MODELS_DIR / "config.json"


def verify_independent_test(pair_identities):
    """Ensure official test-pair identities do not occur in train/validation."""
    for path in (
        SPLITS_DIR / "peopleTrain.csv",
        SPLITS_DIR / "peopleValidation.csv",
        SPLITS_DIR / "peopleDevTest.csv",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Prepared identity split is missing: {path}")
    training_ids = set(pd.read_csv(SPLITS_DIR / "peopleTrain.csv")["name"])
    validation_ids = set(pd.read_csv(SPLITS_DIR / "peopleValidation.csv")["name"])
    test_ids = set(pd.read_csv(SPLITS_DIR / "peopleDevTest.csv")["name"])
    if training_ids & validation_ids or training_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Train, validation, and test identities are not independent.")
    if not pair_identities <= test_ids:
        raise ValueError("A DevTest pair identity is missing from peopleDevTest.csv.")
    if pair_identities & (training_ids | validation_ids):
        raise ValueError("A test-pair identity was used for training or validation.")
    return test_ids


def embed_test_examples(model, device, identity_names, image_size, max_identities=20):
    people = pd.read_csv(SPLITS_DIR / "peopleDevTest.csv")
    image_counts = dict(zip(people["name"], people["images"]))
    selected_people = sorted(
        name for name in identity_names if int(image_counts.get(name, 0)) >= 2
    )[:max_identities]
    transform = image_transform(image_size)
    images = []
    labels = []
    with torch.inference_mode():
        for person in selected_people:
            for number in range(1, 5):
                path = image_path(IMAGE_DIR, person, number)
                if not path.is_file():
                    continue
                with Image.open(path) as image:
                    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
                images.append(model(tensor).cpu().numpy()[0])
                labels.append(person)
    if len(images) < 3 or len(set(labels)) < 2:
        raise ValueError("Not enough independent test images for embedding visualization.")
    points = PCA(n_components=2, random_state=42).fit_transform(np.asarray(images))
    return points, labels


def save_evaluation_plots(labels, distances, predictions, threshold, auc, model, device,
                          test_identities, image_size):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Unknown / impostor", "Recognized / genuine"],
    )
    display.plot(cmap="Blues", values_format="d")
    plt.title("Independent LFW Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "confusion_matrix.png", dpi=160)
    plt.close()

    false_positive_rate, true_positive_rate, _ = roc_curve(
        labels,
        [-distance for distance in distances],
    )
    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {auc:.3f}")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Chance")
    axis.set(
        xlabel="False positive rate",
        ylabel="True positive rate",
        title="Independent LFW Test ROC Curve",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / "roc_curve.png", dpi=160)
    plt.close(figure)

    genuine = [distance for distance, label in zip(distances, labels) if label == 1]
    impostor = [distance for distance, label in zip(distances, labels) if label == 0]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(genuine, bins=30, alpha=0.6, label="Genuine")
    axis.hist(impostor, bins=30, alpha=0.6, label="Impostor")
    axis.axvline(
        threshold,
        color="red",
        linestyle="--",
        label=f"Validation threshold = {threshold:.4f}",
    )
    axis.set(
        xlabel="Euclidean embedding distance",
        ylabel="Number of pairs",
        title="Independent Test Pair Distances",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / "distance_histograms.png", dpi=160)
    plt.close(figure)

    points, embedding_labels = embed_test_examples(
        model,
        device,
        test_identities,
        image_size,
    )
    figure, axis = plt.subplots(figsize=(9, 7))
    for person in sorted(set(embedding_labels)):
        indexes = [index for index, name in enumerate(embedding_labels) if name == person]
        axis.scatter(points[indexes, 0], points[indexes, 1], label=person, s=22)
    axis.set(
        xlabel="PCA component 1",
        ylabel="PCA component 2",
        title="Independent Test Embeddings (PCA)",
    )
    axis.legend(fontsize="x-small", bbox_to_anchor=(1.02, 1), loc="upper left")
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / "embeddings_visualization.png", dpi=160)
    plt.close(figure)


def main():
    if not WEIGHTS_PATH.is_file() or not CONFIG_PATH.is_file():
        raise FileNotFoundError(
            "Train the model first; models/best_model.pth and models/config.json "
            "are both required."
        )
    with CONFIG_PATH.open(encoding="utf-8") as file:
        config = json.load(file)
    for key in ("embedding_dim", "input_size", "recognition_threshold",
                "validation_fraction", "split_random_state"):
        if key not in config:
            raise ValueError(f"Model configuration is missing required field {key!r}.")

    if not (SPLITS_DIR / "peopleTrain.csv").is_file() or not (
        SPLITS_DIR / "peopleValidation.csv"
    ).is_file():
        prepare_identity_splits(
            validation_fraction=config["validation_fraction"],
            seed=config["split_random_state"],
        )

    pairs, pair_identities = load_lfw_verification_pairs(
        IMAGE_DIR,
        SPLITS_DIR,
        split="DevTest",
    )
    test_identities = verify_independent_test(pair_identities)
    print(f"Independent test identity check: passed ({len(pair_identities)} pair identities)")
    print(f"Independent verification pairs: {len(pairs)}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    model = EmbeddingNetwork(embedding_dim=config["embedding_dim"]).to(device)
    model.load_state_dict(
        torch.load(WEIGHTS_PATH, map_location=device, weights_only=True)
    )
    model.eval()
    dataset = VerificationPairDataset(
        pairs,
        image_transform(config["input_size"][0]),
    )
    loader = DataLoader(
        dataset,
        batch_size=config.get("batch_size", 32),
        shuffle=False,
        num_workers=0,
    )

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

    threshold = float(config["recognition_threshold"])
    predictions = [int(distance <= threshold) for distance in distances]
    scores = [-distance for distance in distances]
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    false_accepts = int(matrix[0, 1])
    false_rejects = int(matrix[1, 0])
    false_accept_rate = false_accepts / max(1, int(sum(label == 0 for label in labels)))
    false_reject_rate = false_rejects / max(1, int(sum(label == 1 for label in labels)))
    roc_auc = roc_auc_score(labels, scores)
    fpr_curve, tpr_curve, _ = roc_curve(labels, scores)
    eer_index = int(np.argmin(np.abs(fpr_curve - (1 - tpr_curve))))
    eer = float((fpr_curve[eer_index] + 1 - tpr_curve[eer_index]) / 2)

    metrics = {
        "test_split": "matchpairsDevTest.csv and mismatchpairsDevTest.csv",
        "test_pairs": len(labels),
        "test_identities": len(pair_identities),
        "threshold_from_validation_config": threshold,
        "decision_rule": "Recognized when distance <= validation threshold; else Unknown",
        "threshold_selection_split": "identity-wise validation holdout from peopleDevTrain.csv",
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1_score": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc),
        "false_accept_rate": float(false_accept_rate),
        "false_reject_rate": float(false_reject_rate),
        "equal_error_rate": eer,
        "unknown_predictions": int(sum(prediction == 0 for prediction in predictions)),
        "confusion_matrix_labels": ["Unknown/impostor", "Recognized/genuine"],
        "confusion_matrix": matrix.tolist(),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = RESULTS_DIR / "part_c_metrics.json"
    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    save_evaluation_plots(
        labels,
        distances,
        predictions,
        threshold,
        roc_auc,
        model,
        device,
        test_identities,
        config["input_size"][0],
    )

    print(f"Validation-selected threshold: {threshold:.6f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Balanced accuracy: {metrics['balanced_accuracy']:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}; EER: {eer:.4f}")
    print(f"False accept rate: {false_accept_rate:.4f}")
    print(f"False reject rate: {false_reject_rate:.4f}")
    print("Confusion matrix [Unknown, Recognized]:")
    print(matrix)
    print(f"Metrics: {metrics_path}")
    print(f"Plots: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
