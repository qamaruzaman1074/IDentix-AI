"""Prepare deterministic identity-wise splits and genuine LFW summary plots."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_DIR / "data" / "lfw"
SPLITS_DIR = DATASET_DIR / "splits"
IMAGE_DIR = DATASET_DIR / "lfw-deepfunneled"
PLOTS_DIR = PROJECT_DIR / "results" / "plots"


def prepare_identity_splits(validation_fraction=0.1, seed=42):
    """Split official development identities into train/validation; keep DevTest untouched."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one.")
    train_metadata = SPLITS_DIR / "peopleDevTrain.csv"
    test_metadata = SPLITS_DIR / "peopleDevTest.csv"
    if not train_metadata.is_file() or not test_metadata.is_file():
        raise FileNotFoundError(
            "LFW identity metadata must include peopleDevTrain.csv and "
            "peopleDevTest.csv under data/lfw/splits."
        )

    people_train = pd.read_csv(train_metadata)
    people_test = pd.read_csv(test_metadata)
    if not {"name", "images"} <= set(people_train.columns):
        raise ValueError("peopleDevTrain.csv must contain name and images columns.")
    if not {"name", "images"} <= set(people_test.columns):
        raise ValueError("peopleDevTest.csv must contain name and images columns.")
    if people_train["name"].duplicated().any() or people_test["name"].duplicated().any():
        raise ValueError("LFW split metadata contains duplicate identity names.")

    shuffled = people_train.sample(frac=1, random_state=seed).reset_index(drop=True)
    validation_size = max(1, round(len(shuffled) * validation_fraction))
    if validation_size >= len(shuffled):
        raise ValueError("Not enough training identities for a train/validation split.")
    validation = shuffled.iloc[:validation_size].sort_values("name")
    training = shuffled.iloc[validation_size:].sort_values("name")

    train_ids = set(training["name"])
    validation_ids = set(validation["name"])
    test_ids = set(people_test["name"])
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Training, validation, and official test identities overlap.")

    for frame in (training, validation, people_test):
        for person, count in zip(frame["name"], frame["images"]):
            if int(count) < 1:
                raise ValueError(f"Identity {person!r} has an invalid image count.")
            image = IMAGE_DIR / person / f"{person}_0001.jpg"
            if not image.is_file():
                raise FileNotFoundError(f"First image for identity {person!r} is missing: {image}")

    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    training.to_csv(SPLITS_DIR / "peopleTrain.csv", index=False)
    validation.to_csv(SPLITS_DIR / "peopleValidation.csv", index=False)
    return training, validation, people_test


def generate_dataset_plots():
    """Generate image-count and actual pixel-dimension distributions from LFW."""
    counts_path = SPLITS_DIR / "lfw_allnames.csv"
    if not counts_path.is_file():
        raise FileNotFoundError(f"LFW identity count metadata is missing: {counts_path}")
    counts = pd.read_csv(counts_path)
    if not {"name", "images"} <= set(counts.columns):
        raise ValueError("lfw_allnames.csv must contain name and images columns.")

    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(counts["images"], bins=30, color="#4477aa")
    axis.set(title="LFW Images per Identity", xlabel="Images per identity",
             ylabel="Number of identities")
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / "dataset_distribution.png", dpi=150)
    plt.close(figure)

    dimensions = []
    for person, count in zip(counts["name"], counts["images"]):
        for number in range(1, int(count) + 1):
            path = IMAGE_DIR / person / f"{person}_{number:04d}.jpg"
            if not path.is_file():
                raise FileNotFoundError(f"LFW image listed in metadata is missing: {path}")
            with Image.open(path) as image:
                dimensions.append(image.size)

    widths, heights = zip(*dimensions)
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.hist(widths, bins=20, alpha=0.65, label="Width")
    axis.hist(heights, bins=20, alpha=0.65, label="Height")
    axis.set(title=f"LFW Image Dimensions ({len(dimensions)} images)",
             xlabel="Pixels", ylabel="Number of images")
    axis.legend()
    figure.tight_layout()
    figure.savefig(PLOTS_DIR / "image_size_distribution.png", dpi=150)
    plt.close(figure)
    return len(dimensions)


def main():
    training, validation, test = prepare_identity_splits()
    image_count = generate_dataset_plots()
    print(f"Train identities: {len(training)}")
    print(f"Validation identities: {len(validation)}")
    print(f"Independent test identities: {len(test)}")
    print(f"Verified image dimensions: {image_count}")


if __name__ == "__main__":
    main()
