"""Explore LFW data and prepare triplets for later model work."""

import random
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import ToTensor

DATASET_DIR = Path("dataset")
IMAGE_DIR = DATASET_DIR / "lfw-deepfunneled" / "lfw-deepfunneled"
RESULTS_DIR = Path("results")
TRIPLET_MARGIN = 0.2


class LFWTripletDataset(Dataset):
    """Return an anchor, a same-person positive, and a different-person negative."""

    def __init__(self, identity_counts, image_dir, transform):
        self.image_paths_by_person = {}

        for person, image_count in zip(
            identity_counts["name"], identity_counts["images"]
        ):
            image_count = int(image_count)
            if image_count >= 2:
                self.image_paths_by_person[person] = [
                    image_dir / person / f"{person}_{number:04d}.jpg"
                    for number in range(1, image_count + 1)
                ]

        self.person_names = list(self.image_paths_by_person)
        self.person_to_label = {
            person: label for label, person in enumerate(self.person_names)
        }
        self.anchor_items = [
            (person, image_path)
            for person, image_paths in self.image_paths_by_person.items()
            for image_path in image_paths
        ]
        self.transform = transform

    def __len__(self):
        return len(self.anchor_items)

    def _load_image(self, image_path):
        with Image.open(image_path) as image:
            return self.transform(image.convert("RGB"))

    def __getitem__(self, index):
        anchor_person, anchor_path = self.anchor_items[index]
        positive_candidates = [
            path
            for path in self.image_paths_by_person[anchor_person]
            if path != anchor_path
        ]
        positive_path = random.choice(positive_candidates)

        negative_candidates = [
            person for person in self.person_names if person != anchor_person
        ]
        negative_person = random.choice(negative_candidates)
        negative_path = random.choice(
            self.image_paths_by_person[negative_person]
        )

        anchor_label = self.person_to_label[anchor_person]
        negative_label = self.person_to_label[negative_person]
        return (
            self._load_image(anchor_path),
            self._load_image(positive_path),
            self._load_image(negative_path),
            anchor_label,
            anchor_label,
            negative_label,
        )


def compare_mining_types(
    anchor_embeddings,
    positive_embeddings,
    negative_embeddings,
    margin,
):
    """Classify triplets by their anchor-positive and anchor-negative distances."""
    positive_distances = torch.linalg.vector_norm(
        anchor_embeddings - positive_embeddings, dim=1
    )
    negative_distances = torch.linalg.vector_norm(
        anchor_embeddings - negative_embeddings, dim=1
    )

    easy = negative_distances >= positive_distances + margin
    semi_hard = (
        (negative_distances > positive_distances)
        & (negative_distances < positive_distances + margin)
    )
    hard = negative_distances <= positive_distances
    return {"easy": easy, "semi-hard": semi_hard, "hard": hard}


identity_counts = pd.read_csv(DATASET_DIR / "lfw_allnames.csv")

print(identity_counts.head())
print("Identity-count table shape:", identity_counts.shape)
print("Total identities:", len(identity_counts))
print("Total images:", identity_counts["images"].sum())
print("Minimum images per identity:", identity_counts["images"].min())
print("Maximum images per identity:", identity_counts["images"].max())

single_image_count = (identity_counts["images"] == 1).sum()
single_image_percent = single_image_count / len(identity_counts) * 100
print("Identities with one image:", single_image_count)
print("Percent with one image:", round(single_image_percent, 2), "%")

sample_person = identity_counts.iloc[0]["name"]
sample_image = next((IMAGE_DIR / sample_person).glob("*.jpg"))
with Image.open(sample_image) as image:
    print("Sample image:", sample_image)
    print("Image size:", image.size)
    print("Image mode:", image.mode)

train_ids = set(pd.read_csv(DATASET_DIR / "peopleDevTrain.csv")["name"])
test_ids = set(pd.read_csv(DATASET_DIR / "peopleDevTest.csv")["name"])
print("Train/test identity overlap:", len(train_ids & test_ids))

RESULTS_DIR.mkdir(exist_ok=True)

plt.figure()
plt.hist(identity_counts["images"], bins=30)
plt.xlabel("Images per identity")
plt.ylabel("Number of identities")
plt.title("LFW Images per Identity")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "images_per_identity.png")
plt.show()
plt.close()

top_people = identity_counts.nlargest(10, "images")
plt.figure(figsize=(10, 5))
plt.bar(top_people["name"], top_people["images"])
plt.xticks(rotation=45, ha="right")
plt.xlabel("Identity")
plt.ylabel("Number of images")
plt.title("Top 10 LFW Identities by Image Count")
plt.tight_layout()
plt.savefig(RESULTS_DIR / "top_10_identities.png")
plt.show()
plt.close()

triplet_dataset = LFWTripletDataset(
    identity_counts,
    IMAGE_DIR,
    ToTensor(),
)
triplet_loader = DataLoader(
    triplet_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0,
)

(
    anchor_images,
    positive_images,
    negative_images,
    anchor_labels,
    positive_labels,
    negative_labels,
) = next(iter(triplet_loader))

print("Triplet-eligible identities:", len(triplet_dataset.person_names))
print("Triplet-eligible anchor images:", len(triplet_dataset))
print("Anchor batch shape:", tuple(anchor_images.shape))
print("Positive batch shape:", tuple(positive_images.shape))
print("Negative batch shape:", tuple(negative_images.shape))
print("Anchor/positive labels match:", torch.equal(anchor_labels, positive_labels))
print("Anchor/negative labels differ:", bool(torch.all(anchor_labels != negative_labels)))

synthetic_anchors = torch.tensor([[0.0, 0.0]] * 3)
synthetic_positives = torch.tensor([[1.0, 0.0]] * 3)
synthetic_negatives = torch.tensor(
    [[1.5, 0.0], [1.1, 0.0], [0.5, 0.0]]
)
mining_results = compare_mining_types(
    synthetic_anchors,
    synthetic_positives,
    synthetic_negatives,
    TRIPLET_MARGIN,
)

print("Mining-rule demo uses synthetic embeddings, not a trained model:")
for mining_type, mask in mining_results.items():
    print(f"{mining_type} triplets:", int(mask.sum()))
