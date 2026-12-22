"""LFW image datasets, identity-aware batches, and verification-pair loading."""

import random
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, Sampler
from torchvision.transforms import (
    ColorJitter,
    Compose,
    RandomHorizontalFlip,
    Resize,
    ToTensor,
)


def image_path(image_root, person, number):
    return Path(image_root) / person / f"{person}_{int(number):04d}.jpg"


def image_transform(image_size, training=False):
    transforms = [Resize((image_size, image_size))]
    if training:
        transforms.extend((
            RandomHorizontalFlip(p=0.5),
            ColorJitter(brightness=0.12, contrast=0.12),
        ))
    transforms.append(ToTensor())
    return Compose(transforms)


class LFWImageDataset(Dataset):
    """Load individual face images with identity labels."""

    def __init__(self, people, image_root, transform):
        self.image_root = Path(image_root)
        self.transform = transform
        self.people = []
        self.samples = []
        self.indices_by_identity = {}

        for person, image_count in zip(people["name"], people["images"]):
            image_count = int(image_count)
            if image_count < 2:
                continue
            label = len(self.people)
            self.people.append(person)
            self.indices_by_identity[label] = []
            for number in range(1, image_count + 1):
                path = image_path(self.image_root, person, number)
                if not path.is_file():
                    raise FileNotFoundError(f"LFW image listed in metadata is missing: {path}")
                index = len(self.samples)
                self.samples.append((path, label))
                self.indices_by_identity[label].append(index)

        if len(self.people) < 2:
            raise ValueError("At least two identities with two images are required.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label


class IdentityBatchSampler(Sampler):
    """Build batches with multiple images from each of several identities."""

    def __init__(
        self,
        dataset,
        identities_per_batch=16,
        images_per_identity=2,
        batches_per_epoch=None,
        seed=42,
    ):
        self.identity_indices = {
            label: indices
            for label, indices in dataset.indices_by_identity.items()
            if len(indices) >= images_per_identity
        }
        self.identities_per_batch = identities_per_batch
        self.images_per_identity = images_per_identity
        self.seed = seed
        self.epoch = 0
        if len(self.identity_indices) < identities_per_batch:
            raise ValueError(
                f"Need at least {identities_per_batch} identities with "
                f"{images_per_identity} images each."
            )
        self.batches_per_epoch = batches_per_epoch or max(
            1,
            len(dataset) // (identities_per_batch * images_per_identity),
        )

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return self.batches_per_epoch

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        identity_labels = list(self.identity_indices)
        for _ in range(self.batches_per_epoch):
            selected = rng.sample(identity_labels, self.identities_per_batch)
            batch = []
            for label in selected:
                batch.extend(rng.sample(
                    self.identity_indices[label],
                    self.images_per_identity,
                ))
            yield batch


class VerificationPairDataset(Dataset):
    """Load same-person and different-person verification pairs."""

    def __init__(self, pairs, transform):
        self.pairs = pairs
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        first_path, second_path, same_person = self.pairs[index]
        with Image.open(first_path) as first_image:
            first = self.transform(first_image.convert("RGB"))
        with Image.open(second_path) as second_image:
            second = self.transform(second_image.convert("RGB"))
        return first, second, int(same_person)


def load_lfw_verification_pairs(image_root, splits_dir, split="DevTest"):
    """Read official LFW match and mismatch pair CSVs."""
    splits_dir = Path(splits_dir)
    match_path = splits_dir / f"matchpairs{split}.csv"
    mismatch_path = splits_dir / f"mismatchpairs{split}.csv"
    for path in (match_path, mismatch_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required LFW verification file is missing: {path}")

    pairs = []
    identities = set()
    matches = pd.read_csv(match_path)
    mismatches = pd.read_csv(mismatch_path)
    for row in matches.itertuples(index=False):
        name, first_number, second_number = row
        pairs.append((
            image_path(image_root, name, first_number),
            image_path(image_root, name, second_number),
            1,
        ))
        identities.add(name)
    for row in mismatches.itertuples(index=False):
        first_name, first_number, second_name, second_number = row
        pairs.append((
            image_path(image_root, first_name, first_number),
            image_path(image_root, second_name, second_number),
            0,
        ))
        identities.update((first_name, second_name))

    if not pairs:
        raise ValueError(f"No verification pairs were found for {split}.")
    missing = [str(path) for first, second, _ in pairs for path in (first, second)
               if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Verification pair image is missing: {missing[0]}")
    return pairs, identities


def create_identity_verification_pairs(people, image_root):
    """Create balanced positive/negative pairs from a held-out identity split."""
    eligible = [
        person for person, count in zip(people["name"], people["images"])
        if int(count) >= 2
    ]
    if len(eligible) < 2:
        raise ValueError("Validation needs at least two identities with two images.")

    pairs = []
    for index, person in enumerate(eligible):
        next_person = eligible[(index + 1) % len(eligible)]
        pairs.append((
            image_path(image_root, person, 1),
            image_path(image_root, person, 2),
            1,
        ))
        pairs.append((
            image_path(image_root, person, 1),
            image_path(image_root, next_person, 1),
            0,
        ))
    return pairs
