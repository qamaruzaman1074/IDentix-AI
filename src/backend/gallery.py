import json
from pathlib import Path

import numpy as np


class Gallery:
    def __init__(self, gallery_dir):
        self.directory = Path(gallery_dir)
        self.metadata_path = self.directory / "gallery_embeddings.json"
        self.embeddings_path = self.directory / "gallery_embeddings.npz"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.load()

    def load(self):
        if self.metadata_path.exists():
            with self.metadata_path.open("r", encoding="utf-8") as file:
                self.metadata = json.load(file)
        else:
            self.metadata = {"identities": {}}

        if self.embeddings_path.exists():
            with np.load(self.embeddings_path, allow_pickle=False) as data:
                self.names = [str(name) for name in data["names"].tolist()]
                self.embeddings = data["embeddings"].copy()
        else:
            self.names = []
            self.embeddings = np.empty((0, 128), dtype=np.float32)

    def save(self):
        with self.metadata_path.open("w", encoding="utf-8") as file:
            json.dump(self.metadata, file, indent=2)
        np.savez(
            self.embeddings_path,
            names=np.asarray(self.names, dtype=str),
            embeddings=self.embeddings,
        )

    def normalize_name(self, name):
        normalized = " ".join(name.strip().split())
        if not normalized:
            raise ValueError("Identity name cannot be empty.")
        return normalized

    def list_names(self):
        return sorted(self.metadata["identities"].keys())

    def get_embeddings(self, name):
        name = self.normalize_name(name)
        indexes = [
            index for index, stored_name in enumerate(self.names)
            if stored_name == name
        ]
        if not indexes:
            return None
        return self.embeddings[indexes]

    def identity_summary(self):
        summaries = []
        for name in self.list_names():
            embeddings = self.get_embeddings(name)
            embedding_count = 0 if embeddings is None else len(embeddings)
            summaries.append({
                "identity": name,
                "embedding_count": embedding_count,
            })
        return summaries

    def enroll(self, name, embedding, image_file_name=None):
        name = self.normalize_name(name)
        embedding = np.asarray(embedding, dtype=np.float32).reshape(1, -1)

        if name not in self.metadata["identities"]:
            self.metadata["identities"][name] = {
                "image_files": [],
                "embedding_count": 0,
            }

        if len(self.embeddings) == 0:
            self.embeddings = embedding
        else:
            if embedding.shape[1] != self.embeddings.shape[1]:
                raise ValueError("The embedding size does not match the gallery.")
            self.embeddings = np.vstack([self.embeddings, embedding])
        self.names.append(name)

        identity = self.metadata["identities"][name]
        identity["embedding_count"] = identity.get("embedding_count", 0) + 1
        if image_file_name:
            identity["image_files"].append(image_file_name)

        self.save()

    def delete(self, name):
        name = self.normalize_name(name)
        if name not in self.metadata["identities"]:
            return False

        keep_indexes = [
            index for index, stored_name in enumerate(self.names)
            if stored_name != name
        ]
        self.names = [self.names[index] for index in keep_indexes]
        if keep_indexes:
            self.embeddings = self.embeddings[keep_indexes]
        else:
            self.embeddings = np.empty((0, self.embeddings.shape[1]), dtype=np.float32)

        del self.metadata["identities"][name]
        self.save()
        return True
