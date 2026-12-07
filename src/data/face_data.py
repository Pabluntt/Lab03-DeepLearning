from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


@dataclass(frozen=True)
class FaceData:
    images: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class FaceSplits:
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray

    def validate(self, labels: np.ndarray) -> None:
        pieces = (self.train, self.val, self.test)
        all_indices = np.concatenate(pieces)
        if not np.array_equal(np.sort(all_indices), np.arange(len(labels))):
            raise ValueError("Los índices deben ser disjuntos y cubrir todo el dataset.")
        identities = np.unique(labels)
        if any(not np.array_equal(np.unique(labels[p]), identities) for p in pieces):
            raise ValueError("Cada split debe contener todas las identidades.")
        if tuple(map(len, pieces)) != (240, 60, 100):
            raise ValueError(f"Tamaños esperados 240/60/100; recibidos {tuple(map(len, pieces))}.")


def load_olivetti(data_home: str | Path = "dataset/sklearn_cache") -> FaceData:
    bunch = fetch_olivetti_faces(
        data_home=str(data_home), shuffle=False, download_if_missing=True
    )
    images = np.asarray(bunch.images, dtype=np.float32)[:, None, :, :]
    labels = np.asarray(bunch.target, dtype=np.int64)
    if images.shape != (400, 1, 64, 64) or np.unique(labels).size != 40:
        raise ValueError(f"Olivetti presenta dimensiones/clases inesperadas: {images.shape}.")
    if not np.isfinite(images).all() or images.min() < 0 or images.max() > 1:
        raise ValueError("Las imágenes de Olivetti deben estar en [0, 1].")
    return FaceData(images=images, labels=labels)


def make_face_splits(labels: np.ndarray, seed: int = 42) -> FaceSplits:
    indices = np.arange(len(labels), dtype=np.int64)
    train_val, test = train_test_split(
        indices, test_size=0.25, random_state=seed, stratify=labels
    )
    train, val = train_test_split(
        train_val, test_size=0.20, random_state=seed, stratify=labels[train_val]
    )
    splits = FaceSplits(np.sort(train), np.sort(val), np.sort(test))
    splits.validate(labels)
    return splits


def load_or_create_face_splits(
    labels: np.ndarray, path: str | Path, seed: int = 42, force: bool = False
) -> FaceSplits:
    path = Path(path)
    if path.exists() and not force:
        with np.load(path, allow_pickle=False) as saved:
            if int(saved["seed"]) != seed or int(saved["n_samples"]) != len(labels):
                raise ValueError(f"{path} usa otra semilla o tamaño; usa --force para regenerar.")
            splits = FaceSplits(saved["train"], saved["val"], saved["test"])
        splits.validate(labels)
        return splits
    splits = make_face_splits(labels, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        train=splits.train,
        val=splits.val,
        test=splits.test,
        seed=np.asarray(seed),
        n_samples=np.asarray(len(labels)),
    )
    return splits


class FaceReconstructionDataset(Dataset):
    def __init__(self, images: np.ndarray) -> None:
        values = np.asarray(images, dtype=np.float32)
        if values.ndim != 4 or values.shape[1:] != (1, 64, 64):
            raise ValueError("images debe tener forma [N, 1, 64, 64].")
        self.images = torch.from_numpy(np.ascontiguousarray(values))

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int) -> torch.Tensor:
        return self.images[index]
