from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import fetch_lfw_people, fetch_olivetti_faces
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset


@dataclass(frozen=True)
class FaceData:
    images: np.ndarray  # float32 [N,1,64,64] in [0,1]
    labels: np.ndarray  # int64 [N]
    name: str
    class_names: tuple[str, ...] | None = None  # id -> nombre legible


class FaceDataset(Dataset):
    def __init__(self, images: np.ndarray, labels: np.ndarray | None = None):
        self.images = torch.from_numpy(images).float()
        self.labels = None if labels is None else torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx):
        x = self.images[idx]
        if self.labels is None:
            return x
        return x, self.labels[idx]


def _to_chw64(images: np.ndarray) -> np.ndarray:
    # images: [N,H,W] or [N,H,W,C]
    arr = np.asarray(images)
    if arr.ndim == 4:  # RGB
        arr = arr.mean(axis=-1)
    if arr.ndim != 3:
        raise ValueError(f"Formato de imagen no soportado: {arr.shape}")
    # Mantener una escala de intensidad común entre imágenes. En particular,
    # fetch_lfw_people ya entrega valores en [0,1]; normalizar cada rostro por
    # separado altera contraste e iluminación, que son parte de la variación LFW.
    arr = arr.astype(np.float32)
    if arr.max() > 1.5:
        arr = arr / 255.0
    arr = np.clip(arr, 0.0, 1.0)
    # resize to 64x64 if needed
    if arr.shape[1:] != (64, 64):
        try:
            from PIL import Image
        except Exception as exc:
            raise ValueError(
                f"Se requiere PIL para redimensionar {arr.shape[1:]} -> (64,64)."
            ) from exc
        resized = []
        for img in arr:
            # PIL trabaja con uint8; la conversión conserva la intensidad [0,1].
            u8 = np.round(img * 255.0).astype(np.uint8)
            pil = Image.fromarray(u8, mode="L").resize((64, 64), Image.BILINEAR)
            resized.append(np.asarray(pil, dtype=np.float32) / 255.0)
        arr = np.stack(resized, axis=0)
    else:
        arr = arr.astype(np.float32)
    return arr[:, None, :, :].astype(np.float32)


def load_olivetti() -> FaceData:
    faces = fetch_olivetti_faces(shuffle=False)
    images = _to_chw64(faces.images)
    labels = faces.target.astype(np.int64)
    # Olivetti no trae nombres reales: se usan identificadores legibles.
    class_names = tuple(f"Identidad {i}" for i in range(int(labels.max()) + 1))
    return FaceData(images=images, labels=labels, name="olivetti", class_names=class_names)


def load_lfw(min_faces_per_person: int = 70, resize: float = 0.5) -> FaceData:
    """Construye subconjunto LFW con sklearn (sin datos externos previos).

    Se documenta la regla: color=False, min_faces_per_person configurable,
    resize de sklearn y luego reescalado a 64x64 gris en [0,1].
    """
    faces = fetch_lfw_people(color=False, min_faces_per_person=min_faces_per_person, resize=resize)
    images = _to_chw64(faces.images)
    # remap labels to 0..K-1 (conservando el orden de np.unique)
    unique_targets, labels = np.unique(faces.target, return_inverse=True)
    labels = labels.astype(np.int64)
    if len(np.unique(labels)) < 2:
        raise ValueError("El subconjunto LFW quedó con menos de 2 identidades.")
    class_names = tuple(str(faces.target_names[int(t)]) for t in unique_targets)
    return FaceData(images=images, labels=labels, name="lfw", class_names=class_names)


def save_class_names(path: str | Path, data: FaceData) -> None:
    """Guarda el mapeo id -> nombre para que la app muestre nombres legibles."""
    if not data.class_names:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mapping = {str(i): name for i, name in enumerate(data.class_names)}
    path.write_text(json.dumps(mapping, indent=2, ensure_ascii=False), encoding="utf-8")


def load_class_names(path: str | Path) -> dict[int, str]:
    path = Path(path)
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {int(k): str(v) for k, v in raw.items()}


def load_dataset(name: str) -> FaceData:
    name = name.lower().strip()
    if name == "olivetti":
        return load_olivetti()
    if name == "lfw":
        return load_lfw()
    raise ValueError(f"Base no soportada: {name}")


def stratified_splits(labels: np.ndarray, seed: int = 42):
    """60/15/25 estratificado: test=25%, luego val=20% del 75% restante."""
    idx = np.arange(len(labels))
    trainval, test = train_test_split(idx, test_size=0.25, stratify=labels, random_state=seed)
    val_size = 0.20  # 20% of 75% = 15% total
    train, val = train_test_split(trainval, test_size=val_size, stratify=labels[trainval], random_state=seed)
    return {"train": np.sort(train), "val": np.sort(val), "test": np.sort(test)}


def validate_splits(splits: dict, labels: np.ndarray) -> dict:
    train, val, test = splits["train"], splits["val"], splits["test"]
    all_idx = np.concatenate([train, val, test])
    if len(all_idx) != len(labels):
        raise ValueError(f"Particiones no cubren el dataset: {len(all_idx)} != {len(labels)}")
    if len(np.unique(all_idx)) != len(all_idx):
        raise ValueError("Hay índices repetidos entre particiones.")
    if set(np.unique(all_idx).tolist()) != set(range(len(labels))):
        raise ValueError("Las particiones no cubren exactamente el dataset.")
    ids = set(np.unique(labels).tolist())
    for name in ("train", "val", "test"):
        part_ids = set(np.unique(labels[splits[name]]).tolist())
        if part_ids != ids:
            missing = ids - part_ids
            raise ValueError(f"Split {name} no contiene todas las identidades. Faltan: {sorted(missing)[:5]}")
    return {
        "n_total": int(len(labels)),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "n_identities": int(len(ids)),
    }


def save_splits(path: str | Path, splits: dict, meta: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, train=splits["train"], val=splits["val"], test=splits["test"], meta=np.array([meta], dtype=object))


def load_splits(path: str | Path) -> dict:
    data = np.load(path, allow_pickle=True)
    return {"train": data["train"], "val": data["val"], "test": data["test"]}
