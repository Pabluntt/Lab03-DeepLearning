from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.face_data import FaceReconstructionDataset
from src.models.face_autoencoder import FaceConvAutoencoder
from src.models.face_variational import FaceConvVAE


@torch.no_grad()
def extract_codes(
    checkpoint_path: str | Path,
    images: np.ndarray,
    batch_size: int = 64,
    device: torch.device | None = None,
) -> np.ndarray:
    device = device or torch.device("cpu")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_type = checkpoint.get("model_type", "cae")
    if model_type == "cvae":
        model = FaceConvVAE(int(checkpoint["latent_dim"])).to(device)
    elif model_type == "caae":
        model = FaceConvAutoencoder(int(checkpoint["latent_dim"])).to(device)
    elif model_type in ("cae", "caae"):
        model = FaceConvAutoencoder(int(checkpoint["latent_dim"])).to(device)
    else:
        raise ValueError(f"Tipo de encoder no soportado en checkpoint: {model_type}")
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    if hasattr(model, "encoder"):
        model.encoder.requires_grad_(False)
    else:
        model.features.requires_grad_(False)
    loader = DataLoader(FaceReconstructionDataset(images), batch_size=batch_size, shuffle=False)
    batches = [model.encode(batch.to(device)).cpu().numpy() for batch in loader]
    return np.concatenate(batches, axis=0).astype(np.float32)


def standardize_codes(
    train_codes: np.ndarray, other_codes: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_codes = np.asarray(train_codes, dtype=np.float32)
    other_codes = np.asarray(other_codes, dtype=np.float32)
    mean = train_codes.mean(axis=0, keepdims=True)
    scale = train_codes.std(axis=0, keepdims=True)
    scale[scale < 1e-8] = 1.0
    train_normalized = (train_codes - mean) / scale
    other_normalized = (other_codes - mean) / scale
    return train_normalized, other_normalized, mean.astype(np.float32), scale.astype(np.float32)
