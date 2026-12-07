import json
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader


def _mse_epoch(model, loader, device, optimizer=None) -> float:
    training = optimizer is not None
    model.train(training)
    squared_error = 0.0
    pixel_count = 0
    with torch.set_grad_enabled(training):
        for images in loader:
            images = images.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            reconstructed = model(images)
            loss = nn.functional.mse_loss(reconstructed, images)
            if training:
                loss.backward()
                optimizer.step()
            squared_error += (reconstructed.detach() - images).square().sum().item()
            pixel_count += images.numel()
    return squared_error / pixel_count


def train_face_autoencoder(
    model,
    train_loader: DataLoader,
    val_loader: DataLoader,
    output_dir: str | Path,
    device: torch.device,
    epochs: int = 50,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 10,
) -> dict:
    if epochs < 1 or patience < 1:
        raise ValueError("epochs y patience deben ser positivos.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    best_val = float("inf")
    best_epoch = 0
    stale = 0
    history = {"train_mse": [], "val_mse": []}
    checkpoint_path = output_dir / "best_model.pt"
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        train_mse = _mse_epoch(model, train_loader, device, optimizer)
        val_mse = _mse_epoch(model, val_loader, device)
        history["train_mse"].append(train_mse)
        history["val_mse"].append(val_mse)
        print(f"Época {epoch:03d}/{epochs} | MSE TRAIN={train_mse:.6f} | VAL={val_mse:.6f}")
        if val_mse < best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "latent_dim": model.latent_dim,
                    "best_epoch": best_epoch,
                    "best_val_mse": best_val,
                },
                checkpoint_path,
            )
        else:
            stale += 1
            if stale >= patience:
                break
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    result = {
        **history,
        "best_epoch": best_epoch,
        "best_val_mse": best_val,
        "duration_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint_path),
    }
    (output_dir / "history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
