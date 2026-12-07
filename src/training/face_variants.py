import json
import time
from pathlib import Path

import torch
from torch import nn


def _reconstruction_mse(model, loader, device, encoder_type: str) -> float:
    model.eval()
    squared_error = 0.0
    pixels = 0
    with torch.no_grad():
        for images in loader:
            images = images.to(device)
            if encoder_type == "cvae":
                mu, _ = model.encode_distribution(images)
                reconstructed = model.decode(mu)
            else:
                reconstructed = model(images)
            squared_error += (reconstructed - images).square().sum().item()
            pixels += images.numel()
    return squared_error / pixels


def train_face_cvae(
    model, train_loader, val_loader, output_dir, device,
    epochs=50, learning_rate=1e-3, weight_decay=1e-5, beta=0.1, patience=10,
):
    if epochs < 1 or patience < 1 or beta < 0:
        raise ValueError("epochs/patience deben ser positivos y beta no negativo.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.MSELoss(reduction="sum")
    best_val, best_epoch, stale = float("inf"), 0, 0
    history = {"train_loss": [], "train_reconstruction": [], "train_kl": [], "val_mse": []}
    checkpoint_path = output_dir / "best_model.pt"
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = total_rec = total_kl = samples = 0
        for images in train_loader:
            images = images.to(device)
            optimizer.zero_grad(set_to_none=True)
            reconstructed, mu, logvar = model(images)
            rec = criterion(reconstructed, images) / len(images)
            kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum() / len(images)
            loss = rec + beta * kl
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
            total_rec += rec.item() * len(images)
            total_kl += kl.item() * len(images)
            samples += len(images)
        val_mse = _reconstruction_mse(model, val_loader, device, "cvae")
        history["train_loss"].append(total_loss / samples)
        history["train_reconstruction"].append(total_rec / samples)
        history["train_kl"].append(total_kl / samples)
        history["val_mse"].append(val_mse)
        print(f"CVAE época {epoch:03d}/{epochs} | rec={total_rec/samples:.4f} | KL={total_kl/samples:.4f} | VAL MSE={val_mse:.6f}")
        if val_mse < best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            torch.save({"model_type": "cvae", "latent_dim": model.latent_dim, "model_state_dict": model.state_dict(), "best_epoch": epoch, "best_val_mse": best_val, "beta": beta}, checkpoint_path)
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["model_state_dict"])
    result = {**history, "best_epoch": best_epoch, "best_val_mse": best_val, "duration_seconds": time.perf_counter()-started, "checkpoint": str(checkpoint_path)}
    (output_dir / "history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def train_face_caae(
    model, discriminator, train_loader, val_loader, output_dir, device,
    epochs=50, learning_rate=1e-3, weight_decay=1e-5,
    discriminator_lr=1e-3, lambda_adv=0.01, patience=10,
):
    if epochs < 1 or patience < 1 or lambda_adv < 0:
        raise ValueError("epochs/patience deben ser positivos y lambda_adv no negativo.")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model, discriminator = model.to(device), discriminator.to(device)
    opt_eg = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    opt_d = torch.optim.Adam(discriminator.parameters(), lr=discriminator_lr)
    reconstruction_loss = nn.MSELoss()
    adversarial_loss = nn.BCEWithLogitsLoss()
    best_val, best_epoch, stale = float("inf"), 0, 0
    history = {"train_mse": [], "train_discriminator_loss": [], "train_adversarial_loss": [], "val_mse": []}
    checkpoint_path = output_dir / "best_model.pt"
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        discriminator.train()
        rec_total = d_total = adv_total = samples = 0
        for images in train_loader:
            images = images.to(device)
            count = len(images)

            opt_eg.zero_grad(set_to_none=True)
            codes = model.encode(images)
            reconstructed = model.decode(codes)
            loss_rec = reconstruction_loss(reconstructed, images)
            loss_rec.backward()
            opt_eg.step()

            codes = model.encode(images).detach()
            prior = torch.randn(count, model.latent_dim, device=device)
            opt_d.zero_grad(set_to_none=True)
            d_real = discriminator(prior)
            d_fake = discriminator(codes)
            loss_d = adversarial_loss(d_real, torch.ones_like(d_real)) + adversarial_loss(d_fake, torch.zeros_like(d_fake))
            loss_d.backward()
            opt_d.step()

            for parameter in discriminator.parameters():
                parameter.requires_grad_(False)
            opt_eg.zero_grad(set_to_none=True)
            codes = model.encode(images)
            d_codes = discriminator(codes)
            loss_adv = adversarial_loss(d_codes, torch.ones_like(d_codes))
            (lambda_adv * loss_adv).backward()
            opt_eg.step()
            for parameter in discriminator.parameters():
                parameter.requires_grad_(True)

            rec_total += loss_rec.item() * count
            d_total += loss_d.item() * count
            adv_total += loss_adv.item() * count
            samples += count
        val_mse = _reconstruction_mse(model, val_loader, device, "caae")
        history["train_mse"].append(rec_total / samples)
        history["train_discriminator_loss"].append(d_total / samples)
        history["train_adversarial_loss"].append(adv_total / samples)
        history["val_mse"].append(val_mse)
        print(f"CAAE época {epoch:03d}/{epochs} | MSE={rec_total/samples:.4f} | D={d_total/samples:.4f} | E_adv={adv_total/samples:.4f} | VAL MSE={val_mse:.6f}")
        if val_mse < best_val:
            best_val, best_epoch, stale = val_mse, epoch, 0
            torch.save({"model_type": "caae", "latent_dim": model.latent_dim, "model_state_dict": model.state_dict(), "best_epoch": epoch, "best_val_mse": best_val, "lambda_adv": lambda_adv}, checkpoint_path)
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True)["model_state_dict"])
    result = {**history, "best_epoch": best_epoch, "best_val_mse": best_val, "duration_seconds": time.perf_counter()-started, "checkpoint": str(checkpoint_path)}
    (output_dir / "history.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
