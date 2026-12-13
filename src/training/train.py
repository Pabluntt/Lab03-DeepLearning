from __future__ import annotations

import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader

from src.models.autoencoders import ConvAAE, ConvAutoencoder, ConvVAE
from src.models.classifiers import build_classifier


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _save_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------- Autoencoders ----------------------

def _unpack_x(batch):
    return batch[0] if isinstance(batch, (list, tuple)) else batch


def _ae_recon_mse(model, loader, device, model_type: str) -> float:
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            xb = _unpack_x(batch).to(device)
            if model_type == "cvae":
                mu, _ = model.encode_stats(xb)
                x_hat = model.decode(mu)
            else:
                z = model.encode(xb)
                x_hat = model.decode(z)
            # MSE media por pixel (comparable)
            total += nn.functional.mse_loss(x_hat, xb, reduction="sum").item()
            n += xb.numel()
    return total / max(n, 1)


def train_autoencoder(
    model_type: str,
    latent_dim: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    out_dir: Path,
    epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    patience: int = 10,
    beta_kl: float = 0.1,
    adv_weight: float = 0.01,
    seed: int = 42,
) -> dict:
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_type = model_type.lower()
    if model_type == "cae":
        model = ConvAutoencoder(latent_dim).to(device)
    elif model_type == "cvae":
        model = ConvVAE(latent_dim).to(device)
    elif model_type == "caae":
        model = ConvAAE(latent_dim).to(device)
    else:
        raise ValueError(model_type)

    history = []
    best = {"val_mse": float("inf"), "epoch": -1}
    best_state = copy.deepcopy(model.state_dict())
    wait = 0
    t0 = time.time()

    if model_type in ("cae", "cvae"):
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        opt_rec = torch.optim.Adam(
            list(model.encoder.parameters()) + list(model.decoder.parameters()),
            lr=lr, weight_decay=weight_decay,
        )
        opt_enc = torch.optim.Adam(
            model.encoder.parameters(), lr=lr, weight_decay=weight_decay,
        )
        opt_d = torch.optim.Adam(model.discriminator.parameters(), lr=lr, weight_decay=weight_decay)
        bce = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss_sum, train_n = 0.0, 0
        extra = {}
        if model_type == "caae":
            d_loss_sum, g_loss_sum, rec_sum = 0.0, 0.0, 0.0

        for batch in train_loader:
            xb = _unpack_x(batch).to(device)
            bsz = xb.size(0)
            if model_type == "cae":
                opt.zero_grad()
                x_hat = model(xb)
                loss = nn.functional.mse_loss(x_hat, xb)
                loss.backward()
                opt.step()
                train_loss_sum += loss.item() * bsz
                train_n += bsz
            elif model_type == "cvae":
                opt.zero_grad()
                x_hat, mu, logvar = model(xb)
                rec = (x_hat - xb).square().flatten(1).sum(1)
                kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(dim=1)
                loss = (rec + beta_kl * kl).mean()
                loss.backward()
                opt.step()
                train_loss_sum += loss.item() * bsz
                train_n += bsz
            else:  # caae
                # 1) reconstrucción (actualiza encoder+decoder)
                opt_rec.zero_grad()
                z = model.encode(xb)
                x_hat = model.decode(z)
                rec = nn.functional.mse_loss(x_hat, xb)
                rec.backward()
                opt_rec.step()

                # 2) D: el prior normal es real (1) y E(x) es código (0).
                opt_d.zero_grad()
                with torch.no_grad():
                    z_code = model.encode(xb)
                z_prior = torch.randn_like(z_code)
                prior_logits = model.discriminator(z_prior)
                code_logits = model.discriminator(z_code.detach())
                prior_labels = torch.ones(bsz, device=device)
                code_labels = torch.zeros(bsz, device=device)
                loss_d = 0.5 * (
                    bce(prior_logits, prior_labels) + bce(code_logits, code_labels)
                )
                loss_d.backward()
                opt_d.step()

                # 3) E engaña a D: sus códigos deben parecer muestras del prior.
                opt_enc.zero_grad()
                model.discriminator.requires_grad_(False)
                z = model.encode(xb)
                code_logits = model.discriminator(z)
                loss_g = bce(code_logits, prior_labels)
                (adv_weight * loss_g).backward()
                opt_enc.step()
                model.discriminator.requires_grad_(True)

                rec_sum += rec.item() * bsz
                d_loss_sum += loss_d.item() * bsz
                g_loss_sum += loss_g.item() * bsz
                train_n += bsz

        val_mse = _ae_recon_mse(model, val_loader, device, model_type)
        row = {"epoch": epoch, "val_mse": val_mse}
        if model_type == "caae":
            row.update({
                "train_rec_mse": rec_sum / max(train_n, 1),
                "train_d_loss": d_loss_sum / max(train_n, 1),
                "train_g_loss": g_loss_sum / max(train_n, 1),
            })
        else:
            row["train_loss"] = train_loss_sum / max(train_n, 1)
        history.append(row)

        if val_mse < best["val_mse"] - 1e-8:
            best = {"val_mse": float(val_mse), "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    ckpt = {
        "model_type": model_type,
        "latent_dim": latent_dim,
        "state_dict": model.state_dict(),
        "best_epoch": best["epoch"],
        "best_val_mse": best["val_mse"],
        "seed": seed,
        "epochs_ran": len(history),
        "beta_kl": beta_kl,
        "adv_weight": adv_weight,
    }
    torch.save(ckpt, out_dir / "best_model.pt")
    _save_json(out_dir / "history.json", {
        "model_type": model_type, "latent_dim": latent_dim, "seed": seed,
        "best_epoch": best["epoch"], "best_val_mse": best["val_mse"],
        "epochs_ran": len(history), "elapsed_sec": elapsed,
        "beta_kl": beta_kl, "adv_weight": adv_weight, "history": history,
    })
    return {"best_val_mse": best["val_mse"], "best_epoch": best["epoch"], "epochs_ran": len(history), "elapsed_sec": elapsed, "checkpoint": str(out_dir / "best_model.pt")}


@torch.no_grad()
def extract_codes(model_type: str, checkpoint_path: str | Path, images: np.ndarray, device: torch.device, batch_size: int = 64) -> np.ndarray:
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    latent_dim = int(ckpt["latent_dim"])
    model_type = ckpt.get("model_type", model_type).lower()
    if model_type == "cae":
        model = ConvAutoencoder(latent_dim)
    elif model_type == "cvae":
        model = ConvVAE(latent_dim)
    elif model_type == "caae":
        model = ConvAAE(latent_dim)
    else:
        raise ValueError(model_type)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    loader = DataLoader(torch.from_numpy(images).float(), batch_size=batch_size, shuffle=False)
    codes = []
    for xb in loader:
        xb = xb.to(device)
        z = model.encode(xb)  # mu for CVAE, deterministic for others
        codes.append(z.detach().cpu().numpy())
    return np.concatenate(codes, axis=0).astype(np.float32)


def standardize_codes(train_codes: np.ndarray, other_codes: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray], dict]:
    mean = train_codes.mean(axis=0)
    std = train_codes.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    out = {k: ((v - mean) / std).astype(np.float32) for k, v in other_codes.items()}
    train_std = ((train_codes - mean) / std).astype(np.float32)
    stats = {"mean": mean.astype(np.float32), "std": std.astype(np.float32)}
    return train_std, out, stats


def save_norm_stats(path: Path, stats: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, mean=stats["mean"], std=stats["std"])


def load_norm_stats(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    return {"mean": d["mean"], "std": d["std"]}


# ---------------------- Classifiers ----------------------

@torch.no_grad()
def evaluate_classifier(model, loader, device, n_classes: int) -> dict:
    model.eval()
    ys, ps = [], []
    for xb, yb in loader:
        logits = model(xb.to(device))
        pred = logits.argmax(dim=1).cpu().numpy()
        ys.append(yb.numpy())
        ps.append(pred)
    y = np.concatenate(ys)
    p = np.concatenate(ps)
    labels = list(range(n_classes))
    return {
        "macro_f1": float(f1_score(y, p, labels=labels, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y, p)),
        "y_true": y.tolist(),
        "y_pred": p.tolist(),
    }


def train_classifier(
    arch: str,
    latent_dim: int,
    n_classes: int,
    train_codes: np.ndarray,
    train_y: np.ndarray,
    val_codes: np.ndarray,
    val_y: np.ndarray,
    device: torch.device,
    out_dir: Path,
    epochs: int = 50,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    channels: int = 32,
    dropout: float = 0.3,
    kernel: int = 3,
    patience: int = 10,
    seed: int = 42,
    trial=None,
) -> dict:
    set_seed(seed)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_classifier(arch, latent_dim, n_classes, channels=channels, dropout=dropout, kernel=kernel).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss()

    def make_loader(x, y, shuffle):
        ds = torch.utils.data.TensorDataset(torch.from_numpy(x).float().unsqueeze(1), torch.from_numpy(y).long())
        return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)

    train_loader = make_loader(train_codes, train_y, True)
    val_loader = make_loader(val_codes, val_y, False)

    best = {"val_macro_f1": -1.0, "epoch": -1}
    best_state = copy.deepcopy(model.state_dict())
    history = []
    wait = 0
    t0 = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        val_metrics = evaluate_classifier(model, val_loader, device, n_classes)
        row = {"epoch": epoch, "val_macro_f1": val_metrics["macro_f1"], "val_accuracy": val_metrics["accuracy"]}
        history.append(row)
        score = val_metrics["macro_f1"]
        if score > best["val_macro_f1"] + 1e-8:
            best = {"val_macro_f1": float(score), "val_accuracy": float(val_metrics["accuracy"]), "epoch": epoch}
            best_state = copy.deepcopy(model.state_dict())
            wait = 0
        else:
            wait += 1

        # poda de Optuna (cumple protocolo del PDF)
        if trial is not None:
            trial.report(score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        if wait >= patience:
            break

    model.load_state_dict(best_state)
    elapsed = time.time() - t0
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    ckpt = {
        "arch": arch,
        "latent_dim": latent_dim,
        "n_classes": n_classes,
        "channels": channels,
        "kernel": kernel,
        "dropout": dropout,
        "state_dict": model.state_dict(),
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
        "seed": seed,
    }
    torch.save(ckpt, out_dir / "model.pt")
    _save_json(out_dir / "history.json", {
        "arch": arch, "latent_dim": latent_dim, "n_classes": n_classes,
        "best": best, "epochs_ran": len(history), "elapsed_sec": elapsed,
        "n_params": n_params, "history": history, "seed": seed,
        "config": {"lr": lr, "weight_decay": weight_decay, "batch_size": batch_size, "channels": channels, "kernel": kernel, "dropout": dropout},
    })
    return {**best, "best_epoch": best["epoch"], "epochs_ran": len(history), "elapsed_sec": elapsed, "n_params": n_params, "checkpoint": str(out_dir / "model.pt")}
