from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import optuna
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from ..data.datasets import FaceDataset
from .train import (
    evaluate_classifier,
    extract_codes,
    get_device,
    load_norm_stats,
    save_norm_stats,
    set_seed,
    standardize_codes,
    train_autoencoder,
    train_classifier,
)


ENCODERS = ["cae", "cvae", "caae"]
DIMS = [32, 64]
CLFS = ["cnn1d", "fcn"]
SEEDS_FINAL = [42, 123, 2026]
PIPELINE_VERSION = 2


def study_name(dataset: str, encoder: str, latent_dim: int, arch: str) -> str:
    """Version studies when preprocessing or model objectives change."""
    return f"{dataset}_{encoder}_z{latent_dim}_{arch}_v{PIPELINE_VERSION}"


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _codes_paths(codes_dir: Path):
    return {
        "train": codes_dir / "z_train.npy",
        "val": codes_dir / "z_val.npy",
        "test": codes_dir / "z_test.npy",
        "y_train": codes_dir / "y_train.npy",
        "y_val": codes_dir / "y_val.npy",
        "y_test": codes_dir / "y_test.npy",
        "norm": codes_dir / "norm_stats.npz",
        "meta": codes_dir / "meta.json",
    }


def _make_loaders(data, splits, batch_size=16):
    xtr = data.images[splits["train"]]
    xva = data.images[splits["val"]]
    tr = DataLoader(FaceDataset(xtr), batch_size=batch_size, shuffle=True)
    va = DataLoader(FaceDataset(xva), batch_size=batch_size, shuffle=False)
    return tr, va


def prepare_representation(
    data,
    splits: dict,
    encoder: str,
    latent_dim: int,
    out_root: Path,
    device: torch.device,
    epochs: int = 30,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    patience: int = 10,
    beta_kl: float = 0.1,
    adv_weight: float = 0.01,
    seed: int = 42,
    force: bool = False,
) -> dict:
    """Entrena (o reutiliza) encoder y genera códigos estandarizados con TRAIN."""
    rep_dir = out_root / f"{data.name}_{encoder}_z{latent_dim}_seed{seed}"
    codes_dir = rep_dir / "codes"
    paths = _codes_paths(codes_dir)
    meta_path = paths["meta"]

    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        # validar que tenga lo necesario
        if (meta.get("pipeline_version") == PIPELINE_VERSION
                and Path(meta["checkpoint"]).exists() and paths["train"].exists()):
            return meta

    tr_loader, va_loader = _make_loaders(data, splits, batch_size=batch_size)
    ae_dir = rep_dir / "autoencoder"
    info = train_autoencoder(
        model_type=encoder, latent_dim=latent_dim,
        train_loader=tr_loader, val_loader=va_loader,
        device=device, out_dir=ae_dir,
        epochs=epochs, lr=lr, weight_decay=weight_decay, patience=patience,
        beta_kl=beta_kl, adv_weight=adv_weight, seed=seed,
    )

    ckpt = info["checkpoint"]
    # extraer códigos (encoder congelado, modo eval)
    X = data.images
    y = data.labels
    z_train = extract_codes(encoder, ckpt, X[splits["train"]], device)
    z_val = extract_codes(encoder, ckpt, X[splits["val"]], device)
    z_test = extract_codes(encoder, ckpt, X[splits["test"]], device)

    z_train_s, others, stats = standardize_codes(z_train, {"val": z_val, "test": z_test})
    _ensure_dir(codes_dir)
    np.save(paths["train"], z_train_s)
    np.save(paths["val"], others["val"])
    np.save(paths["test"], others["test"])
    np.save(paths["y_train"], y[splits["train"]])
    np.save(paths["y_val"], y[splits["val"]])
    np.save(paths["y_test"], y[splits["test"]])
    save_norm_stats(paths["norm"], stats)

    meta = {
        "dataset": data.name,
        "pipeline_version": PIPELINE_VERSION,
        "encoder": encoder,
        "latent_dim": latent_dim,
        "seed": seed,
        "checkpoint": ckpt,
        "codes_dir": str(codes_dir),
        "best_val_mse": info["best_val_mse"],
        "best_epoch": info["best_epoch"],
        "epochs_ran": info["epochs_ran"],
        "elapsed_sec": info["elapsed_sec"],
        "n_train": int(len(splits["train"])),
        "n_val": int(len(splits["val"])),
        "n_test": int(len(splits["test"])),
        "n_classes": int(len(np.unique(y))),
    }
    _save_json(meta_path, meta)
    return meta


def load_codes(meta: dict):
    codes_dir = Path(meta["codes_dir"])
    p = _codes_paths(codes_dir)
    return {
        "z_train": np.load(p["train"]),
        "z_val": np.load(p["val"]),
        "z_test": np.load(p["test"]),
        "y_train": np.load(p["y_train"]),
        "y_val": np.load(p["y_val"]),
        "y_test": np.load(p["y_test"]),
    }


def suggest_params(trial: optuna.Trial, arch: str) -> dict:
    if arch == "cnn1d":
        return {
            "channels": trial.suggest_categorical("channels", [16, 32]),
            "kernel_size": trial.suggest_categorical("kernel_size", [3, 5]),
            "dropout": trial.suggest_categorical("dropout", [0.0, 0.2, 0.4]),
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        }
    if arch == "fcn":
        # PDF: arquitectura FCN fija (kernels 7,5,3; dropout fijo de la arch). Se busca w, lr, wd, batch.
        return {
            "channels": trial.suggest_categorical("channels", [16, 32]),  # w para [w,2w,w]
            "dropout": 0.0,
            "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
            "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        }
    raise ValueError(arch)


def run_study(
    data,
    splits: dict,
    encoder: str,
    latent_dim: int,
    arch: str,
    out_root: Path,
    device: torch.device,
    n_trials: int = 10,
    ae_epochs: int = 30,
    clf_epochs: int = 50,
    ae_batch_size: int = 16,
    patience_ae: int = 10,
    patience_clf: int = 10,
    beta_kl: float = 0.1,
    adv_weight: float = 0.01,
    seed: int = 42,
) -> dict:
    """Un estudio Optuna: encoder fijo + búsqueda de hiperparámetros del clasificador."""
    set_seed(seed)
    rep_meta = prepare_representation(
        data, splits, encoder, latent_dim, out_root, device,
        epochs=ae_epochs, batch_size=ae_batch_size, patience=patience_ae,
        beta_kl=beta_kl, adv_weight=adv_weight, seed=seed,
    )
    codes = load_codes(rep_meta)
    n_classes = int(len(np.unique(codes["y_train"])))

    name = study_name(data.name, encoder, latent_dim, arch)
    study_dir = _ensure_dir(out_root / "studies" / name)
    db_path = out_root / "studies" / "optuna_studies.sqlite3"
    storage = f"sqlite:///{db_path.as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=10, interval_steps=5)
    study = optuna.create_study(direction="maximize", sampler=sampler, pruner=pruner,
                                study_name=name, storage=storage, load_if_exists=True)

    def objective(trial: optuna.Trial):
        params = suggest_params(trial, arch)
        trial_dir = study_dir / f"trial_{trial.number:03d}"
        result = train_classifier(
            arch=arch,
            latent_dim=latent_dim,
            n_classes=n_classes,
            train_codes=codes["z_train"], train_y=codes["y_train"],
            val_codes=codes["z_val"], val_y=codes["y_val"],
            device=device,
            out_dir=trial_dir,
            epochs=clf_epochs,
            batch_size=params["batch_size"],
            lr=params["lr"],
            weight_decay=params["weight_decay"],
            channels=params.get("channels", 32),
            dropout=params.get("dropout", 0.0),
            kernel=params.get("kernel_size", 3),
            patience=patience_clf,
            seed=seed,
            trial=trial,
        )
        # registrar evidencia por trial
        trial.set_user_attr("val_macro_f1", result["val_macro_f1"])
        trial.set_user_attr("val_accuracy", result["val_accuracy"])
        trial.set_user_attr("best_epoch", result["best_epoch"])
        trial.set_user_attr("epochs_ran", result["epochs_ran"])
        trial.set_user_attr("elapsed_sec", result["elapsed_sec"])
        trial.set_user_attr("n_params", result["n_params"])
        trial.set_user_attr("checkpoint", result["checkpoint"])
        trial.set_user_attr("seed", seed)
        trial.set_user_attr("encoder_checkpoint", rep_meta["checkpoint"])
        # guardar params resueltos
        _save_json(trial_dir / "trial.json", {
            "study": name, "trial": trial.number, "params": params,
            "result": result, "seed": seed,
            "encoder": encoder, "latent_dim": latent_dim, "arch": arch, "dataset": data.name,
        })
        return result["val_macro_f1"]

    # ejecutar solo trials faltantes
    done = len([t for t in study.trials if t.state.name in ("COMPLETE", "PRUNED")])
    remaining = max(0, n_trials - done)
    if remaining > 0:
        study.optimize(objective, n_trials=remaining)

    # exportar trials
    rows = []
    for t in study.trials:
        row = {"study": name, "trial": t.number, "state": t.state.name, "value": t.value}
        row.update({f"param_{k}": v for k, v in t.params.items()})
        for k in ["val_macro_f1","val_accuracy","best_epoch","epochs_ran","elapsed_sec","n_params","seed"]:
            row[k] = t.user_attrs.get(k)
        rows.append(row)
    csv_path = study_dir / "trials.csv"
    if rows:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    best = study.best_trial
    summary = {
        "study": name,
        "dataset": data.name, "encoder": encoder, "latent_dim": latent_dim, "arch": arch,
        "n_trials": len(study.trials),
        "best_value": best.value,
        "best_params": best.params,
        "best_trial": best.number,
        "best_user_attrs": {k: best.user_attrs.get(k) for k in ["val_macro_f1","val_accuracy","best_epoch","epochs_ran","elapsed_sec","n_params","checkpoint","seed","encoder_checkpoint"]},
        "encoder_meta": rep_meta,
    }
    _save_json(study_dir / "best.json", summary)
    return summary
