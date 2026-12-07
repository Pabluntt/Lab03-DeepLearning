import json
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from src.data.face_codes import extract_codes, standardize_codes
from src.data.face_data import FaceReconstructionDataset
from src.models.face_autoencoder import FaceConvAutoencoder
from src.models.face_cnn1d import build_face_classifier
from src.models.face_variational import FaceConvVAE, LatentDiscriminator
from src.training.face_autoencoder import train_face_autoencoder
from src.training.face_classifier import train_face_classifier
from src.training.face_variants import train_face_caae, train_face_cvae


ENCODERS = ("cae", "cvae", "caae")
ARCHITECTURES = ("cnn1d", "fcn1d")


def _encoder_duration(checkpoint):
    history_path = Path(checkpoint).parent / "history.json"
    if not history_path.exists():
        return 0.0
    try:
        return float(json.loads(history_path.read_text(encoding="utf-8")).get("duration_seconds", 0.0))
    except (OSError, ValueError, TypeError):
        return 0.0


def ensure_encoder(encoder, latent_dim, data, splits, results_dir, device, seed,
                  epochs=50, batch_size=32, learning_rate=1e-3,
                  weight_decay=1e-5, patience=10, force=False):
    output = Path(results_dir) / f"{encoder}_olivetti_z{latent_dim}_seed{seed}"
    checkpoint = output / "best_model.pt"
    if checkpoint.exists() and not force:
        return checkpoint
    train_loader = DataLoader(FaceReconstructionDataset(data.images[splits.train]),
                              batch_size=batch_size, shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(FaceReconstructionDataset(data.images[splits.val]),
                            batch_size=batch_size, shuffle=False)
    if encoder == "cae":
        model = FaceConvAutoencoder(latent_dim)
        train_face_autoencoder(model, train_loader, val_loader, output, device,
                               epochs, learning_rate, weight_decay, patience)
    elif encoder == "cvae":
        model = FaceConvVAE(latent_dim)
        train_face_cvae(model, train_loader, val_loader, output, device,
                        epochs, learning_rate, weight_decay, patience=patience)
    elif encoder == "caae":
        model = FaceConvAutoencoder(latent_dim)
        discriminator = LatentDiscriminator(latent_dim)
        train_face_caae(model, discriminator, train_loader, val_loader, output, device,
                        epochs, learning_rate, weight_decay, patience=patience)
    else:
        raise ValueError(f"Encoder no reconocido: {encoder}")
    return checkpoint


def get_split_codes(checkpoint, data, splits, device, include_test=False):
    train = extract_codes(checkpoint, data.images[splits.train], device=device)
    val = extract_codes(checkpoint, data.images[splits.val], device=device)
    train, val, mean, scale = standardize_codes(train, val)
    if not include_test:
        return train, val, mean, scale
    test = extract_codes(checkpoint, data.images[splits.test], device=device)
    test = (test - mean) / scale
    return train, val, test, mean, scale


def compare_methods(data, splits, results_dir, device, seed=42, epochs=50,
                    batch_size=32, patience=10, include_fcn=True):
    rows = []
    for encoder in ENCODERS:
        for latent_dim in (32, 64):
            checkpoint = ensure_encoder(encoder, latent_dim, data, splits, results_dir,
                                        device, seed, epochs=epochs,
                                        batch_size=batch_size, patience=patience, force=True)
            encoder_seconds = _encoder_duration(checkpoint)
            train, val, mean, scale = get_split_codes(checkpoint, data, splits, device)
            code_dir = Path(results_dir) / f"{encoder}_olivetti_z{latent_dim}_seed{seed}" / "codes"
            code_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(code_dir / "train_val_codes.npz", train_codes=train,
                                val_codes=val, train_labels=data.labels[splits.train],
                                val_labels=data.labels[splits.val], mean=mean, scale=scale,
                                train_indices=splits.train, val_indices=splits.val)
            architectures = ARCHITECTURES if include_fcn else ("cnn1d",)
            for architecture in architectures:
                config = {"architecture": architecture, "width": 16, "dropout": 0.2}
                model = build_face_classifier(architecture, latent_dim,
                                              int(np.unique(data.labels).size),
                                              width=config["width"], dropout=config["dropout"])
                run_dir = code_dir.parent / f"classifier_{architecture}"
                result = train_face_classifier(
                    model, train, data.labels[splits.train], val, data.labels[splits.val],
                    run_dir, device, epochs=epochs, batch_size=16, patience=patience,
                    model_config=config)
                rows.append({"encoder": encoder, "latent_dim": latent_dim,
                             "classifier": architecture, "best_val_macro_f1": result["best_val_macro_f1"],
                             "val_accuracy": result["val_accuracy"][result["best_epoch"]-1],
                             "best_epoch": result["best_epoch"],
                             "duration_seconds": result["duration_seconds"],
                             "encoder_training_seconds": encoder_seconds,
                             "total_training_seconds": encoder_seconds + result["duration_seconds"],
                             "parameter_count": result["parameter_count"],
                             "checkpoint": result["checkpoint"]})
    output = Path(results_dir) / "face_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


def run_optuna_study(encoder, latent_dim, architecture, data, splits, results_dir,
                     device, seed=42, n_trials=10, epochs=50, batch_size=16,
                     patience=10):
    try:
        import optuna
    except ImportError as error:
        raise ImportError("La búsqueda requiere Optuna: pip install optuna") from error
    checkpoint = ensure_encoder(encoder, latent_dim, data, splits, results_dir,
                                device, seed, epochs=50)
    train, val, mean, scale = get_split_codes(checkpoint, data, splits, device)
    study_name = f"{encoder}_z{latent_dim}_{architecture}_seed{seed}"
    db_path = Path(results_dir) / "optuna" / "studies.sqlite3"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{db_path.resolve().as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=42, n_startup_trials=3)
    study = optuna.create_study(
        study_name=study_name, storage=storage, direction="maximize",
        load_if_exists=True, sampler=sampler,
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=3, n_warmup_steps=10, interval_steps=5))
    def objective(trial):
        fix_seed(42)
        width = trial.suggest_categorical("width", [16, 32])
        dropout = trial.suggest_categorical("dropout", [0.0, 0.2, 0.4]) if architecture == "cnn1d" else 0.0
        kernel = trial.suggest_categorical("kernel_size", [3, 5]) if architecture == "cnn1d" else 3
        lr = trial.suggest_float("learning_rate", 1e-4, 3e-3, log=True)
        wd = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
        trial_batch_size = trial.suggest_categorical("batch_size", [16, 32])
        model = build_face_classifier(architecture, latent_dim,
                                      int(np.unique(data.labels).size), width=width,
                                      kernel_size=kernel, dropout=dropout)
        trial_dir = Path(results_dir) / "optuna" / "checkpoints" / study_name / f"trial_{trial.number}"
        record = train_face_classifier(
            model, train, data.labels[splits.train], val, data.labels[splits.val],
            trial_dir, device, epochs=min(50, epochs), batch_size=trial_batch_size,
            learning_rate=lr, weight_decay=wd, patience=patience, trial=trial,
            model_config={"architecture": architecture, "width": width,
                          "dropout": dropout, "kernel_size": kernel})
        trial.set_user_attr("checkpoint", record["checkpoint"])
        trial.set_user_attr("best_epoch", record["best_epoch"])
        trial.set_user_attr("duration_seconds", record["duration_seconds"])
        return record["best_val_macro_f1"]
    remaining = max(0, n_trials - len(study.trials))
    if remaining:
        study.optimize(objective, n_trials=remaining)
    best = {"study": study_name, "best_value": study.best_value,
            "best_params": study.best_params, "best_trial": study.best_trial.number,
            "trials_csv": str(db_path.parent / f"{study_name}_trials.csv")}
    study.trials_dataframe(attrs=("number", "value", "params", "state", "user_attrs")).to_csv(
        best["trials_csv"], index=False)
    (db_path.parent / f"{study_name}_best.json").write_text(
        json.dumps(best, indent=2), encoding="utf-8")
    return best


def fix_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_final(encoder, latent_dim, architecture, params, data, splits,
                   results_dir, device, seeds=(42, 123, 2026), epochs=50,
                   batch_size=16, patience=10):
    summaries = []
    for seed in seeds:
        fix_seed(seed)
        selected_batch_size = int(params.get("batch_size", batch_size))
        checkpoint = ensure_encoder(encoder, latent_dim, data, splits, results_dir,
                                    device, seed, epochs=epochs, force=True)
        encoder_seconds = _encoder_duration(checkpoint)
        train, val, mean, scale = get_split_codes(checkpoint, data, splits, device)
        width = int(params.get("width", 16))
        model = build_face_classifier(architecture, latent_dim,
                                      int(np.unique(data.labels).size), width=width,
                                      dropout=float(params.get("dropout", 0.2)),
                                      kernel_size=int(params.get("kernel_size", 3)))
        # Se determina el número de épocas exclusivamente con TRAIN/VAL.
        selection = train_face_classifier(
            model, train, data.labels[splits.train], val, data.labels[splits.val],
            Path(results_dir) / "final" / f"selection_{encoder}_z{latent_dim}_{architecture}_s{seed}",
            device, epochs=epochs, batch_size=selected_batch_size,
            learning_rate=float(params.get("learning_rate", 1e-3)),
            weight_decay=float(params.get("weight_decay", 1e-4)), patience=patience,
            model_config=params)
        # Se conserva el mejor checkpoint seleccionado por macro-F1 de VAL.
        final_model = model.to(device)
        train_seconds = selection["duration_seconds"]
        # TEST se carga solo tras fijar hiperparámetros y pesos con TRAIN/VAL.
        raw_test = extract_codes(checkpoint, data.images[splits.test], device=device)
        test = (raw_test - mean) / scale
        final_dir = Path(results_dir) / "final" / f"{encoder}_z{latent_dim}_{architecture}_s{seed}"
        final_dir.mkdir(parents=True, exist_ok=True)
        torch.save({"model_state_dict": final_model.state_dict(), "latent_dim": latent_dim,
                    "num_classes": final_model.num_classes, "architecture": architecture,
                    "model_config": params, "seed": seed,
                    "selected_epochs": selection["best_epoch"],
                    "normalization_mean": mean.tolist(),
                    "normalization_scale": scale.tolist()}, final_dir / "model.pt")
        final_model.eval()
        with torch.no_grad():
            x_test = torch.tensor(test, dtype=torch.float32).unsqueeze(1).to(device)
            logits = final_model(x_test)
            predictions = logits.argmax(1).cpu().numpy()
        y_test = data.labels[splits.test]
        summary = {"encoder": encoder, "latent_dim": latent_dim,
                   "classifier": architecture, "seed": seed,
                   "macro_f1": float(f1_score(y_test, predictions, average="macro", zero_division=0)),
                   "accuracy": float(accuracy_score(y_test, predictions)),
                   "confusion_matrix": confusion_matrix(y_test, predictions, labels=np.arange(40)).tolist(),
                   "selected_epochs": selection["best_epoch"],
                   "training_seconds": train_seconds + encoder_seconds,
                   "encoder_training_seconds": encoder_seconds,
                   "classifier_training_seconds": train_seconds,
                   "parameter_count": sum(p.numel() for p in final_model.parameters()),
                   "checkpoint": str(final_dir / "model.pt"),
                   "normalization_mean": mean.tolist(), "normalization_scale": scale.tolist()}
        (final_dir / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        encoder_model = (FaceConvVAE(latent_dim) if encoder == "cvae"
                         else FaceConvAutoencoder(latent_dim)).to(device)
        encoder_model.load_state_dict(torch.load(checkpoint, map_location=device,
                                                  weights_only=True)["model_state_dict"])
        encoder_model.eval()
        examples = torch.from_numpy(data.images[splits.test[:8]]).to(device)
        with torch.no_grad():
            if encoder == "cvae":
                latent = encoder_model.encode(examples)
                reconstructed = encoder_model.decode(latent)
            else:
                reconstructed = encoder_model(examples)
        originals = examples.cpu().numpy()[:, 0]
        reconstructions = reconstructed.cpu().numpy()[:, 0]
        fig, axes = plt.subplots(2, len(originals), figsize=(12, 3.5))
        for index in range(len(originals)):
            axes[0, index].imshow(originals[index], cmap="gray", vmin=0, vmax=1)
            axes[1, index].imshow(reconstructions[index], cmap="gray", vmin=0, vmax=1)
            axes[0, index].axis("off")
            axes[1, index].axis("off")
        axes[0, 0].set_ylabel("Original TEST")
        axes[1, 0].set_ylabel("Reconstrucción")
        fig.tight_layout()
        fig.savefig(final_dir / "test_reconstructions.png", dpi=150)
        plt.close(fig)
        summaries.append(summary)
    output = Path(results_dir) / "final" / f"{encoder}_z{latent_dim}_{architecture}_summary.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    if summaries:
        import csv
        aggregate = {
            "encoder": encoder,
            "latent_dim": latent_dim,
            "classifier": architecture,
            "seeds": list(seeds),
            "macro_f1_mean": float(np.mean([row["macro_f1"] for row in summaries])),
            "macro_f1_std": float(np.std([row["macro_f1"] for row in summaries])),
            "accuracy_mean": float(np.mean([row["accuracy"] for row in summaries])),
            "accuracy_std": float(np.std([row["accuracy"] for row in summaries])),
            "training_seconds_mean": float(np.mean([row["training_seconds"] for row in summaries])),
            "parameter_count": summaries[0]["parameter_count"],
        }
        (output.parent / f"{encoder}_z{latent_dim}_{architecture}_aggregate.json").write_text(
            json.dumps(aggregate, indent=2), encoding="utf-8")
        table = [{key: value for key, value in row.items() if key != "confusion_matrix"}
                 for row in summaries]
        with (output.parent / f"{encoder}_z{latent_dim}_{architecture}_summary.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(table[0]))
            writer.writeheader()
            writer.writerows(table)
    return summaries
