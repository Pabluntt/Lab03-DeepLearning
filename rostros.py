import argparse
import json
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.face_data import FaceReconstructionDataset, load_olivetti, load_or_create_face_splits
from src.data.face_codes import extract_codes, standardize_codes
from src.models.face_autoencoder import FaceConvAutoencoder
from src.models.face_cnn1d import FaceCNN1D
from src.training.face_classifier import train_face_classifier
from src.training.face_autoencoder import train_face_autoencoder
from src.training.face_experiments import compare_methods, evaluate_final, run_optuna_study
from src.training.face_variants import train_face_caae, train_face_cvae
from src.models.face_variational import FaceConvVAE, LatentDiscriminator


def fix_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Etapas iniciales del Lab 03 de rostros")
    commands = root.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare-data")
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--data-dir", type=Path, default=Path("dataset"))
    prepare.add_argument("--force", action="store_true")
    cae = commands.add_parser("train-cae")
    cae.add_argument("--seed", type=int, default=42)
    cae.add_argument("--data-dir", type=Path, default=Path("dataset"))
    cae.add_argument("--results-dir", type=Path, default=Path("results"))
    cae.add_argument("--latent-dim", type=int, choices=(32, 64), default=32)
    cae.add_argument("--epochs", type=int, default=50)
    cae.add_argument("--batch-size", type=int, default=32)
    cae.add_argument("--learning-rate", type=float, default=1e-3)
    cae.add_argument("--weight-decay", type=float, default=1e-5)
    cae.add_argument("--patience", type=int, default=10)
    cae.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    classifier = commands.add_parser("train-classifier")
    classifier.add_argument("--seed", type=int, default=42)
    classifier.add_argument("--data-dir", type=Path, default=Path("dataset"))
    classifier.add_argument("--results-dir", type=Path, default=Path("results"))
    classifier.add_argument("--cae-checkpoint", type=Path, default=None)
    classifier.add_argument("--latent-dim", type=int, choices=(32, 64), default=32)
    classifier.add_argument("--epochs", type=int, default=50)
    classifier.add_argument("--batch-size", type=int, default=16)
    classifier.add_argument("--learning-rate", type=float, default=1e-3)
    classifier.add_argument("--weight-decay", type=float, default=1e-4)
    classifier.add_argument("--patience", type=int, default=10)
    classifier.add_argument("--dropout", type=float, default=0.2)
    classifier.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    variant = commands.add_parser("train-variant")
    _add_common_training_args(variant)
    variant.add_argument("--encoder", choices=("cvae", "caae"), required=True)
    variant.add_argument("--latent-dim", type=int, choices=(32, 64), default=32)
    variant.add_argument("--beta", type=float, default=0.1)
    variant.add_argument("--lambda-adv", type=float, default=0.01)
    comparison = commands.add_parser("compare")
    _add_common_training_args(comparison)
    comparison.add_argument("--without-fcn", action="store_true")
    search = commands.add_parser("search")
    _add_experiment_args(search)
    search.add_argument("--trials", type=int, default=10)
    search.add_argument("--search-epochs", type=int, default=50)
    search_all = commands.add_parser("search-all")
    search_all.add_argument("--seed", type=int, default=42)
    search_all.add_argument("--data-dir", type=Path, default=Path("dataset"))
    search_all.add_argument("--results-dir", type=Path, default=Path("results"))
    search_all.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    search_all.add_argument("--trials", type=int, default=10)
    search_all.add_argument("--search-epochs", type=int, default=50)
    final = commands.add_parser("evaluate-final")
    _add_experiment_args(final)
    final.add_argument("--params-json", type=Path, required=True)
    final.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    return root


def _add_common_training_args(command):
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--data-dir", type=Path, default=Path("dataset"))
    command.add_argument("--results-dir", type=Path, default=Path("results"))
    command.add_argument("--epochs", type=int, default=50)
    command.add_argument("--batch-size", type=int, default=32)
    command.add_argument("--patience", type=int, default=10)
    command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")


def _add_experiment_args(command):
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--data-dir", type=Path, default=Path("dataset"))
    command.add_argument("--results-dir", type=Path, default=Path("results"))
    command.add_argument("--encoder", choices=("cae", "cvae", "caae"), required=True)
    command.add_argument("--latent-dim", type=int, choices=(32, 64), required=True)
    command.add_argument("--classifier", choices=("cnn1d", "fcn1d"), required=True)
    command.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")


def save_figures(model, history, val_images, output_dir: Path, device) -> None:
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(history["train_mse"], label="TRAIN")
    ax.plot(history["val_mse"], label="VAL")
    ax.set(xlabel="Época", ylabel="MSE por píxel", title="CAE — pérdidas")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "loss_curves.png", dpi=150)
    plt.close(fig)

    model.eval()
    images = torch.from_numpy(val_images[:8]).to(device)
    with torch.no_grad():
        reconstructed = model(images).cpu().numpy()[:, 0]
    originals = images.cpu().numpy()[:, 0]
    fig, axes = plt.subplots(2, len(originals), figsize=(12, 3.5))
    for i in range(len(originals)):
        axes[0, i].imshow(originals[i], cmap="gray", vmin=0, vmax=1)
        axes[1, i].imshow(reconstructed[i], cmap="gray", vmin=0, vmax=1)
        axes[0, i].axis("off")
        axes[1, i].axis("off")
    axes[0, 0].set_ylabel("Original")
    axes[1, 0].set_ylabel("Reconstrucción")
    fig.tight_layout()
    fig.savefig(output_dir / "reconstructions_val.png", dpi=150)
    plt.close(fig)


def run(args) -> int:
    fix_seed(args.seed)
    data = load_olivetti(args.data_dir / "sklearn_cache")
    split_path = args.data_dir / f"splits_olivetti_seed{args.seed}.npz"
    splits = load_or_create_face_splits(
        data.labels,
        split_path,
        seed=args.seed,
        force=getattr(args, "force", False),
    )
    print(f"Olivetti: {len(data.labels)} imágenes, 40 identidades; splits 240/60/100")
    print(f"Índices: {split_path}")
    if args.command == "prepare-data":
        return 0
    if args.command == "train-variant":
        device = _resolve_device(args.device)
        if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
            raise ValueError("epochs, batch-size y patience deben ser positivos.")
        train_loader = DataLoader(FaceReconstructionDataset(data.images[splits.train]),
                                  batch_size=args.batch_size, shuffle=True,
                                  generator=torch.Generator().manual_seed(args.seed))
        val_loader = DataLoader(FaceReconstructionDataset(data.images[splits.val]),
                                batch_size=args.batch_size, shuffle=False)
        output = args.results_dir / f"{args.encoder}_olivetti_z{args.latent_dim}_seed{args.seed}"
        if args.encoder == "cvae":
            result = train_face_cvae(FaceConvVAE(args.latent_dim), train_loader, val_loader,
                                     output, device, epochs=args.epochs, patience=args.patience,
                                     beta=args.beta)
        else:
            result = train_face_caae(FaceConvAutoencoder(args.latent_dim),
                                     LatentDiscriminator(args.latent_dim), train_loader,
                                     val_loader, output, device, epochs=args.epochs,
                                     patience=args.patience, lambda_adv=args.lambda_adv)
        print(f"Mejor época={result['best_epoch']}; MSE VAL={result['best_val_mse']:.6f}")
        return 0
    if args.command == "compare":
        device = _resolve_device(args.device)
        rows = compare_methods(data, splits, args.results_dir, device, seed=args.seed,
                               epochs=args.epochs, batch_size=args.batch_size,
                               patience=args.patience, include_fcn=not args.without_fcn)
        print(f"Combinaciones completadas: {len(rows)}; TEST no se utilizó.")
        return 0
    if args.command == "search":
        if args.trials < 1:
            raise ValueError("trials debe ser positivo.")
        if args.trials > 10:
            raise ValueError("El presupuesto de laboratorio permite como máximo 10 trials por estudio.")
        result = run_optuna_study(args.encoder, args.latent_dim, args.classifier,
                                  data, splits, args.results_dir, _resolve_device(args.device),
                                  seed=args.seed, n_trials=args.trials,
                                  epochs=args.search_epochs, patience=10)
        print(f"Mejor macro-F1 VAL={result['best_value']:.4f}; parámetros={result['best_params']}")
        return 0
    if args.command == "search-all":
        if not 1 <= args.trials <= 10:
            raise ValueError("trials debe estar entre 1 y el máximo de 10 del presupuesto.")
        reports = []
        for encoder in ("cae", "cvae", "caae"):
            for latent_dim in (32, 64):
                for architecture in ("cnn1d", "fcn1d"):
                    reports.append(run_optuna_study(
                        encoder, latent_dim, architecture, data, splits,
                        args.results_dir, _resolve_device(args.device),
                        seed=42, n_trials=args.trials,
                        epochs=args.search_epochs, patience=10))
        (args.results_dir / "optuna" / "olivetti_search_all.json").write_text(
            json.dumps(reports, indent=2), encoding="utf-8")
        print(f"Estudios Olivetti completados: {len(reports)}. TEST no se utilizó.")
        return 0
    if args.command == "evaluate-final":
        params = json.loads(args.params_json.read_text(encoding="utf-8"))
        if "best_params" in params:
            params = params["best_params"]
        summaries = evaluate_final(args.encoder, args.latent_dim, args.classifier,
                                   params, data, splits, args.results_dir,
                                   _resolve_device(args.device), seeds=args.seeds)
        print(f"Evaluaciones TEST completas: {len(summaries)}; métricas exportadas.")
        return 0
    if args.command == "train-classifier":
        if args.epochs < 1 or args.batch_size < 1 or args.patience < 1:
            raise ValueError("epochs, batch-size y patience deben ser positivos.")
        device = _resolve_device(args.device)
        cae_dir = args.results_dir / f"cae_olivetti_z{args.latent_dim}_seed{args.seed}"
        checkpoint_path = args.cae_checkpoint or (cae_dir / "best_model.pt")
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"No existe el checkpoint CAE: {checkpoint_path}. Entrena primero con train-cae."
            )
        train_raw = extract_codes(
            checkpoint_path, data.images[splits.train], device=device
        )
        val_raw = extract_codes(
            checkpoint_path, data.images[splits.val], device=device
        )
        train_codes, val_codes, mean, scale = standardize_codes(train_raw, val_raw)
        code_dir = cae_dir / "codes"
        code_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            code_dir / "train_val_codes.npz",
            train_codes=train_codes,
            val_codes=val_codes,
            train_labels=data.labels[splits.train],
            val_labels=data.labels[splits.val],
            train_indices=splits.train,
            val_indices=splits.val,
            mean=mean,
            scale=scale,
        )
        classifier_dir = cae_dir / "classifier_cnn1d"
        model = FaceCNN1D(
            latent_dim=args.latent_dim,
            num_classes=int(np.unique(data.labels).size),
            dropout=args.dropout,
        )
        result = train_face_classifier(
            model,
            train_codes,
            data.labels[splits.train],
            val_codes,
            data.labels[splits.val],
            classifier_dir,
            device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            patience=args.patience,
        )
        print(
            f"Mejor época={result['best_epoch']}; "
            f"macro-F1 VAL={result['best_val_macro_f1']:.4f}"
        )
        print("TEST no se usó.")
        print(f"Artefactos: {classifier_dir}")
        return 0

    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs y batch-size deben ser positivos.")
    device = _resolve_device(args.device)
    train_loader = DataLoader(
        FaceReconstructionDataset(data.images[splits.train]),
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_loader = DataLoader(
        FaceReconstructionDataset(data.images[splits.val]),
        batch_size=args.batch_size,
        shuffle=False,
    )
    output_dir = args.results_dir / f"cae_olivetti_z{args.latent_dim}_seed{args.seed}"
    model = FaceConvAutoencoder(args.latent_dim)
    result = train_face_autoencoder(
        model,
        train_loader,
        val_loader,
        output_dir,
        device,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        patience=args.patience,
    )
    save_figures(model, result, data.images[splits.val], output_dir, device)
    print(f"Mejor época={result['best_epoch']}; MSE VAL={result['best_val_mse']:.6f}")
    print(f"Artefactos: {output_dir}")
    return 0


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA solicitada pero no está disponible.")
    return device


if __name__ == "__main__":
    raise SystemExit(run(parser().parse_args()))
