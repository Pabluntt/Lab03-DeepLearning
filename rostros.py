from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.data.datasets import (
    load_dataset, stratified_splits, validate_splits, save_splits, load_splits, save_class_names,
)
from src.training.train import get_device, set_seed
from src.training.experiments import (
    run_study, prepare_representation, ENCODERS, DIMS, CLFS,
)
from src.training.evaluate import evaluate_final


def _ensure_splits(data, splits_path: Path, seed: int = 42):
    if splits_path.exists():
        splits = load_splits(splits_path)
    else:
        splits = stratified_splits(data.labels, seed=seed)
        save_splits(splits_path, splits, {"dataset": data.name, "seed": seed})
    save_class_names(splits_path.parent / f"classes_{data.name}.json", data)
    stats = validate_splits(splits, data.labels)
    return splits, stats


def cmd_prepare_data(args):
    data = load_dataset(args.dataset)
    splits_path = Path(args.out) / f"splits_{data.name}.npz"
    splits, stats = _ensure_splits(data, splits_path, seed=args.seed)
    print(json.dumps({"dataset": data.name, "splits": str(splits_path), **stats}, indent=2))


def cmd_train_ae(args):
    set_seed(args.seed)
    device = get_device()
    data = load_dataset(args.dataset)
    splits_path = Path(args.out) / f"splits_{data.name}.npz"
    splits, stats = _ensure_splits(data, splits_path, seed=42)
    meta = prepare_representation(
        data, splits, args.encoder, args.latent_dim, Path(args.out), device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience,
        beta_kl=args.beta_kl, adv_weight=args.adv_weight, seed=args.seed,
        force=args.force,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


def cmd_search(args):
    set_seed(args.seed)
    device = get_device()
    data = load_dataset(args.dataset)
    splits_path = Path(args.out) / f"splits_{data.name}.npz"
    splits, _ = _ensure_splits(data, splits_path, seed=42)
    summary = run_study(
        data=data, splits=splits, encoder=args.encoder, latent_dim=args.latent_dim, arch=args.arch,
        out_root=Path(args.out), device=device,
        n_trials=args.trials, ae_epochs=args.ae_epochs, clf_epochs=args.clf_epochs,
        ae_batch_size=args.batch_size, patience_ae=args.patience_ae, patience_clf=args.patience_clf,
        beta_kl=args.beta_kl, adv_weight=args.adv_weight, seed=args.seed,
    )
    print(json.dumps({"study": summary["study"], "best_value": summary["best_value"], "best_params": summary["best_params"], "best_trial": summary["best_trial"]}, indent=2))


def cmd_search_all(args):
    """Ejecuta los 24 estudios (2 bases x 3 encoders x 2 dims x 2 clfs). CUIDADO: corrida larga."""
    device = get_device()
    datasets = [args.dataset] if args.dataset != "both" else ["olivetti", "lfw"]
    for ds_name in datasets:
        data = load_dataset(ds_name)
        splits_path = Path(args.out) / f"splits_{data.name}.npz"
        splits, stats = _ensure_splits(data, splits_path, seed=42)
        print(f"== Dataset {data.name} {stats}")
        for encoder in ENCODERS:
            for latent_dim in DIMS:
                for arch in CLFS:
                    print(f"-- search {data.name} {encoder} z={latent_dim} {arch}")
                    run_study(
                        data=data, splits=splits, encoder=encoder, latent_dim=latent_dim, arch=arch,
                        out_root=Path(args.out), device=device,
                        n_trials=args.trials, ae_epochs=args.ae_epochs, clf_epochs=args.clf_epochs,
                        ae_batch_size=args.batch_size, patience_ae=args.patience_ae, patience_clf=args.patience_clf,
                        beta_kl=args.beta_kl, adv_weight=args.adv_weight, seed=args.seed,
                    )


def cmd_eval_final(args):
    device = get_device()
    data = load_dataset(args.dataset)
    splits_path = Path(args.out) / f"splits_{data.name}.npz"
    splits, _ = _ensure_splits(data, splits_path, seed=42)
    seeds = [int(s) for s in args.seeds.split(",")]
    out = evaluate_final(
        data, splits, Path(args.out), device, seeds=seeds,
        ae_epochs=args.ae_epochs, clf_epochs=args.clf_epochs, ae_batch_size=args.batch_size,
        patience_ae=args.patience_ae, patience_clf=args.patience_clf,
        beta_kl=args.beta_kl, adv_weight=args.adv_weight,
    )
    print(json.dumps(out["aggregates"], indent=2, ensure_ascii=False))


def cmd_smoke(args):
    """Smoke test rápido en Olivetti (1 encoder, 1 dim, 1 clf, 1 trial, pocas épocas)."""
    device = get_device()
    data = load_dataset("olivetti")
    out = Path(args.out)
    splits_path = out / "splits_olivetti.npz"
    splits, stats = _ensure_splits(data, splits_path, seed=42)
    print("splits:", stats)
    summary = run_study(
        data=data, splits=splits, encoder=args.encoder, latent_dim=args.latent_dim, arch=args.arch,
        out_root=out, device=device,
        n_trials=1, ae_epochs=args.ae_epochs, clf_epochs=args.clf_epochs,
        ae_batch_size=16, patience_ae=2, patience_clf=2,
        beta_kl=0.1, adv_weight=0.01, seed=42,
    )
    print("smoke best:", summary["best_value"], summary["best_params"])
    # mini final con 1 seed para validar flujo (solo la combo buscada)
    out_final = evaluate_final(
        data, splits, out, device, seeds=[42],
        ae_epochs=args.ae_epochs, clf_epochs=args.clf_epochs, ae_batch_size=16,
        patience_ae=2, patience_clf=2,
        only_encoders=[args.encoder], only_dims=[args.latent_dim], only_archs=[args.arch],
    )
    print("smoke final aggregates:", json.dumps(out_final["aggregates"], indent=2))


def build_parser():
    p = argparse.ArgumentParser(description="Lab 3 - Reconocimiento facial con autoencoders (mínimo formal).")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--out", default="results", help="Directorio de salida")
        sp.add_argument("--seed", type=int, default=42)

    sp = sub.add_parser("prepare-data")
    sp.add_argument("--dataset", choices=["olivetti", "lfw"], required=True)
    common(sp)
    sp.set_defaults(func=cmd_prepare_data)

    sp = sub.add_parser("train-ae")
    sp.add_argument("--dataset", choices=["olivetti", "lfw"], required=True)
    sp.add_argument("--encoder", choices=ENCODERS, required=True)
    sp.add_argument("--latent-dim", type=int, choices=DIMS, required=True)
    sp.add_argument("--epochs", type=int, default=30)
    sp.add_argument("--batch-size", type=int, default=16)
    sp.add_argument("--lr", type=float, default=1e-3)
    sp.add_argument("--weight-decay", type=float, default=0.0)
    sp.add_argument("--patience", type=int, default=10)
    sp.add_argument("--beta-kl", type=float, default=0.1)
    sp.add_argument("--adv-weight", type=float, default=0.01)
    sp.add_argument("--force", action="store_true")
    common(sp)
    sp.set_defaults(func=cmd_train_ae)

    sp = sub.add_parser("search", help="Busca hiperparámetros para UN estudio (1 encoder+dim+clf).")
    sp.add_argument("--dataset", choices=["olivetti", "lfw"], required=True)
    sp.add_argument("--encoder", choices=ENCODERS, required=True)
    sp.add_argument("--latent-dim", type=int, choices=DIMS, required=True)
    sp.add_argument("--arch", choices=CLFS, required=True)
    sp.add_argument("--trials", type=int, default=10)
    sp.add_argument("--ae-epochs", type=int, default=30)
    sp.add_argument("--clf-epochs", type=int, default=50)
    sp.add_argument("--batch-size", type=int, default=16)
    sp.add_argument("--patience-ae", type=int, default=10)
    sp.add_argument("--patience-clf", type=int, default=10)
    sp.add_argument("--beta-kl", type=float, default=0.1)
    sp.add_argument("--adv-weight", type=float, default=0.01)
    common(sp)
    sp.set_defaults(func=cmd_search)

    sp = sub.add_parser("search-all", help="Corre TODOS los estudios (24 = 2 bases x 12 configs). LARGO.")
    sp.add_argument("--dataset", choices=["olivetti", "lfw", "both"], default="both")
    sp.add_argument("--trials", type=int, default=10)
    sp.add_argument("--ae-epochs", type=int, default=30)
    sp.add_argument("--clf-epochs", type=int, default=50)
    sp.add_argument("--batch-size", type=int, default=16)
    sp.add_argument("--patience-ae", type=int, default=10)
    sp.add_argument("--patience-clf", type=int, default=10)
    sp.add_argument("--beta-kl", type=float, default=0.1)
    sp.add_argument("--adv-weight", type=float, default=0.01)
    common(sp)
    sp.set_defaults(func=cmd_search_all)

    sp = sub.add_parser("eval-final", help="Evaluación final (3 semillas). Requiere best.json de la búsqueda.")
    sp.add_argument("--dataset", choices=["olivetti", "lfw"], required=True)
    sp.add_argument("--seeds", default="42,123,2026")
    sp.add_argument("--ae-epochs", type=int, default=30)
    sp.add_argument("--clf-epochs", type=int, default=50)
    sp.add_argument("--batch-size", type=int, default=16)
    sp.add_argument("--patience-ae", type=int, default=10)
    sp.add_argument("--patience-clf", type=int, default=10)
    sp.add_argument("--beta-kl", type=float, default=0.1)
    sp.add_argument("--adv-weight", type=float, default=0.01)
    common(sp)
    sp.set_defaults(func=cmd_eval_final)

    sp = sub.add_parser("smoke", help="Smoke test rápido (Olivetti, 1 trial, pocas épocas).")
    sp.add_argument("--encoder", choices=ENCODERS, default="cae")
    sp.add_argument("--latent-dim", type=int, choices=DIMS, default=32)
    sp.add_argument("--arch", choices=CLFS, default="cnn1d")
    sp.add_argument("--ae-epochs", type=int, default=2)
    sp.add_argument("--clf-epochs", type=int, default=2)
    sp.add_argument("--out", default="results_smoke")
    sp.add_argument("--seed", type=int, default=42)
    sp.set_defaults(func=cmd_smoke)

    return p


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
