from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from ..data.datasets import FaceDataset
from .train import evaluate_classifier, get_device, load_norm_stats, save_norm_stats, set_seed, train_classifier
from .experiments import (
    CLFS, DIMS, ENCODERS, PIPELINE_VERSION, SEEDS_FINAL, _ensure_dir, _save_json, load_codes, prepare_representation,
    study_name,
)



def _test_reconstruction_mse(data, splits, encoder, latent_dim, checkpoint, device):
    from ..models.autoencoders import ConvAutoencoder, ConvVAE, ConvAAE
    import torch
    from torch.utils.data import DataLoader
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    mt = ckpt.get("model_type", encoder).lower()
    if mt == "cae":
        model = ConvAutoencoder(latent_dim)
    elif mt == "cvae":
        model = ConvVAE(latent_dim)
    else:
        model = ConvAAE(latent_dim)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    loader = DataLoader(torch.from_numpy(data.images[splits["test"]]).float(), batch_size=64, shuffle=False)
    total, n = 0.0, 0
    with torch.no_grad():
        for xb in loader:
            xb = xb.to(device)
            if mt == "cvae":
                mu, _ = model.encode_stats(xb)
                x_hat = model.decode(mu)
            else:
                x_hat = model.decode(model.encode(xb))
            total += torch.nn.functional.mse_loss(x_hat, xb, reduction="sum").item()
            n += xb.numel()
    return total / max(n, 1)
def _load_best_params(study_dir: Path) -> dict:
    best = json.loads((study_dir / "best.json").read_text(encoding="utf-8"))
    return best["best_params"]


def evaluate_final(
    data,
    splits: dict,
    out_root: Path,
    device: torch.device,
    seeds: list[int] | None = None,
    ae_epochs: int = 30,
    clf_epochs: int = 50,
    ae_batch_size: int = 16,
    patience_ae: int = 10,
    patience_clf: int = 10,
    beta_kl: float = 0.1,
    adv_weight: float = 0.01,
    only_encoders=None,
    only_dims=None,
    only_archs=None,
) -> dict:
    """Evaluación final: 3 semillas. Por semilla, un encoder compartido entre CNN1D y FCN1D."""
    seeds = seeds or SEEDS_FINAL
    encoders = only_encoders or ENCODERS
    dims = only_dims or DIMS
    archs = only_archs or CLFS
    results = []
    summary_rows = []

    for encoder in encoders:
        for latent_dim in dims:
            # cargar mejores params por clasificador (de la búsqueda)
            params_by_arch = {}
            for arch in archs:
                study_dir = out_root / "studies" / study_name(data.name, encoder, latent_dim, arch)
                best_path = study_dir / "best.json"
                if not best_path.exists():
                    raise FileNotFoundError(
                        f"No existe estudio/best.json para {data.name} {encoder} z{latent_dim} {arch}. Ejecuta la búsqueda primero."
                    )
                params_by_arch[arch] = _load_best_params(study_dir)

            for seed in seeds:
                # entrenar/reusar encoder para esta semilla (compartido entre clasificadores)
                rep_meta = prepare_representation(
                    data, splits, encoder, latent_dim, out_root, device,
                    epochs=ae_epochs, batch_size=ae_batch_size, patience=patience_ae,
                    beta_kl=beta_kl, adv_weight=adv_weight, seed=seed,
                )
                codes = load_codes(rep_meta)
                n_classes = int(len(np.unique(codes["y_train"])))

                # MSE de reconstruccion en TEST para este encoder/seed (evidencia del codificador)
                test_mse = _test_reconstruction_mse(data, splits, encoder, latent_dim, rep_meta["checkpoint"], device)

                for arch in archs:
                    params = params_by_arch[arch]
                    run_dir = _ensure_dir(out_root / "final" / data.name / f"{encoder}_z{latent_dim}" / arch / f"seed_{seed}")
                    train_info = train_classifier(
                        arch=arch,
                        latent_dim=latent_dim,
                        n_classes=n_classes,
                        train_codes=codes["z_train"], train_y=codes["y_train"],
                        val_codes=codes["z_val"], val_y=codes["y_val"],
                        device=device,
                        out_dir=run_dir,
                        epochs=clf_epochs,
                        batch_size=int(params.get("batch_size", 16)),
                        lr=float(params.get("lr", 1e-3)),
                        weight_decay=float(params.get("weight_decay", 1e-4)),
                        channels=int(params.get("channels", 32)),
                        dropout=float(params.get("dropout", 0.0)),
                        kernel=int(params.get("kernel_size", 3)),
                        patience=patience_clf,
                        seed=seed,
                    )
                    # evaluar en TEST una sola vez
                    model_ckpt = torch.load(run_dir / "model.pt", map_location=device, weights_only=False)
                    from ..models.classifiers import build_classifier
                    model = build_classifier(arch, latent_dim, n_classes,
                                             channels=int(model_ckpt.get("channels", 32)),
                                             dropout=float(model_ckpt.get("dropout", 0.0)),
                                             kernel=int(model_ckpt.get("kernel", 3)))
                    model.load_state_dict(model_ckpt["state_dict"])
                    model.to(device).eval()
                    test_loader = DataLoader(
                        torch.utils.data.TensorDataset(
                            torch.from_numpy(codes["z_test"]).float().unsqueeze(1),
                            torch.from_numpy(codes["y_test"]).long(),
                        ),
                        batch_size=64, shuffle=False,
                    )
                    test_metrics = evaluate_classifier(model, test_loader, device, n_classes)
                    cm = confusion_matrix(test_metrics["y_true"], test_metrics["y_pred"], labels=list(range(n_classes)))

                    row = {
                        "pipeline_version": PIPELINE_VERSION,
                        "dataset": data.name,
                        "encoder": encoder,
                        "latent_dim": latent_dim,
                        "arch": arch,
                        "seed": seed,
                        "test_macro_f1": test_metrics["macro_f1"],
                        "test_accuracy": test_metrics["accuracy"],
                        "val_macro_f1": train_info["val_macro_f1"],
                        "val_accuracy": train_info["val_accuracy"],
                        "best_epoch": train_info["best_epoch"],
                        "epochs_ran": train_info["epochs_ran"],
                        "elapsed_sec": train_info["elapsed_sec"],
                        "n_params": train_info["n_params"],
                        "encoder_best_val_mse": rep_meta["best_val_mse"],
                        "encoder_test_mse": test_mse,
                        "encoder_best_epoch": rep_meta["best_epoch"],
                        "encoder_checkpoint": rep_meta["checkpoint"],
                        "classifier_checkpoint": str(run_dir / "model.pt"),
                        "params": params,
                    }
                    _save_json(run_dir / "metrics.json", row)
                    np.save(run_dir / "confusion_matrix.npy", cm)
                    # also save csv-like confusion matrix
                    np.savetxt(run_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
                    results.append(row)
                    summary_rows.append(row)
                    print(f"[FINAL] {data.name} {encoder} z={latent_dim} {arch} seed={seed} -> F1={row['test_macro_f1']:.4f} acc={row['test_accuracy']:.4f}")

    # agregados mean/std por configuración
    agg = {}
    for r in results:
        key = (r["dataset"], r["encoder"], r["latent_dim"], r["arch"])
        agg.setdefault(key, []).append(r)
    aggregates = []
    for (dataset, encoder, latent_dim, arch), rows in agg.items():
        f1s = [x["test_macro_f1"] for x in rows]
        accs = [x["test_accuracy"] for x in rows]
        aggregates.append({
            "dataset": dataset, "encoder": encoder, "latent_dim": latent_dim, "arch": arch,
            "n_seeds": len(rows),
            "test_macro_f1_mean": float(np.mean(f1s)),
            "test_macro_f1_std": float(np.std(f1s)),
            "test_accuracy_mean": float(np.mean(accs)),
            "test_accuracy_std": float(np.std(accs)),
            "seeds": [x["seed"] for x in rows],
        })

    out = {"results": results, "aggregates": aggregates}
    _save_json(out_root / "final" / data.name / "final_results.json", out)
    # CSV summary
    import csv
    csv_path = out_root / "final" / data.name / "final_results.csv"
    if results:
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            keys = ["dataset","encoder","latent_dim","arch","seed","test_macro_f1","test_accuracy","val_macro_f1","val_accuracy","best_epoch","epochs_ran","elapsed_sec","n_params","encoder_best_val_mse","encoder_test_mse","encoder_best_epoch"]
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in results:
                w.writerow({k: r.get(k) for k in keys})
    csv_agg = out_root / "final" / data.name / "final_aggregates.csv"
    if aggregates:
        with csv_agg.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(aggregates[0].keys()))
            w.writeheader()
            w.writerows(aggregates)
    return out
