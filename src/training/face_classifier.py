import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@torch.no_grad()
def _evaluate(model, loader, device, num_classes: int) -> tuple[float, float]:
    model.eval()
    y_true, y_pred = [], []
    for codes, labels in loader:
        logits = model(codes.to(device))
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(logits.argmax(dim=1).cpu().numpy().tolist())
    labels_order = np.arange(num_classes)
    return (
        float(f1_score(y_true, y_pred, labels=labels_order, average="macro", zero_division=0)),
        float(accuracy_score(y_true, y_pred)),
    )


def train_face_classifier(
    model,
    train_codes: np.ndarray,
    train_labels: np.ndarray,
    val_codes: np.ndarray,
    val_labels: np.ndarray,
    output_dir: str | Path,
    device: torch.device,
    epochs: int = 50,
    batch_size: int = 16,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    patience: int = 10,
    trial=None,
    model_config: dict | None = None,
) -> dict:
    if epochs < 1 or batch_size < 1 or patience < 1:
        raise ValueError("epochs, batch_size y patience deben ser positivos.")
    if len(train_codes) != len(train_labels) or len(val_codes) != len(val_labels):
        raise ValueError("Los códigos y etiquetas deben tener la misma cantidad de muestras.")
    train_x = torch.as_tensor(train_codes, dtype=torch.float32).unsqueeze(1)
    train_y = torch.as_tensor(train_labels, dtype=torch.long)
    val_x = torch.as_tensor(val_codes, dtype=torch.float32).unsqueeze(1)
    val_y = torch.as_tensor(val_labels, dtype=torch.long)
    train_loader = DataLoader(
        TensorDataset(train_x, train_y), batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=batch_size)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    criterion = nn.CrossEntropyLoss()
    best_f1 = -1.0
    best_epoch = 0
    stale = 0
    history = {"train_loss": [], "val_macro_f1": [], "val_accuracy": []}
    checkpoint_path = output_dir / "best_classifier.pt"
    started = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        samples = 0
        for codes, labels in train_loader:
            codes, labels = codes.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(codes), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            samples += len(labels)
        val_f1, val_accuracy = _evaluate(model, val_loader, device, model.num_classes)
        train_loss = loss_sum / samples
        history["train_loss"].append(train_loss)
        history["val_macro_f1"].append(val_f1)
        history["val_accuracy"].append(val_accuracy)
        print(
            f"Época {epoch:03d}/{epochs} | pérdida TRAIN={train_loss:.4f} "
            f"| macro-F1 VAL={val_f1:.4f} | accuracy VAL={val_accuracy:.4f}"
        )
        if val_f1 > best_f1:
            best_f1, best_epoch, stale = val_f1, epoch, 0
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "latent_dim": model.latent_dim,
                    "num_classes": model.num_classes,
                    "architecture": getattr(model, "architecture_name", "cnn1d"),
                    "model_config": model_config or {},
                    "best_epoch": best_epoch,
                    "best_val_macro_f1": best_f1,
                },
                checkpoint_path,
            )
            if trial is not None:
                trial.set_user_attr("checkpoint", str(checkpoint_path))
                trial.set_user_attr("best_epoch", best_epoch)
                trial.set_user_attr("best_val_macro_f1", best_f1)
        else:
            stale += 1
            if stale >= patience:
                break
        if trial is not None:
            trial.report(val_f1, step=epoch)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned()

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    result = {
        **history,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_f1,
        "duration_seconds": time.perf_counter() - started,
        "checkpoint": str(checkpoint_path),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
    }
    (output_dir / "classifier_history.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result
