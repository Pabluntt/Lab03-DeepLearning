# -*- coding: utf-8 -*-
# Codigo extraido de DL_Lab03_CAE_PyTorch.ipynb (celdas de codigo, en orden).
# Las salidas del cuaderno no se incluyen; cada bloque conserva su codigo original.

# %% Celda 1 (id: cae_cnn1d_002)
import importlib.util, subprocess, sys
faltantes = [p for p, mod in [
    ("scikit-learn", "sklearn"), ("matplotlib", "matplotlib"), ("optuna", "optuna")
] if importlib.util.find_spec(mod) is None]
if faltantes:
    subprocess.check_call([sys.executable, "-m", "pip", "install", *faltantes])

# %% Celda 2 (id: cae_cnn1d_004)
import copy, random, time
import numpy as np
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
torch.set_num_threads(2)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LATENT_DIM, BATCH_SIZE = 32, 32
EPOCHS_AE, EPOCHS_CLF, PATIENCE = 30, 50, 10
print("PyTorch:", torch.__version__, "Dispositivo:", device)

# %% Celda 3 (id: cae_cnn1d_006)
faces = fetch_olivetti_faces(shuffle=False)
X = faces.images.astype("float32")[:, None, :, :]  # [400, 1, 64, 64]
y = faces.target.astype("int64")                 # IDs 0..39
indices = np.arange(len(y))
idx_dev, idx_test = train_test_split(
    indices, test_size=0.25, stratify=y, random_state=SEED)
idx_train, idx_val = train_test_split(
    idx_dev, test_size=0.20, stratify=y[idx_dev], random_state=SEED)
assert not (set(idx_train) & set(idx_val) or
            set(idx_train) & set(idx_test) or set(idx_val) & set(idx_test))
assert X.shape[1:] == (1, 64, 64)
assert 0 <= X.min() <= X.max() <= 1
N_CLASSES = len(np.unique(y))
print("Forma:", X.shape, "Clases:", N_CLASSES)
print("Train/Val/Test:", len(idx_train), len(idx_val), len(idx_test))

# %% Celda 4 (id: cae_cnn1d_008)
fig, axes = plt.subplots(1, 6, figsize=(10, 2))
for ax, i in zip(axes, idx_train[:6]):
    ax.imshow(X[i, 0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"ID {y[i]}")
    ax.axis("off")
plt.tight_layout()
plt.show()

# %% Celda 5 (id: cae_cnn1d_010)
def loader(indices, shuffle=False):
    ds = TensorDataset(torch.from_numpy(X[indices]), torch.from_numpy(y[indices]))
    gen = torch.Generator().manual_seed(SEED)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, generator=gen)

train_loader = loader(idx_train, shuffle=True)
val_loader = loader(idx_val)
test_loader = loader(idx_test)
xb, yb = next(iter(train_loader))
print("Imágenes:", xb.shape, "Etiquetas:", yb.shape)

# %% Celda 6 (id: cae_cnn1d_012)
class Encoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, latent_dim)
        )
    def forward(self, x):
        return self.net(x)

# %% Celda 7 (id: cae_cnn1d_014)
class Decoder(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, 64 * 8 * 8), nn.ReLU(),
            nn.Unflatten(1, (64, 8, 8)),
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Sigmoid()
        )
    def forward(self, z):
        return self.net(z)

class CAE(nn.Module):
    def __init__(self, latent_dim=32):
        super().__init__()
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
    def forward(self, x):
        return self.decoder(self.encoder(x))

model = CAE(LATENT_DIM).to(device)

# %% Celda 8 (id: cae_cnn1d_016)
with torch.no_grad():
    demo = xb[:4].to(device)
    z_demo = model.encoder(demo)
    rec_demo = model(demo)
assert z_demo.shape == (4, LATENT_DIM)
assert rec_demo.shape == demo.shape
print("Entrada:", demo.shape, "Código:", z_demo.shape, "Reconstrucción:", rec_demo.shape)
print("Parámetros:", sum(p.numel() for p in model.parameters()))

# %% Celda 9 (id: cae_cnn1d_018)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
ejemplo = criterion(torch.tensor([0.3, 0.6]), torch.tensor([0.2, 0.8]))
assert torch.isclose(ejemplo, torch.tensor(0.025))
print("MSE del ejemplo:", ejemplo.item())

# %% Celda 10 (id: cae_cnn1d_020)
def reconstruction_epoch(data_loader, training):
    model.train(training)
    total = 0.0
    with torch.set_grad_enabled(training):
        for images, _ in data_loader:
            images = images.to(device)
            if training:
                optimizer.zero_grad()
            reconstructed = model(images)
            loss = criterion(reconstructed, images)
            if training:
                loss.backward()
                optimizer.step()
            total += loss.item() * len(images)
    return total / len(data_loader.dataset)

# %% Celda 11 (id: cae_cnn1d_022)
history = {"train": [], "val": []}
best_val, best_state, stale = float("inf"), None, 0
start = time.perf_counter()
for epoch in range(EPOCHS_AE):
    train_loss = reconstruction_epoch(train_loader, True)
    val_loss = reconstruction_epoch(val_loader, False)
    history["train"].append(train_loss)
    history["val"].append(val_loss)
    if val_loss < best_val - 1e-6:
        best_val = val_loss
        best_state = copy.deepcopy(model.state_dict())
        stale = 0
    else:
        stale += 1
    if epoch == 0 or (epoch + 1) % 5 == 0:
        print(f"Época {epoch+1}: train={train_loss:.5f}, val={val_loss:.5f}")
    if stale >= PATIENCE:
        break
model.load_state_dict(best_state)
print("Tiempo CAE (s):", round(time.perf_counter() - start, 2))

# %% Celda 12 (id: cae_cnn1d_024)
plt.plot(history["train"], label="Entrenamiento")
plt.plot(history["val"], label="Validación")
plt.xlabel("Época"); plt.ylabel("MSE"); plt.legend(); plt.show()

model.eval()
images = torch.from_numpy(X[idx_val[:6]]).to(device)
with torch.no_grad():
    reconstructed = model(images).cpu()
fig, axes = plt.subplots(2, 6, figsize=(10, 4))
for j in range(6):
    axes[0, j].imshow(images[j, 0].cpu(), cmap="gray", vmin=0, vmax=1)
    axes[1, j].imshow(reconstructed[j, 0], cmap="gray", vmin=0, vmax=1)
    for row in range(2):
        axes[row, j].axis("off")
axes[0, 0].set_title("Original")
axes[1, 0].set_title("Reconstrucción")
plt.tight_layout(); plt.show()

# %% Celda 13 (id: cae_cnn1d_026)
model.eval()
model.encoder.requires_grad_(False)
@torch.no_grad()
def extract_codes(indices):
    outputs = []
    for images, _ in loader(indices):
        outputs.append(model.encoder(images.to(device)).cpu())
    return torch.cat(outputs)

z_train = extract_codes(idx_train)
z_val = extract_codes(idx_val)
print(z_train.shape, z_val.shape)

# %% Celda 14 (id: cae_cnn1d_028)
z_mean = z_train.mean(dim=0, keepdim=True)
z_std = z_train.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
z_train_norm = (z_train - z_mean) / z_std
z_val_norm = (z_val - z_mean) / z_std
y_train_tensor = torch.from_numpy(y[idx_train])
y_val_tensor = torch.from_numpy(y[idx_val])
print("Código:", z_train_norm.shape,
      "Entrada a Conv1d:", z_train_norm.unsqueeze(1).shape)

# %% Celda 15 (id: cae_cnn1d_030)
class LatentCNN1D(nn.Module):
    def __init__(self, latent_dim, n_classes, channels=16, kernel=3, dropout=0.2):
        super().__init__()
        self.latent_dim = latent_dim
        self.net = nn.Sequential(
            nn.Conv1d(1, channels, kernel, padding=kernel//2), nn.ReLU(),
            nn.Conv1d(channels, 2*channels, kernel, padding=kernel//2), nn.ReLU(),
            nn.Flatten(), nn.Dropout(dropout),
            nn.Linear(2*channels*latent_dim, n_classes))
    def forward(self, z):
        assert z.ndim == 2 and z.shape[1] == self.latent_dim
        return self.net(z.unsqueeze(1))  # [B,d] -> [B,1,d]

for dim in (32, 64):
    check_model = LatentCNN1D(dim, N_CLASSES)
    assert check_model(torch.zeros(4, dim)).shape == (4, N_CLASSES)
print("Formas verificadas para códigos de 32 y 64 componentes")

# %% Celda 16 (id: cae_cnn1d_032)
def confusion_counts(real, predicted, n_classes):
    real = torch.as_tensor(real, dtype=torch.long).cpu()
    predicted = torch.as_tensor(predicted, dtype=torch.long).cpu()
    return torch.bincount(n_classes*real + predicted,
                          minlength=n_classes*n_classes).reshape(n_classes, n_classes)

def macro_f1(real, predicted, n_classes):
    cm = confusion_counts(real, predicted, n_classes).float()
    denominator = cm.sum(0) + cm.sum(1)
    return (2*cm.diag()/denominator.clamp_min(1)).mean().item()

assert macro_f1([0,1,1], [0,1,1], 2) == 1.0
assert abs(macro_f1([0,0,1,1], [0,1,0,1], 2) - 0.5) < 1e-6

# %% Celda 17 (id: cae_cnn1d_034)
def fit_classifier(config, trial=None, max_epochs=EPOCHS_CLF):
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    net = LatentCNN1D(LATENT_DIM, N_CLASSES, config["channels"],
                      config["kernel"], config["dropout"]).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=config["lr"],
                            weight_decay=config["weight_decay"])
    batches = DataLoader(TensorDataset(z_train_norm, y_train_tensor),
                         batch_size=config["batch_size"], shuffle=True,
                         generator=torch.Generator().manual_seed(SEED))
    best_score, best_state, best_epoch, stale = -1., None, 0, 0
    for epoch in range(max_epochs):
        net.train()
        for codes, labels in batches:
            codes, labels = codes.to(device), labels.to(device)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(codes), labels)
            loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            val_pred = net(z_val_norm.to(device)).argmax(1).cpu()
        score = macro_f1(y_val_tensor, val_pred, N_CLASSES)
        if score > best_score:
            best_score, best_state = score, copy.deepcopy(net.state_dict())
            best_epoch, stale = epoch + 1, 0
        else:
            stale += 1
        if trial is not None:
            trial.report(score, step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()
        if stale >= PATIENCE:
            break
    net.load_state_dict(best_state); net.eval()
    return net, best_score, best_epoch

# %% Celda 18 (id: cae_cnn1d_036)
import optuna, hashlib
from pathlib import Path
TRIALS_DEMO = 5
trial_dir = Path("optuna_cnn1d_trials"); trial_dir.mkdir(exist_ok=True)

def objective(trial):
    config = {
        "lr": trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        "weight_decay": trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [16, 32]),
        "channels": trial.suggest_categorical("channels", [16, 32]),
        "kernel": trial.suggest_categorical("kernel", [3, 5]),
        "dropout": trial.suggest_categorical("dropout", [0., 0.2, 0.4])}
    net, score, epoch = fit_classifier(config, trial)
    checkpoint_path = trial_dir / f"trial_{trial.number}.pt"
    torch.save({"weights": net.state_dict(), "config": config,
                "best_epoch": epoch}, checkpoint_path)
    trial.set_user_attr("checkpoint", str(checkpoint_path))
    trial.set_user_attr("best_epoch", epoch)
    return score

# No mezclar historiales si cambian los códigos del encoder.
fingerprint = hashlib.sha256(z_train_norm.numpy().tobytes()).hexdigest()[:10]
trial_dir = Path("optuna_cnn1d_trials") / fingerprint
trial_dir.mkdir(parents=True, exist_ok=True)
study = optuna.create_study(
    direction="maximize", study_name=f"olivetti_cae_d{LATENT_DIM}_cnn1d_{fingerprint}",
    storage="sqlite:///optuna_cnn1d.db", load_if_exists=True,
    sampler=optuna.samplers.TPESampler(seed=SEED, n_startup_trials=3),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=3,
        n_warmup_steps=10, interval_steps=5))
remaining = max(0, TRIALS_DEMO - len(study.trials))
study.optimize(objective, n_trials=remaining, n_jobs=1)
study.trials_dataframe().to_csv("optuna_cnn1d_trials.csv", index=False)
print("Mejores parámetros:", study.best_params)
print("Macro-F1 VAL:", study.best_value)

# %% Celda 19 (id: cae_cnn1d_038)
best_info = torch.load(study.best_trial.user_attrs["checkpoint"],
                       map_location=device, weights_only=True)
classifier_config = best_info["config"]
classifier = LatentCNN1D(LATENT_DIM, N_CLASSES,
    classifier_config["channels"], classifier_config["kernel"],
    classifier_config["dropout"]).to(device)
classifier.load_state_dict(best_info["weights"])
classifier.eval()
best_f1 = study.best_value
print("Trial seleccionado:", study.best_trial.number,
      "Época:", best_info["best_epoch"])

# %% Celda 20 (id: cae_cnn1d_040)
if importlib.util.find_spec("tsai") is not None:
    from tsai.models.FCN import FCN
    reference = FCN(c_in=1, c_out=N_CLASSES,
                    layers=[16,32,16], kss=[7,5,3]).to(device)
    reference.eval()
    with torch.no_grad():
        assert reference(z_val_norm[:4].to(device).unsqueeze(1)).shape == (4, N_CLASSES)
    print("FCN-1D cargada. El equipo debe entrenarla y compararla.")
else:
    print("Opcional: instalar tsai para cargar la FCN-1D de referencia.")

# %% Celda 21 (id: cae_cnn1d_042)
z_test = extract_codes(idx_test)
z_test_norm = (z_test - z_mean) / z_std
with torch.no_grad():
    logits_test = classifier(z_test_norm.to(device))
    probabilities = logits_test.softmax(dim=1).cpu().numpy()
predictions = probabilities.argmax(axis=1)
test_mse = reconstruction_epoch(test_loader, False)
print("Accuracy TEST:", float(np.mean(y[idx_test] == predictions)))
print("Macro-F1 TEST:", macro_f1(y[idx_test], predictions, N_CLASSES))
print("MSE TEST:", test_mse)
cm = confusion_counts(y[idx_test], predictions, N_CLASSES).numpy()
fig, ax = plt.subplots(figsize=(10,10))
ax.imshow(cm, cmap="Blues")
ax.set_xlabel("Identidad predicha"); ax.set_ylabel("Identidad real")
ax.set_title("CNN 1D sobre z · TEST")
plt.show()

# %% Celda 22 (id: cae_cnn1d_044)
POSICION = 0
assert 0 <= POSICION < len(idx_test)
i = idx_test[POSICION]
predicted = int(predictions[POSICION])
plt.imshow(X[i, 0], cmap="gray", vmin=0, vmax=1)
plt.title(f"Real: {y[i]} / Predicción: {predicted}")
plt.axis("off"); plt.show()
top = probabilities[POSICION].argsort()[-3:][::-1]
print("Acierto:", predicted == int(y[i]))
for identity in top:
    print(f"ID {identity}: {probabilities[POSICION, identity]:.3f}")

# %% Celda 23 (id: cae_cnn1d_046)
checkpoint = {
    "latent_dim": LATENT_DIM, "n_classes": N_CLASSES, "seed": SEED,
    "autoencoder": model.state_dict(), "classifier": classifier.state_dict(), "classifier_config": classifier_config,
    "z_mean": z_mean, "z_std": z_std,
    "idx_train": torch.tensor(idx_train),
    "idx_val": torch.tensor(idx_val),
    "idx_test": torch.tensor(idx_test)
}
torch.save(checkpoint, "cae_olivetti.pt")
np.savez("particiones_olivetti.npz",
         train=idx_train, val=idx_val, test=idx_test)
print("Guardados: cae_olivetti.pt y particiones_olivetti.npz")

# %% Celda 24 (id: cae_cnn1d_048)
saved = torch.load("cae_olivetti.pt", map_location="cpu", weights_only=True)
loaded_ae = CAE(saved["latent_dim"])
loaded_ae.load_state_dict(saved["autoencoder"])
cfg = saved["classifier_config"]
loaded_clf = LatentCNN1D(saved["latent_dim"], saved["n_classes"],
                        cfg["channels"], cfg["kernel"], cfg["dropout"])
loaded_clf.load_state_dict(saved["classifier"])
loaded_ae.eval(); loaded_clf.eval()
with torch.no_grad():
    photo = torch.from_numpy(X[i:i+1])
    code = loaded_ae.encoder(photo)
    code = (code - saved["z_mean"]) / saved["z_std"]
    loaded_prediction = loaded_clf(code).argmax(1).item()
assert loaded_prediction == predicted
print("Predicción conservada:", loaded_prediction)
