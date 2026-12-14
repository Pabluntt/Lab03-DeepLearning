import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image

from src.models.autoencoders import ConvAutoencoder, ConvVAE, ConvAAE
from src.models.classifiers import build_classifier
from src.data.datasets import load_class_names
from src.training.experiments import PIPELINE_VERSION

st.set_page_config(page_title="Lab 3 - Reconocimiento facial", layout="wide")
st.title("Laboratorio 3 - Codificacion y reconocimiento de rostros")
st.caption("Selecciona base, codificador y clasificador. La prediccion asigna una identidad entre las clases conocidas por el modelo.")

# Artefactos de la evaluación final del proyecto.
PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS = PROJECT_ROOT / "results_retrain_full"


def find_available():
    rows = []
    final_dir = RESULTS / "final"
    if not final_dir.exists():
        return rows
    for metrics_path in final_dir.rglob("metrics.json"):
        try:
            m = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if m.get("pipeline_version") == PIPELINE_VERSION:
            rows.append(m)
    return rows


def resolve_result_path(value: str) -> Path:
    """Resolve saved absolute artifact paths after moving/unzipping the project."""
    # Checkpoints created on Windows are serialized with backslashes. Normalize
    # separators so the same bundle also works when extracted on POSIX systems.
    normalized = value.replace("\\", "/")
    path = Path(normalized)
    if path.exists():
        return path
    parts = path.parts
    if RESULTS.name in parts:
        idx = parts.index(RESULTS.name)
        relocated = PROJECT_ROOT.joinpath(*parts[idx:])
        if relocated.exists():
            return relocated
    return path


def load_encoder(encoder: str, latent_dim: int, checkpoint: str, device):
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
    return model, mt


def load_clf(arch: str, latent_dim: int, n_classes: int, checkpoint: str, device):
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    model = build_classifier(arch, latent_dim, n_classes, channels=int(ckpt.get("channels", 32)), dropout=float(ckpt.get("dropout", 0.0)), kernel=int(ckpt.get("kernel", 3)))
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    return model


rows = find_available()
if not rows:
    st.warning("No hay resultados finales en results_retrain_full/final. Ejecuta la evaluación final primero.")
    st.stop()

datasets = sorted({r["dataset"] for r in rows})
col1, col2, col3, col4 = st.columns(4)
dataset_default = datasets.index("olivetti") if "olivetti" in datasets else 0
dataset = col1.selectbox("Base", datasets, index=dataset_default, format_func=str.upper)
encoders = sorted({r["encoder"] for r in rows if r["dataset"] == dataset})
encoder_default = encoders.index("cae") if "cae" in encoders else 0
encoder = col2.selectbox("Codificador", encoders, index=encoder_default, format_func=str.upper)
dims = sorted({int(r["latent_dim"]) for r in rows if r["dataset"] == dataset and r["encoder"] == encoder})
dim_default = dims.index(32) if 32 in dims else 0
latent_dim = col3.selectbox("Dimension z", dims, index=dim_default)
archs = sorted({r["arch"] for r in rows if r["dataset"] == dataset and r["encoder"] == encoder and int(r["latent_dim"]) == latent_dim})
arch_default = archs.index("cnn1d") if "cnn1d" in archs else 0
arch = col4.selectbox("Clasificador", archs, index=arch_default, format_func=str.upper)

class_names = load_class_names(RESULTS / f"classes_{dataset}.json")


def label_name(idx: int) -> str:
    return class_names.get(idx, f"Identidad {idx}")

candidates = [r for r in rows if r["dataset"]==dataset and r["encoder"]==encoder and int(r["latent_dim"])==latent_dim and r["arch"]==arch]
# La demo usa una semilla fijada de antemano. TEST no selecciona checkpoints.
chosen = next((r for r in candidates if int(r["seed"]) == 42), candidates[0])
summary_path = RESULTS / "final" / dataset / "final_results.json"
summary = json.loads(summary_path.read_text(encoding="utf-8"))
aggregate = next(r for r in summary["aggregates"]
                 if r["encoder"] == encoder and int(r["latent_dim"]) == int(latent_dim) and r["arch"] == arch)
st.write(f"Checkpoint de demostración: seed={chosen['seed']} (semilla fijada, no elegida por TEST).")
st.write(
    f"Resultados agregados de TEST (3 semillas): macro-F1 "
    f"{aggregate['test_macro_f1_mean']:.3f} ± {aggregate['test_macro_f1_std']:.3f}; "
    f"accuracy {aggregate['test_accuracy_mean']:.3f} ± {aggregate['test_accuracy_std']:.3f}."
)

device = torch.device("cpu")
encoder_checkpoint = resolve_result_path(chosen["encoder_checkpoint"])
classifier_checkpoint = resolve_result_path(chosen["classifier_checkpoint"])
enc_model, mt = load_encoder(encoder, int(latent_dim), str(encoder_checkpoint), device)

clf_ckpt = torch.load(classifier_checkpoint, map_location=device, weights_only=False)
n_classes = int(clf_ckpt["n_classes"])
clf_model = load_clf(arch, int(latent_dim), n_classes, str(classifier_checkpoint), device)

norm_path = encoder_checkpoint.parent.parent / "codes" / "norm_stats.npz"
if norm_path.exists():
    norm = np.load(norm_path)
    mean, std = norm["mean"], norm["std"]
else:
    mean, std = None, None
    st.warning("No se encontro norm_stats.npz; la prediccion puede ser incorrecta.")

uploaded = st.file_uploader("Cargar fotografia (rostro)", type=["png", "jpg", "jpeg", "bmp", "pgm"])
st.caption("La predicción elige entre identidades conocidas por el modelo. Fotos externas pueden diferir del conjunto de entrenamiento en encuadre, iluminación y escala; su predicción no equivale a una evaluación en TEST.")
true_label = st.text_input("Identidad real (opcional, numero)", value="")

if uploaded is not None:
    # El modelo recibe imágenes en escala de grises, 64x64 y rango [0,1],
    # igual que las entradas del conjunto usado durante el entrenamiento.
    img = Image.open(uploaded).convert("L").resize(
        (64, 64), resample=Image.Resampling.BILINEAR
    )
    x = np.asarray(img, dtype=np.float32) / 255.0
    x_t = torch.from_numpy(x).unsqueeze(0).unsqueeze(0)

    with torch.no_grad():
        if mt == "cvae":
            mu, _ = enc_model.encode_stats(x_t)
            z = mu
            x_hat = enc_model.decode(mu)
        else:
            z = enc_model.encode(x_t)
            x_hat = enc_model.decode(z)
        z_np = z.cpu().numpy()
        if mean is not None:
            z_np = (z_np - mean) / np.where(std < 1e-8, 1.0, std)
        logits = clf_model(torch.from_numpy(z_np).float().unsqueeze(1))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
        pred = int(np.argmax(probs))
        conf = float(np.max(probs))

    c1, c2, c3 = st.columns(3)
    c1.image(x, caption="Entrada (64x64 gris)", clamp=True, width=200)
    c2.image(x_hat.squeeze().cpu().numpy(), caption="Reconstruccion", clamp=True, width=200)
    c3.metric("Prediccion", label_name(pred))
    c3.caption(f"Clase {pred} · {dataset.upper()} · {encoder.upper()} z={latent_dim} · {arch.upper()}")
    c3.metric("Confianza", f"{conf:.3f}")
    if true_label.strip() != "":
        try:
            true_id = int(true_label.strip())
            true_text = f"{true_id} - {label_name(true_id)}"
        except ValueError:
            true_text = true_label.strip()
        c3.write(f"Identidad real: {true_text}")

    with st.expander("Vector latente z (normalizado)"):
        st.write(z_np[0].round(4).tolist())
    with st.expander("Probabilidades (top 10)"):
        top = np.argsort(-probs)[:10]
        st.table({
            "clase": [int(i) for i in top],
            "identidad": [label_name(int(i)) for i in top],
            "prob": [float(probs[i]) for i in top],
        })
