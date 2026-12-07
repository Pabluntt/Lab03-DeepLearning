from pathlib import Path

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps

from src.data.face_codes import standardize_codes
from src.models.face_autoencoder import FaceConvAutoencoder
from src.models.face_cnn1d import build_face_classifier
from src.models.face_variational import FaceConvVAE


st.set_page_config(page_title="Reconocimiento facial — Lab 3", layout="wide")
st.title("Reconocimiento facial con representaciones latentes")
st.caption("Demo sobre Olivetti. La foto se convierte a escala de grises y 64×64 píxeles.")

encoder_path = st.text_input("Checkpoint del encoder", "results/cae_olivetti_z32_seed42/best_model.pt")
classifier_path = st.text_input("Checkpoint del clasificador", "results/final/cae_z32_cnn1d_s42/model.pt")
normalization_path = st.text_input("Archivo de códigos (opcional si está en el checkpoint)", "")
uploaded = st.file_uploader("Carga una fotografía", type=["png", "jpg", "jpeg", "bmp"])
real_identity = st.selectbox("Identidad real (opcional)", ["No indicada"] + list(range(40)))

if uploaded:
    image = Image.open(uploaded)
    gray = ImageOps.fit(image.convert("L"), (64, 64), method=Image.Resampling.LANCZOS)
    pixels = np.asarray(gray, dtype=np.float32) / 255.0
    st.image(gray, caption="Entrada procesada", width=220)
    if st.button("Reconstruir y predecir"):
        ep, cp = Path(encoder_path), Path(classifier_path)
        if not ep.exists() or not cp.exists():
            st.error("No se encuentra uno de los checkpoints indicados.")
            st.stop()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        enc = torch.load(ep, map_location=device, weights_only=True)
        kind, dim = enc.get("model_type", "cae"), int(enc["latent_dim"])
        encoder = FaceConvVAE(dim) if kind == "cvae" else FaceConvAutoencoder(dim)
        encoder.load_state_dict(enc["model_state_dict"])
        encoder.to(device).eval()
        sample = torch.from_numpy(pixels[None, None]).to(device)
        with torch.no_grad():
            if kind == "cvae":
                code = encoder.encode(sample)
                reconstruction = encoder.decode(code)
            else:
                code = encoder.encode(sample)
                reconstruction = encoder.decode(code)
        cp_data = torch.load(cp, map_location=device, weights_only=True)
        config = cp_data.get("model_config", {})
        architecture = cp_data.get("architecture", "cnn1d")
        classifier = build_face_classifier(
            architecture, dim, int(cp_data["num_classes"]),
            width=int(config.get("width", 16)),
            dropout=float(config.get("dropout", 0.2)),
            kernel_size=int(config.get("kernel_size", 3)),
        )
        classifier.load_state_dict(cp_data["model_state_dict"])
        classifier.to(device).eval()
        if "normalization_mean" in cp_data and "normalization_scale" in cp_data:
            mean = np.asarray(cp_data["normalization_mean"], dtype=np.float32)
            scale = np.asarray(cp_data["normalization_scale"], dtype=np.float32)
        elif normalization_path:
            if not Path(normalization_path).exists():
                st.error("No se encuentra el archivo de estadísticas ajustadas en TRAIN.")
                st.stop()
            with np.load(normalization_path, allow_pickle=False) as codes:
                mean, scale = codes["mean"], codes["scale"]
        else:
            st.error("Indica las estadísticas TRAIN usadas al entrenar el clasificador.")
            st.stop()
        normalized = (code.cpu().numpy() - mean) / scale
        with torch.no_grad():
            logits = classifier(torch.from_numpy(normalized).float().unsqueeze(1).to(device))
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted = int(probabilities.argmax().item())
        left, right = st.columns(2)
        with left:
            st.image(reconstruction[0, 0].cpu().numpy(), clamp=True,
                     caption="Reconstrucción del encoder", width=260)
        with right:
            st.metric("Identidad predicha (índice Olivetti)", predicted)
            st.metric("Confianza", f"{probabilities[predicted].item():.1%}")
            if real_identity != "No indicada":
                st.metric("Identidad real", real_identity)
                st.write("Coincide" if predicted == real_identity else "No coincide")
            st.caption("La confianza es la probabilidad softmax del clasificador; la demo no identifica personas fuera de las 40 clases de entrenamiento.")
