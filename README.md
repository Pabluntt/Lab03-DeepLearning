# Laboratorio 3 — Codificación y reconocimiento de rostros

Implementación mínima formal del Lab 3 (Deep Learning, UCN) basada en el código base `DL_Lab03_CAE_PyTorch.py`.

## Qué incluye

- **Bases**: Olivetti (sklearn) y LFW (subconjunto construido con `sklearn.datasets.fetch_lfw_people`, `min_faces_per_person=70`, `color=False`, `resize=0.5`, luego reescalado a 64x64 gris en `[0,1]`). No existía subconjunto LFW previo; se documenta esta construcción.
- **Particiones**: estratificadas 60/15/25 (train/val/test) con semilla 42, guardadas en `results/splits_*.npz`.
- **Codificadores**: CAE, CVAE (código = μ) y CAAE (regularización adversarial latente), con `z` de 32 y 64.
- **Clasificadores**: CNN 1D propia (`LatentCNN1D`) y FCN-1D de `tsai` (`tsai.models.FCN.FCN`), sobre `z` con forma `[B,1,d]`.
- **Búsqueda**: Optuna (TPE, `seed=42`, `MedianPruner(n_startup_trials=3, n_warmup_steps=10, interval_steps=5)`), 10 trials por estudio, SQLite + CSV + checkpoints. La selección usa macro-F1 en validación; TEST no se usa en búsqueda.
- **Evaluación final**: semillas 42/123/2026. Recomendación aplicada: **se reentrena el encoder por semilla y se comparte entre CNN 1D y FCN-1D de esa semilla**. Se reporta media/desvío de macro-F1/accuracy, matriz de confusión y MSE de reconstrucción.
- **Interfaz**: `app.py` (Streamlit) para elegir base/codificador/clasificador y probar una foto.

## Estructura

```
baseline/DL_Lab03_CAE_PyTorch.py   # código base original (referencia, intacto)
rostros.py                         # CLI principal
app.py                             # demo Streamlit
src/data/datasets.py               # carga de datos y splits
src/models/autoencoders.py         # CAE / CVAE / CAAE
src/models/classifiers.py          # CNN1D / FCN(tsai)
src/training/train.py              # entrenamiento
src/training/experiments.py        # preparación de representaciones + Optuna
src/training/evaluate.py           # evaluación final
results/                           # artefactos (ignorado en git)
```

## Entorno

Se creó un entorno dedicado `.venv313` (Python 3.13, con paquetes del sistema visibles) e instaló `optuna` y `tsai`.

```powershell
# activar
.\.venv313\Scripts\Activate.ps1

# si necesitas recrearlo
C:\Python313\python.exe -m venv .venv313 --system-site-packages
.\.venv313\Scripts\python.exe -m pip install optuna tsai
```

Dependencias principales: torch, scikit-learn, numpy, matplotlib, optuna, tsai, streamlit, pillow.

> Nota: en esta máquina `tsai/fastdownload` requirió un shim `fcntl.py` dentro del venv en Windows. Si la importación de `tsai.models.FCN` falla por `fcntl`, crear un shim similar en el site-packages del venv.

## Uso

```powershell
# 1) preparar particiones
.\.venv313\Scripts\python.exe rostros.py prepare-data --dataset olivetti
.\.venv313\Scripts\python.exe rostros.py prepare-data --dataset lfw

# 2) smoke test rápido (NO corrida completa)
.\.venv313\Scripts\python.exe rostros.py smoke --encoder cae --latent-dim 32 --arch cnn1d --ae-epochs 2 --clf-epochs 2

# 3) búsqueda de UN estudio (10 trials por defecto)
.\.venv313\Scripts\python.exe rostros.py search --dataset olivetti --encoder cae --latent-dim 32 --arch cnn1d --trials 10

# 4) búsqueda completa (24 estudios = 2 bases x 3 encoders x 2 dims x 2 clfs) — LARGA
.\.venv313\Scripts\python.exe rostros.py search-all --dataset both --trials 10

# 5) evaluación final (requiere best.json de los 12 estudios de la base)
.\.venv313\Scripts\python.exe rostros.py eval-final --dataset olivetti --seeds 42,123,2026

# 6) demo web
.\.venv313\Scripts\python.exe -m streamlit run app.py
```

## Protocolo (resumen)

- 24 estudios Optuna (2 bases × 3 codificadores × 2 dimensiones × 2 clasificadores), 10 trials c/u.
- Espacio CNN1D: canales {16,32}, kernel 3, dropout [0.1,0.5], lr [1e-4,3e-3] log, wd [1e-6,1e-3] log, batch {16,32}.
- Espacio FCN: arquitectura fija de `tsai`; se buscan dropout/lr/wd/batch (y se registra canal base).
- CVAE: `beta_kl=0.1` (registrado; ajustar si KL domina). CAAE: `adv_weight=0.01` (registrado).
- Selección por macro-F1 de validación. TEST solo en evaluación final.
- Presupuesto base: 30 épocas autoencoder (con parada temprana por VAL, paciencia 10) y 50 épocas clasificador (paciencia 10). Ajustar por costo en CPU.

## Decisiones

- LFW se construye con `fetch_lfw_people` de sklearn porque no había subconjunto previo del lab anterior.
- Se reentrena el encoder por semilla en la evaluación final y se comparte entre CNN1D y FCN1D (recomendación del enunciado).
