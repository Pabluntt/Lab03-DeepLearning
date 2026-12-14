# Laboratorio 3 — Codificación y reconocimiento de rostros

Proyecto modular del Lab 3 (Deep Learning, UCN) para codificación y reconocimiento facial.

## Qué incluye

El **entregable principal es este proyecto modular con interfaz web**. No requiere incluir el notebook didáctico ni el código base monolítico.

- **Bases**: Olivetti (sklearn) y LFW (subconjunto construido con `sklearn.datasets.fetch_lfw_people`, `min_faces_per_person=70`, `color=False`, `resize=0.5`, luego reescalado a 64x64 gris en `[0,1]`). No existía subconjunto LFW previo; se documenta esta construcción.
- **Particiones**: estratificadas 60/15/25 (train/val/test) con semilla 42, guardadas en `results_retrain_full/splits_*.npz`.
- **Codificadores**: CAE, CVAE (código = μ) y CAAE (regularización adversarial latente), con `z` de 32 y 64.
- **Clasificadores**: CNN 1D propia (`LatentCNN1D`) y FCN-1D de `tsai` (`tsai.models.FCN.FCN`), sobre `z` con forma `[B,1,d]`.
- **Búsqueda**: Optuna (TPE, `seed=42`, `MedianPruner(n_startup_trials=3, n_warmup_steps=10, interval_steps=5)`), 10 trials por estudio, SQLite + CSV + checkpoints. La selección usa macro-F1 en validación; TEST no se usa en búsqueda.
- **Evaluación final**: semillas 42/123/2026. Recomendación aplicada: **se reentrena el encoder por semilla y se comparte entre CNN 1D y FCN-1D de esa semilla**. Se reporta media/desvío de macro-F1/accuracy, matriz de confusión y MSE de reconstrucción.
- **Interfaz**: `app.py` (Streamlit) para elegir base/codificador/clasificador y probar una foto.
- **Entregable**: código modular, dependencias, informe final y resultados/modelos para abrir la demo sin volver a entrenar. La guía PDF del laboratorio se conserva como referencia.

## Estructura

```
rostros.py                         # CLI principal
app.py                             # demo Streamlit
src/data/datasets.py               # carga de datos y splits
src/models/autoencoders.py         # CAE / CVAE / CAAE
src/models/classifiers.py          # CNN1D / FCN(tsai)
src/training/train.py              # entrenamiento
src/training/experiments.py        # preparación de representaciones + Optuna
src/training/evaluate.py           # evaluación final
src/compat/fcntl.py                # compatibilidad de tsai/fastdownload en Windows
results_retrain_full/              # corridas finales, checkpoints y métricas
```

## Entorno

Requiere Python 3.10 o posterior. En la primera ejecución, scikit-learn puede descargar Olivetti o LFW; se necesita Internet para esa descarga. Los resultados y checkpoints versionados permiten abrir la interfaz sin reentrenar modelos.

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

En Windows, el proyecto incluye una compatibilidad mínima para que `tsai` pueda importar la FCN aunque el sistema no tenga el módulo POSIX `fcntl`.

## Uso

```bash
# 1) preparar particiones
python rostros.py prepare-data --dataset olivetti
python rostros.py prepare-data --dataset lfw

# 2) smoke test rápido (NO corrida completa; usa otra carpeta)
python rostros.py smoke --encoder cae --latent-dim 32 --arch cnn1d --ae-epochs 2 --clf-epochs 2

# 3) búsqueda de UN estudio (10 trials por defecto)
python rostros.py search --dataset olivetti --encoder cae --latent-dim 32 --arch cnn1d --trials 10

# 4) búsqueda completa (24 estudios = 2 bases x 3 encoders x 2 dims x 2 clfs) — LARGA
python rostros.py search-all --dataset both --trials 10

# 5) evaluación final (requiere best.json de los 12 estudios de la base)
python rostros.py eval-final --dataset olivetti --seeds 42,123,2026

# 6) demo web (con los resultados versionados no hace falta entrenar)
python -m streamlit run app.py
```

En PowerShell se puede ejecutar directamente con `python -m streamlit run app.py` desde la carpeta del proyecto. La aplicación fija de antemano el checkpoint de semilla 42 y muestra los promedios de TEST de las tres semillas; no selecciona modelos usando TEST.

## Protocolo (resumen)

- 24 estudios Optuna (2 bases × 3 codificadores × 2 dimensiones × 2 clasificadores), 10 trials c/u.
- Espacio CNN1D: canales {16,32}, kernel {3,5}, dropout {0.0,0.2,0.4}, lr [1e-4,3e-3] log, wd [1e-6,1e-3] log, batch {16,32}.
- Espacio FCN: arquitectura fija de `tsai` (kernels 7,5,3 y dropout 0); se buscan canales base {16,32}, lr, wd y batch.
- CVAE: `beta_kl=0.1` (registrado; ajustar si KL domina). CAAE: `adv_weight=0.01` (registrado).
- Selección por macro-F1 de validación. TEST solo en evaluación final.
- Presupuesto base: 30 épocas autoencoder (con parada temprana por VAL, paciencia 10) y 50 épocas clasificador (paciencia 10). Ajustar por costo en CPU.

## Decisiones

- LFW se construye con `fetch_lfw_people` de sklearn porque no había subconjunto previo del lab anterior.
- Se reentrena el encoder por semilla en la evaluación final y se comparte entre CNN1D y FCN1D (recomendación del enunciado).
- La demo fija el checkpoint de semilla 42; no escoge el checkpoint según el resultado TEST. Muestra las métricas TEST agregadas de las tres semillas.
- La búsqueda y evaluación completas incluidas (24 estudios × 10 trials; tres semillas) están en `results_retrain_full/`. La app usa esos checkpoints y agregados.

## Informe

El informe final se entrega como `Informe_Lab03_entrega_v11.pdf`, acompañado por `Informe_Lab03_apendices_final.tex`. La figura comparativa puede regenerarse desde las métricas con:

```bash
python scripts/build_figures.py --results results_retrain_full
```

Este comando solo genera la figura; el informe se edita y compila manualmente en LaTeX. Los resultados finales y archivos de búsqueda usados para el informe se conservan en `results_retrain_full/`.

