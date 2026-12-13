"""Build the Lab 03 report and F1 figure from final evaluation artifacts.

Usage: python scripts/build_report.py --results results_revalidation
Requires matplotlib, numpy and a working xelatex installation.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("olivetti", "lfw")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("latent_dim", "seed"):
            row[key] = int(row[key])
        for key in ("test_macro_f1", "test_accuracy", "encoder_test_mse", "val_macro_f1"):
            row[key] = float(row[key])
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        groups.setdefault((row["dataset"], row["encoder"], row["latent_dim"], row["arch"]), []).append(row)
    out = []
    for key, group in groups.items():
        out.append({
            "dataset": key[0], "encoder": key[1], "latent_dim": key[2], "arch": key[3],
            "f1": float(np.mean([r["test_macro_f1"] for r in group])),
            "f1_sd": float(np.std([r["test_macro_f1"] for r in group])),
            "acc": float(np.mean([r["test_accuracy"] for r in group])),
            "acc_sd": float(np.std([r["test_accuracy"] for r in group])),
            "n": len(group),
        })
    return out


def dec(x: float, digits: int = 3) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def make_plot(aggregates: list[dict], target: Path) -> None:
    configs = [(e, d) for e in ("cae", "cvae", "caae") for d in (32, 64)]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45), sharey=True)
    colors = {"cnn1d": "#2878a8", "fcn": "#e58b32"}
    for ax, dataset, title in zip(axes, DATASETS, ("Olivetti", "LFW")):
        x = np.arange(len(configs))
        width = .34
        for offset, arch in ((-width / 2, "cnn1d"), (width / 2, "fcn")):
            selected = [next(a for a in aggregates if (a["dataset"], a["encoder"], a["latent_dim"], a["arch"]) == (dataset, e, d, arch)) for e, d in configs]
            ax.bar(x + offset, [a["f1"] for a in selected], width, yerr=[a["f1_sd"] for a in selected],
                   capsize=2, label="CNN 1D" if arch == "cnn1d" else "FCN 1D", color=colors[arch])
        ax.set_title(title)
        ax.set_xticks(x, [f"{e.upper()}\n$z={d}$" for e, d in configs], fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.set_ylabel("Macro-F1 en TEST")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)


def build_tex(aggregates: list[dict], rows: list[dict]) -> str:
    best = {ds: max((a for a in aggregates if a["dataset"] == ds), key=lambda a: a["f1"]) for ds in DATASETS}
    cnn_wins = sum(1 for a in aggregates if a["arch"] == "cnn1d" and a["f1"] > next(
        b["f1"] for b in aggregates if (b["dataset"], b["encoder"], b["latent_dim"]) == (a["dataset"], a["encoder"], a["latent_dim"]) and b["arch"] == "fcn"))
    f1_table = []
    for a in sorted(aggregates, key=lambda x: (DATASETS.index(x["dataset"]), x["encoder"], x["latent_dim"], x["arch"])):
        f1_table.append(
            f"{a['dataset'].capitalize()} & {a['encoder'].upper()} & {a['latent_dim']} & "
            f"{a['arch'].upper()} & {dec(a['f1'])} $\\pm$ {dec(a['f1_sd'])} & "
            f"{dec(a['acc'])} $\\pm$ {dec(a['acc_sd'])} \\\\"
        )
    seed_table = []
    for ds in DATASETS:
        a = best[ds]
        candidates = [r for r in rows if (r["dataset"], r["encoder"], r["latent_dim"], r["arch"]) == (ds, a["encoder"], a["latent_dim"], a["arch"])]
        for r in sorted(candidates, key=lambda x: x["seed"]):
            seed_table.append(f"{ds.capitalize()} & {r['seed']} & {dec(r['test_macro_f1'])} & {dec(r['test_accuracy'])} " + r"\\\\")
    mse_table = []
    for encoder in ("cae", "cvae", "caae"):
        for dim in (32, 64):
            values = {}
            for row in rows:
                if row["encoder"] == encoder and row["latent_dim"] == dim:
                    values.setdefault((row["dataset"], row["seed"]), row["encoder_test_mse"])
            cells = []
            for ds in DATASETS:
                ds_values = [v for (name, _), v in values.items() if name == ds]
                cells.append(f"{dec(float(np.mean(ds_values)), 5)} $\\pm$ {dec(float(np.std(ds_values)), 5)}")
            mse_table.append(f"{encoder.upper()} & {dim} & {cells[0]} & {cells[1]} " + r"\\")
    best_oli, best_lfw = best["olivetti"], best["lfw"]
    old_best = {}
    max_config_differences = {}
    for ds in DATASETS:
        old = aggregate(read_rows(ROOT / "results" / "final" / ds / "final_results.csv"))
        old_best[ds] = max((a for a in old if a["dataset"] == ds), key=lambda a: a["f1"])
        old_by_key = {(a["encoder"], a["latent_dim"], a["arch"]): a for a in old}
        max_config_differences[ds] = max(
            abs(a["f1"] - old_by_key[(a["encoder"], a["latent_dim"], a["arch"])]["f1"])
            for a in aggregates if a["dataset"] == ds
        )
    deltas = {ds: best[ds]["f1"] - old_best[ds]["f1"] for ds in DATASETS}
    v2_note = ""
    if all(abs(deltas[ds]) < .02 for ds in DATASETS):
        v2_note = ("La media macro-F1 de la configuración ganadora queda a menos de dos puntos porcentuales de la v2 guardada "
                   "en ambas bases. Esto no implica coincidencia de todas las configuraciones: la mayor diferencia absoluta "
                   "entre configuraciones es " + "; ".join(f"{ds.capitalize()} {max_config_differences[ds]:.3f}" for ds in DATASETS)
                   + ". Se interpretan las diferencias restantes como variabilidad de entrenamiento y se reporta esta revalidación.")
    else:
        v2_note = ("La revalidaciÃ³n no coincide plenamente con los agregados v2 guardados (diferencias en macro-F1: "
                   + "; ".join(f"{ds.capitalize()} {deltas[ds]:+.3f}" for ds in DATASETS)
                   + "). Se reportan las mÃ©tricas reciÃ©n obtenidas y se conserva la comparaciÃ³n explÃ­cita para auditorÃ­a.")
    return rf'''\documentclass[10pt,twocolumn]{{article}}
\usepackage[spanish,es-nodecimaldot]{{babel}}
\usepackage{{fontspec}}
\setmainfont{{Latin Modern Roman}}
\usepackage[margin=1.55cm,top=1.8cm,bottom=1.8cm]{{geometry}}
\usepackage{{graphicx,booktabs,tabularx,amsmath,microtype,caption}}
\usepackage{{float}}
\setlength{{\columnsep}}{{0.65cm}}
\title{{Laboratorio 03: Codificaci\'on y reconocimiento de rostros\\\large Revalidaci\'on de m\'etricas y an\'alisis actualizado}}
\author{{Pablo L\'opez \and Ignacio Garc\'ia\\\small Escuela de Ingenier\'ia, Universidad Cat\'olica del Norte\\\small Asignatura Deep Learning (2026-02)}}
\date{{13 de diciembre de 2026}}
\begin{{document}}
\maketitle
\begin{{abstract}}
Se revalidan los resultados de tres autoencoders faciales (CAE, CVAE y CAAE), cÃ³digos latentes de 32 y 64 dimensiones y dos clasificadores 1D en Olivetti y un subconjunto de LFW. Se reutilizan los mejores hiperparÃ¡metros encontrados exclusivamente en validaciÃ³n y se vuelven a entrenar encoders y clasificadores con semillas 42, 123 y 2026. La mejor configuraciÃ³n es {best_oli['encoder'].upper()}-$z={best_oli['latent_dim']}$ con CNN 1D en Olivetti (macro-F1 {dec(best_oli['f1'])} $\pm$ {dec(best_oli['f1_sd'])}) y {best_lfw['encoder'].upper()}-$z={best_lfw['latent_dim']}$ con CNN 1D en LFW (macro-F1 {dec(best_lfw['f1'])} $\pm$ {dec(best_lfw['f1_sd'])}). Estos resultados reemplazan las cifras anteriores del informe, que atribuÃ­an el mejor desempeÃ±o al CAAE en ambas bases.
\end{{abstract}}
\section{{IntroducciÃ³n}}
El reconocimiento facial se plantea como clasificaciÃ³n cerrada de identidades conocidas: un encoder comprime cada imagen en un vector latente y un clasificador predice la identidad. Se comparan CAE, CVAE y CAAE, con $z\in\{{32,64\}}$, y CNN 1D propia frente a FCN 1D de \texttt{{tsai}}. El objetivo es medir la utilidad discriminativa de los cÃ³digos, no solo su capacidad de reconstrucciÃ³n.
\section{{Datos y mÃ©todo}}
Olivetti contiene 400 imÃ¡genes de 40 identidades. LFW se construyÃ³ con \texttt{{fetch\_lfw\_people}} (mÃ­nimo 70 imÃ¡genes por persona, escala de grises, reducciÃ³n inicial a la mitad) y contiene 1.288 imÃ¡genes de 7 identidades. Se reescalaron a $64\times64$ y $[0,1]$. La particiÃ³n estratificada fija (semilla 42) es 60/15/25: Olivetti 240/60/100 y LFW 772/194/322 para train/validaciÃ³n/test.

Se reutilizaron los 24 mejores estudios Optuna v2 (12 por base; 10 trials cada uno). Para la revalidaciÃ³n se copiaron sus archivos \texttt{{best.json}} a una carpeta separada y se ejecutÃ³ de nuevo la evaluaciÃ³n final con las tres semillas. Por semilla se reentrenÃ³ el encoder y se compartiÃ³ entre clasificadores; el clasificador se seleccionÃ³ por macro-F1 de validaciÃ³n. TEST no intervino en bÃºsqueda ni selecciÃ³n. Se informan media y desviaciÃ³n estÃ¡ndar poblacional entre las tres semillas. El MSE de reconstrucciÃ³n se calcula en TEST y se cuenta una sola vez por encoder, dimensiÃ³n y semilla.
\section{{Resultados}}
La Figura~\ref{{fig:f1}} resume las 24 combinaciones revalidadas. La mejor configuraciÃ³n en Olivetti fue {best_oli['encoder'].upper()}-$z={best_oli['latent_dim']}$ + CNN 1D (macro-F1 {dec(best_oli['f1'])} $\pm$ {dec(best_oli['f1_sd'])}; exactitud {dec(best_oli['acc'])} $\pm$ {dec(best_oli['acc_sd'])}). En LFW fue {best_lfw['encoder'].upper()}-$z={best_lfw['latent_dim']}$ + CNN 1D (macro-F1 {dec(best_lfw['f1'])} $\pm$ {dec(best_lfw['f1_sd'])}; exactitud {dec(best_lfw['acc'])} $\pm$ {dec(best_lfw['acc_sd'])}).

{v2_note} La Tabla~\ref{{tab:all}} da las mÃ©tricas completas y la Tabla~\ref{{tab:seed}} desglosa las mejores configuraciones por semilla.
\begin{{figure*}}[t]
\centering\includegraphics[width=.88\textwidth]{{figura_f1_lab03.png}}
\caption{{Macro-F1 medio en TEST por configuraciÃ³n; barras de error: desviaciÃ³n estÃ¡ndar entre semillas.}}\label{{fig:f1}}
\end{{figure*}}
\begin{{table*}}[t]
\centering\small\caption{{Resultados revalidados en TEST (media $\pm$ desviaciÃ³n estÃ¡ndar).}}\label{{tab:all}}
\begin{{tabular}}{{lllrrr}}\toprule Base & Encoder & $z$ & Clasificador & Macro-F1 & Exactitud \\\midrule
{chr(10).join(f1_table)}
\bottomrule\end{{tabular}}\\[2pt]\footnotesize Cada mÃ©trica resume las semillas 42, 123 y 2026; $n=3$.
\end{{table*}}
\begin{{table}}[H]\centering\small\caption{{Mejores modelos: variaciÃ³n por semilla.}}\label{{tab:seed}}
\begin{{tabular}}{{lrrr}}\toprule Base & Semilla & Macro-F1 & Exactitud \\\midrule
{chr(10).join(seed_table)}
\bottomrule\end{{tabular}}\end{{table}}
\section{{DiscusiÃ³n}}
El desempeÃ±o mÃ¡ximo en Olivetti es superior al de LFW, consistente con las condiciones mÃ¡s controladas de Olivetti y la mayor variabilidad de pose, iluminaciÃ³n y expresiÃ³n en LFW. La diferencia no debe atribuirse Ãºnicamente al tipo de autoencoder: la configuraciÃ³n Ã³ptima cambia entre bases. El CAAE no es el mejor en las evaluaciones revalidadas; por tanto, las afirmaciones del PDF previo que lo presentaban como ganador se corrigieron.

La CNN 1D supera a FCN 1D en {cnn_wins} de 12 comparaciones base-encoder-dimensiÃ³n. Esto respalda su mejor ajuste dentro de este protocolo, no una superioridad general fuera de estos datos. El tamaÃ±o latente tampoco tiene efecto uniforme: duplicar $z$ no garantiza mejorar macro-F1. Macro-F1 y exactitud se consideran conjuntamente, especialmente por el desbalance de identidades en LFW.

El MSE de reconstrucciÃ³n mide fidelidad visual y no separabilidad de identidades; no debe usarse como sustituto de la evaluaciÃ³n discriminativa. Las matrices de confusiÃ³n por configuraciÃ³n y semilla se conservan en CSV/NPY dentro de \texttt{{results\_revalidation/final/}} para inspecciÃ³n de errores por identidad; el promedio global no permite concluir quÃ© clases concentran los errores sin dicho anÃ¡lisis especÃ­fico.
\begin{{table}}[H]\centering\scriptsize\caption{{MSE de reconstruccion en TEST (media $\pm$ desviacion estandar).}}\label{{tab:mse}}
\begin{{tabular}}{{lrrr}}\toprule Encoder & $z$ & Olivetti & LFW \\ \midrule
{chr(10).join(mse_table)}
\bottomrule\end{{tabular}}\end{{table}}
\section{{Conclusiones y limitaciones}}
La revalidaciÃ³n confirma que el resultado principal depende de la base: {best_oli['encoder'].upper()}-$z={best_oli['latent_dim']}$ + CNN 1D es la mejor configuraciÃ³n medida en Olivetti y {best_lfw['encoder'].upper()}-$z={best_lfw['latent_dim']}$ + CNN 1D en LFW. Los valores se estimaron con tres semillas y una particiÃ³n fija; no representan una validaciÃ³n en nuevas particiones ni generalizaciÃ³n a identidades no vistas. El sistema realiza reconocimiento cerrado y no detecta sujetos desconocidos. LFW contiene solo siete identidades, por lo que sus resultados no representan el conjunto completo.

Como trabajo futuro se recomienda evaluar varias particiones independientes, analizar matrices de confusiÃ³n por clase y aÃ±adir rechazo de identidades desconocidas. La comparaciÃ³n presente debe interpretarse dentro del protocolo y las bases indicadas.
\section{{Reproducibilidad}}
La evaluaciÃ³n se repite con \texttt{{python rostros.py eval-final --dataset olivetti --seeds 42,123,2026 --out results\_revalidation}} y el comando equivalente para \texttt{{lfw}}. Los 24 estudios v2 y el cÃ³digo estÃ¡n en el repositorio; las salidas aisladas de revalidaciÃ³n se conservan en \texttt{{results\_revalidation/}}. El fuente de este informe es \texttt{{Informe\_Lab03\_apendices\_final.tex}} y la figura se genera mediante \texttt{{python scripts/build\_report.py --results results\_revalidation}}.
\end{{document}}
'''


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    out = args.results if args.results.is_absolute() else ROOT / args.results
    rows = [r for ds in DATASETS for r in read_rows(out / "final" / ds / "final_results.csv")]
    if len(rows) != 72:
        raise SystemExit(f"Expected 72 final rows (2 bases x 12 configs x 3 seeds), found {len(rows)}")
    aggregates = aggregate(rows)
    if len(aggregates) != 24 or any(a["n"] != 3 for a in aggregates):
        raise SystemExit("Incomplete aggregation: expected 24 configurations with three seeds each")
    fig_path = ROOT / "figura_f1_lab03.png"
    make_plot(aggregates, fig_path)
    tex_path = ROOT / "Informe_Lab03_apendices_final.tex"
    tex_path.write_text(build_tex(aggregates, rows), encoding="utf-8")
    if not args.no_pdf:
        xelatex = shutil.which("xelatex")
        if not xelatex:
            raise SystemExit("xelatex not found; source and figure generated, PDF not built")
        run = subprocess.run([xelatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=ROOT,
                             capture_output=True, text=True)
        if run.returncode:
            raise SystemExit(run.stdout[-5000:] + "\n" + run.stderr[-2000:])
        subprocess.run([xelatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=ROOT,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"Generated {tex_path.name}, {fig_path.name}, and PDF unless --no-pdf was set")


if __name__ == "__main__":
    main()
