"""Generate the Lab 03 result figure without changing the hand-written report."""
from __future__ import annotations

import argparse
import csv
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
        for key in ("test_macro_f1", "test_accuracy"):
            row[key] = float(row[key])
    return rows


def aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        key = (row["dataset"], row["encoder"], row["latent_dim"], row["arch"])
        groups.setdefault(key, []).append(row)
    return [{
        "dataset": key[0], "encoder": key[1], "latent_dim": key[2], "arch": key[3],
        "f1": float(np.mean([r["test_macro_f1"] for r in group])),
        "f1_sd": float(np.std([r["test_macro_f1"] for r in group])),
        "n": len(group),
    } for key, group in groups.items()]


def make_plot(aggregates: list[dict], target: Path) -> None:
    configs = [(encoder, dim) for encoder in ("cae", "cvae", "caae") for dim in (32, 64)]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.45), sharey=True)
    colors = {"cnn1d": "#2878a8", "fcn": "#e58b32"}
    for ax, dataset, title in zip(axes, DATASETS, ("Olivetti", "LFW")):
        x, width = np.arange(len(configs)), .34
        for offset, arch in ((-width / 2, "cnn1d"), (width / 2, "fcn")):
            selected = [next(a for a in aggregates if
                             (a["dataset"], a["encoder"], a["latent_dim"], a["arch"]) ==
                             (dataset, encoder, dim, arch)) for encoder, dim in configs]
            ax.bar(x + offset, [a["f1"] for a in selected], width,
                   yerr=[a["f1_sd"] for a in selected], capsize=2,
                   label="CNN 1D" if arch == "cnn1d" else "FCN 1D", color=colors[arch])
        ax.set_title(title)
        ax.set_xticks(x, [f"{encoder.upper()}\n$z={dim}$" for encoder, dim in configs], fontsize=8)
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        ax.set_ylabel("Macro-F1 en TEST")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate figures from saved final evaluation CSVs.")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    results = args.results if args.results.is_absolute() else ROOT / args.results
    rows = [r for dataset in DATASETS for r in read_rows(results / "final" / dataset / "final_results.csv")]
    if len(rows) != 72:
        raise SystemExit(f"Expected 72 final rows (2 datasets x 12 configs x 3 seeds), found {len(rows)}")
    aggregates = aggregate(rows)
    if len(aggregates) != 24 or any(item["n"] != 3 for item in aggregates):
        raise SystemExit("Incomplete aggregation: expected 24 configurations with three seeds each")
    make_plot(aggregates, ROOT / "figura_f1_lab03.png")
    print("Generated figura_f1_lab03.png; the LaTeX report and PDF were not changed")


if __name__ == "__main__":
    main()
