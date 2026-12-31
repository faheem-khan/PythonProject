"""Compare the first full run with its repeat on a second computer, and write the paper's table of it.

Usage: python scripts/make_repeat_table.py

results/results.json holds the first run and results/repeat_laptop.csv the drag scores of the repeat
(same data, code and seeds; Windows laptop, Python 3.12.3, torch 2.16.0 without GPU support, numpy 2.5.5).
results/new_labels_laptop.csv holds a third training on the laptop: XFOIL solved the real airfoils
again there, and the generated airfoils kept their first labels. It is printed below the table.
"""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import RESULTS, ROOT  # noqa: E402

MEASURES = {"median": ("Median $C_D$ error per airfoil", lambda r: r["median_airfoil_rmse"]["CD"]),
            "rmse_without": ("$C_D$ RMSE without \\texttt{sc1095r8}", lambda r: r["test_without_odd"]["CD"]["RMSE"]),
            "noisy": ("$C_D$ RMSE, noise $\\sigma=10^{-3}$", lambda r: r["noisy"]["0.001"]["test"]["CD"]["RMSE"]),
            "naca_rmse": ("NACA 0012 $C_D$ RMSE, XFOIL", lambda r: r["naca_vs_xfoil"]["CD"]["RMSE"])}
SETUPS = {("real+gan", "feature", 0.0): "Real+GAN, benchmark", ("real", "feature", 0.0): "Real",
          ("real+gan", "channel", 0.0): "Real+GAN, per-channel", ("real+gan", "feature", 0.001): "Real+GAN, noisy training"}


def first_run(setup, get):
    data, scaling, noise = setup
    runs = [r for r in RUNS if r["protocol"] == "airfoil" and r["scaling"] == scaling and r["noise"] == noise
            and r["synthetic"] == (data == "real+gan")]
    return [[get(r) for r in sorted(runs, key=lambda r: r["seed"]) if r["model"] == m] for m in ("mlp", "cnn")]


def read_scores(file):
    scores = defaultdict(lambda: ([], []))
    with open(RESULTS / file, newline="") as f:
        for row in csv.DictReader(f):
            pair = scores[(row["data"], row["scaling"], float(row["training_noise"])), row["measure"]]
            pair[0].append(float(row["mlp"]))
            pair[1].append(float(row["cnn"]))
    return scores


def cells(pair):
    mlp, cnn = np.array(pair)
    return f"{mlp.mean():.5f}", f"{cnn.mean():.5f}", f"{100 * (cnn.mean() / mlp.mean() - 1):+.0f}\\,\\%", f"{(cnn < mlp).sum()} of {len(mlp)}"


if __name__ == "__main__":
    RUNS = json.loads((RESULTS / "results.json").read_text())
    repeat, new_labels = read_scores("repeat_laptop.csv"), read_scores("new_labels_laptop.csv")
    tex = ["\\begin{tabular}{@{}llllllllll@{}}", "\\toprule",
           " & & \\multicolumn{4}{l}{First run} & \\multicolumn{4}{l}{Repeat} \\\\",
           "Setup & Measure & MLP & 1D-CNN & Change & Wins & MLP & 1D-CNN & Change & Wins \\\\"]
    for setup, label in SETUPS.items():
        tex.append("\\midrule")
        for key, (name, get) in MEASURES.items():
            row = [label, name, *cells(first_run(setup, get)), *cells(repeat[setup, key])]
            print(" | ".join(row).replace("\\", ""))
            tex.append(" & ".join(row) + " \\\\")
            label = ""
    (ROOT / "paper").mkdir(exist_ok=True)
    (ROOT / "paper" / "table_repeat.tex").write_text("\n".join([*tex, "\\bottomrule", "\\end{tabular}"]) + "\n")

    print("\nThird training, new labels for real airfoils")
    for setup, label in SETUPS.items():
        for key, (name, _) in MEASURES.items():
            print(" | ".join([label, name, *cells(new_labels[setup, key])]).replace("\\", ""))
