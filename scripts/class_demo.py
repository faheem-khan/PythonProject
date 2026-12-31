"""Walk through the whole project in about two minutes, for a live demo on a laptop.

Every step runs for real. Only the training is cut to a few epochs; the final predictions use
the saved, fully trained networks. Nothing in data/ or results/ is changed.

Usage: python scripts/class_demo.py                 wait for Enter between the steps, open a plot
       python scripts/class_demo.py --no-pause      run straight through and only save the plot
       python scripts/class_demo.py --epochs 1      an even shorter training
"""
import argparse
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airfoil.config import ALPHAS, DATA, FIGURES, RE_TEST  # noqa: E402
from airfoil.data import Scaler, load_data, load_naca0012, split_rows  # noqa: E402
from airfoil.metrics import scores  # noqa: E402
from airfoil.models import build_model, count_weights  # noqa: E402
from airfoil.runs import Run, load_run  # noqa: E402
from airfoil.train import predict, predict_noisy, train  # noqa: E402

NETS = (("mlp", "MLP", "#257de0"), ("cnn", "1D-CNN", "#f47230"))


def naca_case():
    """NACA 0012 shape, the 21 flow rows and XFOIL's answers."""
    table = np.loadtxt(DATA / "naca0012_xfoil_Re500000.csv", delimiter=",", skiprows=1)
    flow = np.column_stack([ALPHAS, np.full(len(ALPHAS), RE_TEST)]).astype(float)
    return load_naca0012(), flow, table[:, 1:3]


def step_data():
    data = load_data(include_synthetic=True)
    print(f"{len(data.names):,} airfoils and {len(data):,} samples (NACA 0012 is removed).")
    row = int(np.flatnonzero((data.names[data.airfoil] == "naca4412") & (data.flow[:, 0] == 4)
                             & (data.flow[:, 1] == RE_TEST))[0])
    print(f"Sample {row}: {data.names[data.airfoil[row]]}, outline {data.shapes[data.airfoil[row]].shape}, "
          f"angle {data.flow[row, 0]:.0f}, Re {data.flow[row, 1]:,.0f}")
    print(f"XFOIL's answer: C_L {data.targets[row, 0]:.4f}, C_D {data.targets[row, 1]:.5f}")
    return data


def step_xfoil():
    if not (os.environ.get("XFOIL_EXE") or shutil.which("xfoil")):
        print("XFOIL is not installed here, so this step is skipped. The stored answers are used.")
        print("To include it, set XFOIL_EXE to the full path of xfoil.exe.")
        return
    from solve_labels import sweep
    shape, _, true = naca_case()
    for angle in (0, 5, 10):
        stored = true[ALPHAS.index(angle)]
        now = sweep(shape, RE_TEST, [angle]).get(angle)
        now = "gave no answer" if now is None else f"now ({now[0]:.4f}, {now[1]:.5f})"
        print(f"angle {angle:2d}: XFOIL {now}, stored ({stored[0]:.4f}, {stored[1]:.5f})")


def step_split(data):
    parts = split_rows(data, "airfoil", 0)
    for name, rows in zip(("training", "validation", "test"), parts):
        print(f"{name:10s} {len(rows):7,} samples from {len(np.unique(data.airfoil[rows])):5,} airfoils")
    shared = np.intersect1d(data.airfoil[parts[0]], data.airfoil[parts[2]])
    print(f"Airfoils in both training and test: {len(shared)}")
    scaler = Scaler(data, parts[0], "feature")
    print(f"Smallest spread of an x coordinate: {scaler.shape_std[:, 0].min():.1e} chords (why noise hurts)")
    return parts


def step_train(data, parts, epochs):
    for net, label, _ in NETS:
        print(f"{label}: {count_weights(build_model(net)):,} weights")
        train(data, parts[0], parts[1], net, "feature", 0, max_epochs=epochs,
              report=lambda e, a, b: print(f"  epoch {e}: training loss {a:.4f}, validation loss {b:.4f}", flush=True))
    print("The saved networks were trained the same way, until the validation loss stopped improving.")


def step_predict(show):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    shape, flow, true = naca_case()
    noisy = shape + np.random.default_rng(0).normal(0, 0.001, shape.shape)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True, constrained_layout=True)
    for ax, points, title in zip(axes, (shape, noisy), ("Clean outline", "Outline with noise of 0.001 chords")):
        print(title)
        ax.plot(flow[:, 0], true[:, 1], "o", mfc="white", mec="#191919", label="XFOIL")
        for net, label, colour in NETS:
            model, scaler, _ = load_run(Run(net, "feature", True, "airfoil", 0))
            pred = predict(model, scaler, np.repeat(points[None], len(flow), axis=0), flow)
            s = scores(true, pred)
            print(f"  {label:6s} C_L RMSE {s['CL']['RMSE']:.4f}, C_D RMSE {s['CD']['RMSE']:.5f}, C_D R2 {s['CD']['R2']:.3f}")
            ax.plot(flow[:, 0], pred[:, 1], color=colour, label=label)
        ax.set(title=title, xlabel="angle of attack (degrees)", ylabel="$C_D$")
        ax.legend(frameon=False)
    print("The noisy plot is one random draw. Typical C_D RMSE (median of 200 draws):")
    for net, label, _ in NETS:
        model, scaler, _ = load_run(Run(net, "feature", True, "airfoil", 0))
        draws = predict_noisy(model, scaler, np.repeat(shape[None], len(flow), axis=0), flow, 0.001, 200, np.random.default_rng(0))
        print(f"  {label:6s} {np.median([scores(true, d)['CD']['RMSE'] for d in draws]):.5f}")
    target = FIGURES / "class_demo.png"
    fig.savefig(target, dpi=150)
    print("Plot saved to", target)
    if show:
        print("Close the plot window to finish.")
        plt.show()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--no-pause", action="store_true")
    args = ap.parse_args()

    def title(text):
        print(f"\n=== {text} ===", flush=True)

    def pause():
        if not args.no_pause:
            input("Press Enter for the next step ")

    torch.set_num_threads(1)      # these networks are small; one thread is fastest
    start = time.time()
    title("1. Load the data")
    everything = step_data()
    pause()
    title("2. Ask XFOIL again")
    step_xfoil()
    pause()
    title("3. Split by airfoil and scale")
    split = step_split(everything)
    pause()
    title(f"4. Train both networks for {args.epochs} epochs")
    step_train(everything, split, args.epochs)
    pause()
    title("5. Predict NACA 0012 with the saved networks")
    step_predict(show=not args.no_pause)
    print(f"\nFinished in {time.time() - start:.0f} s")
