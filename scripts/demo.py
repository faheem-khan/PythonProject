"""Live demo: predict lift and drag of one airfoil with both networks, next to XFOIL.

Usage: python scripts/demo.py                      NACA0012
       python scripts/demo.py --airfoil e387       any airfoil name in the data set
       python scripts/demo.py --noise 0.001        shift the points randomly first
       python scripts/demo.py --airfoil sc1095r8 --seed 3     networks trained on another split
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import ALPHAS, DATA, RE_TEST  # noqa: E402
from airfoil.data import load_data, load_naca0012, split_rows  # noqa: E402
from airfoil.metrics import scores  # noqa: E402
from airfoil.runs import Run, load_run  # noqa: E402
from airfoil.train import predict  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--airfoil", default="naca0012")
    ap.add_argument("--noise", type=float, default=0.0, help="noise standard deviation in chords")
    ap.add_argument("--seed", type=int, default=0, choices=range(5), help="which of the five trained pairs to use")
    args = ap.parse_args()

    if args.airfoil == "naca0012":
        shape = load_naca0012()
        table = np.loadtxt(DATA / "naca0012_xfoil_Re500000.csv", delimiter=",", skiprows=1)
        flow = np.column_stack([ALPHAS, np.full(len(ALPHAS), RE_TEST)]).astype(float)
        true, note = table[:, 1:3], "never used in training"
    else:
        data = load_data(include_synthetic=True)
        if args.airfoil not in data.names:
            sys.exit(f"{args.airfoil} is not in the data. Examples: {', '.join(data.names[:8])}")
        number = int(np.flatnonzero(data.names == args.airfoil)[0])
        rows = np.flatnonzero((data.airfoil == number) & (data.flow[:, 1] == RE_TEST))
        shape, flow, true = data.shapes[number], data.flow[rows], data.targets[rows]
        parts = split_rows(data, "airfoil", args.seed)
        note = next(f"in the {n} set" for n, p in zip(("training", "validation", "test"), parts) if rows[0] in p)

    if args.noise:
        shape = shape + np.random.default_rng(0).normal(0, args.noise, shape.shape)
    pred = {}
    for name in ("mlp", "cnn"):
        model, scaler, _ = load_run(Run(name, "feature", True, "airfoil", args.seed))
        pred[name] = predict(model, scaler, np.repeat(shape[None], len(flow), axis=0), flow)

    print(f"{args.airfoil} ({note}), Re = {RE_TEST:,}, coordinate noise = {args.noise}")
    print("alpha |  C_L XFOIL     MLP  1D-CNN |  C_D XFOIL      MLP   1D-CNN")
    for i, (alpha, _) in enumerate(flow):
        print(f"{alpha:5.0f} | {true[i, 0]:10.3f} {pred['mlp'][i, 0]:7.3f} {pred['cnn'][i, 0]:7.3f} | "
              f"{true[i, 1]:10.4f} {pred['mlp'][i, 1]:8.4f} {pred['cnn'][i, 1]:8.4f}")
    for name, p in pred.items():
        s = scores(true, p)
        print(f"{name.upper()}: C_L RMSE {s['CL']['RMSE']:.4f}, C_D RMSE {s['CD']['RMSE']:.5f}, C_D R2 {s['CD']['R2']:.3f}")


if __name__ == "__main__":
    main()
