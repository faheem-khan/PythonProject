"""Score every trained run and write results/results.json.

For each run: the test set, NACA0012 at Re = 5e5 (against XFOIL and CFD), and both again
with noise added to the coordinates.

Usage: python scripts/evaluate_all.py
"""
import json
import sys
import time
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import ALPHAS, DATA, RE_TEST, RESULTS, RUNS  # noqa: E402
from airfoil.data import load_data, load_naca0012, plausible_drag, split_rows  # noqa: E402
from airfoil.metrics import rmse_per_airfoil, scores  # noqa: E402
from airfoil.runs import ALL_RUNS, Run, load_run  # noqa: E402
from airfoil.train import predict, predict_noisy  # noqa: E402

NOISE_LEVELS = (1e-4, 3e-4, 1e-3, 3e-3)   # standard deviation in chords
ODD_AIRFOIL = "sc1095r8"                   # its x coordinates lie far outside all others after per-feature scaling
NACA_COPIES = 200                          # noisy copies averaged on NACA0012

load_data = lru_cache(load_data)


def reference(filename: str) -> np.ndarray:
    """C_L and C_D at the 21 angles, shape (21, 2)."""
    table = np.loadtxt(DATA / filename, delimiter=",", skiprows=1)
    assert table[:, 0].tolist() == ALPHAS
    return table[:, 1:3]


def seconds_per_prediction(model, scaler, shape: np.ndarray) -> float:
    times = []
    for _ in range(200):
        start = time.perf_counter()
        predict(model, scaler, shape[None], np.array([[5.0, RE_TEST]]))
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def evaluate(run: Run) -> dict:
    model, scaler, saved = load_run(run)
    data = load_data(run.synthetic)
    rows_train, _, test = split_rows(data, run.protocol, run.seed)
    shapes, flow, true = data.shapes[data.airfoil[test]], data.flow[test], data.targets[test]
    pred = predict(model, scaler, shapes, flow)
    plausible = plausible_drag(data)[test]
    each = rmse_per_airfoil(true, pred, data.airfoil[test])
    worst = max(each, key=lambda a: each[a][0])
    cl, cd = np.array(list(each.values())).T

    is_odd = data.names[data.airfoil[test]] == ODD_AIRFOIL
    odd = list(data.names).index(ODD_AIRFOIL)
    parts = dict(zip(("train", "validation", "test"), split_rows(data, run.protocol, run.seed)))
    loss = np.array(saved["history"])[:, 2]

    naca, xfoil, cfd = load_naca0012(), reference("naca0012_xfoil_Re500000.csv"), reference("cfd_naca0012_digitized.csv")
    naca_flow = np.column_stack([ALPHAS, np.full(len(ALPHAS), RE_TEST)]).astype(float)
    naca_shapes = np.repeat(naca[None], len(ALPHAS), axis=0)
    naca_pred = predict(model, scaler, naca_shapes, naca_flow)

    noisy = {}
    for sigma in NOISE_LEVELS:
        rng = np.random.default_rng(run.seed)
        # One noisy outline per angle and copy
        copies = predict_noisy(model, scaler, naca_shapes, naca_flow, sigma, NACA_COPIES, rng)
        noisy[f"{sigma:g}"] = {
            "test": scores(true, predict_noisy(model, scaler, shapes, flow, sigma, 1, rng)[0]),
            "naca_single": [scores(xfoil, c) for c in copies],
            "naca_averaged_vs_xfoil": scores(xfoil, copies.mean(axis=0)),
            "naca_averaged_vs_cfd": scores(cfd, copies.mean(axis=0)),
        }
        single = noisy[f"{sigma:g}"]["naca_single"]
        noisy[f"{sigma:g}"]["naca_single"] = {
            c: {m: float(np.median([s[c][m] for s in single])) for m in ("RMSE", "MAE", "R2")} for c in ("CL", "CD")}

    return {
        **asdict(run), "name": run.name, "epochs": len(loss), "best_epoch": int(loss.argmin()) + 1, "train_seconds": saved["seconds"],
        "rows": [len(rows_train), len(data) - len(rows_train) - len(test), len(test)],
        "test_airfoils": len(each),
        "test_airfoils_in_train": int(np.isin(list(each), data.airfoil[rows_train]).sum()),
        "test": scores(true, pred), "test_plausible": scores(true[plausible], pred[plausible]),
        "test_without_odd": scores(true[~is_odd], pred[~is_odd]),
        "odd_airfoil_in": [part for part, rows in parts.items() if (data.airfoil[rows] == odd).any()],
        "odd_airfoil_max_input": float(np.abs(scaler.scale_shapes(data.shapes[odd][None])).max()),
        "implausible_test_rows": int((~plausible).sum()),
        "median_airfoil_rmse": {"CL": float(np.median(cl)), "CD": float(np.median(cd))},
        "p95_airfoil_rmse": {"CL": float(np.percentile(cl, 95)), "CD": float(np.percentile(cd, 95))},
        "worst_airfoil": {"name": str(data.names[worst]), "CL_RMSE": float(cl.max())},
        "naca_vs_xfoil": scores(xfoil, naca_pred), "naca_vs_cfd": scores(cfd, naca_pred),
        "naca_pred": naca_pred.tolist(), "xfoil_vs_cfd": scores(cfd, xfoil),
        "seconds_per_prediction": seconds_per_prediction(model, scaler, naca), "noisy": noisy,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = []
    for r in ALL_RUNS:
        if not (RUNS / f"{r.name}.pt").exists():
            print("not trained yet:", r.name)
            continue
        results.append(evaluate(r))
        t, n = results[-1]["test"], results[-1]["naca_vs_xfoil"]
        print(f"{r.name:42s} test CL {t['CL']['RMSE']:.4f} CD {t['CD']['RMSE']:.5f} R2 {t['CD']['R2']:.3f} | "
              f"NACA CL {n['CL']['RMSE']:.4f} CD {n['CD']['RMSE']:.5f} R2 {n['CD']['R2']:.3f}", flush=True)
    (RESULTS / "results.json").write_text(json.dumps(results, indent=1))
