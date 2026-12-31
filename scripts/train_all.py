"""Train every run in airfoil/runs.py, several at a time. Finished runs are skipped.

Usage: python scripts/train_all.py [--workers 4] [--only TEXT]
"""
import argparse
import multiprocessing as mp
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from airfoil.config import RUNS  # noqa: E402
from airfoil.data import load_data, split_rows  # noqa: E402
from airfoil.runs import ALL_RUNS, Run, save_run  # noqa: E402
from airfoil.train import train  # noqa: E402


def do_run(run: Run) -> str:
    torch.set_num_threads(1)
    torch.set_flush_denormal(True)
    start = time.time()
    data = load_data(run.synthetic)
    rows_train, rows_val, _ = split_rows(data, run.protocol, run.seed)
    model, scaler, history = train(data, rows_train, rows_val, run.model, run.scaling, run.seed, run.noise)
    save_run(run, model, scaler, history, time.time() - start)
    return f"{run.name}: {len(history)} epochs, {time.time() - start:.0f} s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="train only runs whose name contains this text")
    args = ap.parse_args()
    todo = [r for r in ALL_RUNS if args.only in r.name and not (RUNS / f"{r.name}.pt").exists()]
    print(f"{len(todo)} runs to train", flush=True)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for line in pool.imap_unordered(do_run, todo, chunksize=1):
            print(line, flush=True)
