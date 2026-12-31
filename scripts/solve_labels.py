"""Solve C_L and C_D with XFOIL for every outline, at 3 Reynolds numbers and 21 angles.

Usage: python scripts/solve_labels.py outlines.npz alone.csv --way alone
       python scripts/solve_labels.py outlines.npz sweep.csv --way sweep

--way alone: every angle gets its own XFOIL run, so no answer depends on another.
--way sweep: angles 0 to 15, then 0 to -5; XFOIL starts each angle from the previous answer.

XFOIL can settle on a false solution either way, so settle_labels.py compares the two.
Cases already in the answer file are skipped, so a stopped run can be continued. For the 1,940
real outlines both ways take about an hour each on 4 cores. Try a few first with --limit 5.

XFOIL must be on the PATH or in XFOIL_EXE (on Windows: set XFOIL_EXE=C:\\path\\to\\xfoil.exe).
If a Linux build stops with floating-point errors, set XFOIL_PRELOAD to a library that switches
that trap off.
"""
import argparse
import csv
import os
import random
import subprocess
import sys
import tempfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airfoil.config import ALPHAS  # noqa: E402

REYNOLDS = (300_000, 500_000, 800_000)


def sweep(points, re, angles) -> dict:
    """Run XFOIL over the angles in order. Returns {angle: (C_L, C_D)} where it found an answer."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        folder = Path(folder)
        (folder / "af.dat").write_text("airfoil\n" + "".join(f"{x:.6f} {y:.6f}\n" for x, y in points))
        lines = ["PLOP", "G F", "", "LOAD af.dat", "PANE", "OPER", "VPAR", "N 9", "", "ITER 100", f"VISC {re}",
                 "PACC", "polar.txt", "", *[f"ALFA {a}" for a in angles], "PACC", "", "QUIT", ""]
        env = dict(os.environ)
        if "XFOIL_PRELOAD" in env:
            env["LD_PRELOAD"] = env["XFOIL_PRELOAD"]
        try:
            subprocess.run([os.environ.get("XFOIL_EXE", "xfoil")], input="\n".join(lines).encode(), cwd=folder,
                           env=env, capture_output=True, timeout=10)
        except subprocess.TimeoutExpired:
            pass  # the angles solved so far are already in the file
        answers = {}
        if (folder / "polar.txt").exists():
            text = (folder / "polar.txt").read_text()
            for line in text.partition("------")[2].splitlines()[1:]:
                values = line.split()
                if len(values) >= 3:
                    answers[int(float(values[0]))] = (float(values[1]), float(values[2]))
        return answers


def solve(case, way: str):
    """(name, Re, {angle: answer or None}) for one outline at one Reynolds number."""
    name, points, re = case
    if way == "alone":
        answers = {}
        for a in ALPHAS:
            answers.update(sweep(points, re, [a]))
    elif way == "sweep":
        answers = {**sweep(points, re, range(0, -6, -1)), **sweep(points, re, range(0, 16))}
    elif way == "down":
        answers = sweep(points, re, ALPHAS[::-1])
    else:
        raise ValueError(f"unknown way: {way}")
    return name, re, {a: answers.get(a) for a in ALPHAS}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("outlines", type=Path)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--way", choices=("alone", "sweep"), required=True)
    ap.add_argument("--limit", type=int, help="only the first few outlines")
    args = ap.parse_args()

    data, done = np.load(args.outlines), set()
    if args.answers.exists():
        with open(args.answers, newline="") as f:
            done = {(r["name"], int(r["Re"])) for r in csv.DictReader(f)}
    cases = [(str(n), s, re) for n, s in list(zip(data["names"], data["shapes"]))[:args.limit] for re in REYNOLDS
             if (str(n), re) not in done]
    random.Random(0).shuffle(cases)
    with open(args.answers, "a", newline="") as f, Pool() as pool:
        writer = csv.writer(f)
        if f.tell() == 0:
            writer.writerow(["name", "Re", "alpha", "Cl", "Cd"])
        for i, (name, re, answers) in enumerate(pool.imap_unordered(partial(solve, way=args.way), cases), 1):
            # An angle without a solution keeps its row, with empty values
            writer.writerows((name, re, a, *(v or ("", ""))) for a, v in answers.items())
            f.flush()
            if i % 200 == 0 or i == len(cases):
                print(f"{i} of {len(cases)} cases", flush=True)
