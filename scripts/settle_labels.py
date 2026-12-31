"""Keep only the XFOIL answers that two different ways of running XFOIL agree on.

One run of XFOIL can settle on a false solution, usually with far too little drag. So every
sample is solved two ways by solve_labels.py: on its own and in a sweep from 0 degrees. Where the
two drags differ by more than 5 %, or only one way found an answer, a third way decides: a sweep
down from 15 degrees. The rules are:

1. An answer is kept if at least two of the three ways agree within 5 % in C_D.
2. It is dropped after all if the remaining way gives more drag. False solutions have too little
   drag, and two sweeps can share one.
3. Drag below the friction of a laminar flat plate is dropped as impossible.

Usage: python scripts/settle_labels.py shapes.npz alone.csv sweep.csv down.csv final.csv

down.csv is written on the first run and reused afterwards. XFOIL is needed only to write it.
"""
import csv
import sys
from collections import Counter
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from solve_labels import solve  # noqa: E402

TOLERANCE = 0.05
HEAD = ["name", "Re", "alpha", "Cl", "Cd"]


def read(path) -> dict:
    """{(name, Re, alpha): (C_L, C_D)}; rows without an answer are skipped."""
    with open(path, newline="") as f:
        return {(r["name"], int(r["Re"]), int(r["alpha"])): (float(r["Cl"]), float(r["Cd"]))
                for r in csv.DictReader(f) if r["Cd"]}


def write(path, answers: dict) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEAD)
        writer.writerows((*key, *value) for key, value in sorted(answers.items()))


def agree(a, b) -> bool:
    return a is not None and b is not None and abs(a[1] - b[1]) <= TOLERANCE * min(a[1], b[1])


def settle(alone, swept, down):
    """The answer that at least two of the three ways support and none contradicts with more drag, or None."""
    if agree(alone, swept) or agree(alone, down):
        answer = alone
    elif agree(swept, down):
        answer = swept
    else:
        return None
    more_drag = any(w is not None and w[1] > (1 + TOLERANCE) * answer[1] for w in (alone, swept, down))
    return None if more_drag else answer


if __name__ == "__main__":
    shapes_file, alone_file, sweep_file, down_file, final_file = map(Path, sys.argv[1:])
    alone, swept = read(alone_file), read(sweep_file)
    samples = sorted(alone.keys() | swept.keys())
    open_samples = [k for k in samples if not agree(alone.get(k), swept.get(k))]
    if not down_file.exists():
        data = np.load(shapes_file)
        shapes = dict(zip(map(str, data["names"]), data["shapes"]))
        cases = sorted({k[:2] for k in open_samples})
        print(f"third solve for {len(cases)} cases", flush=True)
        with Pool() as pool:
            solved = pool.imap_unordered(partial(solve, way="down"), [(n, shapes[n], re) for n, re in cases])
            write(down_file, {(n, re, a): v for n, re, answers in solved for a, v in answers.items() if v})
    down = read(down_file)

    final, count = {}, Counter()
    for k in samples:
        first, second = alone.get(k), swept.get(k)
        answer = settle(first, second, down.get(k))
        if answer is None:
            count["dropped, answers disagree"] += 1
        elif answer[1] < 2 * 1.328 / np.sqrt(k[1]):
            count["dropped, below the flat plate"] += 1
        else:
            count["kept, first two agree" if agree(first, second) else "kept, third solve decided"] += 1
            final[k] = answer
    write(final_file, final)
    for reason, n in sorted(count.items()):
        print(f"{reason}: {n}")
    print(f"{len(final)} samples of {len({k[0] for k in final})} airfoils written to {final_file}")
