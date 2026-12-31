"""Pack outlines and their checked XFOIL answers into one file for training.

Usage: python scripts/prepare_data.py outlines.npz labels.csv data/real.npz
       python scripts/prepare_data.py generated_outlines.npz generated_labels.csv data/synthetic.npz --draw 300

--draw 300 takes 300 airfoils at random (seed 42) from those with at least 11 confirmed angles at
every Reynolds number. It is used for the generated airfoils, because the benchmark uses 300.

outlines.npz: names (A) and shapes (A, 201, 2), from prepare_outlines.py.
labels.csv:   name, Re, alpha, Cl, Cd, from settle_labels.py.
Airfoils without any answer are left out.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from settle_labels import read  # noqa: E402
from solve_labels import REYNOLDS  # noqa: E402

MIN_ANGLES = 11


def draw(answers: dict, count: int) -> dict:
    """The answers of `count` randomly drawn airfoils that have enough angles at every Reynolds number."""
    angles = Counter((name, re) for name, re, _ in answers)
    good = sorted({name for name, _, _ in answers if min(angles[name, re] for re in REYNOLDS) >= MIN_ANGLES})
    chosen = set(np.random.RandomState(42).choice(good, count, replace=False))
    print(f"{len(good)} airfoils have at least {MIN_ANGLES} angles at every Reynolds number, {count} drawn")
    return {key: value for key, value in answers.items() if key[0] in chosen}


def pack(outlines: Path, labels: Path, target: Path, count: int | None = None) -> None:
    data, answers = np.load(outlines), read(labels)
    if count:
        answers = draw(answers, count)
    shapes = dict(zip(map(str, data["names"]), data["shapes"]))
    names = sorted({name for name, _, _ in answers})
    number = {name: i for i, name in enumerate(names)}
    keys = sorted(answers)
    np.savez_compressed(target, names=np.array(names), shapes=np.array([shapes[n] for n in names]),
                        airfoil=np.array([number[name] for name, _, _ in keys]),
                        flow=np.array([(alpha, re) for _, re, alpha in keys], dtype=float),
                        targets=np.array([answers[k] for k in keys]))
    print(f"{target}: {len(names)} airfoils, {len(keys)} samples")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("outlines", "labels", "target"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--draw", type=int)
    args = ap.parse_args()
    pack(args.outlines, args.labels, args.target, args.draw)
