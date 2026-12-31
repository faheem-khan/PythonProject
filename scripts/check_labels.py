"""Compare the corrected XFOIL labels with the first ones.

The first labels came from one XFOIL sweep from -5 to 15 degrees. For some airfoils XFOIL settled
on a false solution at the start and kept it, with about half the true drag.

Usage: python scripts/check_labels.py                  counts for all real airfoils
       python scripts/check_labels.py --airfoil e387   old and new drag of one airfoil
       python scripts/check_labels.py --airfoil e387 --solve    the same, and ask XFOIL again now
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from airfoil.config import ALPHAS, DATA  # noqa: E402
from solve_labels import REYNOLDS, solve  # noqa: E402


def load(path) -> dict:
    """{(name, Re, alpha): (C_L, C_D)}"""
    data = np.load(path)
    return {(str(data["names"][k]), int(re), int(a)): tuple(t)
            for k, (a, re), t in zip(data["airfoil"], data["flow"], data["targets"])}


def below_flat_plate(labels: dict) -> int:
    return sum(cd < 2 * 1.328 / np.sqrt(re) for (_, re, _), (_, cd) in labels.items())


def compare(old: dict, new: dict) -> None:
    both = [k for k in old if k in new]
    ratio = np.array([old[k][1] / new[k][1] for k in both])
    low = ratio < 0.9
    same_lift = np.array([abs(old[k][0] - new[k][0]) < 0.05 for k in both])
    names, place = np.unique([k[0] for k in both], return_inverse=True)
    share = np.bincount(place, weights=low) / np.bincount(place)
    print(f"samples: {len(old)} old, {len(new)} new, {len(both)} in both")
    print(f"old drag more than 10 % too low:  {low.sum()} ({100 * low.mean():.1f} %)")
    print(f"old drag more than 10 % too high: {(ratio > 1.1).sum()} ({100 * (ratio > 1.1).mean():.1f} %)")
    print(f"too low, but lift within 0.05: {100 * same_lift[low].mean():.0f} %")
    print(f"airfoils: {len(names)}, with any low value {(share > 0).sum()}, with more than half low {(share > 0.5).sum()}")
    for re in REYNOLDS:
        here = np.array([k[1] == re for k in both])
        print(f"Re {re}: {(low & here).sum()} of {here.sum()} too low")
    print(f"below the flat-plate limit: {below_flat_plate(old)} old, {below_flat_plate(new)} new")


def show(name: str, re: int, old: dict, new: dict, ask_xfoil: bool) -> None:
    now = {}
    if ask_xfoil:
        data = np.load(DATA / "real.npz")
        now = solve((name, data["shapes"][list(data["names"]).index(name)], re), "alone")[2]
    print("angle   old C_D   new C_D" + ("   XFOIL now" if ask_xfoil else ""))
    for a in ALPHAS:
        row = [labels.get((name, re, a)) for labels in (old, new)] + ([now.get(a)] if ask_xfoil else [])
        print(f"{a:5d}" + "".join(f"   {v[1]:.5f}" if v else "         -" for v in row))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--airfoil")
    ap.add_argument("--re", type=int, default=500_000, choices=REYNOLDS)
    ap.add_argument("--solve", action="store_true", help="run XFOIL on this airfoil (needs XFOIL)")
    args = ap.parse_args()
    before, after = load(DATA / "old_labels.npz"), load(DATA / "real.npz")
    if args.airfoil:
        show(args.airfoil, args.re, before, after, args.solve)
    else:
        compare(before, after)
