"""Draw the NACA 4-digit airfoils that the demo page offers as "design your own".

Usage: pip install aerosandbox
       python scripts/prepare_design_shapes.py design_outlines.npz

The shapes are redrawn with 201 points in the same way as the training airfoils (prepare_outlines.py). XFOIL's
answers for them come from solve_labels.py and settle_labels.py, as for the training data.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_outlines import problem, redraw  # noqa: E402

CAMBER = range(0, 7)            # highest point of the middle line, % of the length
POSITION = range(2, 7)          # where that point is, tenths of the length
THICKNESS = range(8, 21)        # % of the length


def naca4(camber: int, position: int, thickness: int, n: int = 200) -> np.ndarray:
    """Points of a NACA 4-digit airfoil with its small tail gap, from the tail over the top to the nose and back."""
    m, p, t = camber / 100, position / 10, thickness / 100
    x = (1 - np.cos(np.linspace(0, np.pi, n))) / 2
    half = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x ** 2 + 0.2843 * x ** 3 - 0.1015 * x ** 4)
    front = x < p
    middle = np.where(front, m / p ** 2 * (2 * p * x - x ** 2), m / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x ** 2))
    slope = np.arctan(np.where(front, 2 * m / p ** 2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x)))
    top = np.column_stack([x - half * np.sin(slope), middle + half * np.cos(slope)])
    bottom = np.column_stack([x + half * np.sin(slope), middle - half * np.cos(slope)])
    return np.concatenate([top[::-1], bottom[1:]])


if __name__ == "__main__":
    names, shapes = [], []
    for m in CAMBER:
        for p in POSITION if m else [0]:       # without camber the position has no meaning
            for t in THICKNESS:
                name = f"naca{m}{p}{t:02d}"
                shape = redraw(naca4(m, p or 4, t), name)
                if reason := problem(shape):
                    sys.exit(f"{name}: {reason}")
                names.append(name)
                shapes.append(np.round(shape, 6))
    np.savez_compressed(sys.argv[1], names=np.array(names), shapes=np.array(shapes))
    print(f"{len(names)} shapes")
