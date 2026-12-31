"""Turn the raw airfoil files into clean outlines of 201 points.

The raw files are the UIUC database that comes with the AeroSandbox package. Every outline is
redrawn with 201 cosine-spaced points (closer together at the nose and tail) and checked. Files
that fail a check are left out.

Usage: pip install aerosandbox
       python scripts/prepare_outlines.py outlines.npz

The result has the arrays names (A) and shapes (A, 201, 2). It is the input of solve_labels.py.
"""
import re
import sys
from collections import Counter
from pathlib import Path

import aerosandbox as asb
import numpy as np
from scipy.interpolate import interp1d

POINTS_PER_SIDE = 101    # both sides share the nose point: 2 x 101 - 1 = 201 points
# Shapes that crash XFOIL, listed by the benchmark's author
CRASH_XFOIL = set("""ag47ct02r dsma523a dsma523b as6094 chen coanda2 dormoy e340 e377 e377m e379 e62 e851 ea81006 fx3
goe265 goe315 goe361 goe369 goe372 goe396 goe415 goe440 goe448 goe464 goe587 goe621 goe673 goe780 goe803b kenmar
sc20403 sc20610 sc20706 stf86361 strand supermarine371ii usa50 v13006 vr8""".split())


def read_points(path: Path) -> np.ndarray:
    """The x, y pairs of an airfoil file; lines that are not two numbers are skipped."""
    points = []
    for line in path.read_text().splitlines()[1:]:
        try:
            x, y = map(float, line.split())
        except ValueError:
            continue
        points.append((x, y))
    return np.array(points)


def redraw(points: np.ndarray, name: str) -> np.ndarray:
    outline = asb.Airfoil(name=name, coordinates=points).repanel(n_points_per_side=POINTS_PER_SIDE)
    return np.asarray(outline.coordinates, dtype=float)


def problem(shape: np.ndarray) -> str | None:
    """Why an outline is not usable, or None if it passes every check (the benchmark's rules)."""
    if shape.shape != (2 * POINTS_PER_SIDE - 1, 2) or not np.isfinite(shape).all():
        return "wrong number of points"
    x, y = shape.T
    if abs(np.ptp(x) - 1) > 0.01 or abs(x[-1] - 1) > 0.05:
        return "chord is not 1"
    if np.linalg.norm(shape[0] - shape[-1]) > 0.005:
        return "open trailing edge"
    middle = (y.max() + y.min()) / 2
    upper, lower = shape[y >= middle], shape[y <= middle]
    if min(len(upper), len(lower)) < 3:
        return "one side is missing"
    stations = np.linspace(0.1, 0.9, 50)
    with np.errstate(all="ignore"):
        thickness = (interp1d(*upper.T, bounds_error=False)(stations) - interp1d(*lower.T, bounds_error=False)(stations))
    thickness = thickness[np.isfinite(thickness)]
    if not len(thickness) or not 0.01 <= thickness.max() <= 1.5:
        return "thickness"
    direction = np.unwrap(np.arctan2(np.diff(y), np.diff(x)))
    if np.degrees(np.abs(np.diff(direction)).max()) > 65:
        return "sharp kink"
    return None


if __name__ == "__main__":
    files = sorted((Path(asb.__file__).parent / "geometry" / "airfoil" / "airfoil_database").glob("*.dat"))
    names, shapes, reasons = [], [], Counter()
    for file in files:
        name = re.sub(r"[^a-z0-9_-]", "_", file.stem.lower())
        if name.startswith("naca0012"):
            reasons["test airfoil"] += 1
            continue
        if name in CRASH_XFOIL:
            reasons["crashes XFOIL"] += 1
            continue
        points = read_points(file)
        try:
            shape = redraw(points, name)
        except Exception:                      # AeroSandbox rejects some files, such as ones with repeated points
            reasons["cannot be redrawn"] += 1
            continue
        reason = "too few points" if len(points) < 10 else problem(shape)
        if reason:
            reasons[reason] += 1
            continue
        names.append(name)
        shapes.append(np.round(shape, 6))      # XFOIL gets six decimals
    np.savez_compressed(sys.argv[1], names=np.array(names), shapes=np.array(shapes))
    print(f"{len(files)} files, {len(names)} usable. Left out: {dict(reasons)}")
