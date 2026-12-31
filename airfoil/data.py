"""Load the airfoil data, group duplicate shapes, split it and scale it.

Each airfoil shape is stored once. A sample is (shape number, alpha, Re) -> (C_L, C_D),
so the 94,000 samples do not each need their own copy of the 402 coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import DATA, DUPLICATE_RMS, N_POINTS


@dataclass
class AirfoilData:
    """names (A,), shapes (A, 201, 2), airfoil (N,), flow (N, 2) = alpha and Re, targets (N, 2) = C_L and C_D."""

    names: np.ndarray
    shapes: np.ndarray
    airfoil: np.ndarray
    flow: np.ndarray
    targets: np.ndarray

    def __len__(self) -> int:
        return len(self.airfoil)


def rms_distance(shapes: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """RMS point-to-point distance (in chords) from every shape to one reference shape."""
    return np.sqrt(((shapes - reference) ** 2).sum(axis=-1).mean(axis=-1))


def load_naca0012() -> np.ndarray:
    """The 201 NACA0012 points, shape (201, 2)."""
    return np.loadtxt(DATA / "naca0012_201.dat", skiprows=1)


def load_data(include_synthetic: bool, exclude_naca0012: bool = True) -> AirfoilData:
    """Load the real airfoils, plus the 300 generated ones if asked.

    NACA0012 is removed by shape, not by name: the UIUC database also stores it as "n0012",
    and a name filter misses that copy.
    """
    parts = [np.load(DATA / "real.npz")]
    if include_synthetic:
        parts.append(np.load(DATA / "synthetic.npz"))
    names = np.concatenate([p["names"] for p in parts])
    shapes = np.concatenate([p["shapes"] for p in parts])
    offsets = np.cumsum([0] + [len(p["names"]) for p in parts[:-1]])
    airfoil = np.concatenate([p["airfoil"] + o for p, o in zip(parts, offsets)])
    flow = np.concatenate([p["flow"] for p in parts])
    targets = np.concatenate([p["targets"] for p in parts])

    if exclude_naca0012:
        keep_shape = rms_distance(align(shapes), align(load_naca0012()[None])[0]) > DUPLICATE_RMS
        rows = keep_shape[airfoil]
        new_number = np.cumsum(keep_shape) - 1
        names, shapes = names[keep_shape], shapes[keep_shape]
        airfoil, flow, targets = new_number[airfoil[rows]], flow[rows], targets[rows]
    return AirfoilData(names, shapes, airfoil, flow, targets)


def plausible_drag(data: AirfoilData) -> np.ndarray:
    """True where C_D is at least the friction drag of a laminar flat plate (Blasius, both sides).

    Lower values are almost certainly false XFOIL convergences. The first labels had some; the
    corrected ones have none.
    """
    return data.targets[:, 1] >= 2 * 1.328 / np.sqrt(data.flow[:, 1])


def align(shapes: np.ndarray) -> np.ndarray:
    """Move, turn and stretch every outline so its nose is at (0, 0) and its tail at (1, 0).

    The database holds some airfoils twice, once turned by a small angle.
    """
    tail = (shapes[:, 0] + shapes[:, -1]) / 2
    nose_index = np.linalg.norm(shapes - tail[:, None], axis=-1).argmax(axis=1)
    nose = shapes[np.arange(len(shapes)), nose_index]
    chord = tail - nose
    length = np.linalg.norm(chord, axis=1)
    cos, sin = (chord / length[:, None]).T[:, :, None]
    x, y = np.moveaxis((shapes - nose[:, None]) / length[:, None, None], -1, 0)
    return np.stack([x * cos + y * sin, y * cos - x * sin], axis=-1)


def duplicate_groups(shapes: np.ndarray, tol: float = DUPLICATE_RMS) -> np.ndarray:
    """Give airfoils with (nearly) the same shape the same group number, also if one is turned."""
    shapes = align(shapes)
    flat = shapes.reshape(len(shapes), -1)
    square = (flat ** 2).sum(axis=1)
    distance2 = (square[:, None] + square[None] - 2 * flat @ flat.T) / shapes.shape[1]
    group = np.arange(len(shapes))
    for i, j in np.argwhere(np.triu(distance2 < tol ** 2, k=1)):
        group[group == group[j]] = group[i]
    return group


def split_rows(data: AirfoilData, protocol: str, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return row numbers for train, validation and test (72.25 / 12.75 / 15 %).

    "random":  split single rows, as the benchmark's code does. One airfoil can be in all three sets.
    "airfoil": split whole airfoils, so test shapes are new to the model.
    """
    rows = np.arange(len(data))
    if protocol == "random":
        rest, test = train_test_split(rows, test_size=0.15, random_state=seed)
        train, val = train_test_split(rest, test_size=0.15, random_state=seed)
    elif protocol == "airfoil":
        groups = duplicate_groups(data.shapes)[data.airfoil]
        rest, test = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(rows, groups=groups))
        a, b = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed).split(rest, groups=groups[rest]))
        train, val = rest[a], rest[b]
    else:
        raise ValueError(f"unknown protocol: {protocol}")
    return train, val, test


class Scaler:
    """Standardise inputs and targets with statistics from the training rows only.

    mode "feature": every one of the 402 coordinates gets its own mean and standard deviation
                    (the benchmark's StandardScaler).
    mode "channel": one mean and standard deviation for all x values and one for all y values,
                    so the outline keeps its shape.
    """

    def __init__(self, data: AirfoilData, train: np.ndarray, mode: str):
        if mode not in ("feature", "channel"):
            raise ValueError(f"unknown scaling mode: {mode}")
        counts = np.bincount(data.airfoil[train], minlength=len(data.shapes)).astype(float)
        weight = (counts / counts.sum())[:, None, None]
        mean = (weight * data.shapes).sum(axis=0)
        var = (weight * (data.shapes - mean) ** 2).sum(axis=0)
        if mode == "channel":
            overall = mean.mean(axis=0)
            var = (var + (mean - overall) ** 2).mean(axis=0) * np.ones((N_POINTS, 1))
            mean = overall * np.ones((N_POINTS, 1))
        self.shape_mean, self.shape_std = mean, np.sqrt(var)
        self.flow_mean, self.flow_std = data.flow[train].mean(axis=0), data.flow[train].std(axis=0)
        self.target_mean, self.target_std = data.targets[train].mean(axis=0), data.targets[train].std(axis=0)

    def scale_shapes(self, shapes: np.ndarray) -> np.ndarray:
        return ((shapes - self.shape_mean) / self.shape_std).astype(np.float32)

    def scale_flow(self, flow: np.ndarray) -> np.ndarray:
        return ((flow - self.flow_mean) / self.flow_std).astype(np.float32)

    def scale_targets(self, targets: np.ndarray) -> np.ndarray:
        return ((targets - self.target_mean) / self.target_std).astype(np.float32)

    def unscale_targets(self, scaled: np.ndarray) -> np.ndarray:
        return scaled * self.target_std + self.target_mean

    def state(self) -> dict[str, np.ndarray]:
        """The six mean / standard-deviation arrays, for saving."""
        return dict(vars(self))

    @classmethod
    def from_state(cls, state: dict[str, np.ndarray]) -> "Scaler":
        scaler = cls.__new__(cls)
        vars(scaler).update(state)
        return scaler
