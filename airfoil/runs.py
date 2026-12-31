"""The list of experiments, and how a trained run is saved and loaded."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch

from .config import RUNS
from .data import Scaler
from .models import build_model


@dataclass(frozen=True)
class Run:
    model: str              # "mlp" or "cnn"
    scaling: str            # "feature" (benchmark) or "channel"
    synthetic: bool         # add the 300 generated airfoils?
    protocol: str           # "random" (rows, as the benchmark's code) or "airfoil" (whole shapes)
    seed: int               # sets both the split and the starting weights
    noise: float = 0.0      # coordinate noise during training, in chords

    @property
    def name(self) -> str:
        data = "real+gan" if self.synthetic else "real"
        noise = f"_noise{self.noise:g}" if self.noise else ""
        return f"{self.model}_{self.scaling}_{data}_{self.protocol}{noise}_s{self.seed}"


SEEDS = (0, 1, 2, 3, 4)
TRAIN_NOISE = 1e-3

ALL_RUNS = (
    # Reproduction of Tables 2 and 3: the benchmark's row split
    [Run(m, "feature", syn, "random", 0) for syn in (False, True) for m in ("cnn", "mlp")]
    # Main comparison: architecture x scaling on unseen airfoils, same data as Table 3
    + [Run(m, sc, True, "airfoil", s) for s in SEEDS for m in ("cnn", "mlp") for sc in ("feature", "channel")]
    # The same comparison without generated airfoils (Table 2 data)
    + [Run(m, "feature", False, "airfoil", s) for s in SEEDS for m in ("cnn", "mlp")]
    # Coordinate noise during training
    + [Run(m, "feature", True, "airfoil", s, TRAIN_NOISE) for s in SEEDS for m in ("cnn", "mlp")]
)


def save_run(run: Run, model: torch.nn.Module, scaler: Scaler, history: list, seconds: float) -> None:
    RUNS.mkdir(parents=True, exist_ok=True)
    torch.save({"run": asdict(run), "weights": model.state_dict(), "history": history, "seconds": seconds,
                "scaler": {k: torch.from_numpy(v) for k, v in scaler.state().items()}}, RUNS / f"{run.name}.pt")


def load_run(run: Run) -> tuple[torch.nn.Module, Scaler, dict]:
    saved = torch.load(RUNS / f"{run.name}.pt", weights_only=True)
    model = build_model(run.model)
    model.load_state_dict(saved["weights"])
    model.eval()
    return model, Scaler.from_state({k: v.numpy() for k, v in saved["scaler"].items()}), saved
