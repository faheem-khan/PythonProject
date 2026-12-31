"""Train one surrogate with the benchmark paper's settings, and use it to predict."""
from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from .config import BATCH_SIZE, LEARNING_RATE, LOSS_WEIGHTS, MAX_EPOCHS, MIN_DELTA, PATIENCE
from .data import AirfoilData, Scaler
from .models import build_model


def weighted_mse(pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
    """1 x MSE(C_L) + 2 x MSE(C_D), both on standardised targets."""
    mse = ((pred - true) ** 2).mean(dim=0)
    return LOSS_WEIGHTS[0] * mse[0] + LOSS_WEIGHTS[1] * mse[1]


def train(data: AirfoilData, rows_train: np.ndarray, rows_val: np.ndarray, model_name: str, scaling: str,
          seed: int, noise: float = 0.0, max_epochs: int = MAX_EPOCHS, report=None) -> tuple[nn.Module, Scaler, list]:
    """Return (model with its best validation weights, scaler, history).

    noise is the standard deviation (in chords) of random shifts added to the training
    coordinates, drawn again for every batch. 0 means clean coordinates.
    report, if given, is called after every epoch with (epoch, training loss, validation loss).
    """
    torch.manual_seed(seed)
    scaler = Scaler(data, rows_train, scaling)
    shapes = torch.from_numpy(scaler.scale_shapes(data.shapes))
    flow = torch.from_numpy(scaler.scale_flow(data.flow))
    targets = torch.from_numpy(scaler.scale_targets(data.targets))
    airfoil = torch.from_numpy(data.airfoil).long()
    noise_scale = torch.from_numpy((noise / scaler.shape_std).astype(np.float32))
    rows_train, rows_val = torch.from_numpy(rows_train), torch.from_numpy(rows_val)

    model = build_model(model_name)
    optimiser = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, fused=True)
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimiser, factor=0.5, patience=10)

    best_loss, best_state = float("inf"), None
    stop_loss, waited, history = float("inf"), 0, []
    for epoch in range(max_epochs):
        model.train()
        total = 0.0
        batches = rows_train[torch.randperm(len(rows_train))].split(BATCH_SIZE)
        for b in batches:
            x = shapes[airfoil[b]]
            if noise > 0:
                x = x + torch.randn_like(x) * noise_scale
            loss = weighted_mse(model(x, flow[b]), targets[b])
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item()

        model.eval()
        with torch.no_grad():
            pred = torch.cat([model(shapes[airfoil[b]], flow[b]) for b in rows_val.split(4096)])
            val_loss = weighted_mse(pred, targets[rows_val]).item()
        schedule.step(val_loss)
        history.append((epoch + 1, total / len(batches), val_loss))
        if report:
            report(*history[-1])

        if val_loss < best_loss:
            best_loss, best_state = val_loss, copy.deepcopy(model.state_dict())
        if val_loss < stop_loss - MIN_DELTA:
            stop_loss, waited = val_loss, 0
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, scaler, history


def predict(model: nn.Module, scaler: Scaler, shapes: np.ndarray, flow: np.ndarray) -> np.ndarray:
    """Predict real-unit C_L and C_D. shapes is (N, 201, 2) and flow is (N, 2), one row per sample."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(flow), 4096):
            x = torch.from_numpy(scaler.scale_shapes(shapes[i:i + 4096]))
            out.append(model(x, torch.from_numpy(scaler.scale_flow(flow[i:i + 4096]))).numpy())
    return scaler.unscale_targets(np.concatenate(out))


def predict_noisy(model: nn.Module, scaler: Scaler, shapes: np.ndarray, flow: np.ndarray, sigma: float,
                  copies: int, rng: np.random.Generator) -> np.ndarray:
    """Predictions for several noisy copies of the coordinates, shape (copies, N, 2)."""
    return np.stack([predict(model, scaler, shapes + rng.normal(0.0, sigma, shapes.shape), flow)
                     for _ in range(copies)])
