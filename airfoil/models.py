"""The two networks. Both take shapes (B, 201, 2) and flow (B, 2) and return (B, 2) = C_L, C_D."""
import torch
from torch import nn


class MLP(nn.Module):
    """Benchmark network: 402 coordinates + alpha + Re -> 256 -> 256 -> 2."""

    def __init__(self, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(404, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, shapes: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([shapes.flatten(1), flow], dim=1))


class CNN1D(nn.Module):
    """Extension: filters slide along the airfoil outline, so neighbouring points are read together.

    Three convolutions shrink 201 points to 26 positions of 32 features. Alpha and Re join after
    that, and two dense layers give C_L and C_D. The size is set to match the MLP's weight count.
    """

    def __init__(self, hidden: int = 160):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(2, 16, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            nn.Conv1d(16, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(32 * 26 + 2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, shapes: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        features = self.conv(shapes.transpose(1, 2)).flatten(1)
        return self.head(torch.cat([features, flow], dim=1))


def build_model(name: str) -> nn.Module:
    return {"mlp": MLP, "cnn": CNN1D}[name]()


def count_weights(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
