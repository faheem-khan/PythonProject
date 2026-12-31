"""Error measures used in every table."""
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score


def rmse(true: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(true) - np.asarray(pred)) ** 2)))


def scores(true: np.ndarray, pred: np.ndarray) -> dict[str, dict[str, float]]:
    """RMSE, MAE and R2 for C_L (column 0) and C_D (column 1)."""
    return {
        name: {
            "RMSE": rmse(true[:, k], pred[:, k]),
            "MAE": float(mean_absolute_error(true[:, k], pred[:, k])),
            "R2": float(r2_score(true[:, k], pred[:, k])),
        }
        for k, name in enumerate(("CL", "CD"))
    }


def rmse_per_airfoil(true: np.ndarray, pred: np.ndarray, airfoil: np.ndarray) -> dict[int, tuple[float, float]]:
    """RMSE of C_L and C_D for each airfoil on its own."""
    return {int(a): (rmse(true[airfoil == a, 0], pred[airfoil == a, 0]),
                     rmse(true[airfoil == a, 1], pred[airfoil == a, 1])) for a in np.unique(airfoil)}
