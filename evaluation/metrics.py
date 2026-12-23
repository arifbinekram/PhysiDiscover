"""The three error metrics of the project: MAE, MSE and RMSE.

All three compare true values with predictions; 0 means perfect. They answer slightly
different questions:
* MAE  - "on average, how far off am I?" (in the target's own units)
* MSE  - the average SQUARED error; big mistakes count much more than small ones
* RMSE - the square root of MSE, so it is back in the target's units; the main metric here
"""

import numpy as np  # array maths


def _as_pair(y_true, y_pred):
    """Turn both inputs into flat float arrays and make sure they have the same length.
    (Comparing arrays of different lengths would silently give a meaningless number.)"""
    a = np.asarray(y_true, dtype=float).ravel()  # true values
    b = np.asarray(y_pred, dtype=float).ravel()  # predictions
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    return a, b


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error = mean(|y - prediction|)."""
    a, b = _as_pair(y_true, y_pred)
    return float(np.mean(np.abs(a - b)))


def mse(y_true, y_pred) -> float:
    """Mean Squared Error = mean((y - prediction)^2)."""
    a, b = _as_pair(y_true, y_pred)
    return float(np.mean((a - b) ** 2))


def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error = sqrt(MSE); punishes large mistakes more than MAE does."""
    a, b = _as_pair(y_true, y_pred)
    return float(np.sqrt(np.mean((a - b) ** 2)))
