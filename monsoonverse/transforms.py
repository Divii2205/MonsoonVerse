"""Physical units <-> model space.

Model space: rain is log1p(mm/day) (tames its skewed distribution); every other channel stays as is.
The network works on standardized anomalies a = (f(x) - f(climatology)) / sigma, with sigma per channel and grid cell.
"""
import numpy as np
import torch

TP = 1
LOG_TP_MAX = 7.0          # expm1(7) ~ 1100 mm/day: a hard ceiling for the inverse


def fwd_np(x: np.ndarray) -> np.ndarray:
    """Physical -> model space for arrays [..., 6, 32, 36]."""
    y = np.array(x, dtype="f4", copy=True)
    y[..., TP, :, :] = np.log1p(np.maximum(y[..., TP, :, :], 0.0))
    return y


def inv_np(y: np.ndarray) -> np.ndarray:
    x = np.array(y, dtype="f4", copy=True)
    x[..., TP, :, :] = np.expm1(np.clip(x[..., TP, :, :], 0.0, LOG_TP_MAX))
    return x


def inv_tp_torch(y_tp: torch.Tensor) -> torch.Tensor:
    return torch.expm1(y_tp.clamp(0.0, LOG_TP_MAX))
