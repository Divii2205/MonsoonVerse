"""Damped anomaly persistence (DAP): the safety-net forecaster.

forecast(day k) = climatology(day k) + coef[k] * (last input day - climatology(last input day))

coef has one value per lead day, channel and grid cell, fitted by least squares on training years.
It is simple, stable, local, and beats both persistence and climatology on average.
"""
from pathlib import Path

import numpy as np

from .calendar import slots_for_rollout

T2M_MIN, T2M_MAX = 235.0, 330.0


class DampedAnomalyPersistence:
    def __init__(self, clim: np.ndarray, coef: np.ndarray):
        self.clim = clim.astype("f4")          # [366, 6, 32, 36]
        self.coef = coef.astype("f4")          # [max_lead, 6, 32, 36]

    @classmethod
    def load(cls, weights_dir: Path):
        weights_dir = Path(weights_dir)
        clim = np.load(weights_dir / "climatology.npy")
        coef = np.load(weights_dir / "dap_coef.npz")["coef"]
        return cls(clim, coef)

    def simulate(self, init_states: np.ndarray, doy_sincos, steps: int, perturbation=None) -> np.ndarray:
        last = init_states[-1].astype("f4").copy()
        if perturbation is not None and np.any(perturbation):
            last = last + perturbation
        slots = slots_for_rollout(doy_sincos[0], doy_sincos[1], steps)
        anom = last - self.clim[slots[0]]
        out = np.empty((steps,) + last.shape, "f4")
        for k in range(1, steps + 1):
            c = self.coef[min(k, len(self.coef)) - 1]
            out[k - 1] = self.clim[slots[k]] + c * anom
        return clamp_physical(out)


def clamp_physical(x: np.ndarray) -> np.ndarray:
    """Keep every value finite and physically possible."""
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    x[:, 0] = np.clip(x[:, 0], T2M_MIN, T2M_MAX)
    x[:, 1] = np.maximum(x[:, 1], 0.0)
    x[:, 5] = np.maximum(x[:, 5], 0.0)
    return x
