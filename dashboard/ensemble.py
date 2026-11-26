"""Ensemble starting states: the observed 3 days plus small, spatially smooth random nudges.

Shared by the dashboard's Uncertainty tab and eval/reliability.py, so what is verified is exactly what is shown.
DEFAULT_AMP is the nudge size (fraction of each variable's typical variation) chosen by eval/reliability.py.
"""
from __future__ import annotations

import numpy as np

from .geo import LAT, LON

DEFAULT_AMP = 0.2


def _blob(rng, lat0, lon0, r):
    return np.exp(-((LAT[:, None] - lat0) ** 2 + (LON[None, :] - lon0) ** 2) / (2 * r ** 2))


def members(init: np.ndarray, n: int, amp: float, std: np.ndarray, seed: int = 1, blobs: int = 6) -> list:
    """n nudged copies of init [3,6,32,36]; the same nudge is applied to all 3 input days."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        noise = np.zeros((6, 32, 36), "f4")
        for _b in range(blobs):
            noise += _blob(rng, rng.uniform(6.5, 37.5), rng.uniform(65.5, 100.5), rng.uniform(2, 5)) * rng.standard_normal((6, 1, 1))
        x = init + (amp * std[:, None, None] * noise)[None]
        x[:, 1] = np.maximum(x[:, 1], 0); x[:, 5] = np.maximum(x[:, 5], 0)
        out.append(x.astype("f4"))
    return out
