"""Shock builders: physical deltas [6,32,36] added to the last input day (the API's `perturbation`)."""
from __future__ import annotations

import numpy as np

from .geo import BOX_ARABIAN_SEA, BOX_BAY_OF_BENGAL, LAT, LON, box_mask

CH = {"t2m": 0, "tp": 1, "u10": 2, "v10": 3, "msl": 4, "tcwv": 5}

PRESETS = {
    "Warm Bay of Bengal (judges' shock)": "warm_ocean",
    "Monsoon stall: weaker Arabian Sea winds (judges' shock)": "monsoon_stall",
    "Rajasthan heat dome (+3 °C)": "heat_dome",
    "Gangetic moisture surge (+10 kg/m²)": "moisture_surge",
    "Bay of Bengal depression (−5 hPa)": "depression",
}


def gaussian(lat0, lon0, radius_deg):
    d2 = (LAT[:, None] - lat0) ** 2 + (LON[None, :] - lon0) ** 2
    return np.exp(-d2 / (2 * radius_deg ** 2))


def preset(name: str, last: np.ndarray) -> np.ndarray:
    d = np.zeros((6, 32, 36), "f4")
    if name == "warm_ocean":                          # identical to the kit's make_shock
        m = box_mask(BOX_BAY_OF_BENGAL); d[0][m] = 3.0; d[5][m] = 0.15 * last[5][m]
    elif name == "monsoon_stall":
        m = box_mask(BOX_ARABIAN_SEA); d[2][m] = -0.4 * last[2][m]; d[3][m] = -0.4 * last[3][m]
    elif name == "heat_dome":
        d[0] = 3.0 * gaussian(27.0, 72.5, 2.5)
    elif name == "moisture_surge":
        d[5] = 10.0 * gaussian(26.0, 83.0, 2.5)
    elif name == "depression":
        d[4] = -500.0 * gaussian(17.0, 88.0, 2.0)
    return d


def custom(last, lat0, lon0, radius, channel, magnitude, relative=False, shape="Gaussian"):
    w = gaussian(lat0, lon0, radius) if shape == "Gaussian" else box_mask((lat0 - radius, lat0 + radius, lon0 - radius, lon0 + radius)).astype("f4")
    d = np.zeros((6, 32, 36), "f4")
    c = CH[channel]
    d[c] = w * (magnitude / 100.0 * last[c] if relative else magnitude)
    if c in (1, 5):
        d[c] = np.maximum(d[c], -last[c])            # never push rain or moisture below zero
    return d


def support(delta: np.ndarray) -> np.ndarray:
    """Cells where the shock was applied (for ripple distances)."""
    mag = np.abs(delta).max(axis=0)
    return mag > 0.05 * max(mag.max(), 1e-12)
