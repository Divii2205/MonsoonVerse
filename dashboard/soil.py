"""Soil-water bucket model for crop stress, driven by the twin's rain and temperature.

Per land grid square:  soil(t+1) = min(CAP, soil(t) + rain(t) - ET(t))
  potential ET (Hamon):  PET = 29.8 * daylight_hours * e_sat(T) / (T + 273.2)   [mm/day, T in °C, e_sat in kPa]
  actual ET:             ET = PET * min(1, soil / (0.5 * CAP))                    (plants struggle as soil dries)
  crop water stress:     1 - ET / PET   (0 = no stress, 1 = no water available)
The starting soil water is the climatological value for the date (the bucket run through the average year), then
updated with the 3 observed input days. This is a deliberately simple, transparent index, not a crop model.
"""
from __future__ import annotations

import numpy as np

from .geo import LAT

CAP = 150.0                          # mm of plant-available water in the root zone
SOWING_WINDOW = (166, 212)           # 15 Jun .. 31 Jul: main Kharif sowing period
SOWING_MIN = 0.35                    # relative soil moisture needed to sow safely (index threshold)


def daylight_hours(doy: float) -> np.ndarray:
    dec = 0.409 * np.sin(2 * np.pi * doy / 365.0 - 1.39)
    x = np.clip(-np.tan(np.deg2rad(LAT)) * np.tan(dec), -1, 1)
    return (24.0 / np.pi * np.arccos(x))[:, None]


def pet(t2m_k: np.ndarray, doy: float) -> np.ndarray:
    t = t2m_k - 273.15
    es = 0.6108 * np.exp(17.27 * t / (t + 237.3))
    return np.maximum(29.8 * daylight_hours(doy) * es / (t + 273.2), 0.0)


def step(soil, rain, t2m_k, doy):
    p = pet(t2m_k, doy)
    et = p * np.minimum(1.0, soil / (0.5 * CAP))
    new = np.clip(soil + rain - et, 0.0, CAP)
    stress = np.where(p > 0.1, 1.0 - et / np.maximum(p, 1e-6), 0.0)
    return new, stress


def climatological_soil(clim: np.ndarray, spinup_years: int = 3) -> np.ndarray:
    """[366,32,36] typical soil water for each calendar slot (bucket run through the average year)."""
    soil = np.full(clim.shape[2:], CAP / 2)
    out = np.zeros((366,) + clim.shape[2:])
    for _ in range(spinup_years):
        for s in range(366):
            soil, _ = step(soil, clim[s, 1], clim[s, 0], s + 1)
            out[s] = soil
    return out


def run(roll: np.ndarray, init: np.ndarray, doy0: float, soil_clim: np.ndarray, slot_of) -> dict:
    """roll [K,6,32,36] forecast, init [3,6,32,36] observed days (oldest first), doy0 = day of year of init[-1].
    Returns relative soil moisture per day, mean crop water stress, and the end-state anomaly vs normal."""
    soil = soil_clim[slot_of(doy0 - 3)].copy()
    for i, day in enumerate(init):                           # observed days -2, -1, 0
        soil, _ = step(soil, day[1], day[0], doy0 - 2 + i)
    rel, stress = [], []
    for k, day in enumerate(roll, 1):
        soil, s = step(soil, day[1], day[0], doy0 + k)
        rel.append(soil / CAP); stress.append(s)
    rel, stress = np.stack(rel), np.stack(stress)
    normal_end = soil_clim[slot_of(doy0 + len(roll))] / CAP
    in_window = SOWING_WINDOW[0] <= (doy0 % 365) <= SOWING_WINDOW[1] or \
        SOWING_WINDOW[0] <= ((doy0 + len(roll)) % 365) <= SOWING_WINDOW[1]
    return {"rel": rel, "stress": stress.mean(0), "end": rel[-1], "anomaly": rel[-1] - normal_end,
            "sowing_window": bool(in_window), "too_dry_to_sow": rel[-1] < SOWING_MIN}


def by_state(res: dict, cell_state, farm: np.ndarray) -> list:
    """Per-state summary over farmland squares."""
    names = sorted({s for row in cell_state for s in row if s})
    grid = np.array(cell_state, dtype=object)
    rows = []
    for n in names:
        m = (grid == n) & farm
        if m.sum() == 0:
            continue
        rows.append({"state": n, "squares": int(m.sum()), "soil": float(res["end"][m].mean()),
                     "anomaly": float(res["anomaly"][m].mean()), "stress": float(res["stress"][m].mean()),
                     "stressed_share": float((res["stress"][m] > 0.5).mean() * 100),
                     "too_dry_share": float(res["too_dry_to_sow"][m].mean() * 100)})
    return rows
