"""Monsoon Risk Lens: impact indices computed from live rollouts (pure numpy).

All functions take rollouts [K,6,32,36] in physical units and the climatology of the same days [K,6,32,36].
Thresholds follow IMD conventions where they exist (rain departure categories, 2.5 mm rainy day, 64.5 mm heavy rain);
heat stress uses daily-mean temperature, so it is a proxy for IMD's maximum-temperature heatwave rule.
"""
from __future__ import annotations

import numpy as np

from .geo import REGIONS, WIND_BELTS, box_mask

IMD_CATS = ["Large Excess", "Excess", "Normal", "Deficient", "Large Deficient"]   # >=60, 20..59, -19..19, -59..-20, <=-60


def _cat_index(dep):
    return np.select([dep >= 60, dep >= 20, dep > -20, dep > -60], [0, 1, 2, 3], 4)


def farm_mask(static) -> np.ndarray:
    """Agricultural-belt proxy: land below 1000 m."""
    return (static["land_sea_mask"] > 0.5) & (static["orography_m"] < 1000)


def rain_departure(roll, clim):
    """% departure of accumulated rain from climatology over the rollout, per cell."""
    acc, nor = roll[:, 1].sum(0), clim[:, 1].sum(0)
    return np.where(nor > 1.0, 100.0 * (acc - nor) / np.maximum(nor, 1e-6), np.nan)


def imd_category(dep: np.ndarray) -> np.ndarray:
    """0..4 index into IMD_CATS (nan stays nan)."""
    return np.where(np.isfinite(dep), _cat_index(np.nan_to_num(dep)), np.nan)


def deficit_share(dep, mask) -> float:
    v = dep[mask & np.isfinite(dep)]
    return float((v <= -20).mean() * 100) if v.size else float("nan")


def dry_spell(roll) -> np.ndarray:
    """Longest run of days with < 2.5 mm (IMD rainy-day threshold)."""
    dry = roll[:, 1] < 2.5
    best = np.zeros(dry.shape[1:], int); cur = np.zeros_like(best)
    for k in range(len(dry)):
        cur = np.where(dry[k], cur + 1, 0); best = np.maximum(best, cur)
    return best


def heat_stress_days(roll, clim, land) -> np.ndarray:
    """Days per cell with daily-mean t2m >= 4.5 K above normal or >= 35 °C, on land."""
    hot = ((roll[:, 0] - clim[:, 0]) >= 4.5) | (roll[:, 0] >= 308.15)
    return np.where(land, hot.sum(0), 0)


def flood_flag(roll) -> np.ndarray:
    """Any 3-day total > 150 mm or any single day > 64.5 mm (IMD 'heavy rain')."""
    tp = roll[:, 1]
    three = np.stack([tp[k:k + 3].sum(0) for k in range(max(1, len(tp) - 2))]).max(0)
    return (three > 150) | (tp.max(0) > 64.5)


def capacity_factor(roll) -> np.ndarray:
    """Generic turbine at 100 m (power law, exponent 1/7): cut-in 3, rated 12, cut-out 25 m/s. Mean over days."""
    v = np.hypot(roll[:, 2], roll[:, 3]) * 10 ** (1 / 7)
    p = np.clip((v ** 3 - 27) / (12 ** 3 - 27), 0, 1)
    p[(v < 3) | (v > 25)] = 0
    return p.mean(0)


def region_mean(field, box, extra=None):
    m = box_mask(box) & (np.isfinite(field))
    if extra is not None:
        m &= extra
    return float(field[m].mean()) if m.any() else float("nan")


def summary(roll, clim, static) -> dict:
    land = static["land_sea_mask"] > 0.5
    dep = rain_departure(roll, clim)
    farm = farm_mask(static)
    cf = capacity_factor(roll)
    heat = heat_stress_days(roll, clim, land)
    flood = flood_flag(roll) & land
    regions = {}
    for name, box in REGIONS.items():
        rm = box_mask(box) & land
        acc = roll[:, 1].sum(0)[rm].mean(); nor = clim[:, 1].sum(0)[rm].mean()
        regions[name] = {"rain_mm": float(acc), "normal_mm": float(nor),
                         "departure_pct": float(100 * (acc - nor) / max(nor, 1e-6)),
                         "heat_cell_days": int(heat[rm].sum()), "flood_cells": int(flood[rm].sum())}
    return {"departure": dep, "category": imd_category(dep), "deficit_share": deficit_share(dep, farm),
            "dry_spell": dry_spell(roll), "heat_days": heat, "flood": flood, "cf": cf,
            "wind": {k: region_mean(cf, b) for k, b in WIND_BELTS.items()},
            "monsoon_index": float(roll[:, 2][:, box_mask((8, 20, 65, 75))].mean()),
            "regions": regions}


def category_name(dep_pct: float) -> str:
    return IMD_CATS[int(_cat_index(np.asarray(dep_pct)))]


def insight(prime: dict, multi: dict, shock_name: str, days: int) -> list:
    """Templated one-liners comparing the two timelines (no language model)."""
    lines = []
    for reg in prime["regions"]:
        p, m = prime["regions"][reg], multi["regions"][reg]
        if p["rain_mm"] > 1:
            ch = 100 * (m["rain_mm"] - p["rain_mm"]) / p["rain_mm"]
            if abs(ch) >= 5:
                lines.append(f"{shock_name} changes {days}-day rain over {reg} by {ch:+.0f}% "
                             f"({category_name(p['departure_pct'])} → {category_name(m['departure_pct'])}).")
        dh = m["heat_cell_days"] - p["heat_cell_days"]
        if abs(dh) >= 3:
            lines.append(f"Heat-stress cell-days in {reg}: {p['heat_cell_days']} → {m['heat_cell_days']} ({dh:+d}).")
    d = multi["deficit_share"] - prime["deficit_share"]
    if np.isfinite(d) and abs(d) >= 2:
        lines.append(f"Share of the farm belt in rain deficit: {prime['deficit_share']:.0f}% → {multi['deficit_share']:.0f}%.")
    for belt in prime["wind"]:
        a, b = prime["wind"][belt], multi["wind"][belt]
        if a > 0.01 and abs(b - a) / a >= 0.05:
            lines.append(f"{belt}: wind capacity factor {100 * a:.0f}% → {100 * b:.0f}% ({100 * (b - a) / a:+.0f}%).")
    return lines or ["No large impact differences between the two timelines over this period."]
