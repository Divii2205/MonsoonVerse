"""Physics exam: does the twin respond to shocks in the physically expected DIRECTION?

Each test applies a shock, compares the shocked and normal rollouts, and checks the sign (or size) of one physically
meaningful number. Used live in the dashboard (one starting day) and by eval/physics_exam.py (many starting days).
`sim(init, sincos, steps, perturbation)` is any simulator that returns [steps, 6, 32, 36] in physical units.
"""
from __future__ import annotations

import numpy as np

from .geo import LAT, LON, box_mask
from .shocks import gaussian, preset

WEST_COAST = (8.0, 21.0, 72.0, 77.5)          # Western Ghats and the Konkan/Malabar coast
GHATS_INLAND = (8.0, 21.0, 75.5, 78.5)        # just east of the benchmark Arabian Sea box (which ends at 75°E)
BAY = (8.0, 20.0, 82.0, 94.0)                 # the benchmark Bay of Bengal box
RAJASTHAN = (24.5, 29.5, 69.0, 76.0)
GANGETIC = (24.0, 28.0, 78.0, 88.0)
DEPRESSION = (17.0, 88.0)                     # centre of the low-pressure test

MONSOON = (6, 7, 8, 9)
PRE_MONSOON = (3, 4, 5, 6)
ANY = tuple(range(1, 13))


def _mean(field, box, land=None):
    m = box_mask(box)
    if land is not None:
        m = m & land
    return float(field[..., m].mean())


def _circulation(du, dv, lat0, lon0, r=3):
    """Anticlockwise circulation of the wind change around a square of half-width r cells (> 0 = cyclonic, NH)."""
    i = int(np.abs(LAT - lat0).argmin()); j = int(np.abs(LON - lon0).argmin())
    south = du[i - r, j - r:j + r + 1].mean(); north = du[i + r, j - r:j + r + 1].mean()
    west = dv[i - r:i + r + 1, j - r].mean(); east = dv[i - r:i + r + 1, j + r].mean()
    return float((south - north) + (east - west))


def _diff(sim, init, sc, steps, delta):
    return sim(init, sc, steps, delta) - sim(init, sc, steps, None)


def t_stall_rain(sim, init, sc, land):
    d = _diff(sim, init, sc, 5, preset("monsoon_stall", init[-1]))
    return _mean(d[:, 1], WEST_COAST, land)


def t_stall_coast_wind(sim, init, sc, land):
    """Change in wind speed over west-coast land on day 2 (the shock itself is applied over the sea)."""
    base = sim(init, sc, 2, None); shock = sim(init, sc, 2, preset("monsoon_stall", init[-1]))
    speed = lambda r: np.hypot(r[1, 2], r[1, 3])
    return _mean(speed(shock) - speed(base), GHATS_INLAND, land)


def t_warm_rain(sim, init, sc, land):
    d = _diff(sim, init, sc, 3, preset("warm_ocean", init[-1]))
    return _mean(d[:, 1], BAY)


def t_warm_pressure(sim, init, sc, land):
    d = _diff(sim, init, sc, 5, preset("warm_ocean", init[-1]))
    return _mean(d[1:5, 4], BAY) / 100.0


def t_heat_low(sim, init, sc, land):
    d = _diff(sim, init, sc, 3, preset("heat_dome", init[-1]))
    return _mean(d[:, 4], RAJASTHAN) / 100.0


def t_heat_relaxes(sim, init, sc, land):
    d = _diff(sim, init, sc, 5, preset("heat_dome", init[-1]))
    return _mean(d[4, 0], RAJASTHAN) / max(_mean(d[0, 0], RAJASTHAN), 1e-6)


def t_moisture_rain(sim, init, sc, land):
    d = _diff(sim, init, sc, 3, preset("moisture_surge", init[-1]))
    return _mean(d[:, 1], GANGETIC)


def t_depression_cyclonic(sim, init, sc, land):
    d = _diff(sim, init, sc, 1, preset("depression", init[-1]))
    return _circulation(d[0, 2], d[0, 3], *DEPRESSION)


STD = np.array([13.46, 7.55, 2.90, 2.43, 619.0, 20.49], "f4")[:, None, None]   # stats.json, for unit-free comparison


def t_antisymmetric(sim, init, sc, land):
    dp = preset("warm_ocean", init[-1])
    keep = [0, 5]                     # the shocked variables; rain/wind respond non-linearly (rain cannot go below 0)
    a = (_diff(sim, init, sc, 1, dp)[0] / STD)[keep]; b = (_diff(sim, init, sc, 1, -dp)[0] / STD)[keep]
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def t_proportional(sim, init, sc, land):
    dp = preset("heat_dome", init[-1])
    a = np.linalg.norm(_diff(sim, init, sc, 1, dp)); b = np.linalg.norm(_diff(sim, init, sc, 1, 2 * dp))
    return float(b / max(a, 1e-12))


_CLIM = None


def _climatology():
    global _CLIM
    if _CLIM is None:
        from pathlib import Path
        _CLIM = np.load(Path(__file__).resolve().parents[1] / "weights" / "climatology.npy")
    return _CLIM


def t_no_drift(sim, init, sc, land):
    """30-day run: largest domain-mean departure from the seasonal normal of each date (K), after day 1."""
    from .geo import future_slots
    out = sim(init, sc, 30, None)
    if not np.isfinite(out).all():
        return float("inf")
    anom = (out[:, 0] - _climatology()[future_slots(sc, 30), 0]).mean(axis=(1, 2))
    return float(np.abs(anom).max())


# id, short name, what we expect and why, test function, unit, pass rule, months where the physics applies
TESTS = [
    ("stall_rain", "Weaker monsoon winds → less rain on the Western Ghats",
     "Onshore Arabian Sea winds lift moist air over the Ghats; weaker winds should mean less rain (days 1–5).",
     t_stall_rain, "mm/day", lambda v: v < 0, MONSOON),
    ("stall_coast_wind", "Weaker winds over the sea → weaker winds inland next day",
     "The shock is applied over the Arabian Sea only (west of 75°E); the slower air should reach the land east of it by day 2.",
     t_stall_coast_wind, "m/s", lambda v: v < 0, MONSOON),
    ("warm_rain", "Warmer, moister Bay → more rain over the Bay",
     "Warmer, wetter air is more unstable and rains more (days 1–3).",
     t_warm_rain, "mm/day", lambda v: v > 0, MONSOON + (10, 11)),
    ("warm_pressure", "Warmer Bay → lower pressure over the Bay",
     "Warm air rises and lowers surface pressure (days 2–5).",
     t_warm_pressure, "hPa", lambda v: v < 0, MONSOON + (10, 11)),
    ("heat_low", "Rajasthan heat patch → a local 'heat low'",
     "Heated land air expands and rises, so surface pressure falls (days 1–3).",
     t_heat_low, "hPa", lambda v: v < 0, PRE_MONSOON),
    ("heat_relaxes", "Heat patch fades over time",
     "Without a sustained source, an isolated warm patch mixes away: day-5 warming should be smaller than day 1.",
     t_heat_relaxes, "day 5 / day 1", lambda v: 0 <= v < 1, ANY),
    ("moisture_rain", "Extra moisture over the Ganges plains → more rain there",
     "More water vapour in monsoon air means more rain (days 1–3).",
     t_moisture_rain, "mm/day", lambda v: v > 0, MONSOON),
    ("depression_cyclonic", "Pressure dip → winds turn anticlockwise around it",
     "Around a low in the northern hemisphere winds circulate anticlockwise (cyclonic), day 1.",
     t_depression_cyclonic, "m/s", lambda v: v > 0, ANY),
    ("antisymmetric", "Opposite shock → opposite temperature and moisture response",
     "Cooling and drying the Bay should mirror warming and moistening it in those variables (correlation near −1). "
     "Rain is not expected to mirror: it is a threshold process and cannot go below zero.",
     t_antisymmetric, "correlation", lambda v: v < -0.8, ANY),
    ("proportional", "Double the shock → about double the response",
     "Small shocks should respond roughly in proportion (ratio 1.6–2.4).",
     t_proportional, "ratio", lambda v: 1.6 <= v <= 2.4, ANY),
    ("no_drift", "30 days without drifting away",
     "In a 30-day free run, India-average temperature should stay within 2 K of the normal for each date.",
     t_no_drift, "K", lambda v: v < 2.0, ANY),
]


def run(sim, init, sc, land, tests=TESTS):
    """Runs the tests for one starting state. Returns a list of (id, name, value, unit, passed, expectation)."""
    out = []
    for tid, name, why, fn, unit, ok, _months in tests:
        try:
            v = fn(sim, init, sc, land)
            out.append((tid, name, v, unit, bool(ok(v)), why))
        except Exception as e:  # report, never crash the page
            out.append((tid, name, float("nan"), unit, False, f"error: {type(e).__name__}"))
    return out
