"""Grid, variables, places and calendar helpers for the dashboard."""
from __future__ import annotations

import math

import numpy as np

LAT = np.arange(6.5, 37.5 + 1e-9, 1.0)
LON = np.arange(65.5, 100.5 + 1e-9, 1.0)

# colour scales chosen for the subject: rain runs from dry paper to monsoon teal to storm indigo
RAIN = [[0, "#F7FAFB"], [0.08, "#CFE6E4"], [0.25, "#7FC1C0"], [0.5, "#1E8C94"], [0.75, "#24578F"], [1, "#2A1E6B"]]
DIVERGING = [[0, "#1F4E8C"], [0.25, "#8DB3D9"], [0.5, "#F7F7F5"], [0.75, "#E59A7A"], [1, "#A7262E"]]

# index, label, display unit, physical -> display conversion, colour scale
VARS = {
    "Rain": (1, "mm/day", lambda x: x, RAIN),
    "Temperature": (0, "°C", lambda x: x - 273.15, "RdYlBu_r"),
    "Moisture": (5, "kg/m²", lambda x: x, "YlGnBu"),
    "Pressure": (4, "hPa", lambda x: x / 100.0, "Cividis"),
    "Wind, east–west": (2, "m/s", lambda x: x, DIVERGING),
    "Wind, north–south": (3, "m/s", lambda x: x, DIVERGING),
}
CHANNEL_NAMES = ["t2m", "tp", "u10", "v10", "msl", "tcwv"]

CITIES = {"Delhi": (28.6, 77.2), "Mumbai": (19.1, 72.9), "Kolkata": (22.6, 88.4), "Chennai": (13.1, 80.3),
          "Bengaluru": (13.0, 77.6), "Guwahati": (26.1, 91.7), "Bhubaneswar": (20.3, 85.8), "Ahmedabad": (23.0, 72.6)}

# approximate IMD homogeneous regions as lat/lon boxes (lat0, lat1, lon0, lon1)
REGIONS = {"North-West India": (24, 32, 68, 78), "Central India": (18, 26, 74, 86),
           "South Peninsula": (8, 18, 74, 82), "East & North-East": (20, 28, 84, 97)}
WIND_BELTS = {"Gujarat wind belt": (20, 24.5, 68, 74.5), "Tamil Nadu wind belt": (8, 13.5, 76.5, 80.5)}
BOX_BAY_OF_BENGAL = (8.0, 20.0, 82.0, 94.0)
BOX_ARABIAN_SEA = (8.0, 20.0, 65.0, 75.0)


def cell(lat: float, lon: float):
    return int(np.abs(LAT - lat).argmin()), int(np.abs(LON - lon).argmin())


def box_mask(box) -> np.ndarray:
    la0, la1, lo0, lo1 = box
    return ((LAT >= la0) & (LAT <= la1))[:, None] & ((LON >= lo0) & (LON <= lo1))[None, :]


def lat_weights() -> np.ndarray:
    w = np.cos(np.deg2rad(LAT)); return (w / w.mean())[:, None] * np.ones((1, len(LON)))


# --- calendar (same convention as the API: [sin, cos] of 2*pi*doy/365 for the last input day) -----------------
def sincos(doy: float):
    a = 2 * math.pi * doy / 365.0
    return math.sin(a), math.cos(a)


def doy_from_sincos(s, c) -> float:
    d = (math.atan2(s, c) % (2 * math.pi)) * 365.0 / (2 * math.pi)
    return 365.0 if d < 0.5 else d


def clim_slot(doy: float) -> int:
    d = int(round(doy)) % 365
    d = 365 if d == 0 else d
    return d - 1 if d <= 59 else d


def future_slots(sc, steps):
    d0 = doy_from_sincos(*sc)
    return [clim_slot(d0 + k) for k in range(1, steps + 1)]


def month_of(doy: float) -> int:
    """1..12 for a day of year (non-leap numbering)."""
    d = int(round(doy)) % 365 or 365
    for m, n in enumerate([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], 1):
        if d <= n:
            return m
        d -= n
    return 12


def day_label(doy: float) -> str:
    months = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    d = int(round(doy)) % 365 or 365
    for m, n in enumerate(months):
        if d <= n:
            return f"{d} {names[m]}"
        d -= n
    return "31 Dec"
