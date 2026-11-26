"""Pick evaluation windows algorithmically (no hardcoded dates), mirroring the judge's 5 hidden categories.

A window is the index t of the LAST input day: inputs are days t-2..t, truth is t+1..t+10.
"""
from __future__ import annotations

import numpy as np
from monsoon_r1 import contract as C

from train.data import year_mask

PER_YEAR = 5          # windows per category per year
MIN_GAP = 7           # days between chosen windows
STEPS = 10


def _box(lat0, lat1, lon0, lon1):
    return C.box_mask((lat0, lat1, lon0, lon1))


KERALA = _box(8, 13, 74, 78)
NW_INDIA = _box(28, 37, 70, 80)


def _months(dates):
    return dates // 100 % 100


def _pick(score: np.ndarray, cand: np.ndarray, n: int) -> list:
    """Greedy top-n by score among candidate indices, at least MIN_GAP days apart."""
    order = cand[np.argsort(-score[cand])]
    out = []
    for i in order:
        if all(abs(int(i) - j) >= MIN_GAP for j in out):
            out.append(int(i))
        if len(out) == n:
            break
    return sorted(out)


def select(data, dates, static, clim_slots_data, years) -> dict:
    """Returns {category: [t, ...]} for the given years. clim_slots_data = climatology value for each day [N,6,32,36]."""
    n = len(dates)
    valid = np.zeros(n, bool); valid[2:n - STEPS] = True
    in_years = year_mask(dates, years) & valid
    mon = _months(dates)
    land = static[0] > 0.5
    ocean = ~land
    tp = data[:, 1]
    fut = lambda arr, k: np.stack([np.roll(arr, -j, axis=0) for j in range(1, k + 1)]).mean(axis=0)   # mean over t+1..t+k
    out = {}
    out["general"] = [int(i) for i in np.where(in_years)[0][::5]]

    per_year = {}
    for y in range(years[0], years[1] + 1):
        yr = in_years & (dates // 10000 == y)
        per_year[y] = yr

    kerala = tp[:, KERALA].mean(axis=1)
    rise = fut(kerala, 5) - np.stack([np.roll(kerala, j) for j in range(5)]).mean(axis=0)
    heavy = (tp > 50.0).reshape(n, -1).sum(axis=1).astype("f8")
    heavy_fut = fut(heavy, 8)
    t_anom = (data[:, 0] - clim_slots_data[:, 0])[:, land].mean(axis=1)
    heat_fut = fut(t_anom, 5)
    msl_min = -data[:, 4][:, ocean].min(axis=1)
    cyc_fut = np.stack([np.roll(msl_min, -j) for j in range(1, 6)]).max(axis=0)
    wd = tp[:, NW_INDIA].mean(axis=1)
    wd_fut = fut(wd, 5)

    rules = {
        "onset": (rise, (mon == 5) | (mon == 6)),
        "heavy_rain": (heavy_fut, (mon >= 6) & (mon <= 9)),
        "heatwave": (heat_fut, (mon >= 4) & (mon <= 6)),
        "cyclone": (cyc_fut, ((mon >= 4) & (mon <= 6)) | (mon >= 10)),
        "western_disturbance": (wd_fut, (mon == 12) | (mon <= 2)),
    }
    for name, (score, season) in rules.items():
        picks = []
        for y, yr in per_year.items():
            cand = np.where(yr & season)[0]
            picks += _pick(score, cand, PER_YEAR)
        out[name] = sorted(picks)
    return out
