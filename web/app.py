"""MonsoonVerse web app: the map-centred simulation interface and its small JSON backend.

It never imports the model. Every forecast comes from the inference server over HTTP (address and route in
dashboard/config.json, overridable with SIM_URL); this process only prepares starting states, builds scenario changes,
and turns rollouts into impact numbers with the helpers in dashboard/.

    python serve.py --port 8000                       # the simulator
    python -m web.app --port 8501                     # the web app  ->  http://localhost:8501
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import client, ensemble, geo, impact, physics, shocks, soil  # noqa: E402

HERE = Path(__file__).parent
STATIC = HERE / "static"

# ---- resources loaded once --------------------------------------------------------------------------------------
_st = np.load(ROOT / "weights" / "static.npz")
STATIC_FIELDS = {"land_sea_mask": _st["land_sea_mask"], "orography_m": _st["orography_m"]}
LAND = STATIC_FIELDS["land_sea_mask"] > 0.5
FARM = impact.farm_mask(STATIC_FIELDS)
CLIM = np.load(ROOT / "weights" / "climatology.npy")
STD = np.array(json.loads((ROOT / "weights" / "stats.json").read_text())["std"], "f4")
SOIL_CLIM = soil.climatological_soil(CLIM)
_sc = np.load(ROOT / "dashboard" / "showcase.npz", allow_pickle=False)
CASES = {"labels": [str(x) for x in _sc["labels"]], "inits": _sc["inits"].astype("f4"), "doys": _sc["doys"].astype(float)}
GEO = json.loads((ROOT / "dashboard" / "assets" / "india_geo.json").read_text())
CAL_FILE = ROOT / "dashboard" / "assets" / "rain_chance_calibration.json"
CAL = json.loads(CAL_FILE.read_text()) if CAL_FILE.exists() else None
NC_PATH = os.environ.get("MONSOON_NC", client.CFG.get("nc_path", ""))

CASE_NOTES = {
    "Monsoon onset": "The days the monsoon rains reach Kerala.",
    "Heavy monsoon rain": "A very wet spell in the middle of the monsoon.",
    "Pre-monsoon heatwave": "An unusually hot spell before the monsoon.",
    "Cyclone season low": "A deep low-pressure system over the sea.",
    "Winter western disturbance": "A winter storm bringing rain and snow to North India.",
}
PRESETS = [
    {"id": "monsoon_stall", "name": "Weaker monsoon winds", "detail": "Arabian Sea winds 40% weaker", "benchmark": True,
     "box": geo.BOX_ARABIAN_SEA, "layer": "rain"},
    {"id": "warm_ocean", "name": "Warmer Bay of Bengal", "detail": "+3 °C and 15% more moisture", "benchmark": True,
     "box": geo.BOX_BAY_OF_BENGAL, "layer": "temp"},
    {"id": "heat_dome", "name": "Rajasthan heat dome", "detail": "+3 °C over Rajasthan", "benchmark": False,
     "circle": [27.0, 72.5, 2.5], "layer": "temp"},
    {"id": "moisture_surge", "name": "Ganges moisture surge", "detail": "+10 kg/m² water vapour", "benchmark": False,
     "circle": [26.0, 83.0, 2.5], "layer": "rain"},
    {"id": "depression", "name": "Bay of Bengal low", "detail": "−5 hPa, like a depression", "benchmark": False,
     "circle": [17.0, 88.0, 2.0], "layer": "pressure"},
]
PHYS_REGIONS = {"stall_rain": physics.WEST_COAST, "stall_coast_wind": physics.GHATS_INLAND, "warm_rain": physics.BAY,
                "warm_pressure": physics.BAY, "heat_low": physics.RAJASTHAN, "heat_relaxes": physics.RAJASTHAN,
                "moisture_rain": physics.GANGETIC, "depression_cyclonic": (14.0, 20.0, 85.0, 91.0),
                "antisymmetric": physics.BAY, "proportional": physics.RAJASTHAN, "no_drift": (6.5, 37.5, 65.5, 100.5)}
PHYS_SHOCK = {"stall_rain": "monsoon_stall", "stall_coast_wind": "monsoon_stall", "warm_rain": "warm_ocean",
              "warm_pressure": "warm_ocean", "heat_low": "heat_dome", "heat_relaxes": "heat_dome",
              "moisture_rain": "moisture_surge", "depression_cyclonic": "depression", "antisymmetric": "warm_ocean",
              "proportional": "heat_dome", "no_drift": None}


def b64(a) -> str:
    return base64.b64encode(np.ascontiguousarray(np.nan_to_num(np.asarray(a, "<f4"), nan=-9999.0)).tobytes()).decode()


def _round_rings(rings):
    return [[[round(x, 2), round(y, 2)] for x, y in r] for r in rings]


@lru_cache(maxsize=1)
def _nc():
    import xarray as xr
    ds = xr.open_dataset(NC_PATH)
    return ds, ds["time"].values.astype("datetime64[D]")


def start_state(case: int | None, date: str | None):
    """(init [3,6,32,36], day of year of the last observed day, label)."""
    if date:
        if not (NC_PATH and Path(NC_PATH).exists()):
            raise HTTPException(400, "Any-date mode needs the organisers' NetCDF file (set MONSOON_NC).")
        ds, days = _nc()
        try:
            when = np.datetime64(date, "D")
        except ValueError:
            raise HTTPException(400, f"{date!r} is not a date; use YYYY-MM-DD.") from None
        hit = np.where(days == when)[0]
        if not len(hit) or hit[0] < 2:
            raise HTTPException(400, f"No data for {date}.")
        t = int(hit[0])
        d = days[t].astype(object)
        return ds["data"].values[t - 2:t + 1].astype("f4"), float(d.timetuple().tm_yday), d.strftime("%d %b %Y")
    i = int(case or 0)
    if not 0 <= i < len(CASES["labels"]):
        raise HTTPException(400, "Unknown starting case.")
    return CASES["inits"][i], float(CASES["doys"][i]), CASES["labels"][i]


@lru_cache(maxsize=48)
def _normal(key, steps):
    init, doy, _ = start_state(*key)
    out, ms = client.simulate(init, geo.sincos(doy), steps, None)
    return out, ms


def build_shock(spec: dict | None, last: np.ndarray, key=None, steps: int = 10):
    if not spec:
        return None, None
    if spec.get("trace"):
        t = spec["trace"]
        steps = min(steps, MAX_TRACE_DAYS)
        tr = trace_core(key, steps, int(t.get("var", 1)), round(float(t.get("lat", 19)), 2),
                        round(float(t.get("lon", 73)), 2), int(t.get("radius", 1)))
        k = int(np.clip(int(t.get("day", 1)) - 1, 0, steps - 1))
        sign = 1.0 if float(t.get("sign", 1)) >= 0 else -1.0
        d = sign * nudge(tr["infl"][k], tr["typical"], float(np.clip(float(t.get("size", NUDGE_SIZE)), 0.25, 2.0)))
        word = ("higher" if sign > 0 else "lower") if tr["var"] == 4 else ("more" if sign > 0 else "less")
        return d.astype("f4"), f"Traced nudge: {word} {VAR_NAMES[tr['var']]} near {tr['place']}, day {k + 1}"
    if spec.get("preset"):
        d = shocks.preset(spec["preset"], last) * float(spec.get("strength", 1.0))
        name = next((p["name"] for p in PRESETS if p["id"] == spec["preset"]), spec["preset"])
        return d.astype("f4"), name
    c = spec.get("custom") or {}
    changes = c.get("changes") or [{"var": c.get("var", "t2m"), "amount": c.get("amount", 3)}]
    lat, lon = float(c.get("lat", 20)), float(c.get("lon", 80))
    radius = float(np.clip(float(c.get("radius", 3)), 1.0, 8.0))
    d, names = np.zeros((6, 32, 36), "f4"), []
    for ch in changes:
        var = ch.get("var")
        if var not in CUSTOM_LIMIT:
            raise HTTPException(400, f"Unknown variable {var!r}.")
        lim = CUSTOM_LIMIT[var]
        amount = float(np.clip(float(ch.get("amount", 0)), -lim, lim))
        if amount:
            d += shocks.custom(last, lat, lon, radius, var, amount, False)
            names.append(CUSTOM_LABEL[var])
    if not names:
        return None, None
    return d, "Your scenario (" + (" and ".join(names) if len(names) <= 2 else ", ".join(names[:-1]) + " and " + names[-1]) + ")"


# Largest change per variable in Design your own (physical units; pressure in Pa). Beyond these the model's starting
# state is already at its limit of how unusual weather can be (6 typical departures), so a bigger change would do
# nothing more, and a rain change much above this can push the response past what is physically sensible.
CUSTOM_LIMIT = {"t2m": 10.0, "tp": 30.0, "u10": 8.0, "v10": 8.0, "msl": 1000.0, "tcwv": 15.0}
CUSTOM_LABEL = {"t2m": "temperature", "tp": "rain", "u10": "east–west wind", "v10": "north–south wind",
                "msl": "pressure", "tcwv": "moisture"}


# ---- trace the source -------------------------------------------------------------------------------------------
VAR_NAMES = ["temperature", "rain", "east–west wind", "north–south wind", "pressure", "moisture"]
# Influence is measured per typical day-to-day departure from normal, so variables and places compare fairly. The
# simulator reports the model's own per-square value; if it cannot (the fallback model), this India-wide value is used
# (std of daily departures from the normal for the date, 2005-2020): K, mm/day, m/s, m/s, Pa, kg/m2.
ANOM_STD = np.array([1.72, 6.20, 1.51, 1.37, 281.0, 6.06], "f4")
NUDGE_SIZE = 0.5            # the traced nudge peaks at this many typical departures
KM_PER_CELL = 111.0
MAX_TRACE_DAYS = 14        # the simulator traces up to 14 days ahead


def place_name(lat: float, lon: float) -> str:
    """The nearest listed city if it is close, otherwise the state, sea or neighbouring country."""
    name, (la, lo) = min(geo.CITIES.items(), key=lambda kv: (kv[1][0] - lat) ** 2 + ((kv[1][1] - lon) * 0.93) ** 2)
    if np.hypot(la - lat, (lo - lon) * 0.93) * KM_PER_CELL < 160:
        return name
    return region_of(*geo.cell(lat, lon))


def region_of(i: int, j: int) -> str:
    """Readable name for a grid square: the Indian state, or a sea or neighbouring country (approximate)."""
    st = GEO["cell_state"][i][j]
    if st:
        return st
    lat, lon = float(geo.LAT[i]), float(geo.LON[j])
    if not LAND[i, j]:
        if lon < 77.5:
            return "Arabian Sea"
        if lat < 9.5 and lon < 80.5:
            return "Indian Ocean"
        return "Andaman Sea" if lon >= 94.5 and lat < 16.5 else "Bay of Bengal"
    if lat < 10.5 and 79.0 <= lon <= 82.5:
        return "Sri Lanka"
    if lon < 75.5:
        return "Pakistan"
    if lon >= 92.5 and lat < 28.5:
        return "Myanmar"
    if 88.0 <= lon < 92.5 and lat < 26.8:
        return "Bangladesh"
    if lat >= 30.5 or (lon >= 88.0 and lat >= 26.8):
        return "Tibet and the Himalaya"
    if 80.0 <= lon < 88.5 and 26.0 <= lat < 30.5:
        return "Nepal"
    return "Neighbouring land"


REGIONS = [[region_of(i, j) for j in range(36)] for i in range(32)]
EDGE = np.zeros((32, 36), bool)             # the outermost squares stand in for weather arriving from off the map
EDGE[0, :] = EDGE[-1, :] = EDGE[:, 0] = EDGE[:, -1] = True


def target_cells(lat: float, lon: float, radius: int):
    ci, cj = geo.cell(lat, lon)
    cells = [(i, j) for i in range(max(0, ci - radius), min(32, ci + radius + 1))
             for j in range(max(0, cj - radius), min(36, cj + radius + 1))
             if (i - ci) ** 2 + (j - cj) ** 2 <= radius ** 2 + 0.5]
    return ci, cj, cells


def nudge(infl_k: np.ndarray, typical: np.ndarray, size: float) -> np.ndarray:
    """The change that moves the target most for its size: proportional to each square's influence, peaking at `size`
    typical departures. infl_k [6,32,36] = gradient x typical."""
    peak = float(np.abs(infl_k).max())
    if peak <= 0:
        return np.zeros_like(infl_k)
    return size * typical * infl_k / peak


@lru_cache(maxsize=24)
def trace_core(key, steps: int, var: int, lat: float, lon: float, radius: int):
    init, doy, label = start_state(*key)
    ci, cj, cells = target_cells(lat, lon, radius)
    vals, grad, typical, per_day, ms = client.sensitivity(init, geo.sincos(doy), steps, var, cells)
    if typical is None:
        typical = np.broadcast_to(ANOM_STD[:, None, None], (6, 32, 36)).astype("f4")
    infl = grad * typical[None]                      # target change for a typical departure of each variable, per square
    return {"vals": vals, "grad": grad, "infl": infl, "typical": typical, "per_day": per_day, "ms": ms, "cells": cells, "ci": ci, "cj": cj,
            "var": var, "place": place_name(lat, lon), "label": label}


def _compass(dx, dy):
    if np.hypot(dx, dy) < 0.6:
        return ""
    names = ["east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast"]
    return names[int(np.round(np.degrees(np.arctan2(dy, dx)) / 45.0)) % 8]


def trace_summary(tr, size: float):
    infl, cells, per_day = tr["infl"], tr["cells"], tr["per_day"]
    ii, jj = np.meshgrid(np.arange(32), np.arange(36), indexing="ij")
    tm = np.zeros((32, 36), bool)
    dist = np.full((32, 36), 99)                     # grid squares (Chebyshev) from the nearest target square
    for i, j in cells:
        tm[i, j] = True
        dist = np.minimum(dist, np.maximum(abs(ii - i), abs(jj - j)))
    lat0 = float(np.mean([geo.LAT[i] for i, _ in cells])); lon0 = float(np.mean([geo.LON[j] for _, j in cells]))
    kx = np.cos(np.deg2rad(lat0))
    days = []
    for k in range(infl.shape[0]):
        a = np.abs(infl[k])
        mag = a.sum(0)
        tot = float(mag.sum())
        if tot <= 0:
            days.append(None)
            continue
        by_reg = {}
        for i, j in zip(*np.nonzero(mag > 1e-3 * mag.max())):
            by_reg[REGIONS[i][j]] = by_reg.get(REGIONS[i][j], 0.0) + float(mag[i, j])
        w = mag / tot
        dy = float((w * (geo.LAT[:, None] - lat0)).sum()); dx = float((w * (geo.LON[None, :] - lon0)).sum()) * kx
        reach = per_day * (k + 1)
        p = nudge(infl[k], tr["typical"], size)
        days.append({
            "shares": (a.sum((1, 2)) / tot * 100).tolist(),
            "sources": [{"name": n, "share": v / tot * 100} for n, v in sorted(by_reg.items(), key=lambda kv: -kv[1])[:5]],
            "centre_km": float(np.hypot(dx, dy) * KM_PER_CELL), "centre_dir": _compass(dx, dy),
            "local_pct": float(mag[tm].sum() / tot * 100),
            "edge_pct": float(mag[EDGE].sum() / tot * 100),
            "reach_cells": reach,
            "inside_pct": float(mag[dist <= reach].sum() / tot * 100) if reach else 100.0,
            "farthest_km": float(dist[mag > 1e-6 * mag.max()].max() * KM_PER_CELL),
            "predicted": float((tr["grad"][k] * p).sum()),
            "nudge_peak": [float(np.abs(p[c]).max()) for c in range(6)],
        })
    return days


def world_summary(roll, init, doy, clim_fut):
    s = impact.summary(roll, clim_fut, STATIC_FIELDS)
    sp = soil.run(roll, init, doy, SOIL_CLIM, geo.clim_slot)
    w = geo.lat_weights()[:, None] * LAND
    rain_daily = [float((d[1] * w).sum() / w.sum()) for d in roll]
    heat_daily = [float((((d[0] - c[0]) >= 4.5) | (d[0] >= 308.15))[LAND].mean() * 100) for d, c in zip(roll, clim_fut)]
    states = soil.by_state(sp, GEO["cell_state"], FARM)
    return {
        "kpi": {
            "rain_mm": float(np.mean(rain_daily)),
            "deficit_share": float(np.nan_to_num(s["deficit_share"])),
            "heat_days": int(s["heat_days"].sum()),
            "flood_squares": int(s["flood"].sum()),
            "monsoon_wind": float(s["monsoon_index"]),
            "farm_stress": float((sp["stress"][FARM] > 0.5).mean() * 100),
            "soil": float(sp["end"][FARM].mean() * 100),
            "soil_anomaly": float(sp["anomaly"][FARM].mean() * 100),
            "too_dry": float(sp["too_dry_to_sow"][FARM].mean() * 100),
        },
        "daily": {"rain": rain_daily, "heat": heat_daily,
                  "soil": [float(r[FARM].mean() * 100) for r in sp["rel"]]},
        "wind": s["wind"], "regions": s["regions"], "states": states, "sowing_window": sp["sowing_window"],
        "maps": {"category": b64(s["category"]), "heat_days": b64(s["heat_days"]), "flood": b64(s["flood"]),
                 "soil": b64(np.where(LAND, sp["rel"], np.nan)), "stress": b64(np.where(LAND, sp["stress"], np.nan)),
                 "soil_anomaly": b64(np.where(LAND, sp["anomaly"], np.nan))},
    }


def ripple(prime, multi, delta):
    from dashboard.plots import ripple as _ripple
    energy = (((multi - prime) / STD[None, :, None, None]) ** 2).sum(1)
    area, reach, outside = _ripple(energy, shocks.support(delta))
    return {"area": area, "reach_km": reach, "outside_pct": outside}


def state_lines(p, m):
    rows_m = {r["state"]: r for r in m["states"]}
    ch = []
    for r in p["states"]:
        q = rows_m.get(r["state"])
        if q:
            ch.append((abs(q["stressed_share"] - r["stressed_share"]) + 100 * abs(q["soil"] - r["soil"]), r, q))
    ch.sort(key=lambda t: -t[0])
    return [f"{r['state']}: farmland under water stress {r['stressed_share']:.0f}% → {q['stressed_share']:.0f}%, "
            f"soil moisture {100 * r['soil']:.0f}% → {100 * q['soil']:.0f}%." for c, r, q in ch[:3] if c >= 1]


# ---- API --------------------------------------------------------------------------------------------------------
app = FastAPI(title="MonsoonVerse", docs_url=None, redoc_url=None)


class RunReq(BaseModel):
    case: int | None = 0
    date: str | None = None
    steps: int = 10
    shock: dict | None = None


class TraceReq(BaseModel):
    case: int | None = 0
    date: str | None = None
    steps: int = 10
    var: int = 1
    lat: float = 19.0
    lon: float = 73.0
    radius: int = 1
    size: float = NUDGE_SIZE


class EnsReq(BaseModel):
    case: int | None = 0
    date: str | None = None
    steps: int = 10
    members: int = 20
    amp: float = ensemble.DEFAULT_AMP


class PhysReq(BaseModel):
    case: int | None = 0
    date: str | None = None


@app.get("/api/meta")
def meta():
    h = client.health()
    nc_ok = bool(NC_PATH and Path(NC_PATH).exists())
    exam = (ROOT / "docs" / "PHYSICS_EXAM.md")
    return {
        "server": {"ok": bool(h and h.get("status") == "ready"), "model": (h or {}).get("model_name"), "url": client.BASE},
        "grid": {"lat": geo.LAT.tolist(), "lon": geo.LON.tolist()},
        "land": b64(STATIC_FIELDS["land_sea_mask"]),
        "geo": {"india": _round_rings(GEO["india"]), "neighbours": _round_rings(GEO["neighbours"]),
                "states": {k: _round_rings(v) for k, v in GEO["states"].items()}, "cell_state": GEO["cell_state"]},
        "cities": [{"name": n, "lat": la, "lon": lo} for n, (la, lo) in geo.CITIES.items()],
        "cases": [{"id": i, "label": lab, "kind": lab.split(" · ")[0], "date": lab.split(" · ")[-1],
                   "note": CASE_NOTES.get(lab.split(" · ")[0], "")} for i, lab in enumerate(CASES["labels"])],
        "any_date": nc_ok,
        "presets": PRESETS,
        "tests": [{"id": t[0], "name": t[1], "why": t[2], "unit": t[4], "months": list(t[6]),
                   "region": PHYS_REGIONS.get(t[0]), "shock": PHYS_SHOCK.get(t[0])} for t in physics.TESTS],
        "calibration": CAL,
        "exam_overall": _exam_overall(exam),
    }


def _exam_overall(p: Path):
    if not p.exists():
        return None
    import re
    m = re.findall(r"\*\*(\d+)%\*\*", p.read_text(encoding="utf-8").splitlines()[-1])
    return {"twin": int(m[0]), "fallback": int(m[1])} if len(m) >= 2 else None


@app.post("/api/run")
def run(req: RunReq):
    steps = int(np.clip(req.steps, 1, 30))
    key = (req.case, req.date)
    init, doy, label = start_state(*key)
    sc = geo.sincos(doy)
    t0 = time.perf_counter()
    try:
        prime, prime_ms = _normal(key, steps)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"The simulator did not answer at {client.BASE}: {type(e).__name__}")
    clim_fut = CLIM[geo.future_slots(sc, steps)]
    delta, shock_name = build_shock(req.shock, init[-1], key, steps)
    out = {"label": label, "doy": doy, "steps": steps,
           "dates": [geo.day_label(doy + k) for k in range(-2, steps + 1)],
           "init": b64(init), "normal": b64(prime), "normal_ms": prime_ms,
           "climatology": b64(clim_fut),
           "worlds": {"normal": world_summary(prime, init, doy, clim_fut)}}
    if delta is not None:
        multi, multi_ms = client.simulate(init, sc, steps, delta)
        out.update({"whatif": b64(multi), "whatif_ms": multi_ms, "delta": b64(delta), "shock_name": shock_name,
                    "ripple": ripple(prime, multi, delta)})
        out["worlds"]["whatif"] = world_summary(multi, init, doy, clim_fut)
        ip = impact.summary(prime, clim_fut, STATIC_FIELDS); im = impact.summary(multi, clim_fut, STATIC_FIELDS)
        out["insights"] = [s for s in impact.insight(ip, im, shock_name, steps)] + \
            state_lines(out["worlds"]["normal"], out["worlds"]["whatif"])
    out["total_ms"] = (time.perf_counter() - t0) * 1000
    return out


@app.post("/api/ensemble")
def run_ensemble(req: EnsReq):
    steps = int(np.clip(req.steps, 1, 30)); n = int(np.clip(req.members, 5, 50))
    amp = float(np.clip(req.amp, 0.05, 0.5)) if np.isfinite(req.amp) else ensemble.DEFAULT_AMP
    init, doy, _ = start_state(req.case, req.date)
    sc = geo.sincos(doy)
    t0 = time.perf_counter()
    ens = np.stack(client.simulate_many(ensemble.members(init, n, amp, STD), sc, steps))
    raw = (ens[:, :, 1] > 10).mean(0)
    rain = np.asarray(CAL["observed"])[np.clip(np.digitize(raw, CAL["edges"]) - 1, 0, len(CAL["observed"]) - 1)] if CAL else raw
    clim_fut = CLIM[geo.future_slots(sc, steps)]
    heat = (((ens[:, :, 0] - clim_fut[None, :, 0]) >= 4.5) | (ens[:, :, 0] >= 308.15)).mean(0)
    spread = ens[:, :, 0].std(0)
    w = geo.lat_weights()[:, None] * LAND
    land_mean = lambda f: [float((d * w).sum() / w.sum()) for d in f]
    return {"members": n, "amp": amp, "calibrated": CAL is not None,
            "rain_chance": b64(rain * 100), "heat_chance": b64(heat * 100), "t_spread": b64(spread),
            "daily": {"rain_area": [float((r >= 0.4)[LAND].mean() * 100) for r in rain],
                      "heat_area": [float((h >= 0.5)[LAND].mean() * 100) for h in heat],
                      "spread": land_mean(spread),
                      "rain_lo": [float(np.percentile([(m[1] * w).sum() / w.sum() for m in ens[:, k]], 10)) for k in range(steps)],
                      "rain_hi": [float(np.percentile([(m[1] * w).sum() / w.sum() for m in ens[:, k]], 90)) for k in range(steps)]},
            "ms": (time.perf_counter() - t0) * 1000}


@app.post("/api/trace")
def run_trace(req: TraceReq):
    steps = int(np.clip(req.steps, 1, MAX_TRACE_DAYS)); var = int(np.clip(req.var, 0, 5)); radius = int(np.clip(req.radius, 0, 3))
    size = float(np.clip(req.size, 0.25, 2.0))
    if not (6.0 <= req.lat <= 38.0 and 65.0 <= req.lon <= 101.0):
        raise HTTPException(400, "Pick a point inside the map.")
    t0 = time.perf_counter()
    try:
        tr = trace_core((req.case, req.date), steps, var, round(req.lat, 2), round(req.lon, 2), radius)
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(503, f"The simulator could not trace this ({type(e).__name__}). Is it running at {client.BASE}?")
    return {"var": var, "var_name": VAR_NAMES[var], "place": tr["place"], "cells": tr["cells"],
            "centre": [tr["ci"], tr["cj"]], "steps": steps, "cells_per_day": tr["per_day"], "size": size,
            "values": tr["vals"].tolist(), "influence": b64(tr["infl"]),
            "days": trace_summary(tr, size), "server_ms": tr["ms"], "ms": (time.perf_counter() - t0) * 1000}


@app.post("/api/physics")
def run_physics(req: PhysReq):
    init, doy, _ = start_state(req.case, req.date)
    month = geo.month_of(doy)
    sim = lambda i, s, n, p=None: client.simulate(i, s, n, p)[0]
    t0 = time.perf_counter()
    res = physics.run(sim, init, geo.sincos(doy), LAND)
    months = {t[0]: t[6] for t in physics.TESTS}
    return {"month": month, "ms": (time.perf_counter() - t0) * 1000,
            "results": [{"id": tid, "name": name, "value": None if not np.isfinite(v) else float(v), "unit": unit,
                         "passed": ok, "why": why, "in_season": month in months[tid]}
                        for tid, name, v, unit, ok, why in res]}


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})


app.mount("/static", StaticFiles(directory=STATIC), name="static")
app.mount("/fonts", StaticFiles(directory=ROOT / "dashboard" / "static" / "fonts"), name="fonts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--host", default="0.0.0.0")
    a = ap.parse_args()
    print(f"MonsoonVerse: http://localhost:{a.port}  (simulator at {client.BASE})", flush=True)
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")
