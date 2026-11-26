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
        hit = np.where(days == np.datetime64(date))[0]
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


def build_shock(spec: dict | None, last: np.ndarray):
    if not spec:
        return None, None
    if spec.get("preset"):
        d = shocks.preset(spec["preset"], last) * float(spec.get("strength", 1.0))
        name = next((p["name"] for p in PRESETS if p["id"] == spec["preset"]), spec["preset"])
        return d.astype("f4"), name
    c = spec.get("custom") or {}
    var = c.get("var", "t2m")
    d = shocks.custom(last, float(c.get("lat", 20)), float(c.get("lon", 80)), float(c.get("radius", 3)), var,
                      float(c.get("amount", 3)), bool(c.get("relative", False)))
    label = {"t2m": "temperature", "tp": "rain", "u10": "east–west wind", "v10": "north–south wind",
             "msl": "pressure", "tcwv": "moisture"}.get(var, var)
    return d, f"Your {label} change"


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
    delta, shock_name = build_shock(req.shock, init[-1])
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
    init, doy, _ = start_state(req.case, req.date)
    sc = geo.sincos(doy)
    t0 = time.perf_counter()
    ens = np.stack(client.simulate_many(ensemble.members(init, n, float(req.amp), STD), sc, steps))
    raw = (ens[:, :, 1] > 10).mean(0)
    rain = np.asarray(CAL["observed"])[np.clip(np.digitize(raw, CAL["edges"]) - 1, 0, len(CAL["observed"]) - 1)] if CAL else raw
    clim_fut = CLIM[geo.future_slots(sc, steps)]
    heat = (((ens[:, :, 0] - clim_fut[None, :, 0]) >= 4.5) | (ens[:, :, 0] >= 308.15)).mean(0)
    spread = ens[:, :, 0].std(0)
    w = geo.lat_weights()[:, None] * LAND
    land_mean = lambda f: [float((d * w).sum() / w.sum()) for d in f]
    return {"members": n, "amp": req.amp, "calibrated": CAL is not None,
            "rain_chance": b64(rain * 100), "heat_chance": b64(heat * 100), "t_spread": b64(spread),
            "daily": {"rain_area": [float((r >= 0.4)[LAND].mean() * 100) for r in rain],
                      "heat_area": [float((h >= 0.5)[LAND].mean() * 100) for h in heat],
                      "spread": land_mean(spread),
                      "rain_lo": [float(np.percentile([(m[1] * w).sum() / w.sum() for m in ens[:, k]], 10)) for k in range(steps)],
                      "rain_hi": [float(np.percentile([(m[1] * w).sum() / w.sum() for m in ens[:, k]], 90)) for k in range(steps)]},
            "ms": (time.perf_counter() - t0) * 1000}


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
