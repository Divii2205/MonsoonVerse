"""MonsoonVerse inference server (Round 1 contract).

Run:  python serve.py --port 8000   (listens on 0.0.0.0, fully offline; weights are read from ./weights)
"""
import argparse
import base64
import math
import sys
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from monsoonverse.calendar import sincos
from monsoonverse.engine import PERT_SHAPE, STATE_SHAPE, TwinEngine

MAX_STEPS = 60
MAX_TRACE_STEPS = 14     # a trace runs one backward pass per day; keep it short so it never stalls the simulator

# Load once at import and warm up, so /health is ready before the first scored call.
ENGINE = TwinEngine()
_warm = np.broadcast_to(ENGINE.clim[150][None], STATE_SHAPE).copy()
ENGINE.simulate(_warm, sincos(150), 10, None)

app = FastAPI()


def _arr(x, shape):
    """Decode nested lists (the contract) or {'b64': ..., 'shape': [...]} (tolerated) into float32."""
    if isinstance(x, dict):
        a = np.frombuffer(base64.b64decode(x["b64"]), dtype="<f4").reshape(x["shape"]).astype("f4")
    else:
        a = np.asarray(x, dtype="f4")
    if a.shape != shape:
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    return a


def _steps(v):
    """steps must be a whole number (10 or 10.0), not true/false or 10.9."""
    if isinstance(v, bool) or not isinstance(v, (int, float)) or float(v) != int(v):
        raise ValueError("steps must be a whole number")
    return int(v)


def _bad(msg):
    return JSONResponse(status_code=422, content={"error": msg})


@app.get("/health")
@app.post("/health")
def health():
    return {"status": "ready", "model_name": ENGINE.name}


@app.post("/simulate")
async def simulate_endpoint(request: Request):
    t0 = time.perf_counter()
    try:
        body = await request.json()
        init = _arr(body["init_states"], STATE_SHAPE)
        pert = None if body.get("perturbation") is None else _arr(body["perturbation"], PERT_SHAPE)
        steps = _steps(body.get("steps", 10))
        doy = [float(v) for v in body["doy_sincos"]]
        if not 1 <= steps <= MAX_STEPS:
            return _bad(f"steps must be within 1..{MAX_STEPS}")
        if len(doy) != 2 or not all(math.isfinite(v) for v in doy):
            return _bad("doy_sincos must be two finite numbers")
    except Exception as e:
        print(f"bad request: {type(e).__name__}: {e}", file=sys.stderr)
        return _bad(f"malformed request: {type(e).__name__}")
    out = ENGINE.simulate(init, doy, steps, pert)
    return {"rollout": out.astype("f4").tolist(), "inference_ms": (time.perf_counter() - t0) * 1000.0}


@app.post("/sensitivity")
async def sensitivity_endpoint(request: Request):
    """Optional extra (not part of the scored contract): how much a forecast quantity depends on the starting weather.

    Body: {"init_states": [3,6,32,36], "doy_sincos": [sin, cos], "steps": 10 (max 14),
           "target": {"variable": 0..5, "cells": [[i, j], ...]}}      (i = latitude row, j = longitude column)
    Returns {"values": [steps], "gradient": [steps,6,32,36], "typical": [6,32,36] or null, "cells_per_day": int,
             "model_name": str, "inference_ms": float}.
    gradient[k] is d(mean of the variable over the cells on day k+1) / d(perturbation), in physical units per unit
    of each input variable: the same perturbation /simulate accepts. typical is the model's typical day-to-day
    departure from normal for each variable and square (physical units), for comparing variables fairly.
    """
    t0 = time.perf_counter()
    try:
        body = await request.json()
        init = _arr(body["init_states"], STATE_SHAPE)
        steps = _steps(body.get("steps", 10))
        doy = [float(v) for v in body["doy_sincos"]]
        tgt = body["target"]
        var = int(tgt["variable"])
        cells = [(int(i), int(j)) for i, j in tgt["cells"]]
        if not 1 <= steps <= MAX_TRACE_STEPS:
            return _bad(f"steps must be within 1..{MAX_TRACE_STEPS}")
        if not 0 <= var < 6:
            return _bad("target.variable must be a channel index 0..5")
        if not 1 <= len(cells) <= 32 * 36:
            return _bad("target.cells must list at least one [i, j] cell")
        if len(doy) != 2 or not all(math.isfinite(v) for v in doy):
            return _bad("doy_sincos must be two finite numbers")
    except Exception as e:
        print(f"bad request: {type(e).__name__}: {e}", file=sys.stderr)
        return _bad(f"malformed request: {type(e).__name__}")
    try:
        vals, grad, typical, name, reach = ENGINE.sensitivity(init, doy, steps, var, cells)
    except ValueError as e:
        return _bad(str(e))
    except RuntimeError as e:
        return JSONResponse(status_code=503, content={"error": str(e)})
    return {"values": vals.tolist(), "gradient": grad.tolist(),
            "typical": None if typical is None else typical.tolist(), "cells_per_day": reach, "model_name": name,
            "inference_ms": (time.perf_counter() - t0) * 1000.0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="0.0.0.0", port=ap.parse_args().port, log_level="warning")
