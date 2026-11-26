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
        steps = int(body.get("steps", 10))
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


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="0.0.0.0", port=ap.parse_args().port, log_level="warning")
