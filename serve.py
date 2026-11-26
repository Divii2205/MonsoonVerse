"""MonsoonVerse inference server (Round 1 contract).

Run:  python serve.py --port 8000   (listens on 0.0.0.0, fully offline)

Phase 1: API plumbing only. simulate() is still the placeholder that repeats the last day;
it is replaced by the MonsoonVerse engine in a later phase.
"""
import argparse
import base64
import time

import numpy as np
import uvicorn
from fastapi import FastAPI, Request

app = FastAPI()
MODEL_NAME = "MonsoonVerse-placeholder"
STATE_SHAPE = (3, 6, 32, 36)
PERT_SHAPE = (6, 32, 36)


def _arr(x, shape):
    """Decode nested lists (the contract) or {'b64': ..., 'shape': [...]} (tolerated) into float32."""
    if isinstance(x, dict):
        a = np.frombuffer(base64.b64decode(x["b64"]), dtype="<f4").reshape(x["shape"]).astype("f4")
    else:
        a = np.asarray(x, dtype="f4")
    if a.shape != shape:
        raise ValueError(f"expected shape {shape}, got {a.shape}")
    return a


def simulate(init_states: np.ndarray, doy_sincos, steps: int, perturbation) -> np.ndarray:
    """init_states [3,6,32,36] physical units, oldest first; perturbation [6,32,36] or None.
    Returns [steps,6,32,36] in physical units."""
    last = init_states[-1].copy()
    if perturbation is not None:
        last = last + perturbation
    return np.repeat(last[None], steps, axis=0)  # PLACEHOLDER


@app.get("/health")
@app.post("/health")
def health():
    return {"status": "ready", "model_name": MODEL_NAME}


@app.post("/simulate")
async def simulate_endpoint(request: Request):
    t0 = time.perf_counter()
    body = await request.json()
    init = _arr(body["init_states"], STATE_SHAPE)
    pert = None if body.get("perturbation") is None else _arr(body["perturbation"], PERT_SHAPE)
    steps = int(body.get("steps", 10))
    out = simulate(init, body["doy_sincos"], steps, pert)
    return {"rollout": np.asarray(out, dtype="f4").tolist(), "inference_ms": (time.perf_counter() - t0) * 1000.0}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8000)
    uvicorn.run(app, host="0.0.0.0", port=ap.parse_args().port, log_level="warning")
