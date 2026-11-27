"""HTTP client for the MonsoonVerse server. The dashboard never imports the model: every number comes from the live API.
Server URL and route come from dashboard/config.json (overridable with the SIM_URL environment variable)."""
from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

CFG = json.loads((Path(__file__).parent / "config.json").read_text())
BASE = os.environ.get("SIM_URL", CFG["server_url"]).rstrip("/")


def health() -> dict | None:
    try:
        r = requests.post(BASE + CFG["health_route"], timeout=3)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def simulate(init: np.ndarray, sincos, steps: int, pert: np.ndarray | None = None):
    """Returns (rollout [steps,6,32,36], server inference_ms)."""
    body = {"init_states": np.asarray(init, "f4").tolist(), "doy_sincos": [float(sincos[0]), float(sincos[1])],
            "steps": int(steps), "perturbation": None if pert is None else np.asarray(pert, "f4").tolist()}
    r = requests.post(BASE + CFG["route"], json=body, timeout=60)
    r.raise_for_status()
    js = r.json()
    return np.asarray(js["rollout"], "f4"), float(js["inference_ms"])


def sensitivity(init: np.ndarray, sincos, steps: int, variable: int, cells):
    """Trace the source. Returns (values [steps], gradient [steps,6,32,36], typical departure [6,32,36] or None,
    cells reached per day, server ms)."""
    body = {"init_states": np.asarray(init, "f4").tolist(), "doy_sincos": [float(sincos[0]), float(sincos[1])],
            "steps": int(steps), "target": {"variable": int(variable), "cells": [[int(i), int(j)] for i, j in cells]}}
    r = requests.post(BASE + CFG.get("sensitivity_route", "/sensitivity"), json=body, timeout=60)
    r.raise_for_status()
    js = r.json()
    typical = None if js.get("typical") is None else np.asarray(js["typical"], "f4")
    return (np.asarray(js["values"], "f4"), np.asarray(js["gradient"], "f4"), typical, int(js["cells_per_day"]),
            float(js["inference_ms"]))


def simulate_many(inits, sincos, steps, workers: int = 4):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(lambda x: simulate(x, sincos, steps)[0], inits))
