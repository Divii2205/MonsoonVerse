"""Trace the source (/sensitivity): exact zero outside the reachable zone, agreement with real simulator runs,
and a contract-style HTTP interface that leaves the simulator untouched."""
import asyncio
import json

import numpy as np
from monsoon_r1 import contract as C
from starlette.requests import Request

import serve
from monsoonverse.engine import TwinEngine

ENGINE = serve.ENGINE if isinstance(serve.ENGINE, TwinEngine) else TwinEngine()


def _post(handler, body):
    """Call an endpoint handler with a JSON body (no HTTP client library needed)."""
    raw = json.dumps(body).encode()

    async def receive():
        return {"type": "http.request", "body": raw, "more_body": False}

    resp = asyncio.run(handler(Request({"type": "http", "method": "POST", "headers": []}, receive)))
    if isinstance(resp, dict):
        return 200, resp
    return resp.status_code, json.loads(resp.body)


def _state(seed=0):
    r = np.random.default_rng(seed)
    base = np.array([300.0, 8.0, 4.0, 2.0, 100200.0, 50.0], "f4")[:, None, None]
    st = base + r.normal(0, 1, (3, 6, 32, 36)) * np.array([2, 4, 2, 2, 200, 6], "f4")[None, :, None, None]
    st[:, 1] = np.abs(st[:, 1])
    return st.astype("f4")


def test_gradient_is_zero_outside_the_reachable_zone():
    st = _state(1)
    ci, cj = 13, 8                                         # ~19.5N 73.5E, near Mumbai
    vals, grad, typical, name, reach = ENGINE.sensitivity(st, C.doy_sincos(190), 5, 1, [(ci, cj)])
    assert grad.shape == (5, 6, 32, 36) and vals.shape == (5,)
    assert typical is None or (typical.shape == (6, 32, 36) and (typical > 0).all())
    ii, jj = np.meshgrid(np.arange(32), np.arange(36), indexing="ij")
    dist = np.maximum(abs(ii - ci), abs(jj - cj))
    for k in range(5):
        mag = np.abs(grad[k]).sum(0)
        assert mag.max() > 0, "the target must depend on something"
        if reach:                                           # the neural twin: a hard limit of reach cells per day
            assert mag[dist > reach * (k + 1)].max() == 0.0


def test_gradient_predicts_a_real_simulate_run():
    """A small nudge along the gradient changes the real simulator output by what the gradient predicts."""
    st, sc, k, var = _state(2), C.doy_sincos(200), 3, 0
    cells = [(14, 20), (14, 21), (15, 20), (15, 21)]          # central India, temperature
    vals, grad, _, _, _ = ENGINE.sensitivity(st, sc, k + 1, var, cells)
    g = grad[k]
    u = g / np.linalg.norm(g)
    eps = 0.5
    mask = np.zeros((32, 36), bool)
    for i, j in cells:
        mask[i, j] = True
    J = lambda p: float(ENGINE.simulate(st, sc, k + 1, p)[k, var][mask].mean())
    measured = (J(eps * u) - J(-eps * u)) / (2 * eps)
    predicted = float((g * u).sum())
    assert predicted > 0
    assert abs(measured - predicted) <= 0.1 * abs(predicted), (measured, predicted)


def test_values_match_simulate():
    st, sc = _state(3), C.doy_sincos(150)
    vals, _, _, _, _ = ENGINE.sensitivity(st, sc, 4, 0, [(10, 10)])
    out = ENGINE.simulate(st, sc, 4, None)
    assert np.allclose(vals, out[:, 0, 10, 10], atol=0.05)


def test_http_endpoint_and_errors():
    st = _state(4)
    body = {"init_states": st.tolist(), "doy_sincos": list(C.doy_sincos(180)), "steps": 3,
            "target": {"variable": 1, "cells": [[12, 10], [12, 11]]}}
    code, js = _post(serve.sensitivity_endpoint, body)
    assert code == 200
    assert np.asarray(js["gradient"]).shape == (3, 6, 32, 36) and len(js["values"]) == 3
    assert np.isfinite(np.asarray(js["gradient"])).all()
    assert js["typical"] is None or np.asarray(js["typical"]).shape == (6, 32, 36)
    for bad in ({"variable": 9, "cells": [[1, 1]]}, {"variable": 0, "cells": [[40, 1]]}, {"variable": 0, "cells": []}):
        assert _post(serve.sensitivity_endpoint, {**body, "target": bad})[0] == 422
    assert _post(serve.sensitivity_endpoint, {**body, "steps": serve.MAX_TRACE_STEPS + 1})[0] == 422


def test_steps_must_be_a_whole_number():
    body = {"init_states": _state(6).tolist(), "doy_sincos": list(C.doy_sincos(180)), "steps": 2, "perturbation": None}
    assert _post(serve.simulate_endpoint, {**body, "steps": 2.0})[0] == 200
    for bad in (True, 2.5, "2", None):
        assert _post(serve.simulate_endpoint, {**body, "steps": bad})[0] == 422


def test_simulate_is_unchanged_after_a_trace():
    st, sc = _state(5), C.doy_sincos(170)
    before = ENGINE.simulate(st, sc, 10, None)
    ENGINE.sensitivity(st, sc, 10, 1, [(15, 15)])
    after = ENGINE.simulate(st, sc, 10, None)
    assert np.array_equal(before, after)
