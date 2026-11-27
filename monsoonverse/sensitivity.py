"""Trace the source: how much does a forecast quantity depend on each part of the starting weather?

For a target J_k = mean of one variable over a set of grid cells on forecast day k, this returns dJ_k / dp, where p is
the same physical-unit perturbation the simulate endpoint accepts. So gradient[k][c, i, j] answers: "if I add 1 unit of
variable c at cell (i, j) to the starting weather, how much does the target change on day k?"

The neural twin is differentiable end to end, so one forward pass and one backward pass per day give the exact
(first-order) answer in well under a second on a CPU. The damped-persistence fallback is linear per cell, so its
gradient is written down directly. Nothing here changes the simulate endpoint.

Because every VAYU step moves information at most `blocks` cells, gradient[k] is exactly zero further than
k * blocks cells (Chebyshev distance on the grid) from the target cells.
"""
from __future__ import annotations

import numpy as np
import torch

from .calendar import clim_slot, doy_from_sincos, slot_sincos

N_CH = 6


def _target_mask(cells) -> np.ndarray:
    m = np.zeros((32, 36), bool)
    for i, j in cells:
        i, j = int(i), int(j)
        if not (0 <= i < 32 and 0 <= j < 36):
            raise ValueError(f"target cell {(i, j)} is outside the 32 x 36 grid")
        m[i, j] = True
    if not m.any():
        raise ValueError("target needs at least one cell")
    return m


def twin_sensitivity(twin, init_states, doy_sincos, steps: int, variable: int, cells):
    """Neural twin. Returns (values [steps], gradient [steps, 6, 32, 36], typical [6, 32, 36]) in physical units.

    typical[c, i, j] is the size of a typical day-to-day departure from normal of variable c at that square, in
    physical units, as the model measures it (its per-square sigma; for rain, converted from log space at the
    current rain). gradient x typical compares variables and places fairly."""
    mask = torch.from_numpy(_target_mask(cells))
    x0 = torch.from_numpy(np.asarray(init_states, "f4"))
    p = torch.zeros(N_CH, 32, 36, requires_grad=True)
    all_days = bool(twin.calib and twin.calib.get("shock_all_days"))
    if all_days:                                                  # mirror NeuralTwin.simulate exactly
        x = x0 + p[None]
    else:
        x = torch.cat([x0[:2], (x0[2] + p)[None]], 0)

    d0 = doy_from_sincos(doy_sincos[0], doy_sincos[1])
    slots = [clim_slot(d0 + k) for k in range(-2, steps + 1)]
    fclim = torch.from_numpy(twin.fclim)
    sigma = torch.from_numpy(twin.sigma)

    fx = torch.cat([x[:, :1], torch.log1p(x[:, 1:2].clamp(min=0.0)), x[:, 2:]], 1)
    a = ((fx - fclim[slots[:3]]) / sigma).clamp(-6.0, 6.0)
    fut = slots[3:]
    climn = twin.fclim_n[fut][None]
    sc = torch.tensor([slot_sincos(s) for s in fut], dtype=torch.float32)[None]

    for prm in twin.net.parameters():
        prm.requires_grad_(False)
    with torch.enable_grad():
        an, _ = twin.net.rollout(a.reshape(1, 18, 32, 36), climn, sc)
        y = fclim[fut] + sigma * an[0]                               # model space, [steps, 6, 32, 36]
        out = torch.cat([y[:, :1], torch.expm1(y[:, 1:2].clamp(0.0, 7.0)), y[:, 2:]], 1)
        if twin.calib:                                               # the linear part of the calibration
            idx = np.minimum(np.arange(steps), len(twin.calib["beta"]) - 1)
            beta = torch.tensor(np.asarray(twin.calib["beta"], "f4")[idx])[:, :, None, None]
            clim_fut = torch.from_numpy(twin.clim[fut])
            out = clim_fut + beta * (out - clim_fut)
        series = out[:, variable][:, mask].mean(1)                   # [steps]
        grads = []
        for k in range(steps):
            g, = torch.autograd.grad(series[k], p, retain_graph=k < steps - 1)
            grads.append(g)
    typical = twin.sigma.copy()
    typical[1] = twin.sigma[1] * (1.0 + np.maximum(np.asarray(init_states, "f4")[-1, 1], 0.0))
    return series.detach().numpy().astype("f4"), torch.stack(grads).numpy().astype("f4"), typical.astype("f4")


def dap_sensitivity(dap, init_states, doy_sincos, steps: int, variable: int, cells):
    """Fallback model: forecast_k = clim_k + coef_k * (last - clim_0), per cell, so the gradient is coef_k on the mask."""
    mask = _target_mask(cells)
    out = dap.simulate(np.asarray(init_states, "f4"), doy_sincos, steps, None)
    grad = np.zeros((steps, N_CH, 32, 36), "f4")
    for k in range(steps):
        c = dap.coef[min(k + 1, len(dap.coef)) - 1][variable]
        grad[k, variable][mask] = c[mask] / mask.sum()
    return out[:, variable][:, mask].mean(1).astype("f4"), grad, None
