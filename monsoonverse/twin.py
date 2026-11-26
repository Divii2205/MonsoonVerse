"""NeuralTwin: loads a trained VAYU checkpoint and rolls India's weather forward.

Optional calibration (weights/calibration.json), applied to the returned fields only, never to the model's own state:
  - beta[k][c]: shrink lead-k anomalies toward climatology (least-squares optimal, with a variance floor against blur)
  - rain_hi[k] / rain_lo[k]: heavy-rain head thresholds that raise rain to >10 mm/day or trim false alarms
  - shock_all_days: also apply the perturbation to the two earlier input days (a sustained anomaly, not a one-day jump)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from .calendar import clim_slot, doy_from_sincos, slot_sincos
from .fallback import clamp_physical
from .net import VayuNet
from .transforms import fwd_np, inv_np

HEAVY = 10.0


def load_checkpoint(path: Path) -> dict:
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:                      # older torch without weights_only
        return torch.load(path, map_location="cpu")


class NeuralTwin:
    def __init__(self, ckpt_path: Path, clim: np.ndarray, calib_path: Path | None = None, threads: int = 4):
        torch.set_num_threads(threads)
        ck = load_checkpoint(Path(ckpt_path))
        cfg = ck["config"]
        self.net = VayuNet(torch.zeros(4, 32, 36), width=cfg["width"], blocks=cfg["blocks"])
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.sigma = ck["sigma"].numpy().astype("f4")                   # [6,32,36]
        self.clim = clim.astype("f4")                                   # [366,6,32,36] physical
        self.fclim = fwd_np(clim)                                       # model space
        m = ck["fclim_mean"].numpy()[None, :, None, None]; s = ck["fclim_std"].numpy()[None, :, None, None]
        self.fclim_n = torch.from_numpy(((self.fclim - m) / s).astype("f4"))
        self.config = cfg
        self.calib = json.loads(Path(calib_path).read_text()) if calib_path and Path(calib_path).exists() else None

    def simulate(self, init_states, doy_sincos, steps: int, perturbation=None, return_rain_prob=False, calibrate=True):
        x = np.array(init_states, dtype="f4", copy=True)
        if perturbation is not None and np.any(perturbation):
            if self.calib and self.calib.get("shock_all_days"):
                x = x + perturbation[None]
            else:
                x[-1] = x[-1] + perturbation
        d0 = doy_from_sincos(doy_sincos[0], doy_sincos[1])
        slots = [clim_slot(d0 + k) for k in range(-2, steps + 1)]      # input days t-2..t, then t+1..t+steps
        a = np.clip((fwd_np(x) - self.fclim[slots[:3]]) / self.sigma, -6.0, 6.0)
        fut = slots[3:]
        climn = self.fclim_n[fut][None]                                 # [1,K,6,H,W]
        sc = torch.tensor([slot_sincos(s) for s in fut], dtype=torch.float32)[None]
        with torch.inference_mode():
            a3 = torch.from_numpy(a.reshape(1, 18, 32, 36))
            an, logits = self.net.rollout(a3, climn, sc)
        an = an[0].numpy()
        prob = torch.sigmoid(logits[0]).numpy()
        out = inv_np(self.fclim[fut] + self.sigma * an)
        if calibrate and self.calib:
            out = apply_calibration(out, prob, self.clim[fut], self.calib)
        out = clamp_physical(out)
        return (out, prob) if return_rain_prob else out


def apply_calibration(out: np.ndarray, prob: np.ndarray, clim_fut: np.ndarray, calib: dict) -> np.ndarray:
    k = out.shape[0]
    idx = np.minimum(np.arange(k), len(calib["beta"]) - 1)
    beta = np.asarray(calib["beta"], "f4")[idx][:, :, None, None]
    out = clim_fut + beta * (out - clim_fut)
    if "rain_hi" in calib:
        hi = np.asarray(calib["rain_hi"], "f4")[idx][:, None, None]
        lo = np.asarray(calib["rain_lo"], "f4")[idx][:, None, None]
        tp = out[:, 1]
        tp = np.where(prob > hi, np.maximum(tp, HEAVY + 0.5), tp)
        tp = np.where((prob < lo) & (tp > HEAVY), HEAVY - 0.5, tp)
        out[:, 1] = tp
    return out
