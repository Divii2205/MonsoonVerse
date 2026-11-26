"""Fit output calibration for a trained twin on a year it never trained on.

  beta[k][c]   least-squares shrinkage of lead-k anomalies toward climatology (minimizes RMSE, the 30-point item),
               floored so the field keeps >= VAR_FLOOR of the real spatial variance (the 10-point anti-blur item)
  rain_hi/lo   heavy-rain head thresholds per lead that maximize CSI at 10 mm/day (the 15-point item)
               while letting rain RMSE rise by at most 2 %

  python -m train.fit_calibration --split dev   --ckpt runs/dev/twin.pt   --out runs/dev/calibration.json
  python -m train.fit_calibration --split final --ckpt weights/twin.pt    --out weights/calibration.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from monsoon_r1 import contract as C
from monsoon_r1 import scoring as S

from monsoonverse.calendar import clim_slot, doy_from_sincos
from monsoonverse.twin import HEAVY, NeuralTwin
from train.data import REPO, WEIGHTS, cache_dir, config, load_cache, to_date, year_mask

STEPS = 10
VAR_FLOOR = 0.5
BETAS = np.linspace(0.0, 1.0, 101)
THRESH = np.round(np.arange(0.05, 1.0, 0.05), 2)


def collect(twin, data, dates, years, stride):
    idx = np.where(year_mask(dates, years))[0]
    idx = idx[(idx >= 2) & (idx + STEPS < len(dates))][::stride]
    P, PR, Y, CL = [], [], [], []
    for t in idx:
        sc = C.doy_sincos(to_date(dates[t]).timetuple().tm_yday)
        out, prob = twin.simulate(data[t - 2:t + 1], sc, STEPS, None, return_rain_prob=True, calibrate=False)
        d0 = doy_from_sincos(*sc)
        P.append(out); PR.append(prob); Y.append(data[t + 1:t + 1 + STEPS])
        CL.append(twin.clim[[clim_slot(d0 + k) for k in range(1, STEPS + 1)]])
    return np.stack(P), np.stack(PR), np.stack(Y), np.stack(CL)        # [W,K,6,H,W], [W,K,H,W], ...


def fit_beta(P, Y, CL):
    w = C.lat_weights()[None, :, None]
    beta = np.ones((STEPS, 6), "f4")
    for k in range(STEPS):
        for c in range(6):
            p, y, cl = P[:, k, c], Y[:, k, c], CL[:, k, c]
            d = p - cl
            b_ls = float(np.clip((d * (y - cl) * w).sum() / max((d * d * w).sum(), 1e-12), 0.0, 1.0))
            vy = y.reshape(len(y), -1).var(axis=1)
            ok = vy > 0
            ratio = lambda b: np.mean((cl + b * d).reshape(len(y), -1).var(axis=1)[ok] / vy[ok])
            b_floor = next((float(b) for b in BETAS if ratio(b) >= VAR_FLOOR), 1.0)
            beta[k, c] = max(b_ls, b_floor)
    return beta


def fit_rain(Pb, PR, Y):
    hi, lo = np.ones(STEPS, "f4") * 2.0, np.zeros(STEPS, "f4")     # 2.0 / 0.0 = disabled
    for k in range(STEPS):
        tp, pr, yt = Pb[:, k, 1], PR[:, k], Y[:, k, 1]
        base_rmse = np.sqrt(((tp - yt) ** 2).mean())
        best = (S.csi(tp, yt), 2.0, 0.0)
        for h in list(THRESH) + [2.0]:
            up = np.where(pr > h, np.maximum(tp, HEAVY + 0.5), tp)
            for l in [0.0] + list(THRESH):
                if l >= h:
                    continue
                t2 = np.where((pr < l) & (up > HEAVY), HEAVY - 0.5, up)
                if np.sqrt(((t2 - yt) ** 2).mean()) > 1.02 * base_rmse:
                    continue
                c = S.csi(t2, yt)
                if np.isfinite(c) and c > best[0] + 1e-4:
                    best = (c, h, l)
        hi[k], lo[k] = best[1], best[2]
        print(f"lead {k + 1}: CSI {S.csi(tp, yt):.3f} -> {best[0]:.3f}  (raise above p>{best[1]:.2f}, trim below p<{best[2]:.2f})")
    return hi, lo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "final"], default="dev")
    ap.add_argument("--ckpt", default="runs/dev/twin.pt")
    ap.add_argument("--out", default="runs/dev/calibration.json")
    ap.add_argument("--stride", type=int, default=1, help="use every n-th start day")
    ap.add_argument("--no-blend", action="store_true", help="keep beta = 1 (only rain thresholds)")
    ap.add_argument("--shock-all-days", action="store_true")
    a = ap.parse_args()
    cfg = config()
    data, dates, _ = load_cache()
    clim = np.load(cache_dir() / "clim_dev.npy") if a.split == "dev" else np.load(WEIGHTS / "climatology.npy")
    years = cfg["splits"]["dev"]["val"] if a.split == "dev" else cfg["splits"]["final"]["calib"]
    ckpt = Path(a.ckpt) if Path(a.ckpt).is_absolute() else REPO / a.ckpt
    twin = NeuralTwin(ckpt, clim)
    P, PR, Y, CL = collect(twin, data, dates, years, a.stride)
    print(f"collected {len(P)} rollouts")
    beta = np.ones((STEPS, 6), "f4") if a.no_blend else fit_beta(P, Y, CL)
    for k in (0, 3, 7):
        print(f"beta lead {k + 1}: " + " ".join(f"{c}={b:.2f}" for c, b in zip(C.CHANNELS, beta[k])))
    Pb = CL + beta[None, :, :, None, None] * (P - CL)
    Pb[:, :, 1] = np.maximum(Pb[:, :, 1], 0)
    hi, lo = fit_rain(Pb, PR, Y)
    calib = {"beta": beta.round(4).tolist(), "rain_hi": hi.round(3).tolist(), "rain_lo": lo.round(3).tolist(),
             "shock_all_days": bool(a.shock_all_days), "fitted_on": f"{a.split} calibration years"}
    out = Path(a.out) if Path(a.out).is_absolute() else REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(calib, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
