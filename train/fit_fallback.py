"""Fit damped-anomaly-persistence coefficients: coef[k] = sum(a0 * ak) / sum(a0^2), per lead, channel and cell.

Usage: python -m train.fit_fallback --split dev     (fits on dev-train years with the dev climatology)
       python -m train.fit_fallback --split final   (fits on final-train years with the shipped climatology)
Writes weights/dap_coef.npz for --split final, <data_dir>/cache/dap_coef_dev.npz for --split dev.
"""
from __future__ import annotations

import argparse

import numpy as np
from monsoon_r1.stats import _doy_index

from train.data import WEIGHTS, cache_dir, config, load_cache, to_date, year_mask

MAX_LEAD = 14


def slots_of(dates: np.ndarray) -> np.ndarray:
    return np.array([_doy_index(to_date(d)) for d in dates])


def fit(data, dates, clim, years) -> np.ndarray:
    anom = data - clim[slots_of(dates)]
    sel = np.where(year_mask(dates, years))[0]
    num = np.zeros((MAX_LEAD,) + data.shape[1:], "f8")
    den = np.zeros(data.shape[1:], "f8")
    sel0 = sel[sel + MAX_LEAD < len(dates)]
    sel0 = sel0[year_mask(dates[sel0 + MAX_LEAD], years)]          # keep pairs inside the training years
    a0 = anom[sel0].astype("f8")
    den = (a0 ** 2).sum(axis=0)
    for k in range(1, MAX_LEAD + 1):
        num[k - 1] = (a0 * anom[sel0 + k]).sum(axis=0)
    coef = num / np.maximum(den, 1e-12)
    return np.clip(coef, 0.0, 1.0).astype("f4")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "final"], default="dev")
    a = ap.parse_args()
    cfg = config()
    data, dates, _ = load_cache()
    if a.split == "dev":
        clim = np.load(cache_dir() / "clim_dev.npy"); years = cfg["splits"]["dev"]["train"]
        out = cache_dir() / "dap_coef_dev.npz"
    else:
        clim = np.load(WEIGHTS / "climatology.npy"); years = cfg["splits"]["final"]["train"]
        out = WEIGHTS / "dap_coef.npz"
    coef = fit(data, dates, clim, years)
    np.savez(out, coef=coef)
    means = coef.mean(axis=(2, 3))
    for k in (1, 4, 8):
        print(f"lead {k}: mean coef per channel", np.round(means[k - 1], 3))
    print("wrote", out)


if __name__ == "__main__":
    main()
