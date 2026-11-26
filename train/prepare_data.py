"""Read the organisers' NetCDF once and write everything training/eval and the server need.

Outputs
  <data_dir>/cache/cache.npz       data [N,6,32,36], dates, static     (outside the repo, never committed)
  <data_dir>/cache/clim_dev.npy    climatology from dev-train years     (honest reference for development)
  weights/climatology.npy          climatology from all years 2005-2021 (shipped; same recipe as the kit)
  weights/static.npz               land_sea_mask, orography_m           (shipped)
  weights/stats.json               per-channel mean/std from the kit    (shipped)

Usage: python -m train.prepare_data
"""
from __future__ import annotations

import shutil

import numpy as np
import xarray as xr
from monsoon_r1 import contract as C
from monsoon_r1.stats import climatology

from train.data import WEIGHTS, cache_dir, config, data_path, year_mask


def main() -> None:
    cfg = config()
    ds = xr.open_dataset(data_path(cfg["nc_file"]))
    chans = [str(c) for c in ds["channel"].values]
    assert tuple(chans) == C.CHANNELS, chans
    assert np.allclose(ds["lat"].values, C.LAT) and np.allclose(ds["lon"].values, C.LON), "grid mismatch"
    data = ds["data"].values.astype("f4")
    static = ds["static"].values.astype("f4")
    t = ds["time"].values.astype("datetime64[D]").astype(str)
    dates = np.array([int(s.replace("-", "")) for s in t], dtype=np.int64)
    assert np.isfinite(data).all(), "non-finite values in data"
    assert (np.diff(ds["time"].values).astype("timedelta64[D]").astype(int) == 1).all(), "gaps in time axis"
    print(f"data {data.shape}  {dates[0]} .. {dates[-1]}  static {static.shape}")

    np.savez(cache_dir() / "cache.npz", data=data, dates=dates, static=static)

    dev = year_mask(dates, cfg["splits"]["dev"]["train"])
    np.save(cache_dir() / "clim_dev.npy", climatology(data[dev], dates[dev]))
    print(f"clim_dev from {dev.sum()} days")

    WEIGHTS.mkdir(exist_ok=True)
    np.save(WEIGHTS / "climatology.npy", climatology(data, dates))
    np.savez(WEIGHTS / "static.npz", land_sea_mask=static[0], orography_m=static[1])
    shutil.copy(data_path(cfg["stats_file"]), WEIGHTS / "stats.json")
    print("wrote weights/climatology.npy, weights/static.npz, weights/stats.json")


if __name__ == "__main__":
    main()
