"""Build dashboard/showcase.npz: a handful of real 3-day starting states so the dashboard works without the NetCDF.

Picks one window per category (onset, heavy rain, heatwave, cyclone, western disturbance) from each of the last two
years using the same algorithmic rules as the local judge. At most 10 windows of [3,6,32,36] (the repo scan only
flags archives longer than 400 days). The server never reads this file.

  python -m scripts.make_showcase
"""
import calendar as cal

import numpy as np
from monsoon_r1.stats import _doy_index

from eval import windows as W
from train.data import REPO, cache_dir, load_cache, to_date

NAMES = {"onset": "Monsoon onset", "heavy_rain": "Heavy monsoon rain", "heatwave": "Pre-monsoon heatwave",
         "cyclone": "Cyclone season low", "western_disturbance": "Winter western disturbance"}


def main():
    data, dates, static = load_cache()
    clim = np.load(cache_dir() / "clim_dev.npy")
    clim_days = clim[[_doy_index(to_date(d)) for d in dates]]
    inits, doys, labels = [], [], []
    for years in ([2020, 2020], [2021, 2021]):
        wins = W.select(data, dates, static, clim_days, years)
        for cat, name in NAMES.items():
            if wins[cat]:
                t = wins[cat][len(wins[cat]) // 2]
                d = to_date(dates[t])
                inits.append(data[t - 2:t + 1]); doys.append(d.timetuple().tm_yday)
                labels.append(f"{name} · {d.day} {cal.month_abbr[d.month]} {d.year}")
    out = REPO / "dashboard" / "showcase.npz"
    np.savez_compressed(out, inits=np.stack(inits).astype("f4"), doys=np.array(doys), labels=np.array(labels))
    print(f"wrote {out}: {len(labels)} cases")
    for l in labels:
        print(" ", l)


if __name__ == "__main__":
    main()
