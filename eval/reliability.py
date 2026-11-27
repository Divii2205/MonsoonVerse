"""Is the ensemble honest? Spread-vs-error and heavy-rain reliability on a year the model never saw (2021).

For several nudge sizes: run n-member ensembles (dashboard/ensemble.py) from many 2021 starting days with the
shipped engine. The raw "fraction of members with rain > 10 mm/day" is overconfident (a deterministic model damps
small differences), so we also fit a calibration map (raw fraction -> observed frequency, monotone) on half the
starting days and test it on the other half.
Writes docs/RELIABILITY.md and dashboard/assets/rain_chance_calibration.json (used by the dashboard).

  python -m eval.reliability [--starts 40 --members 16]
"""
from __future__ import annotations

import argparse
import json

import numpy as np
from monsoon_r1 import contract as C

from dashboard.ensemble import members
from monsoonverse.engine import TwinEngine
from train.data import REPO, grader_std, load_cache, to_date, year_mask

LEADS = (1, 4, 8)
AMPS = (0.05, 0.1, 0.2)
EDGES = [0, 0.05, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.0001]


def monotone(y, w):
    """Pool-adjacent-violators: non-decreasing fit of y with weights w."""
    blocks = [[v, wt, 1] for v, wt in zip(y, w)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            a, b = blocks[i], blocks[i + 1]
            wt = a[1] + b[1]
            blocks[i] = [(a[0] * a[1] + b[0] * b[1]) / max(wt, 1e-12), wt, a[2] + b[2]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    return [v for v, _, n in blocks for _ in range(n)]


def fit_map(p, o):
    idx = np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)
    freq = [float(o[idx == b].mean()) if (idx == b).any() else np.nan for b in range(len(EDGES) - 1)]
    cnt = [int((idx == b).sum()) for b in range(len(EDGES) - 1)]
    freq = [f if np.isfinite(f) else (EDGES[b] + EDGES[b + 1]) / 2 for b, f in enumerate(freq)]
    return monotone(freq, cnt)


def apply_map(p, m):
    return np.asarray(m)[np.clip(np.digitize(p, EDGES) - 1, 0, len(EDGES) - 2)]


def brier_skill(p, o):
    return 1 - ((p - o) ** 2).mean() / max(o.mean() * (1 - o.mean()), 1e-12)


def table(p, o):
    rows = []
    for lo, hi in zip([0, .1, .3, .5, .7, .9], [.1, .3, .5, .7, .9, 1.0001]):
        m = (p >= lo) & (p < hi)
        rows.append((lo, min(hi, 1), int(m.sum()), float(p[m].mean()) if m.any() else np.nan, float(o[m].mean()) if m.any() else np.nan))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--starts", type=int, default=40)
    ap.add_argument("--members", type=int, default=16)
    a = ap.parse_args()
    data, dates, _ = load_cache()
    std = grader_std()
    eng = TwinEngine()
    idx = np.where(year_mask(dates, [2021, 2021]))[0]
    idx = idx[(idx >= 2) & (idx + 10 < len(dates))]
    starts = idx[np.linspace(0, len(idx) - 1, a.starts).astype(int)]
    w = C.lat_weights()[:, None]
    res = {}
    for amp in AMPS:
        spread = {k: [] for k in LEADS}; err = {k: [] for k in LEADS}
        P = {"fit": [], "test": []}; O = {"fit": [], "test": []}
        for n_, t in enumerate(starts):
            sc = C.doy_sincos(to_date(dates[t]).timetuple().tm_yday)
            ens = np.stack([eng.simulate(m, sc, 10) for m in members(data[t - 2:t + 1], a.members, amp, std, seed=int(t))])
            truth = data[t + 1:t + 11]
            for k in LEADS:
                e = ens[:, k - 1] / std[None, :, None, None]; y = truth[k - 1] / std[:, None, None]
                spread[k].append(float(np.sqrt((e.var(0, ddof=1) * w).mean())))
                err[k].append(float(np.sqrt((((e.mean(0) - y) ** 2) * w).mean())))
            half = "fit" if n_ % 2 == 0 else "test"
            for k in range(2, 8):                                    # days 3..8 pooled for the rain chance
                P[half].append((ens[:, k, 1] > 10).mean(0).ravel()); O[half].append((truth[k, 1] > 10).ravel().astype(float))
        pf, of = np.concatenate(P["fit"]), np.concatenate(O["fit"])
        pt, ot = np.concatenate(P["test"]), np.concatenate(O["test"])
        cmap = fit_map(pf, of)
        res[amp] = {"ratio": {k: np.mean(spread[k]) / np.mean(err[k]) for k in LEADS}, "map": cmap,
                    "bss_raw": brier_skill(pt, ot), "bss_cal": brier_skill(apply_map(pt, cmap), ot),
                    "rel_raw": table(pt, ot), "rel_cal": table(apply_map(pt, cmap), ot)}
        r = res[amp]
        print(f"amp {amp}: spread/error " + " ".join(f"d{k}={v:.2f}" for k, v in r["ratio"].items())
              + f" | Brier skill on held-out days: raw {r['bss_raw']:+.3f}, calibrated {r['bss_cal']:+.3f}", flush=True)

    best = max(AMPS, key=lambda x: res[x]["bss_cal"])
    b = res[best]
    (REPO / "dashboard" / "assets").mkdir(exist_ok=True)
    (REPO / "dashboard" / "assets" / "rain_chance_calibration.json").write_text(json.dumps(
        {"nudge": best, "edges": EDGES, "observed": [round(x, 4) for x in b["map"]],
         "note": "raw ensemble fraction (rain > 10 mm/day, days 3-8) -> observed frequency, fitted on half of 2021"}, indent=1))
    lines = ["# Ensemble reliability", "",
             f"{a.members}-member ensembles from {a.starts} starting days in 2021, a year the shipped model never trained on. "
             "Generated by `python -m eval.reliability`.", "",
             "## Spread vs error (1.0 = honest; below 1 = overconfident)", "",
             "| Nudge size | day 1 | day 4 | day 8 | Brier skill, heavy rain: raw | calibrated |", "|---|---|---|---|---|---|"]
    for amp in AMPS:
        r = res[amp]
        lines.append(f"| {amp}{' (used)' if amp == best else ''} | {r['ratio'][1]:.2f} | {r['ratio'][4]:.2f} | {r['ratio'][8]:.2f} "
                     f"| {r['bss_raw']:+.3f} | {r['bss_cal']:+.3f} |")
    lines += ["", "The raw ensemble is **overconfident**: a deterministic model damps small differences, so its members agree "
              "more than the real error warrants. We therefore report a **calibrated chance**: the raw fraction of members "
              "with rain is mapped to how often rain actually happened in such cases (fitted on every other 2021 starting "
              "day, about 9 days apart, and checked on the rest). Both halves come from the same year and season, so the "
              "checked skill is somewhat optimistic; a fully independent check needs a second held-out year. Brier skill > 0 means better than always forecasting the average frequency.", "",
              f"## Chance of rain > 10 mm/day, days 3–8, held-out days (nudge size {best})", "",
              "| Chance shown | Cases | Raw: forecast → observed | Calibrated: forecast → observed |", "|---|---|---|---|"]
    for (lo, hi, n, pf_, of_), (_, _, n2, pc, oc) in zip(b["rel_raw"], b["rel_cal"]):
        fmt = lambda x: "–" if not np.isfinite(x) else f"{x:.0%}"
        lines.append(f"| {lo:.0%}–{hi:.0%} | {n} / {n2} | {fmt(pf_)} → {fmt(of_)} | {fmt(pc)} → {fmt(oc)} |")
    out = REPO / "docs" / "RELIABILITY.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("chosen nudge size:", best, "| wrote", out)


if __name__ == "__main__":
    main()
