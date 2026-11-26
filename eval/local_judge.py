"""Local replica of the Round 1 judge, built on the organisers' own scoring functions (monsoon_r1.scoring).

Scores any forecaster f(init_states, doy_sincos, steps, perturbation) -> [steps,6,32,36] on held-out years:
  forecast skill (RMSE 30 + heavy-rain CSI 15), anti-blur (10), shock causality (15)  => estimated 70 automatic points.
Repo (15) and brief (15) are not included.

Usage:
  python -m eval.local_judge --model persistence|climatology|dap [--split dev]
  python -m eval.local_judge --model server        (calls a running server; URL and route from eval/config.json)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import numpy as np
from monsoon_r1 import contract as C
from monsoon_r1 import scoring as S
from monsoon_r1.stats import _doy_index

from eval import windows as W
from monsoonverse.fallback import DampedAnomalyPersistence
from train.data import REPO, WEIGHTS, cache_dir, config, grader_std, load_cache, to_date

LEADS = [0, 3, 7]                     # days 1, 4, 8
TEST_LIKE = ["onset", "heavy_rain", "heatwave", "cyclone", "western_disturbance"]
SHOCK_BASES = ["onset", "heavy_rain", "heatwave", "cyclone", "western_disturbance"]
BOXES = {"warm_ocean": C.BOX_BAY_OF_BENGAL, "monsoon_stall": C.BOX_ARABIAN_SEA}


# ---- forecasters -------------------------------------------------------------------------------------------
def persistence_model(init, doy_sincos, steps, pert=None):
    last = init[-1] + (pert if pert is not None else 0)
    return np.repeat(last[None], steps, axis=0)


def make_climatology_model(clim):
    from monsoonverse.calendar import slots_for_rollout

    def f(init, doy_sincos, steps, pert=None):
        s = slots_for_rollout(doy_sincos[0], doy_sincos[1], steps)
        return np.stack([clim[s[k]] for k in range(1, steps + 1)])
    return f


def make_server_model():
    import requests
    cfg = json.loads((REPO / "eval" / "config.json").read_text())
    url = cfg["server_url"].rstrip("/") + cfg["route"]
    sess = requests.Session()

    def f(init, doy_sincos, steps, pert=None):
        body = {"init_states": C.encode_list(init), "doy_sincos": list(map(float, doy_sincos)), "steps": steps,
                "perturbation": None if pert is None else C.encode_list(pert)}
        r = sess.post(url, json=body, timeout=cfg["timeout_s"])
        r.raise_for_status()
        return np.asarray(r.json()["rollout"], "f4")
    return f


# ---- judging -----------------------------------------------------------------------------------------------
def doy_sincos_of(date_int: int):
    return C.doy_sincos(to_date(date_int).timetuple().tm_yday)


def judge_window(f, data, dates, clim, t, steps=10):
    init = data[t - 2:t + 1]
    truth = data[t + 1:t + 1 + steps]
    t0 = time.perf_counter()
    pred = np.asarray(f(init, doy_sincos_of(dates[t]), steps, None), "f4")
    ms = (time.perf_counter() - t0) * 1000
    bad = S.validity(pred, steps)
    persist = np.repeat(init[-1][None], steps, axis=0)
    climf = np.stack([clim[_doy_index(to_date(dates[t + k]))] for k in range(1, steps + 1)])
    sk = S.skill_vs_best_ref(pred[LEADS], truth[LEADS], persist[LEADS], climf[LEADS])
    d4 = S.skill_vs_best_ref(pred[[3]], truth[[3]], persist[[3]], climf[[3]])
    c_m = S.csi(pred[LEADS, 1], truth[LEADS, 1])
    c_p = S.csi(persist[LEADS, 1], truth[LEADS, 1])
    c_c = S.csi(climf[LEADS, 1], truth[LEADS, 1])
    return {"t": int(t), "date": int(dates[t]), "valid": not bad, "violations": bad, "ms": ms,
            "ss": float(np.nanmean(sk["ss"])) if not bad else 0.0, "ss_ch": sk["ss"],
            "ss_persist_d4": d4["ss_persist"], "csi": c_m, "csi_ref": np.nanmax([c_p, c_c]) if np.isfinite([c_p, c_c]).any() else np.nan,
            "csi_skill": S.csi_skill(c_m, c_p, c_c) if not bad else 0.0,
            "var_ratio": S.variance_ratio(pred[7], truth[7]), "pred": pred}


def spread_numbers(d, box, std):
    """The two numbers behind the kit's 'propagates' check (pass needs both > 1):
    grow = mean outside energy days 4-8 / (1.5 x day-1 outside energy); reach = same / (2% of peak total energy)."""
    e = ((d / std[None, :, None, None]) ** 2).sum(axis=1)
    near = S.near_mask(box)
    out_e = np.array([e[k][~near].sum() for k in range(len(e))])
    late = out_e[3:8].mean()
    peak = max(e.sum(axis=(1, 2)).max(), 1e-12)
    z = np.abs(d / std[None, :, None, None])
    worst = np.unravel_index(z.argmax(), z.shape)
    return {"grow": float(late / max(1.5 * out_e[0], 1e-12)), "reach": float(late / (0.02 * peak)),
            "max_z": float(z.max()), "max_z_where": f"day{worst[0] + 1}/{['t2m', 'tp', 'u10', 'v10', 'msl', 'tcwv'][worst[1]]}"}


def judge_shocks(f, data, dates, t, std, steps=10):
    init = data[t - 2:t + 1]
    sc = doy_sincos_of(dates[t])
    base = np.asarray(f(init, sc, steps, None), "f4")
    res = {}
    for name, box in BOXES.items():
        pert = S.make_shock(name, init[-1], std)
        shock = np.asarray(f(init, sc, steps, pert), "f4")
        res[name] = S.causality_checks(base, shock, box, std)
        res[name].update(spread_numbers(shock - base, box, std))
    null = np.asarray(f(init, sc, steps, S.make_shock("null", init[-1], std)), "f4")
    null_ok = S.null_consistent(base, null, std)
    pts = S.causality_points([res["warm_ocean"], res["monsoon_stall"]], null_ok)
    return {"t": int(t), "date": int(dates[t]), "checks": res, "null_ok": null_ok, "points": pts}


def run(f, split="dev", label="model", quiet=False, years=None) -> dict:
    cfg = config()
    data, dates, static = load_cache()
    clim = np.load(cache_dir() / "clim_dev.npy") if split == "dev" else np.load(WEIGHTS / "climatology.npy")
    if years is None:
        years = cfg["splits"]["dev"]["holdout"] if split == "dev" else cfg["splits"]["final"]["calib"]
    clim_days = clim[[_doy_index(to_date(d)) for d in dates]]
    wins = W.select(data, dates, static, clim_days, years)
    std = grader_std()

    per_cat = {}
    for cat, ts in wins.items():
        per_cat[cat] = [judge_window(f, data, dates, clim, t) for t in ts]
    test_like = [r for c in TEST_LIKE for r in per_cat[c]]

    fp = S.forecast_points([r["ss"] for r in test_like], [r["csi_skill"] for r in test_like])
    ratios = np.array([r["var_ratio"] for r in test_like])
    blur = S.anti_blur_points(ratios)
    shocks = [judge_shocks(f, data, dates, per_cat[c][len(per_cat[c]) // 2]["t"], std) for c in SHOCK_BASES if per_cat[c]]
    caus = float(np.mean([s["points"] for s in shocks]))
    valid_all = all(r["valid"] for c in per_cat for r in per_cat[c])
    d4 = np.array([r["ss_persist_d4"] for r in test_like])
    beats_d4 = bool(np.nanmean(d4) > 0)
    any_local = any(s["checks"][k]["nonzero"] and s["checks"][k]["localized"] for s in shocks for k in BOXES)

    summary = {"label": label, "split": split, "rmse_pts": fp["rmse_pts"], "csi_pts": fp["csi_pts"], "blur_pts": blur,
               "causality_pts": caus, "total_70": fp["rmse_pts"] + fp["csi_pts"] + blur + caus,
               "mean_ss": fp["mean_ss"], "mean_csi_skill": fp["mean_csi_skill"],
               "gate_valid": valid_all, "gate_beats_persistence_d4": beats_d4, "gate_shock_local": any_local}
    if not quiet:
        report(summary, per_cat, ratios, d4, shocks)
    return summary


def _f(x, n=3):
    return "nan" if x is None or not np.isfinite(x) else f"{x:.{n}f}"


def report(s, per_cat, ratios, d4, shocks):
    ch = C.CHANNELS
    print(f"\n=== Local judge: {s['label']} ({s['split']} holdout) ===")
    print(f"ESTIMATED AUTOMATIC SCORE: {s['total_70']:.1f} / 70   "
          f"(RMSE {s['rmse_pts']:.1f}/30, CSI {s['csi_pts']:.1f}/15, blur {s['blur_pts']:.1f}/10, shocks {s['causality_pts']:.1f}/15)")
    print(f"gates: valid={s['gate_valid']}  beats persistence d4={s['gate_beats_persistence_d4']}  local shock={s['gate_shock_local']}")
    print(f"mean SS={_f(s['mean_ss'])} (full marks at 0.12)   mean CSI skill={_f(s['mean_csi_skill'])} (full marks at 0.10)\n")
    print(f"{'category':22s} {'n':>3s} {'SS':>7s} {'CSI':>6s} {'CSIref':>6s} {'CSIsk':>6s}  SS per channel " + " ".join(f"{c:>6s}" for c in ch))
    for cat, rs in per_cat.items():
        if not rs:
            continue
        ssc = np.nanmean(np.array([r["ss_ch"] for r in rs]), axis=0)
        print(f"{cat:22s} {len(rs):3d} {np.mean([r['ss'] for r in rs]):7.3f} {_f(np.nanmean([r['csi'] for r in rs]),2):>6s} "
              f"{_f(np.nanmean([r['csi_ref'] for r in rs]),2):>6s} {_f(np.nanmean([r['csi_skill'] for r in rs]),2):>6s}  {'':14s} "
              + " ".join(f"{x:6.3f}" for x in ssc))
    print("\nday-8 variance ratio (pass 0.4-2.5):  " + "  ".join(f"{c}={_f(v,2)}" for c, v in zip(ch, np.nanmean(ratios, axis=0))))
    print("day-4 skill vs persistence:          " + "  ".join(f"{c}={_f(v,3)}" for c, v in zip(ch, np.nanmean(d4, axis=0))))
    print("\nshocks (per base window):")
    for sh in shocks:
        line = f"  {sh['date']}  pts={sh['points']:.2f}  null_ok={sh['null_ok']}"
        for k, r in sh["checks"].items():
            line += (f" | {k}: nz={r['nonzero']} loc={r['localized']}({_f(r.get('near_frac_day1'),2)}) "
                     f"prop={r['propagates']}(grow {_f(r['grow'],2)} reach {_f(r['reach'],2)}) stable={r['stable']}(max {_f(r['max_z'],1)} std {r['max_z_where']})")
        print(line)
    ms = [r["ms"] for rs in per_cat.values() for r in rs]
    print(f"\nlatency per 10-step call: median {np.median(ms):.1f} ms, max {np.max(ms):.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="dap", choices=["persistence", "climatology", "dap", "twin", "server"])
    ap.add_argument("--split", default="dev", choices=["dev", "final"])
    ap.add_argument("--ckpt", default="weights/twin.pt", help="checkpoint for --model twin")
    ap.add_argument("--calib", default=None, help="calibration.json for --model twin (default: none)")
    ap.add_argument("--shock-all-days", action="store_true", help="twin: apply shocks to all 3 input days")
    ap.add_argument("--years", default=None, help="evaluate on other years, e.g. 2015-2016 (default: the split's holdout)")
    a = ap.parse_args()
    years = None if a.years is None else [int(y) for y in a.years.split("-")][:2] * (1 if "-" in a.years else 2)
    label = a.model
    if a.model == "twin":
        from monsoonverse.twin import NeuralTwin
        clim = np.load(cache_dir() / "clim_dev.npy") if a.split == "dev" else np.load(WEIGHTS / "climatology.npy")
        ckpt = Path(a.ckpt) if Path(a.ckpt).is_absolute() else REPO / a.ckpt
        calib = None if a.calib is None else (Path(a.calib) if Path(a.calib).is_absolute() else REPO / a.calib)
        twin = NeuralTwin(ckpt, clim, calib)
        if a.shock_all_days:
            twin.calib = {**(twin.calib or {"beta": [[1.0] * 6]}), "shock_all_days": True}
        f = twin.simulate
        label = f"twin:{ckpt.parent.name}/{ckpt.name}" + ("+calib" if calib else "") + ("+shockB" if a.shock_all_days else "")
    elif a.model == "persistence":
        f = persistence_model
    elif a.model == "climatology":
        clim = np.load(cache_dir() / "clim_dev.npy") if a.split == "dev" else np.load(WEIGHTS / "climatology.npy")
        f = make_climatology_model(clim)
    elif a.model == "dap":
        if a.split == "dev":
            m = DampedAnomalyPersistence(np.load(cache_dir() / "clim_dev.npy"), np.load(cache_dir() / "dap_coef_dev.npz")["coef"])
        else:
            m = DampedAnomalyPersistence.load(WEIGHTS)
        f = m.simulate
    elif a.model == "server":
        f = make_server_model()
    if years is not None:
        label += f"@{years[0]}-{years[1]}"
    s = run(f, a.split, label, years=years)
    try:
        fh = open(REPO / "docs" / "EXPERIMENTS.md", "a", encoding="utf-8")
    except OSError:
        return                                   # read-only checkout: skip the log
    with fh:
        fh.write(f"| {dt.datetime.now():%m-%d %H:%M} | {label} | {a.split} | {s['total_70']:.1f} | {s['rmse_pts']:.1f} | "
                 f"{s['csi_pts']:.1f} | {s['blur_pts']:.1f} | {s['causality_pts']:.1f} | {_f(s['mean_ss'])} | "
                 f"{_f(s['mean_csi_skill'])} | {s['gate_beats_persistence_d4']} |\n")


if __name__ == "__main__":
    main()
