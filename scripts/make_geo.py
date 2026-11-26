"""Build dashboard/assets/india_geo.json from Natural Earth (public domain, naturalearthdata.com):
  - India's outline from the India point-of-view countries file (ne_10m_admin_0_countries_ind), and neighbours
  - state / union-territory polygons (ne_10m_admin_1_states_provinces), simplified
  - which state each 1° grid square belongs to (5x5 sub-sample majority vote over land)

  python -m scripts.make_geo <folder with the two Natural Earth geojson files>
"""
import json
import sys
from pathlib import Path

import numpy as np


class MPath:
    """Minimal point-in-polygon (even-odd ray casting) so this script needs only numpy."""

    def __init__(self, ring):
        self.x, self.y = ring[:, 0], ring[:, 1]

    def contains_points(self, pts):
        px, py = pts[:, 0:1], pts[:, 1:2]
        x0, y0 = self.x[None, :-1], self.y[None, :-1]
        x1, y1 = self.x[None, 1:], self.y[None, 1:]
        crosses = ((y0 > py) != (y1 > py)) & (px < (x1 - x0) * (py - y0) / np.where(y1 == y0, 1e-12, y1 - y0) + x0)
        return crosses.sum(axis=1) % 2 == 1

REPO = Path(__file__).resolve().parents[1]
LAT = np.arange(6.5, 37.5 + 1e-9, 1.0)
LON = np.arange(65.5, 100.5 + 1e-9, 1.0)
BOX = (63.0, 103.0, 4.0, 40.0)
NEIGHBOURS = {"PAK", "NPL", "BGD", "LKA", "MMR", "CHN", "BTN", "AFG"}
STEP = 0.04            # simplification: keep points at least this far apart (degrees)


def rings(geom):
    polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
    return [np.asarray(r, float) for p in polys for r in p]


def simplify(r):
    keep = [r[0]]
    for p in r[1:]:
        if np.hypot(*(p - keep[-1])) >= STEP:
            keep.append(p)
    keep.append(r[-1])
    return np.round(np.asarray(keep), 3)


def clip_ok(r):
    x0, x1, y0, y1 = BOX
    return (r[:, 0].max() > x0) and (r[:, 0].min() < x1) and (r[:, 1].max() > y0) and (r[:, 1].min() < y1)


def main():
    src = Path(sys.argv[1])
    countries = json.load(open(src / "ne_10m_admin_0_countries_ind.geojson"))["features"]
    states = json.load(open(src / "ne_10m_admin_1_states_provinces.geojson"))["features"]
    a3 = lambda f: f["properties"].get("ADM0_A3_IN") or f["properties"].get("ADM0_A3")
    india = [simplify(r).tolist() for f in countries if a3(f) == "IND" for r in rings(f["geometry"]) if len(r) > 3]
    neigh = [simplify(r).tolist() for f in countries if a3(f) in NEIGHBOURS for r in rings(f["geometry"])
             if len(r) > 3 and clip_ok(np.asarray(r))]
    st = {}
    for f in states:
        if f["properties"].get("adm0_a3") == "IND":
            st[f["properties"]["name"]] = [simplify(r).tolist() for r in rings(f["geometry"]) if len(r) > 3]

    # state of each grid square: majority over a 5x5 sub-sample of the 1° cell
    paths = {n: [MPath(np.asarray(r)) for r in rs] for n, rs in st.items()}
    off = np.linspace(-0.4, 0.4, 5)
    cell_state = [["" for _ in LON] for _ in LAT]
    for i, la in enumerate(LAT):
        for j, lo in enumerate(LON):
            pts = np.array([(lo + dx, la + dy) for dy in off for dx in off])
            votes = {n: sum(int(p.contains_points(pts).sum()) for p in ps) for n, ps in paths.items()}
            best = max(votes, key=votes.get)
            if votes[best] >= 5:
                cell_state[i][j] = best
    out = {"source": "Natural Earth (public domain); India outline from the India point-of-view dataset",
           "india": india, "neighbours": neigh, "states": st, "cell_state": cell_state}
    dst = REPO / "dashboard" / "assets" / "india_geo.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, separators=(",", ":")))
    n_cells = sum(1 for row in cell_state for c in row if c)
    print(f"wrote {dst} ({dst.stat().st_size // 1024} KB): {len(st)} states, {n_cells} grid squares assigned")


if __name__ == "__main__":
    main()
