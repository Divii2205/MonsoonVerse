"""Plotly figures for the dashboard: maps with coastline and wind arrows, animations, ripple charts."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

from .geo import CITIES, DIVERGING, LAT, LON, RAIN  # noqa: F401

# ---- house style ---------------------------------------------------------------------------------------------------
INK, MUTED, RULE, TEAL, TURMERIC = "#13233A", "#5A6B7E", "#D5DDE3", "#0B6E79", "#D08A00"
FONT = "Hanken Grotesk, Segoe UI, Helvetica, Arial, sans-serif"
CHART_CONFIG = {"displayModeBar": False, "scrollZoom": False}       # pass as st.plotly_chart(config=...)
SERIES = ["#0B6E79", "#2B3A8C", "#D08A00", "#B23A48", "#4F8A3C", "#7A4E9E", "#C66B2E", "#3C7DB0"]

pio.templates["monsoonverse"] = go.layout.Template(layout=go.Layout(
    font=dict(family=FONT, size=12, color=INK), colorway=SERIES,
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    title=dict(x=0, xanchor="left", font=dict(size=14, color=INK)),
    xaxis=dict(gridcolor="#E4EAEE", linecolor=RULE, zeroline=False, tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
    yaxis=dict(gridcolor="#E4EAEE", linecolor=RULE, zeroline=False, tickfont=dict(color=MUTED), title_font=dict(color=MUTED)),
    hoverlabel=dict(bgcolor="white", bordercolor=RULE, font=dict(family=FONT, color=INK)),
    legend=dict(font=dict(color=MUTED)),
    coloraxis=dict(colorbar=dict(outlinewidth=0, thickness=10, tickfont=dict(color=MUTED))),
))
pio.templates.default = "monsoonverse"

# colour scales live in geo.py (RAIN, DIVERGING)

ARROW_EVERY = 2
ARROW_SCALE = 0.18           # degrees per m/s


GEO_FILE = Path(__file__).parent / "assets" / "india_geo.json"


@lru_cache(maxsize=1)
def geo_shapes():
    return json.loads(GEO_FILE.read_text()) if GEO_FILE.exists() else None


def _lines(rings, color, width, dash=None):
    xs, ys = [], []
    for r in rings:
        xs += [p[0] for p in r] + [None]; ys += [p[1] for p in r] + [None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=color, width=width, dash=dash), hoverinfo="skip", showlegend=False)


def _outlines(lsm):
    """Neighbouring countries (grey), Indian states (thin) and India's official outline (bold).
    Falls back to a coastline traced from the land-sea mask if the geo file is missing."""
    g = geo_shapes()
    if g is None:
        return [go.Contour(z=lsm, x=LON, y=LAT, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
                           line=dict(width=1.2), colorscale=[[0, "#333"], [1, "#333"]], showscale=False, hoverinfo="skip")]
    states = [r for rs in g["states"].values() for r in rs]
    return [_lines(g["neighbours"], "rgba(90,107,126,0.45)", 0.7), _lines(states, "rgba(19,35,58,0.35)", 0.6),
            _lines(g["india"], INK, 1.3)]


def _coast(lsm):
    """Kept for compatibility: a single outline trace (India's border, or the land-sea coastline)."""
    return _outlines(lsm)[-1]


def _arrows(u, v):
    xs, ys = [], []
    for i in range(0, len(LAT), ARROW_EVERY):
        for j in range(0, len(LON), ARROW_EVERY):
            x0, y0 = LON[j], LAT[i]
            x1, y1 = x0 + ARROW_SCALE * u[i, j], y0 + ARROW_SCALE * v[i, j]
            xs += [x0, x1, None]; ys += [y0, y1, None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(19,35,58,0.6)", width=1), hoverinfo="skip", showlegend=False)


LABEL_POS = {"Chennai": "middle right", "Bengaluru": "middle left", "Bhubaneswar": "middle right",
             "Kolkata": "top right", "Ahmedabad": "top center", "Mumbai": "middle left"}


def _cities():
    return go.Scatter(x=[c[1] for c in CITIES.values()], y=[c[0] for c in CITIES.values()], mode="markers+text",
                      text=list(CITIES), textposition=[LABEL_POS.get(c, "top center") for c in CITIES], textfont=dict(size=10, color=INK),
                      marker=dict(size=5, color=INK, line=dict(width=1, color="white")), cliponaxis=False, hoverinfo="text", showlegend=False)


def _layout(fig, title, height=520):
    fig.update_layout(title=title, height=height, margin=dict(l=4, r=4, t=40 if title else 8, b=4),
                      xaxis=dict(range=[LON[0] - 0.5, LON[-1] + 0.5], constrain="domain", showgrid=False, ticksuffix="°E",
                                 showline=False, dtick=10),
                      yaxis=dict(range=[LAT[0] - 0.5, LAT[-1] + 0.5], scaleanchor="x", scaleratio=1, constrain="domain", showgrid=False,
                                 ticksuffix="°N", showline=False, dtick=10))
    return fig


def heat(z, scale, zmin=None, zmax=None, unit="", mid=None):
    return go.Heatmap(z=z, x=LON, y=LAT, colorscale=scale, zmin=zmin, zmax=zmax, zmid=mid,
                      colorbar=dict(title=dict(text=unit, font=dict(color=MUTED)), thickness=10, outlinewidth=0, len=0.8), hovertemplate="%{y}°N %{x}°E: %{z:.1f} " + unit + "<extra></extra>")


def map_fig(z, title, scale, lsm, unit="", zmin=None, zmax=None, mid=None, wind=None, height=480):
    data = [heat(z, scale, zmin, zmax, unit, mid), *_outlines(lsm)]
    if wind is not None:
        data.append(_arrows(*wind))
    data.append(_cities())
    return _layout(go.Figure(data=data), title, height)


def small_multiples(frames_z, labels, scale, lsm, zmin, zmax, unit, cols=5, mid=None):
    """All forecast days side by side on one shared colour scale (no animation, nothing flashes)."""
    from plotly.subplots import make_subplots
    n = len(frames_z); rows = int(np.ceil(n / cols))
    fig = make_subplots(rows=rows, cols=cols, subplot_titles=labels, horizontal_spacing=0.01, vertical_spacing=0.06)
    for k in range(n):
        r, c = k // cols + 1, k % cols + 1
        fig.add_trace(go.Heatmap(z=frames_z[k], x=LON, y=LAT, coloraxis="coloraxis",
                                 hovertemplate="%{y}°N %{x}°E: %{z:.1f} " + unit + "<extra></extra>"), r, c)
        fig.add_trace(_coast(lsm), r, c)
        fig.update_xaxes(range=[LON[0] - 0.5, LON[-1] + 0.5], row=r, col=c)
        fig.update_yaxes(range=[LAT[0] - 0.5, LAT[-1] + 0.5], row=r, col=c)
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k + 1 if k else ''}", row=r, col=c)
    fig.update_layout(coloraxis=dict(colorscale=scale, cmin=zmin, cmax=zmax, cmid=mid, colorbar=dict(title=dict(text=unit), thickness=10, outlinewidth=0)),
                      height=235 * rows, margin=dict(l=5, r=5, t=30, b=5), showlegend=False)
    fig.update_annotations(font=dict(size=11, color=MUTED))
    return fig


DIFF_NAMES = ["Temperature (°C)", "Rain (mm/day)", "Wind east-west (m/s)", "Wind north-south (m/s)", "Pressure (hPa)", "Moisture (kg/m²)"]
DIFF_SCALE = np.array([1, 1, 1, 1, 0.01, 1], "f4")


def diff_grid(d, lsm):
    """d [6,H,W] scenario minus baseline for one day: six small maps, each on its own symmetric scale (red = more)."""
    from plotly.subplots import make_subplots
    d = d * DIFF_SCALE[:, None, None]
    lims = [float(np.abs(d[c]).max()) for c in range(6)]
    titles = [f"{n}: up to {l:+.2f}".replace("+", "±") for n, l in zip(DIFF_NAMES, lims)]
    fig = make_subplots(rows=2, cols=3, subplot_titles=titles, horizontal_spacing=0.02, vertical_spacing=0.08)
    for c in range(6):
        r, col = c // 3 + 1, c % 3 + 1
        lim = lims[c] or 1e-6
        fig.add_trace(go.Heatmap(z=d[c], x=LON, y=LAT, colorscale=DIVERGING, zmin=-lim, zmax=lim, zmid=0, showscale=False,
                                 hovertemplate="%{y}°N %{x}°E: %{z:+.2f}<extra></extra>"), r, col)
        fig.add_trace(_coast(lsm), r, col)
        fig.update_xaxes(range=[LON[0] - 0.5, LON[-1] + 0.5], row=r, col=col)
        fig.update_yaxes(range=[LAT[0] - 0.5, LAT[-1] + 0.5], row=r, col=col)
        fig.update_xaxes(visible=False, row=r, col=col)
        fig.update_yaxes(visible=False, scaleanchor=f"x{c + 1 if c else ''}", row=r, col=col)
    fig.update_layout(height=560, margin=dict(l=5, r=5, t=40, b=5), showlegend=False)
    fig.update_annotations(font=dict(size=12, color=MUTED))
    return fig


def ripple(energy, src_mask):
    """energy [K,H,W] (squared response in std units). Returns per-day affected area and reach in km."""
    ii, jj = np.indices(src_mask.shape)
    si, sj = np.where(src_mask)
    dist = np.sqrt(((ii[..., None] - si) ** 2 + (jj[..., None] - sj) ** 2)).min(-1) * 111.0
    area, reach, outside = [], [], []
    ref = max(energy[0].max(), 1e-12)
    for e in energy:
        hit = e > 0.01 * ref
        area.append(int(hit.sum()))
        reach.append(float(dist[hit].max()) if hit.any() else 0.0)
        outside.append(float(e[dist > 0].sum() / max(e.sum(), 1e-12) * 100))
    return area, reach, outside


def ripple_fig(area, reach, outside):
    days = list(range(1, len(area) + 1))
    fig = go.Figure()
    fig.add_bar(x=days, y=area, name="squares noticeably affected", marker_color="#BFD9DB", yaxis="y")
    fig.add_scatter(x=days, y=reach, name="how far beyond the changed area (km)", mode="lines+markers", yaxis="y2", line=dict(color=TEAL, width=2.5))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), title="How far the change has spread, day by day",
                      xaxis=dict(title="forecast day"), yaxis=dict(title="cells"),
                      yaxis2=dict(title="km", overlaying="y", side="right"), legend=dict(orientation="h", y=-0.25))
    return fig
