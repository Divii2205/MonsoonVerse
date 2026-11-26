"""Plotly figures for the dashboard: maps with coastline and wind arrows, animations, ripple charts."""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go

from .geo import CITIES, LAT, LON

ARROW_EVERY = 2
ARROW_SCALE = 0.18           # degrees per m/s


def _coast(lsm):
    return go.Contour(z=lsm, x=LON, y=LAT, contours=dict(start=0.5, end=0.5, size=1, coloring="lines"),
                      line=dict(width=1.2), colorscale=[[0, "#333"], [1, "#333"]], showscale=False, hoverinfo="skip")


def _arrows(u, v):
    xs, ys = [], []
    for i in range(0, len(LAT), ARROW_EVERY):
        for j in range(0, len(LON), ARROW_EVERY):
            x0, y0 = LON[j], LAT[i]
            x1, y1 = x0 + ARROW_SCALE * u[i, j], y0 + ARROW_SCALE * v[i, j]
            xs += [x0, x1, None]; ys += [y0, y1, None]
    return go.Scatter(x=xs, y=ys, mode="lines", line=dict(color="rgba(20,20,20,0.55)", width=1), hoverinfo="skip", showlegend=False)


def _cities():
    return go.Scatter(x=[c[1] for c in CITIES.values()], y=[c[0] for c in CITIES.values()], mode="markers+text",
                      text=list(CITIES), textposition="top center", textfont=dict(size=9),
                      marker=dict(size=5, color="black"), hoverinfo="text", showlegend=False)


def _layout(fig, title, height=520):
    fig.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=50, b=10),
                      xaxis=dict(title="lon °E", range=[LON[0] - 0.5, LON[-1] + 0.5], constrain="domain"),
                      yaxis=dict(title="lat °N", range=[LAT[0] - 0.5, LAT[-1] + 0.5], scaleanchor="x", scaleratio=1))
    return fig


def heat(z, scale, zmin=None, zmax=None, unit="", mid=None):
    return go.Heatmap(z=z, x=LON, y=LAT, colorscale=scale, zmin=zmin, zmax=zmax, zmid=mid,
                      colorbar=dict(title=unit, thickness=12), hovertemplate="%{y}°N %{x}°E: %{z:.1f} " + unit + "<extra></extra>")


def map_fig(z, title, scale, lsm, unit="", zmin=None, zmax=None, mid=None, wind=None, height=480):
    data = [heat(z, scale, zmin, zmax, unit, mid), _coast(lsm)]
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
        fig.update_xaxes(visible=False, row=r, col=c)
        fig.update_yaxes(visible=False, scaleanchor=f"x{k + 1 if k else ''}", row=r, col=c)
    fig.update_layout(coloraxis=dict(colorscale=scale, cmin=zmin, cmax=zmax, cmid=mid, colorbar=dict(title=unit, thickness=10)),
                      height=230 * rows, margin=dict(l=5, r=5, t=30, b=5), showlegend=False)
    fig.update_annotations(font_size=11)
    return fig


DIFF_NAMES = ["Temperature (°C)", "Rain (mm/day)", "Wind east-west (m/s)", "Wind north-south (m/s)", "Pressure (hPa)", "Moisture (kg/m²)"]
DIFF_SCALE = np.array([1, 1, 1, 1, 0.01, 1], "f4")


def diff_grid(d, lsm):
    """d [6,H,W] what-if minus normal for one day: six small maps, each on its own symmetric scale (red = more)."""
    from plotly.subplots import make_subplots
    d = d * DIFF_SCALE[:, None, None]
    lims = [float(np.abs(d[c]).max()) for c in range(6)]
    titles = [f"{n}: up to {l:+.2f}".replace("+", "±") for n, l in zip(DIFF_NAMES, lims)]
    fig = make_subplots(rows=2, cols=3, subplot_titles=titles, horizontal_spacing=0.02, vertical_spacing=0.08)
    for c in range(6):
        r, col = c // 3 + 1, c % 3 + 1
        lim = lims[c] or 1e-6
        fig.add_trace(go.Heatmap(z=d[c], x=LON, y=LAT, colorscale="RdBu_r", zmin=-lim, zmax=lim, zmid=0, showscale=False,
                                 hovertemplate="%{y}°N %{x}°E: %{z:+.2f}<extra></extra>"), r, col)
        fig.add_trace(_coast(lsm), r, col)
        fig.update_xaxes(visible=False, row=r, col=col)
        fig.update_yaxes(visible=False, scaleanchor=f"x{c + 1 if c else ''}", row=r, col=col)
    fig.update_layout(height=560, margin=dict(l=5, r=5, t=40, b=5), showlegend=False)
    fig.update_annotations(font_size=12)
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
    fig.add_bar(x=days, y=area, name="squares noticeably affected", marker_color="#8fb3d9", yaxis="y")
    fig.add_scatter(x=days, y=reach, name="how far beyond the changed area (km)", mode="lines+markers", yaxis="y2", line=dict(color="#c0392b"))
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=40, b=10), title="Ripple: how far the change has spread each day",
                      xaxis=dict(title="forecast day"), yaxis=dict(title="cells"),
                      yaxis2=dict(title="km", overlaying="y", side="right"), legend=dict(orientation="h", y=-0.25))
    return fig
