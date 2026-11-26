"""MonsoonVerse dashboard: forecast, scenarios, impact, uncertainty and validation, driven live by the server API.

Run (server first):  python serve.py --port 8000
                     streamlit run dashboard/app.py          (from the repo root, so .streamlit/config.toml applies)
Starting weather comes from dashboard/showcase.npz or, if available, the organisers' NetCDF (path in config.json or
the MONSOON_NC environment variable). The dashboard never imports the model.
"""
from __future__ import annotations

import datetime as dt
import html
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import client, ensemble, geo, impact, physics, plots, shocks, soil  # noqa: E402

for _m in (geo, client, shocks, impact, plots, physics, soil, ensemble):   # pick up edited helpers without restarting
    importlib.reload(_m)

st.set_page_config(page_title="MonsoonVerse · India weather twin", layout="wide", page_icon="🌧️",
                   initial_sidebar_state="expanded")

# ---- house style ------------------------------------------------------------------------------------------------
st.html("""
<style>
[data-testid="stDecoration"] { display: none; }
.block-container { padding-top: 1.6rem; padding-bottom: 4rem; max-width: 1480px; }
h1, h2, h3, h4 { letter-spacing: -0.01em; }
h3 { font-weight: 650; margin-top: 0.6rem; }
[data-testid="stMetric"] { border-top: 2px solid #13233A; padding-top: 0.55rem; }
[data-testid="stMetricLabel"] p { color: #5A6B7E; font-size: 0.86rem; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; font-weight: 650; }
[data-testid="stMetricDelta"] { font-variant-numeric: tabular-nums; }
.stTabs [data-baseweb="tab-list"] { gap: 1.6rem; border-bottom: 1px solid #D5DDE3; }
.stTabs [data-baseweb="tab"] { padding: 0.5rem 0.1rem; }
.stTabs button[role="tab"] p, .stTabs button[role="tab"] div { font-size: 1.02rem !important; font-weight: 600; }
.lead { color: #3D4F64; font-size: 1.02rem; line-height: 1.55; max-width: 74ch; margin: 0.2rem 0 1.1rem; }
.step { color: #5A6B7E; font-size: 0.82rem; font-weight: 600; margin: 1.4rem 0 -0.2rem; }

/* masthead */
.mv-head { display: grid; grid-template-columns: minmax(260px, 1fr) minmax(380px, 1.5fr); gap: 2.4rem;
           align-items: end; padding-bottom: 1.1rem; border-bottom: 1px solid #D5DDE3; margin-bottom: 0.4rem; }
div.mv-word { font-size: 2.4rem; font-weight: 760; letter-spacing: -0.035em; line-height: 1; color: #13233A; margin: 0; }
.mv-sub { color: #5A6B7E; font-size: 0.98rem; margin-top: 0.45rem; }
.mv-run { margin-top: 0.9rem; font-size: 0.92rem; color: #13233A; }
.mv-run b { font-weight: 650; }
.mv-pill { display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.8rem; color: #0B5560;
           background: #DDEFF0; border-radius: 999px; padding: 0.15rem 0.6rem; margin-left: 0.5rem; white-space: nowrap; }
.mv-pill i { width: 7px; height: 7px; border-radius: 50%; background: #0B6E79; display: inline-block; }
.mv-pulse-title { font-size: 0.8rem; color: #5A6B7E; margin-bottom: 0.35rem; display: flex; justify-content: space-between; }
.mv-pulse { display: flex; align-items: flex-end; gap: 3px; height: 74px; }
.mv-bar { flex: 1; border-radius: 2px 2px 0 0; min-height: 2px; position: relative; }
.mv-bar.obs { background: #C3CDD5; }
.mv-days { display: flex; gap: 3px; margin-top: 0.3rem; }
.mv-days span { flex: 1; text-align: center; font-size: 0.66rem; color: #7A8A9B; font-variant-numeric: tabular-nums;
                white-space: nowrap; overflow: hidden; }
.mv-days span.now { color: #13233A; font-weight: 650; }
@media (max-width: 900px) { .mv-head { grid-template-columns: 1fr; gap: 1rem; } .mv-days span { font-size: 0.55rem; } }

/* sidebar */
section[data-testid="stSidebar"] h3 { font-size: 0.95rem; color: #9FB3C6; font-weight: 600; margin-top: 1rem; }
.sb-brand { font-weight: 760; font-size: 1.25rem; letter-spacing: -0.03em; color: #FFFFFF; }
.sb-note { color: #9FB3C6; font-size: 0.82rem; line-height: 1.45; }
</style>
""")


def lead(text: str):
    st.markdown(f'<p class="lead">{text}</p>', unsafe_allow_html=True)


def step(text: str):
    st.markdown(f'<p class="step">{text}</p>', unsafe_allow_html=True)


def chart(fig, key, where=st):
    where.plotly_chart(fig, width="stretch", key=key, config=plots.CHART_CONFIG)


# ---- guided tour ------------------------------------------------------------------------------------------------
TOUR = [
    ("Welcome to MonsoonVerse",
     "MonsoonVerse is an **AI simulator of India's daily weather**.\n\n"
     "- It reads the **last 3 days** of weather and simulates the **days ahead**, one day at a time.\n"
     "- You can then run a **scenario**: change something (a warmer sea, weaker monsoon winds) and see how the "
     "following days turn out differently.\n\n"
     "This tour shows where everything is. It takes under a minute."),
    ("Set up a scenario",
     "The **left panel** sets the scenario: a **starting day** (for example *Monsoon onset* or *Pre-monsoon heatwave*, "
     "real days from 2020 and 2021) and **how many days** to simulate.\n\n"
     "The strip at the top shows India's average rain for each day: grey bars are observed, coloured bars are simulated."),
    ("Forecast",
     "**Forecast** shows the simulation with nothing changed.\n\n"
     "- Choose a variable: rain, temperature, moisture, pressure or wind.\n"
     "- Move the **day slider** to step through the days on the large map.\n"
     "- Below it: every day at a glance, and a chart for eight cities."),
    ("Scenario",
     "**Scenario** works in three steps:\n\n"
     "1. **Choose a change**, e.g. *Weaker monsoon winds*.\n"
     "2. Press **Run scenario**.\n"
     "3. **Compare** three maps: *baseline*, *scenario* and *difference*. In the difference map, "
     "**red means more** and **blue means less** in the scenario.\n\n"
     "A ripple chart shows the change starting locally and then spreading."),
    ("Impact",
     "**Impact** turns weather into consequences and compares the baseline forecast with the scenario:\n\n"
     "- soil moisture and crop water stress, state by state, with a sowing warning in the Kharif season\n"
     "- rain against normal in IMD categories, heat stress, flood risk and wind power\n"
     "- plain-language sentences on what changed"),
    ("Uncertainty",
     "**Uncertainty** runs many slightly different simulations and shows the **chance** of heavy rain or heat stress "
     "at each place. Where the runs disagree, the forecast is less certain. The rain chances are calibrated against "
     "2021, a year the model never trained on."),
    ("Validation",
     "**Validation** runs 11 physics tests on your starting day, e.g. *weaker monsoon winds lead to less rain on the "
     "Western Ghats* or *a pressure dip makes winds turn anticlockwise*. Each shows a pass or fail and the reason "
     "we expect it."),
    ("You're ready",
     "Start with **Forecast**, then try **Scenario** → *Weaker monsoon winds* → **Run scenario**, then open **Impact**.\n\n"
     "Reopen this tour any time with **Take the tour** in the left panel; **Overview** has the full guide."),
]


def _end_tour():
    st.session_state["tour_done"] = True
    st.session_state["tour_step"] = 0


@st.dialog("Guided tour", width="large", on_dismiss=_end_tour)
def tour():
    i = st.session_state.get("tour_step", 0)
    title, body = TOUR[i]
    st.markdown(f"### {title}")
    st.markdown(body)
    st.progress((i + 1) / len(TOUR), text=f"Step {i + 1} of {len(TOUR)}")
    c1, c2, c3 = st.columns(3)
    if c1.button("Back", disabled=i == 0, key="tour_back", width="stretch"):
        st.session_state["tour_step"] = i - 1; st.rerun()
    if c2.button("Skip tour", key="tour_skip", width="stretch"):
        _end_tour(); st.rerun()
    last = i == len(TOUR) - 1
    if c3.button("Start exploring" if last else "Next", type="primary", key="tour_next", width="stretch"):
        if last:
            _end_tour()
        else:
            st.session_state["tour_step"] = i + 1
        st.rerun()


# ---- static resources -------------------------------------------------------------------------------------------
@st.cache_resource
def statics():
    z = np.load(ROOT / "weights" / "static.npz")
    return {"land_sea_mask": z["land_sea_mask"], "orography_m": z["orography_m"]}


@st.cache_resource
def climatology():
    return np.load(ROOT / "weights" / "climatology.npy")


@st.cache_resource
def channel_std():
    return np.array(json.loads((ROOT / "weights" / "stats.json").read_text())["std"], "f4")


@st.cache_resource
def soil_climatology():
    return soil.climatological_soil(climatology())


@st.cache_resource
def cell_states():
    g = plots.geo_shapes()
    return g["cell_state"] if g else None


@st.cache_resource
def showcase():
    p = ROOT / "dashboard" / "showcase.npz"
    return dict(np.load(p, allow_pickle=False)) if p.exists() else None


@st.cache_resource
def dataset(path):
    import xarray as xr
    ds = xr.open_dataset(path)
    return ds, ds["time"].values.astype("datetime64[D]")


@st.cache_data(show_spinner=False, max_entries=64)
def run_sim(init, sc, steps, pert=None):
    return client.simulate(init, sc, steps, pert)


def display(z, var):
    return geo.VARS[var][2](z)


def display_diff(z, var):
    return z / 100.0 if geo.VARS[var][0] == 4 else z


def colour_range(z, ch):
    if ch == 1:
        return 0.0, float(max(np.nanpercentile(z, 99), 20.0))
    return float(np.nanpercentile(z, 1)), float(np.nanpercentile(z, 99))


def scale_colour(scale, x):
    """Interpolate a Plotly colour scale (list of [pos, '#rrggbb']) at x in [0, 1]."""
    x = float(np.clip(x, 0, 1))
    for (p0, c0), (p1, c1) in zip(scale[:-1], scale[1:]):
        if x <= p1:
            t = 0 if p1 == p0 else (x - p0) / (p1 - p0)
            a = [int(c0[i:i + 2], 16) for i in (1, 3, 5)]; b = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
            return "#" + "".join(f"{round(u + t * (v - u)):02x}" for u, v in zip(a, b))
    return scale[-1][1]


CASE_HELP = {
    "Monsoon onset": "the days when the monsoon rains arrive over Kerala",
    "Heavy monsoon rain": "a very wet spell in the middle of the monsoon",
    "Pre-monsoon heatwave": "an unusually hot spell before the monsoon",
    "Cyclone season low": "a deep low-pressure system over the sea",
    "Winter western disturbance": "a winter storm bringing rain and snow to North India",
}

WHATIF = {
    "Warmer Bay of Bengal": ("warm_ocean", "Air over the Bay of Bengal is **3 °C warmer** and carries **15% more moisture**. "
                             "This is one of the two benchmark scenarios.", "Temperature"),
    "Weaker monsoon winds": ("monsoon_stall", "Winds over the Arabian Sea are **40% weaker**, like a stalling monsoon. "
                             "This is one of the two benchmark scenarios.", "Rain"),
    "Rajasthan heat dome": ("heat_dome", "A patch of air over Rajasthan is **3 °C hotter**.", "Temperature"),
    "Moisture surge over the Ganges plains": ("moisture_surge", "Much **more water vapour** over Uttar Pradesh and Bihar.", "Rain"),
    "Low pressure in the Bay of Bengal": ("depression", "Pressure drops by **5 hPa** in the Bay, like a developing depression.",
                                          "Pressure"),
    "Design my own": ("custom", "Choose the place, size, variable and amount yourself.", "Rain"),
}

# ---- sidebar: scenario ------------------------------------------------------------------------------------------
st.sidebar.markdown('<div class="sb-brand">MonsoonVerse</div>'
                    '<div class="sb-note">Digital twin of India\'s daily weather</div>', unsafe_allow_html=True)
h = client.health()
if not (h and h.get("status") == "ready"):
    st.markdown('<div class="mv-word">MonsoonVerse</div>', unsafe_allow_html=True)
    st.error(f"**The simulation server isn't reachable at {client.BASE}.** Start it with `python serve.py --port 8000` "
             "(or `docker compose up`), then reload this page.")
    st.stop()

st.sidebar.markdown("### Starting day")
sc_data = showcase()
nc_path = os.environ.get("MONSOON_NC", client.CFG.get("nc_path", ""))
sources = (["Example days"] if sc_data is not None else []) + (["Any date"] if nc_path and Path(nc_path).exists() else [])
if not sources:
    st.error("No starting weather is available. Add `dashboard/showcase.npz`, or set `MONSOON_NC` to the organisers' NetCDF file.")
    st.stop()
src = st.sidebar.radio("Source", sources, horizontal=True, label_visibility="collapsed")
if src == "Example days":
    labels = [str(x) for x in sc_data["labels"]]
    i = st.sidebar.selectbox("Example day", range(len(labels)), format_func=lambda k: labels[k])
    init, doy, start_label = sc_data["inits"][i].astype("f4"), float(sc_data["doys"][i]), labels[i]
    kind = labels[i].split(" · ")[0]
    st.sidebar.markdown(f'<div class="sb-note">{html.escape(kind)}: {CASE_HELP.get(kind, "")}.</div>', unsafe_allow_html=True)
else:
    ds, days = dataset(nc_path)
    lo, hi = days[2].astype(dt.date), days[-1].astype(dt.date)
    when = st.sidebar.date_input("Last observed day", value=hi.replace(month=6, day=1), min_value=lo, max_value=hi)
    t = int(np.where(days == np.datetime64(when))[0][0])
    init = ds["data"].values[t - 2:t + 1].astype("f4")
    doy, start_label = float(when.timetuple().tm_yday), when.strftime("%d %b %Y")
st.sidebar.markdown("### Horizon")
steps = st.sidebar.slider("Days to simulate", 5, 30, 10)
st.sidebar.markdown("### Help")
if st.sidebar.button("Take the tour", width="stretch"):
    st.session_state["tour_done"] = False; st.session_state["tour_step"] = 0

if not st.session_state.get("tour_done", False):
    tour()

sc = geo.sincos(doy)
lsm = statics()["land_sea_mask"]
land = lsm > 0.5
day_labels = [f"Day {k} · {geo.day_label(doy + k)}" for k in range(1, steps + 1)]
short_labels = [f"Day {k}" for k in range(1, steps + 1)]
clim_fut = climatology()[geo.future_slots(sc, steps)]
with st.spinner("Simulating…"):
    prime, prime_ms = run_sim(init, sc, steps)
st.sidebar.markdown(f'<div class="sb-note" style="margin-top:1.5rem">Model {html.escape(str(h.get("model_name")))} · '
                    f'server {html.escape(client.BASE)}<br>Last run {prime_ms:.0f} ms</div>', unsafe_allow_html=True)

# ---- masthead: the monsoon pulse (India's land-average rain, observed then simulated) ---------------------------
w = (geo.lat_weights()[:, None] * land)
rain_series = [float((d[1] * w).sum() / w.sum()) for d in init] + [float((d[1] * w).sum() / w.sum()) for d in prime]
top = max(max(rain_series), 6.0)
bars, ticks = [], []
for n_, r in enumerate(rain_series):
    k = n_ - 2                                   # 0 = last observed day
    hgt = max(3.0, 100 * r / top)
    style = f"height:{hgt:.0f}%" + ("" if k <= 0 else f";background:{scale_colour(geo.RAIN, 0.15 + 0.85 * r / top)}")
    bars.append(f'<div class="mv-bar{" obs" if k <= 0 else ""}" style="{style}" title="{geo.day_label(doy + k)}: {r:.1f} mm"></div>')
    lab = geo.day_label(doy + k) if (k <= 0 or steps <= 15 or k % 3 == 0) else ""
    ticks.append(f'<span class="{"now" if k == 0 else ""}">{lab}</span>')
st.markdown(f"""
<div class="mv-head">
  <div>
    <div class="mv-word">MonsoonVerse</div>
    <div class="mv-sub">Digital twin of India's daily weather: forecast it, change it, see what it means.</div>
    <div class="mv-run">From <b>{html.escape(start_label)}</b>, {steps} days ahead
      <span class="mv-pill"><i></i>Live · {prime_ms:.0f} ms</span></div>
  </div>
  <div>
    <div class="mv-pulse-title"><span>Rain over India's land, mm/day</span><span>grey observed · colour simulated</span></div>
    <div class="mv-pulse">{''.join(bars)}</div>
    <div class="mv-days">{''.join(ticks)}</div>
  </div>
</div>
""", unsafe_allow_html=True)

tab_help, tab_fc, tab_wi, tab_imp, tab_unc, tab_phys = st.tabs(
    ["Overview", "Forecast", "Scenario", "Impact", "Uncertainty", "Validation"])

# ---- Overview -----------------------------------------------------------------------------------------------------
with tab_help:
    o1, o2 = st.columns([1.05, 1], gap="large")
    with o1:
        st.markdown("""
### What MonsoonVerse does
It reads the last **3 days** of weather over India (temperature, rain, wind, pressure and moisture on a grid of
~110 km squares) and simulates what happens next, **one day at a time**. Change the starting weather and it shows
how the following days would turn out differently, and what that means for farms, heat, floods and wind power.

### How to use it
1. **Set up a scenario** in the left panel: a starting day and how many days to simulate.
2. **Forecast**: pick a variable and move the day slider.
3. **Scenario**: choose a change, press **Run scenario**, then compare baseline and scenario.
4. **Impact**: soil moisture and crop water stress by state, rain against normal, heat stress, flood risk and wind
   power, for both worlds.

**Uncertainty** shows how sure the forecast is; **Validation** checks that the simulator responds like real weather.
""")
    with o2:
        zr = prime[0, 1]
        chart(plots.map_fig(zr, f"Simulated rain, {day_labels[0]}", geo.RAIN, lsm, "mm/day", *colour_range(prime[:, 1], 1),
                            height=470), "ov_map", o2)
    st.divider()
    r1, r2, r3 = st.columns(3, gap="large")
    r1.markdown("#### Reading the maps\nEach coloured square is a ~110 km patch. The bold line is India's boundary, thin "
                "lines are states and grey lines are neighbouring countries. Hover any map for exact values.")
    r2.markdown("#### Difference maps\nRed means **more** and blue means **less** in the scenario than in the baseline "
                "forecast. White means no change.")
    r3.markdown("#### Why scenarios behave sensibly\nThe model moves information at most **~440 km per day**, so a change "
                "starts local and then spreads, like real weather. A change of zero changes nothing.")

# ---- Forecast -----------------------------------------------------------------------------------------------------
with tab_fc:
    lead("The simulation with nothing changed. Pick a variable, then move the slider to go day by day.")
    c1, c2 = st.columns([2, 1])
    var = c1.selectbox("Variable", list(geo.VARS), key="fc_var")
    show_wind = c2.toggle("Show wind arrows", value=False, key="fc_wind")
    ch, unit, _, scale = geo.VARS[var]
    z = display(prime[:, ch], var)
    zmin, zmax = colour_range(z, ch)
    k = st.select_slider("Day", options=list(range(steps)), format_func=lambda j: day_labels[j], key="fc_day")
    wind = (prime[k, 2], prime[k, 3]) if show_wind else None
    chart(plots.map_fig(z[k], f"{var}, {day_labels[k]}", scale, lsm, unit, zmin, zmax, wind=wind, height=580), "fc_map")
    st.markdown("### Every day at a glance")
    chart(plots.small_multiples(z, short_labels, scale, lsm, zmin, zmax, unit), "fc_strip")
    st.markdown("### Cities")
    fig = go.Figure()
    xs = list(range(-2, steps + 1))
    for name, (la, lo_) in geo.CITIES.items():
        i_, j_ = geo.cell(la, lo_)
        fig.add_scatter(x=xs, y=display(np.concatenate([init[:, ch, i_, j_], prime[:, ch, i_, j_]]), var), name=name,
                        mode="lines+markers", marker=dict(size=5), line=dict(width=2))
    fig.add_vrect(x0=-2.4, x1=0.5, fillcolor="#E8EEF1", line_width=0, layer="below",
                  annotation_text="observed", annotation_position="top left", annotation_font_color=plots.MUTED)
    fig.update_layout(height=380, yaxis_title=unit, xaxis=dict(title="day (0 = last observed day)", dtick=1), margin=dict(l=10, r=10, t=20, b=10),
                      legend=dict(orientation="h", y=-0.22))
    chart(fig, "fc_cities")

# ---- Scenario ------------------------------------------------------------------------------------------------------
with tab_wi:
    lead("Change the starting weather and see how the following days turn out differently: choose a change, run it, "
         "then compare.")
    step("Step 1 of 3")
    st.markdown("### Choose a change")
    s1, s2 = st.columns([1, 1], gap="large")
    with s1:
        choice = st.radio("What should change?", list(WHATIF), key="wi_choice")
        code, desc, default_var = WHATIF[choice]
        st.markdown(desc)
        if code == "custom":
            names = {"Temperature": "t2m", "Moisture": "tcwv", "Wind east-west": "u10", "Wind north-south": "v10",
                     "Pressure": "msl", "Rain": "tp"}
            what = st.selectbox("Variable to change", list(names))
            la0 = st.slider("Centre latitude (°N)", 6.5, 37.5, 17.0, 0.5)
            lo0 = st.slider("Centre longitude (°E)", 65.5, 100.5, 88.0, 0.5)
            rad = st.slider("Radius in degrees (1° ≈ 110 km)", 1.0, 8.0, 3.0, 0.5)
            rel = st.toggle("Change by a percentage", value=what in ("Moisture", "Rain", "Wind east-west", "Wind north-south"))
            hint = "%" if rel else {"Temperature": "°C", "Moisture": "kg/m²", "Pressure": "Pa (100 Pa = 1 hPa)", "Rain": "mm/day"}.get(what, "m/s")
            mag = st.number_input(f"Amount ({hint})", value=-40.0 if rel else 3.0)
            delta = shocks.custom(init[-1], la0, lo0, rad, names[what], mag, rel, "Gaussian")
            shock_name = f"Your {what.lower()} change"
        else:
            delta = shocks.preset(code, init[-1])
            shock_name = choice
    with s2:
        main_c = int(np.abs(delta).reshape(6, -1).max(1).argmax())
        cname = ["temperature (°C)", "rain (mm/day)", "east–west wind (m/s)", "north–south wind (m/s)",
                 "pressure (Pa)", "moisture (kg/m²)"][main_c]
        lim = float(np.abs(delta[main_c]).max()) or 1.0
        chart(plots.map_fig(delta[main_c], f"Where the change is applied: {cname}", geo.DIVERGING, lsm, zmin=-lim, zmax=lim,
                            mid=0, height=400), "wi_shockmap", s2)

    step("Step 2 of 3")
    st.markdown("### Run it")
    key = (start_label, steps, choice, float(np.abs(delta).sum()))
    if st.button("Run scenario", type="primary", key="wi_run"):
        with st.spinner("Simulating the scenario…"):
            st.session_state["multi"] = (key, *run_sim(init, sc, steps, delta), delta, shock_name)

    step("Step 3 of 3")
    st.markdown("### Compare")
    have = "multi" in st.session_state and st.session_state["multi"][0] == key
    if not have:
        st.caption("Press **Run scenario** to see the result here.")
    else:
        _, multi, multi_ms, delta_used, shock_name = st.session_state["multi"]
        st.caption("Left: the baseline forecast. Middle: the scenario. Right: the difference (scenario minus baseline), where "
                   "**red means more and blue means less**. The first two maps share one colour scale for all of India, "
                   "so small changes show best in the difference map.")
        r1, r2 = st.columns([2, 1])
        names_all = list(geo.VARS)
        wvar = r1.selectbox("Variable", names_all, index=names_all.index(default_var), key="wi_var")
        wch, wunit, _, wscale = geo.VARS[wvar]
        k = r2.select_slider("Day", options=list(range(steps)), format_func=lambda j: day_labels[j], key="wi_day")
        d = multi - prime
        zp, zm = display(prime[k, wch], wvar), display(multi[k, wch], wvar)
        lo_, hi_ = colour_range(np.stack([zp, zm]), wch)
        dd = display_diff(d[:, wch], wvar); dl = float(np.nanmax(np.abs(dd))) or 1e-6
        p1, p2, p3 = st.columns(3)
        chart(plots.map_fig(zp, "Baseline", wscale, lsm, wunit, lo_, hi_, height=320), "wi_p", p1)
        chart(plots.map_fig(zm, "Scenario", wscale, lsm, wunit, lo_, hi_, height=320), "wi_m", p2)
        chart(plots.map_fig(dd[k], "Difference", geo.DIVERGING, lsm, wunit, -dl, dl, mid=0, height=320), "wi_d", p3)
        st.markdown(f"### Effect on every variable, {day_labels[k]}")
        st.caption("One change ripples into the others: a warmer, moister sea can bring more rain and lower pressure. "
                   "Each map has its own colour scale; its title gives the largest change.")
        chart(plots.diff_grid(d[k], lsm), "wi_grid")
        energy = ((d / channel_std()[None, :, None, None]) ** 2).sum(1)
        area, reach, outside = plots.ripple(energy, shocks.support(delta_used))
        where = lambda km: "only inside the changed area" if km < 50 else f"up to **~{km:.0f} km** beyond the changed area"
        if reach[-1] < 50:
            st.warning("**The change stayed where it was applied** and faded over the days. The fallback model does not "
                       "move changes around; the AI model does.")
        else:
            st.success(f"**Local first, then spreading.** On day 1 the change is felt {where(reach[0])}; by day {steps} it "
                       f"is felt {where(reach[-1])}.")
        chart(plots.ripple_fig(area, reach, outside), "wi_ripple")
        st.caption(f"Scenario simulated in {multi_ms:.0f} ms. Open **Impact** to see what it means for farms, heat, floods "
                   "and wind power.")
    with st.expander("Checks for experts"):
        e1, e2 = st.columns(2)
        if e1.button("Check that a zero change changes nothing", key="chk_zero"):
            z0, _ = client.simulate(init, sc, steps, np.zeros((6, 32, 36), "f4"))
            diff = float(np.abs(z0 - prime).max())
            (e1.success if diff == 0 else e1.warning)(f"Largest difference from the baseline forecast: {diff:.2e}"
                                                      + (" (identical)" if diff == 0 else ""))
        if e2.button("Butterfly test: a tiny random nudge", key="chk_fly"):
            rng = np.random.default_rng(0)
            nudge = (0.01 * channel_std()[:, None, None] * rng.standard_normal((6, 32, 36))).astype("f4")
            zb, _ = client.simulate(init, sc, steps, nudge)
            rms = np.sqrt((((zb - prime) / channel_std()[None, :, None, None]) ** 2).mean(axis=(1, 2, 3)))
            fig = go.Figure(go.Scatter(x=list(range(1, steps + 1)), y=rms, mode="lines+markers", line=dict(width=2.5)))
            fig.update_layout(height=260, title="How a 1% nudge grows or fades (small means stable)", xaxis_title="day",
                              margin=dict(l=10, r=10, t=40, b=10))
            chart(fig, "chk_fly_fig", e2)

# ---- Impact -------------------------------------------------------------------------------------------------------
with tab_imp:
    lead("What the weather means for farms, heat, floods and wind power. Run a scenario to compare it with the normal "
         "forecast.")
    stat = statics()
    ip = impact.summary(prime, clim_fut, stat)
    have_multi = "multi" in st.session_state and st.session_state["multi"][0] == key
    im = impact.summary(st.session_state["multi"][1], clim_fut, stat) if have_multi else None
    if im is not None:
        st.markdown(f"### What changed with *{st.session_state['multi'][4]}*")
        for line in impact.insight(ip, im, st.session_state["multi"][4], steps):
            st.markdown(f"- {line}")
    st.markdown("### Key numbers" + (", baseline → scenario" if im is not None else ", baseline forecast"))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Farmland short of rain", f"{ip['deficit_share']:.0f}%",
              None if im is None else f"{im['deficit_share'] - ip['deficit_share']:+.0f} pts", delta_color="inverse",
              help="Share of low-lying farmland whose rain over the period is at least 20% below normal (IMD 'deficient').")
    m2.metric("Heat-stress days", int(ip["heat_days"].sum()),
              None if im is None else f"{int(im['heat_days'].sum() - ip['heat_days'].sum()):+d}", delta_color="inverse",
              help="Land squares × days that are 4.5 °C above normal or above 35 °C (daily average).")
    m3.metric("Flood-risk squares", int(ip["flood"].sum()),
              None if im is None else f"{int(im['flood'].sum() - ip['flood'].sum()):+d}", delta_color="inverse",
              help="Land squares with more than 150 mm in 3 days or more than 64.5 mm in one day (IMD 'heavy rain').")
    m4.metric("Monsoon wind strength", f"{ip['monsoon_index']:.1f} m/s",
              None if im is None else f"{im['monsoon_index'] - ip['monsoon_index']:+.1f} m/s",
              help="Average east-west wind over the Arabian Sea, a simple index of the monsoon current.")
    # --- soil moisture and crop water stress ---
    farm = impact.farm_mask(stat)
    sp = soil.run(prime, init, doy, soil_climatology(), geo.clim_slot)
    sm = soil.run(st.session_state["multi"][1], init, doy, soil_climatology(), geo.clim_slot) if im is not None else None
    st.markdown(f"### Soil moisture and crop water stress, end of day {steps}")
    st.caption("A soil-water bucket for each square: rain fills it, evaporation (from temperature and day length) empties "
               "it. **Crop water stress** is how far plants fall short of the water they need (0 none, 1 severe).")
    share = lambda r: float((r["stress"][farm] > 0.5).mean() * 100)
    dry = lambda r: float(r["too_dry_to_sow"][farm].mean() * 100)
    s1, s2, s3 = st.columns(3)
    s1.metric("Farmland under water stress", f"{share(sp):.0f}%", None if sm is None else f"{share(sm) - share(sp):+.0f} pts",
              delta_color="inverse", help="Share of farmland squares where plants get less than half the water they need.")
    s2.metric("Soil moisture on farmland", f"{100 * sp['end'][farm].mean():.0f}% full",
              None if sm is None else f"{100 * (sm['end'][farm].mean() - sp['end'][farm].mean()):+.0f} pts")
    s3.metric("Against normal for the date", f"{round(100 * float(sp['anomaly'][farm].mean())):+d} pts",
              help="Soil moisture compared with what is typical for this date.")
    if sp["sowing_window"]:
        st.warning(f"**Kharif sowing window (15 Jun – 31 Jul):** {dry(sp):.0f}% of farmland is too dry to sow safely"
                   + ("" if sm is None else f" in the baseline forecast, **{dry(sm):.0f}%** in the scenario") + ".")
    soil_scale = [[0, "#8c510a"], [0.25, "#d8b365"], [0.5, "#f6e8c3"], [0.75, "#5ab4ac"], [1, "#01665e"]]
    cols = st.columns(2 if sm is not None else 1)
    for n_, (col, (title, r)) in enumerate(zip(cols, [("Baseline", sp)] + ([("Scenario", sm)] if sm is not None else []))):
        z = np.where(stat["land_sea_mask"] > 0.5, r["end"], np.nan)
        chart(plots.map_fig(z, f"{title}: soil moisture (0 dry, 1 full)", soil_scale, lsm, "", 0, 1, height=440),
              f"imp_soil_{n_}", col)
    cs = cell_states()
    if cs:
        rows_p = {r["state"]: r for r in soil.by_state(sp, cs, farm)}
        rows_m = {r["state"]: r for r in soil.by_state(sm, cs, farm)} if sm is not None else {}
        table = []
        for name, r in rows_p.items():
            row = {"State": name, "Soil moisture": f"{100 * r['soil']:.0f}%", "Against normal": f"{100 * r['anomaly']:+.0f} pts",
                   "Farmland under stress": f"{r['stressed_share']:.0f}%"}
            if name in rows_m:
                q = rows_m[name]
                row.update({"Scenario soil moisture": f"{100 * q['soil']:.0f}%",
                            "Scenario farmland under stress": f"{q['stressed_share']:.0f}%",
                            "_change": q["stressed_share"] - r["stressed_share"] + 100 * abs(q["soil"] - r["soil"])})
            table.append(row)
        if rows_m:
            table.sort(key=lambda r: -abs(r.get("_change", 0)))
            for r in [r for r in table if abs(r.get("_change", 0)) >= 1][:3]:
                st.markdown(f"- **{r['State']}**: farmland under water stress {r['Farmland under stress']} → "
                            f"{r['Scenario farmland under stress']}, soil moisture {r['Soil moisture']} → {r['Scenario soil moisture']}.")
        for r in table:
            r.pop("_change", None)
        with st.expander("By state", expanded=bool(rows_m)):
            st.dataframe(table, width="stretch", hide_index=True)

    st.markdown(f"### Rain over the next {steps} days against normal, in IMD categories")
    cat_scale = [[0, "#1F4E8C"], [0.25, "#8DB3D9"], [0.5, "#ECEFF1"], [0.75, "#E59A7A"], [1, "#A7262E"]]
    cols = st.columns(2 if im is not None else 1)
    for n_, (col, (title, s)) in enumerate(zip(cols, [("Baseline", ip)] + ([("Scenario", im)] if im is not None else []))):
        fig = plots.map_fig(s["category"], title, cat_scale, lsm, zmin=0, zmax=4, height=440)
        fig.data[0].colorbar.update(tickvals=[0, 1, 2, 3, 4], ticktext=impact.IMD_CATS, title="")
        chart(fig, f"imp_cat_{n_}", col)
    st.markdown("### By region")
    rows = []
    for reg, p in ip["regions"].items():
        r = {"Region": reg, "Rain (mm)": round(p["rain_mm"], 1), "Normal rain (mm)": round(p["normal_mm"], 1),
             "Category": impact.category_name(p["departure_pct"]), "Heat-stress days": p["heat_cell_days"]}
        if im is not None:
            q = im["regions"][reg]
            r.update({"Scenario rain (mm)": round(q["rain_mm"], 1), "Scenario category": impact.category_name(q["departure_pct"]),
                      "Scenario heat-stress days": q["heat_cell_days"]})
        rows.append(r)
    st.dataframe(rows, width="stretch", hide_index=True)
    st.markdown("### Wind power")
    wcols = st.columns(4)
    for col, (belt, v) in zip(wcols, ip["wind"].items()):
        col.metric(f"{belt}, output", f"{100 * v:.0f}%",
                   None if im is None else f"{100 * (im['wind'][belt] - v):+.0f} pts",
                   help="Average output of a typical wind turbine at this wind speed, as a share of its rated power.")

# ---- Uncertainty --------------------------------------------------------------------------------------------------
with tab_unc:
    lead("How sure is the forecast? We run many simulations, each from slightly nudged starting weather. Where they "
         "agree the forecast is confident; where they disagree it is uncertain.")
    e1, e2, e3 = st.columns(3)
    n = e1.slider("Number of simulations", 5, 50, 20)
    amp = e2.slider("Size of the nudges", 0.02, 0.5, float(ensemble.DEFAULT_AMP), 0.02,
                    help="As a fraction of a typical day-to-day variation. The default is the size verified to give honest chances.")
    k = e3.select_slider("Day", options=list(range(steps)), value=min(4, steps - 1), format_func=lambda j: day_labels[j], key="unc_day")
    if st.button("Run simulations", type="primary", key="unc_run"):
        members = ensemble.members(init, n, amp, channel_std())
        with st.spinner(f"Running {n} simulations…"):
            st.session_state["ens"] = (start_label, steps, np.stack(client.simulate_many(members, sc, steps)))
    if "ens" in st.session_state and st.session_state["ens"][:2] == (start_label, steps):
        ens = st.session_state["ens"][2]
        q1, q2, q3 = st.columns(3)
        raw = (ens[:, k, 1] > 10).mean(0)
        cal_file = ROOT / "dashboard" / "assets" / "rain_chance_calibration.json"
        if cal_file.exists():
            cal = json.loads(cal_file.read_text())
            chance = np.asarray(cal["observed"])[np.clip(np.digitize(raw, cal["edges"]) - 1, 0, len(cal["observed"]) - 1)]
            title = "Chance of heavy rain (>10 mm), calibrated"
        else:
            chance, title = raw, "Chance of heavy rain (>10 mm), raw"
        chart(plots.map_fig(chance * 100, title, geo.RAIN, lsm, "%", 0, 100, height=410), "unc_rain", q1)
        hot = (ens[:, k, 0] - clim_fut[k, 0] >= 4.5) | (ens[:, k, 0] >= 308.15)
        chart(plots.map_fig(hot.mean(0) * 100, "Chance of heat stress", "OrRd", lsm, "%", 0, 100, height=410), "unc_heat", q2)
        chart(plots.map_fig(ens[:, k, 0].std(0), "Temperature spread between runs", "Purples", lsm, "°C", height=410),
              "unc_spread", q3)
        st.caption("The heavy-rain chance is **calibrated**: the raw share of runs with rain is corrected by how often rain "
                   "really happened in such cases (checked on 2021). The heat chance and the spread are raw and tend to be "
                   "**overconfident**: real uncertainty is larger than the runs suggest.")
    else:
        st.caption("Press **Run simulations** to see the chance maps.")
    rel_doc = ROOT / "docs" / "RELIABILITY.md"
    if rel_doc.exists():
        with st.expander("Are these chances honest? Checked on 2021, a year the model never trained on"):
            st.markdown(rel_doc.read_text(encoding="utf-8").split("\n", 2)[2])

# ---- Validation ---------------------------------------------------------------------------------------------------
with tab_phys:
    lead("Does the simulator respond like real weather? Each test applies a change and checks that the response goes "
         "in the physically expected direction, e.g. weaker monsoon winds lead to less rain on the Western Ghats.")
    month = geo.month_of(doy)
    if st.button("Run the physics check on this starting day", type="primary", key="phys_run"):
        sim = lambda i, s, n, p=None: client.simulate(i, s, n, p)[0]
        with st.spinner("Running 11 tests (about 25 simulations)…"):
            st.session_state["phys"] = (start_label, physics.run(sim, init, sc, land))
    if "phys" in st.session_state and st.session_state["phys"][0] == start_label:
        res = st.session_state["phys"][1]
        months = {t[0]: t[6] for t in physics.TESTS}
        rows = []
        for tid, name, v, unit, ok, why in res:
            in_season = month in months[tid]
            rows.append({"Result": "Pass" if ok else ("Off-season" if not in_season else "Fail"), "Test": name,
                         "Measured": f"{v:+.3g} {unit}", "Why we expect it": why,
                         "Season": "in season" if in_season else "mainly applies in another season"})
        n_ok = sum(r[4] for r in res)
        st.metric("Tests passed on this starting day", f"{n_ok} of {len(res)}")
        st.dataframe(rows, width="stretch", hide_index=True)
        st.caption("Off-season: the test's physics mainly applies in another season (e.g. monsoon-wind tests on a winter day).")
    exam = ROOT / "docs" / "PHYSICS_EXAM.md"
    if exam.exists():
        with st.expander("Full results over many starting days, 2020–2021", expanded=False):
            st.markdown(exam.read_text(encoding="utf-8").split("\n", 2)[2])
