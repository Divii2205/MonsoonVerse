"""MonsoonVerse dashboard: a guided, step-by-step view of the twin, driven live by the server API.

Run (server first):  python serve.py --port 8000
                     streamlit run dashboard/app.py
Starting weather comes from dashboard/showcase.npz or, if available, the organisers' NetCDF (path in config.json or
the MONSOON_NC environment variable). The dashboard never imports the model.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dashboard import client, geo, impact, plots, shocks  # noqa: E402

import importlib  # noqa: E402

for _m in (geo, client, shocks, impact, plots):      # pick up edited helper modules without restarting Streamlit
    importlib.reload(_m)

st.set_page_config(page_title="MonsoonVerse", layout="wide", page_icon="🌧️")

# ---- guided tour ------------------------------------------------------------------------------------------------
TOUR = [
    ("👋 Welcome to MonsoonVerse",
     "MonsoonVerse is an **AI weather simulator for India**.\n\n"
     "- It looks at the **last 3 days** of weather and simulates the **next days**, one day at a time.\n"
     "- You can then ask **\"what if?\"**: change something (say, warmer sea or weaker monsoon winds) and see how the "
     "next days would turn out differently.\n\n"
     "This short tour shows you where everything is. It takes under a minute."),
    ("① Pick a starting day (left panel)",
     "In the **left panel**, choose a **starting day**, for example *Monsoon onset* or *Pre-monsoon heatwave*. "
     "These are real days from 2020 and 2021.\n\n"
     "You can also pick **how many days** to simulate. Everything on the page updates automatically."),
    ("② Forecast tab: what happens next",
     "The **Forecast** tab shows the twin's normal forecast (no changes).\n\n"
     "- Choose what to look at: **rain, temperature, moisture, pressure or wind**.\n"
     "- Move the **day slider** to step through the days on the big map.\n"
     "- Below it, **all days at a glance**, and a chart for **8 cities**."),
    ("③ What-if tab: change the weather",
     "The **What-if** tab works in three steps:\n\n"
     "1. **Choose a change**, e.g. *🌬️ Weaker monsoon winds*.\n"
     "2. Press **Run what-if**.\n"
     "3. **Read the result**: three maps side by side: *normal* | *what-if* | *difference*. "
     "In the difference map, **red = more** and **blue = less** in the what-if world.\n\n"
     "A ripple chart shows the change starting **local** and then **spreading** across India."),
    ("④ Impact tab: what it means for people",
     "The **Impact** tab turns weather into consequences, comparing **normal** and **what-if**:\n\n"
     "- 🌾 **Farms**: rain vs normal in official IMD categories (normal / deficient / excess)\n"
     "- 🔥 **Heat stress** days, 🌊 **flood risk**, 💨 **wind-power** output\n"
     "- Plain-English sentences on what changed."),
    ("⑤ Uncertainty tab: how sure are we?",
     "The **Uncertainty** tab runs many slightly different simulations and shows the **chance** of heavy rain or heat "
     "stress at each place. Where the runs disagree, the forecast is less certain."),
    ("✅ You're ready",
     "Start with **① Forecast**, then try **② What-if** → *Weaker monsoon winds* → **Run**, then look at **③ Impact**.\n\n"
     "You can reopen this tour any time with **❓ Take the tour** in the left panel, and the **Start here** tab has the "
     "full guide."),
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
    if c1.button("◀ Back", disabled=i == 0, key="tour_back", width="stretch"):
        st.session_state["tour_step"] = i - 1; st.rerun()
    if c2.button("Skip tour", key="tour_skip", width="stretch"):
        _end_tour(); st.rerun()
    last = i == len(TOUR) - 1
    if c3.button("Start exploring ✓" if last else "Next ▶", type="primary", key="tour_next", width="stretch"):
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


CASE_HELP = {
    "Monsoon onset": "the days when the monsoon rains arrive over Kerala",
    "Heavy monsoon rain": "a very wet spell in the middle of the monsoon",
    "Pre-monsoon heatwave": "an unusually hot spell before the monsoon",
    "Cyclone season low": "a deep low-pressure system over the sea",
    "Winter western disturbance": "a winter storm bringing rain and snow to North India",
}

WHATIF = {
    "🌊 Warmer Bay of Bengal": ("warm_ocean", "Air over the Bay of Bengal is **3 °C warmer** and carries **15% more moisture**. "
                               "*(One of the judges' tests.)*", "Temperature (2 m)"),
    "🌬️ Weaker monsoon winds": ("monsoon_stall", "Winds over the Arabian Sea are **40% weaker**, like a stalling monsoon. "
                                "*(One of the judges' tests.)*", "Rain"),
    "🔥 Rajasthan heat dome": ("heat_dome", "A patch of air over Rajasthan is **3 °C hotter**.", "Temperature (2 m)"),
    "💧 Moisture surge over the Ganges plains": ("moisture_surge", "Much **more water vapour** over Uttar Pradesh and Bihar.", "Rain"),
    "🌀 Low pressure in the Bay of Bengal": ("depression", "Pressure drops by **5 hPa** in the Bay, like a developing depression.",
                                            "Pressure (sea level)"),
    "🛠️ Design my own": ("custom", "Choose the place, size, variable and amount yourself.", "Rain"),
}

# ---- sidebar: status, starting day, tour --------------------------------------------------------------------------
st.sidebar.title("🌧️ MonsoonVerse")
st.sidebar.caption("AI weather simulator for India")
if st.sidebar.button("❓ Take the tour", width="stretch"):
    st.session_state["tour_done"] = False; st.session_state["tour_step"] = 0
h = client.health()
if not (h and h.get("status") == "ready"):
    st.sidebar.error(f"The simulator is not running at {client.BASE}. Start it with `python serve.py --port 8000`.")
    st.stop()
st.sidebar.success(f"Simulator ready ({h.get('model_name')})")

st.sidebar.markdown("### ① Starting day")
sc_data = showcase()
nc_path = os.environ.get("MONSOON_NC", client.CFG.get("nc_path", ""))
sources = (["Example days"] if sc_data is not None else []) + (["Any date (2005–2021)"] if nc_path and Path(nc_path).exists() else [])
if not sources:
    st.error("No starting weather available: add dashboard/showcase.npz or set MONSOON_NC to the organisers' NetCDF file.")
    st.stop()
src = st.sidebar.radio("Choose from", sources, horizontal=True, label_visibility="collapsed")
if src == "Example days":
    labels = [str(x) for x in sc_data["labels"]]
    i = st.sidebar.selectbox("Example day", range(len(labels)), format_func=lambda k: labels[k])
    init, doy, start_label = sc_data["inits"][i].astype("f4"), float(sc_data["doys"][i]), labels[i]
    kind = labels[i].split(" · ")[0]
    st.sidebar.caption(f"*{kind}*: {CASE_HELP.get(kind, '')}.")
else:
    ds, days = dataset(nc_path)
    lo, hi = days[2].astype(dt.date), days[-1].astype(dt.date)
    when = st.sidebar.date_input("Last observed day", value=hi.replace(month=6, day=1), min_value=lo, max_value=hi)
    t = int(np.where(days == np.datetime64(when))[0][0])
    init = ds["data"].values[t - 2:t + 1].astype("f4")
    doy, start_label = float(when.timetuple().tm_yday), when.strftime("%d %b %Y")
steps = st.sidebar.slider("Days to simulate", 5, 30, 10)

if not st.session_state.get("tour_done", False):
    tour()

sc = geo.sincos(doy)
lsm = statics()["land_sea_mask"]
day_labels = [f"Day {k} · {geo.day_label(doy + k)}" for k in range(1, steps + 1)]
short_labels = [f"Day {k}" for k in range(1, steps + 1)]
clim_fut = climatology()[geo.future_slots(sc, steps)]
with st.spinner("Simulating…"):
    prime, prime_ms = run_sim(init, sc, steps)
st.sidebar.caption(f"Last simulation took {prime_ms:.0f} ms on the server.")

st.title("MonsoonVerse")
st.caption(f"Starting from **{start_label}** · simulating **{steps} days** ahead")
tab_help, tab_fc, tab_wi, tab_imp, tab_unc = st.tabs(
    ["📖 Start here", "① Forecast", "② What-if", "③ Impact", "④ Uncertainty"])

# ---- Start here ---------------------------------------------------------------------------------------------------
with tab_help:
    st.markdown("""
### What is this?
MonsoonVerse is an **AI weather simulator ("digital twin") for India**. It looks at the last **3 days** of weather over
India (temperature, rain, wind, pressure and moisture on a grid of ~110 km squares) and simulates what happens next,
**one day at a time**.

### How to use it, in four steps
| Step | Where | What you do |
|---|---|---|
| **1. Pick a starting day** | left panel | Choose an example day (onset, heatwave, cyclone, …) and how many days to simulate. |
| **2. See the forecast** | **① Forecast** | Pick what to look at (rain, temperature, …) and move the day slider. |
| **3. Ask "what if?"** | **② What-if** | Choose a change → press **Run what-if** → compare *normal* vs *what-if*. |
| **4. See the impact** | **③ Impact** | Farms (rain deficit), heat stress, flood risk and wind power, normal vs what-if. |

**④ Uncertainty** shows how sure the forecast is, by running many slightly different simulations.

### How to read the maps
- Each coloured square is a ~110 km patch of India; the **black outline** is the coastline.
- In **difference** maps, **red = more** and **blue = less** in the what-if world than in the normal forecast.
- Hover over any map to see the exact value.

### Why the what-if behaves sensibly
The twin can move information at most **~440 km per day**, so a change always starts **local** and then **spreads**,
just like real weather. A change of zero changes nothing.
""")

# ---- ① Forecast ---------------------------------------------------------------------------------------------------
with tab_fc:
    st.info("**The normal forecast.** Pick what to look at, then move the slider to go day by day.", icon="ℹ️")
    c1, c2 = st.columns([2, 1])
    var = c1.selectbox("Show", list(geo.VARS), key="fc_var")
    show_wind = c2.toggle("Show wind arrows", value=False, key="fc_wind")
    ch, unit, _, scale = geo.VARS[var]
    z = display(prime[:, ch], var)
    zmin, zmax = colour_range(z, ch)
    k = st.select_slider("Day", options=list(range(steps)), format_func=lambda j: day_labels[j], key="fc_day")
    wind = (prime[k, 2], prime[k, 3]) if show_wind else None
    st.plotly_chart(plots.map_fig(z[k], f"{var} · {day_labels[k]}", scale, lsm, unit, zmin, zmax, wind=wind, height=560),
                    width="stretch", key="fc_map")
    st.markdown("#### All days at a glance")
    st.plotly_chart(plots.small_multiples(z, short_labels, scale, lsm, zmin, zmax, unit), width="stretch", key="fc_strip")
    st.markdown("#### At the cities")
    fig = go.Figure()
    xs = ["−2", "−1", "today"] + [str(j) for j in range(1, steps + 1)]
    for name, (la, lo_) in geo.CITIES.items():
        i_, j_ = geo.cell(la, lo_)
        fig.add_scatter(x=xs, y=display(np.concatenate([init[:, ch, i_, j_], prime[:, ch, i_, j_]]), var), name=name, mode="lines+markers")
    fig.add_vline(x=2, line_dash="dot", annotation_text="observed ← | → simulated")
    fig.update_layout(height=360, yaxis_title=unit, xaxis_title="day", margin=dict(l=10, r=10, t=30, b=10))
    st.plotly_chart(fig, width="stretch", key="fc_cities")

# ---- ② What-if ----------------------------------------------------------------------------------------------------
with tab_wi:
    st.info("**Change the starting weather and see how the next days turn out differently.** "
            "Three steps: choose a change → run → read the result.", icon="ℹ️")
    st.markdown("### Step 1 · Choose a change")
    s1, s2 = st.columns([1, 1])
    with s1:
        choice = st.radio("What should change?", list(WHATIF), key="wi_choice")
        code, desc, default_var = WHATIF[choice]
        st.markdown(desc)
        if code == "custom":
            names = {"Temperature": "t2m", "Moisture": "tcwv", "Wind east-west": "u10", "Wind north-south": "v10",
                     "Pressure": "msl", "Rain": "tp"}
            what = st.selectbox("Variable", list(names))
            la0 = st.slider("Centre latitude (°N)", 6.5, 37.5, 17.0, 0.5)
            lo0 = st.slider("Centre longitude (°E)", 65.5, 100.5, 88.0, 0.5)
            rad = st.slider("Size (radius in degrees, 1° ≈ 110 km)", 1.0, 8.0, 3.0, 0.5)
            rel = st.toggle("Change by a percentage", value=what in ("Moisture", "Rain", "Wind east-west", "Wind north-south"))
            hint = "%" if rel else {"Temperature": "°C", "Moisture": "kg/m²", "Pressure": "Pa (100 Pa = 1 hPa)", "Rain": "mm/day"}.get(what, "m/s")
            mag = st.number_input(f"Amount ({hint})", value=-40.0 if rel else 3.0)
            delta = shocks.custom(init[-1], la0, lo0, rad, names[what], mag, rel, "Gaussian")
            shock_name = f"Your {what.lower()} change"
        else:
            delta = shocks.preset(code, init[-1])
            shock_name = choice[2:].strip()
    with s2:
        main_c = int(np.abs(delta).reshape(6, -1).max(1).argmax())
        cname = ["Temperature change (°C)", "Rain change (mm/day)", "East-west wind change (m/s)", "North-south wind change (m/s)",
                 "Pressure change (Pa)", "Moisture change (kg/m²)"][main_c]
        lim = float(np.abs(delta[main_c]).max()) or 1.0
        st.plotly_chart(plots.map_fig(delta[main_c], f"Where the change is applied: {cname}", "RdBu_r", lsm, zmin=-lim, zmax=lim, mid=0, height=380),
                        width="stretch", key="wi_shockmap")

    st.markdown("### Step 2 · Run it")
    key = (start_label, steps, choice, float(np.abs(delta).sum()))
    if st.button("▶ Run what-if", type="primary", key="wi_run"):
        with st.spinner("Simulating the what-if world…"):
            st.session_state["multi"] = (key, *run_sim(init, sc, steps, delta), delta, shock_name)

    st.markdown("### Step 3 · Read the result")
    have = "multi" in st.session_state and st.session_state["multi"][0] == key
    if not have:
        st.caption("Press **Run what-if** above to see the result here.")
    else:
        _, multi, multi_ms, delta_used, shock_name = st.session_state["multi"]
        with st.expander("How to read these maps", expanded=True):
            st.markdown("**Left:** the normal forecast. **Middle:** the what-if forecast. **Right:** the difference "
                        "(what-if minus normal): **red = more, blue = less**. White means no change. "
                        "Move the day slider to watch the change start local and then spread.\n\n"
                        "The left and middle maps share one colour scale for all of India, so small changes are hard to "
                        "spot there; **the difference map is where to look.**")
        r1, r2 = st.columns([2, 1])
        names_all = list(geo.VARS)
        wvar = r1.selectbox("Show", names_all, index=names_all.index(default_var), key="wi_var")
        wch, wunit, _, wscale = geo.VARS[wvar]
        k = r2.select_slider("Day", options=list(range(steps)), format_func=lambda j: day_labels[j], key="wi_day")
        d = multi - prime
        zp, zm = display(prime[k, wch], wvar), display(multi[k, wch], wvar)
        lo_, hi_ = colour_range(np.stack([zp, zm]), wch)
        dd = display_diff(d[:, wch], wvar); dl = float(np.nanmax(np.abs(dd))) or 1e-6
        p1, p2, p3 = st.columns(3)
        p1.plotly_chart(plots.map_fig(zp, "Normal forecast", wscale, lsm, wunit, lo_, hi_, height=400), width="stretch", key="wi_p")
        p2.plotly_chart(plots.map_fig(zm, "What-if forecast", wscale, lsm, wunit, lo_, hi_, height=400), width="stretch", key="wi_m")
        p3.plotly_chart(plots.map_fig(dd[k], "Difference (red = more, blue = less)", "RdBu_r", lsm, wunit, -dl, dl, mid=0, height=400),
                        width="stretch", key="wi_d")
        st.markdown(f"#### Effect on every variable · {day_labels[k]}")
        st.caption("One change ripples into the others: e.g. a warmer, moister sea can bring more rain and lower pressure. "
                   "Each small map has its own colour scale (red = more, blue = less); the title gives the largest change.")
        st.plotly_chart(plots.diff_grid(d[k], lsm), width="stretch", key="wi_grid")
        energy = ((d / channel_std()[None, :, None, None]) ** 2).sum(1)
        area, reach, outside = plots.ripple(energy, shocks.support(delta_used))
        where = lambda km: "only inside the changed area" if km < 50 else f"up to **~{km:.0f} km** beyond the changed area"
        if reach[-1] < 50:
            st.warning("**What happened:** the change stays where it was applied and fades over the days. "
                       "(The simulator's current model does not move changes around; the AI model does.)", icon="🌀")
        else:
            st.success(f"**What happened:** on day 1 the change is felt {where(reach[0])}; by day {steps} it is felt "
                       f"{where(reach[-1])}. Local first, then spreading.", icon="🌀")
        st.plotly_chart(plots.ripple_fig(area, reach, outside), width="stretch", key="wi_ripple")
        st.caption(f"What-if simulated in {multi_ms:.0f} ms. Next: open **③ Impact** to see what this means for farms, heat, floods and wind power.")
    with st.expander("🔬 For experts: live physics checks"):
        e1, e2 = st.columns(2)
        if e1.button("Check: a zero change must change nothing", key="chk_zero"):
            z0, _ = client.simulate(init, sc, steps, np.zeros((6, 32, 36), "f4"))
            diff = float(np.abs(z0 - prime).max())
            (e1.success if diff == 0 else e1.warning)(f"Largest difference from the normal forecast: {diff:.2e}" + (" (identical ✓)" if diff == 0 else ""))
        if e2.button("Butterfly test: a tiny random nudge", key="chk_fly"):
            rng = np.random.default_rng(0)
            nudge = (0.01 * channel_std()[:, None, None] * rng.standard_normal((6, 32, 36))).astype("f4")
            zb, _ = client.simulate(init, sc, steps, nudge)
            rms = np.sqrt((((zb - prime) / channel_std()[None, :, None, None]) ** 2).mean(axis=(1, 2, 3)))
            fig = go.Figure(go.Scatter(x=list(range(1, steps + 1)), y=rms, mode="lines+markers"))
            fig.update_layout(height=260, title="How a 1% nudge grows or fades (stays small = stable)", xaxis_title="day",
                              margin=dict(l=10, r=10, t=40, b=10))
            e2.plotly_chart(fig, width="stretch", key="chk_fly_fig")

# ---- ③ Impact -----------------------------------------------------------------------------------------------------
with tab_imp:
    st.info("**What the weather means for people**: farms, heat, floods and wind power. "
            "Run a what-if in **②** to compare it with the normal forecast.", icon="ℹ️")
    stat = statics()
    ip = impact.summary(prime, clim_fut, stat)
    have_multi = "multi" in st.session_state and st.session_state["multi"][0] == key
    im = impact.summary(st.session_state["multi"][1], clim_fut, stat) if have_multi else None
    if im is not None:
        st.markdown(f"#### What changed with **{st.session_state['multi'][4]}**")
        for line in impact.insight(ip, im, st.session_state["multi"][4], steps):
            st.markdown(f"- {line}")
    st.markdown("#### Key numbers" + (" (normal → what-if)" if im is not None else " (normal forecast)"))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("🌾 Farmland short of rain", f"{ip['deficit_share']:.0f}%",
              None if im is None else f"{im['deficit_share'] - ip['deficit_share']:+.0f} pts", delta_color="inverse",
              help="Share of low-lying farmland whose rain over the period is at least 20% below normal (IMD 'deficient').")
    m2.metric("🔥 Heat-stress days", int(ip["heat_days"].sum()),
              None if im is None else f"{int(im['heat_days'].sum() - ip['heat_days'].sum()):+d}", delta_color="inverse",
              help="Land squares × days that are 4.5 °C above normal or above 35 °C (daily average).")
    m3.metric("🌊 Flood-risk squares", int(ip["flood"].sum()),
              None if im is None else f"{int(im['flood'].sum() - ip['flood'].sum()):+d}", delta_color="inverse",
              help="Land squares with more than 150 mm in 3 days or more than 64.5 mm in one day (IMD 'heavy rain').")
    m4.metric("💨 Monsoon wind strength", f"{ip['monsoon_index']:.1f} m/s",
              None if im is None else f"{im['monsoon_index'] - ip['monsoon_index']:+.1f} m/s",
              help="Average east-west wind over the Arabian Sea, a simple index of the monsoon current.")
    st.markdown(f"#### 🌾 Rain over the next {steps} days compared with normal (IMD categories)")
    cat_scale = [[0, "#1a4f8b"], [0.25, "#5b9bd5"], [0.5, "#e8e8e8"], [0.75, "#f4a460"], [1, "#b22222"]]
    cols = st.columns(2 if im is not None else 1)
    for n_, (col, (title, s)) in enumerate(zip(cols, [("Normal forecast", ip)] + ([("What-if", im)] if im is not None else []))):
        fig = plots.map_fig(s["category"], title, cat_scale, lsm, zmin=0, zmax=4, height=430)
        fig.data[0].colorbar.update(tickvals=[0, 1, 2, 3, 4], ticktext=impact.IMD_CATS, title="")
        col.plotly_chart(fig, width="stretch", key=f"imp_cat_{n_}")
    st.markdown("#### By region")
    rows = []
    for reg, p in ip["regions"].items():
        r = {"Region": reg, "Rain (mm)": round(p["rain_mm"], 1), "Normal rain (mm)": round(p["normal_mm"], 1),
             "Category": impact.category_name(p["departure_pct"]), "Heat-stress days": p["heat_cell_days"]}
        if im is not None:
            q = im["regions"][reg]
            r.update({"What-if rain (mm)": round(q["rain_mm"], 1), "What-if category": impact.category_name(q["departure_pct"]),
                      "What-if heat-stress days": q["heat_cell_days"]})
        rows.append(r)
    st.dataframe(rows, width="stretch", hide_index=True)
    st.markdown("#### 💨 Wind power")
    st.markdown(" · ".join(f"**{belt}**: {100 * v:.0f}% of full output" + ("" if im is None else f" → {100 * im['wind'][belt]:.0f}% in the what-if")
                           for belt, v in ip["wind"].items()))

# ---- ④ Uncertainty ------------------------------------------------------------------------------------------------
with tab_unc:
    st.info("**How sure is the forecast?** We run many simulations, each from slightly nudged starting weather. "
            "Where they agree the forecast is confident; where they disagree it is uncertain.", icon="ℹ️")
    e1, e2, e3 = st.columns(3)
    n = e1.slider("Number of simulations", 5, 50, 20)
    amp = e2.slider("Size of the nudges", 0.02, 0.3, 0.1, 0.02, help="As a fraction of a typical day-to-day variation.")
    k = e3.select_slider("Day", options=list(range(steps)), value=min(4, steps - 1), format_func=lambda j: day_labels[j], key="unc_day")
    if st.button("▶ Run simulations", type="primary", key="unc_run"):
        rng = np.random.default_rng(1)
        std = channel_std()[:, None, None]
        members = []
        for _ in range(n):
            blob = np.zeros((6, 32, 36), "f4")
            for _b in range(6):
                blob += shocks.gaussian(rng.uniform(6.5, 37.5), rng.uniform(65.5, 100.5), rng.uniform(2, 5)) * rng.standard_normal((6, 1, 1))
            x = init.copy(); x += (amp * std * blob)[None]
            x[:, 1] = np.maximum(x[:, 1], 0); x[:, 5] = np.maximum(x[:, 5], 0)
            members.append(x)
        with st.spinner(f"Running {n} simulations…"):
            st.session_state["ens"] = (start_label, steps, np.stack(client.simulate_many(members, sc, steps)))
    if "ens" in st.session_state and st.session_state["ens"][:2] == (start_label, steps):
        ens = st.session_state["ens"][2]
        q1, q2, q3 = st.columns(3)
        q1.plotly_chart(plots.map_fig((ens[:, k, 1] > 10).mean(0) * 100, "Chance of heavy rain (>10 mm)", "Blues", lsm, "%", 0, 100, height=400),
                        width="stretch", key="unc_rain")
        hot = (ens[:, k, 0] - clim_fut[k, 0] >= 4.5) | (ens[:, k, 0] >= 308.15)
        q2.plotly_chart(plots.map_fig(hot.mean(0) * 100, "Chance of heat stress", "OrRd", lsm, "%", 0, 100, height=400),
                        width="stretch", key="unc_heat")
        q3.plotly_chart(plots.map_fig(ens[:, k, 0].std(0), "Temperature spread between runs (°C)", "Purples", lsm, "°C", height=400),
                        width="stretch", key="unc_spread")
    else:
        st.caption("Press **Run simulations** to see the chance maps.")
