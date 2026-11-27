<h1 align="center">MonsoonVerse</h1>

<p align="center">
  <b>A neural digital twin of India's daily weather.</b><br>
  Simulate the next 10–30 days in a third of a second, ask "what if?", and see why the forecast turns out the way it does.
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB">
  <img alt="PyTorch, CPU only" src="https://img.shields.io/badge/PyTorch-CPU%20only-EE4C2C">
  <img alt="Runs offline" src="https://img.shields.io/badge/runs-fully%20offline-2E8B57">
  <img alt="Docker" src="https://img.shields.io/badge/docker-compose-2496ED">
  <img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-lightgrey">
</p>

<p align="center">
  <img src="docs/img/scenario.png" alt="MonsoonVerse showing a weaker-monsoon-winds scenario as the change against the baseline forecast" width="900">
</p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#features">Features</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#performance">Performance</a> ·
  <a href="#api-reference">API</a> ·
  <a href="#training">Training</a> ·
  <a href="docs/MonsoonVerse_brief.pdf">Two-page brief (PDF)</a>
</p>

---

## Overview

MonsoonVerse reads the last three days of weather over India (temperature, rain, wind, pressure and moisture on a
32 × 36 grid of roughly 110 km squares) and simulates the days that follow, one day at a time. Change the starting
conditions, such as a warmer Bay of Bengal or weaker monsoon winds, and it shows how the following days turn out
differently and what that means for farms, heat, floods and wind power.

It is built to be trusted, not just to be accurate:

- **Physically sensible by construction.** A change can travel at most about 440 km a day, so its effect always starts
  local and then spreads, like real weather.
- **Explainable.** For any place and day, MonsoonVerse can trace which parts of today's weather decide the outcome.
- **Self-contained.** No GPU, no internet, about 310 MB of memory, ready in about 4 seconds. All model files ship in
  this repository (12 MB).

## Quick start

**Docker** (simulator on port 8000, app on http://localhost:8501):

```bash
docker compose up --build
```

**Python 3.10+:**

```bash
pip install -r requirements.txt -r dashboard/requirements.txt
python serve.py --port 8000          # the simulator
python -m web.app --port 8501        # the app  ->  http://localhost:8501
```

Only the simulator is needed for programmatic use (`pip install -r requirements.txt`, then `python serve.py --port 8000`).
The app opens with a short guided tour, which can be replayed at any time with **Take the tour**.

## Features

| Workspace | What it answers |
|---|---|
| **Simulate** | *What will happen?* Rain, temperature, wind, pressure and moisture for 10–30 days, with animated wind flow. View the baseline, the scenario, the difference, or swipe between them. |
| **Impact** | *What does it mean on the ground?* Soil moisture and crop water stress by state, a Kharif sowing alert, IMD rain categories, heat-stress days, flood risk and wind-farm output. |
| **Trace** | *Why will it happen here?* Click a place and a day to see which parts of today's weather drive the result, worked out through the model itself. |
| **Confidence** | *How sure is it?* 5–50 slightly different simulations give a chance of heavy rain and heat stress, checked against real outcomes. |
| **Validation** | *Does it behave like real weather?* 11 physics checks run live on any starting day. |

**Scenarios.** Five built-in scenarios: weaker monsoon winds over the Arabian Sea, a warmer Bay of Bengal, a Rajasthan
heat dome, a moisture surge over the Ganges plains and a Bay of Bengal low. With **Design your own**, you click the map
to place a change of one or several variables at once, for example warmer and moister air together.

Teal always means the **baseline** forecast and amber always means the **scenario**.

<p align="center">
  <img src="docs/img/impact.png" alt="Impact view: change in soil moisture under a scenario, with crop water stress by state" width="900">
</p>

### Trace the source

<p align="center">
  <img src="docs/img/trace.png" alt="Trace view: where rain near Mumbai on day 5 comes from, with the reachable zone shown as a dashed box" width="900">
</p>

Most forecasts answer *what will happen*. Trace answers *why it will happen here*. Pick rain near Mumbai on day 5, and
MonsoonVerse works backwards through the model to measure how much a typical change in each variable, in each square
of today's weather, would move that rain. For a monsoon-onset day the answer is clear: about 70% comes from the Arabian
Sea to the south-west, with the moisture and rain already over the sea mattering most.

- **Computed, not guessed.** The model is small and differentiable, so the answer comes from one backward pass, about
  a second for 10 days on a CPU. It is exact for temperature, wind, pressure and moisture. For rain it leaves out the
  final heavy-rain switch (an on/off step with no gradient), so near 10 mm/day it is an estimate.
- **Shows the design.** Information moves at most 4 squares a day, so by day 5 nothing further than about 2,200 km can
  matter. Trace draws that limit as a dashed box, and 100% of the influence falls inside it.
- **Verifiable.** **Push it** applies the change that moves the target most and runs the full simulation. For
  temperature and pressure the result matches the estimate to within about 10%. Rain responds less evenly because it
  cannot fall below zero, and the app shows both numbers.

An analyst view with the same features on a single scrolling page is also included: `streamlit run dashboard/app.py`.

## How it works

```mermaid
flowchart LR
    A["Last 3 days<br/>6 variables, 32 × 36 grid"] --> B["Difference from the<br/>normal for the date"]
    B --> C["VAYU model, one day:<br/>a(t+1) = λ·a(t) + change"]
    C -->|repeat for each day| C
    C --> D["Back to real units,<br/>sharpen heavy rain"]
    D --> E["Forecast"]
    F["Statistical fallback"] -.->|used automatically if needed| E
```

1. **Predict the departure from normal.** For each day of the year MonsoonVerse knows the typical weather. The model
   predicts how today's departure from normal evolves by tomorrow. Departures fade back towards normal unless something
   sustains them, so long runs neither blow up nor drift.
2. **Move information at a realistic speed.** The model, VAYU (about 0.3 million parameters), is built only from 3 × 3
   convolutions and per-square layers. Information can move at most 4 grid squares (about 440 km) per day, so a change
   always starts local and then spreads. A change of zero gives exactly the same forecast.
3. **Keep heavy rain sharp.** The model is trained to stay accurate over 8-day runs, and a dedicated output step stops
   heavy-rain areas from being smoothed away.
4. **Always answer.** If the model cannot run, a damped-persistence fallback takes over, and every output is checked to
   be physically valid (no negative rain, sensible temperatures).

## Performance

All scores are on years the model never saw during training. *Skill* compares the forecast error with the better of two
simple methods, "repeat yesterday" and "the normal for the date": 0 means no better, and higher is better. Days 1, 4
and 8 ahead are combined.

| Method | Test period | Overall skill | Heavy-rain skill (> 10 mm/day) |
|---|---|---:|---:|
| Repeat yesterday | 2020–21 | −0.19 | −0.05 |
| Normal for the date | 2020–21 | −0.04 | −0.05 |
| Statistical fallback (damped persistence) | 2020–21 | 0.07 | 0.03 |
| **MonsoonVerse** (trained 2005–2018, tuned on 2019) | **2020–21** | **0.14** | **0.13** |
| MonsoonVerse, released model (trained 2005–2020, tuned on 2021) | 2021* | 0.15 | 0.13 |

<sub>* The released model's network never saw 2021, but its heavy-rain switch was tuned on 2021, so this row is partly
measured on the tuning year. The row above it is the clean test.</sub>

| Check | Result |
|---|---|
| Physics checks (11 checks × 12 starting days, 2020–21) | MonsoonVerse passes **92%**; the fallback passes 36% |
| Heavy-rain probability, 2021 | Calibration lifts Brier skill from −0.19 to **+0.24**. Fitted on alternate starting days and checked on the rest; both halves come from one year, so this is an optimistic check |
| 30-day free runs | India-average temperature stays within 2 °C of the normal for each date |
| Speed | About 0.3 s for a 10-day forecast on 4 CPU cores |
| Footprint | About 310 MB of memory; ready in about 4 s |

Detailed results: [physics checks](docs/PHYSICS_EXAM.md) · [ensemble reliability](docs/RELIABILITY.md) ·
[experiment log](docs/EXPERIMENTS.md)

## API reference

The simulator is a small HTTP service. All values are in physical units.

### `POST /health`

Also available as `GET`. Returns `{"status": "ready", "model_name": "MonsoonVerse-VAYU"}` once the model is loaded.

### `POST /simulate`

```json
{
  "init_states": "[3, 6, 32, 36]: the last 3 days, oldest first",
  "doy_sincos": [0.42, -0.91],
  "steps": 10,
  "perturbation": "[6, 32, 36]: a change to the starting weather, or null"
}
```

Returns `{"rollout": [steps, 6, 32, 36], "inference_ms": 142.5}`.

- **Perturbation.** Treated as a change that has persisted across all three starting days, so it is added to each of
  them rather than only the last. A one-day jump looks to the model like a measurement glitch and fades immediately; a
  persistent change is what a scenario such as a warmer sea represents. With `null` or an all-zero perturbation the
  forecast is exactly the unperturbed one.
- **Saturation.** Each starting value is capped at 6 typical departures from normal, so beyond roughly +10 °C, ±10 hPa
  or ±30 mm/day of rain a larger change has little further effect.

### `POST /sensitivity`

Optional, used by Trace. The endpoints above are unaffected by it.

```json
{
  "init_states": "[3, 6, 32, 36]",
  "doy_sincos": [0.42, -0.91],
  "steps": "1 to 14",
  "target": {"variable": 1, "cells": [[13, 7], [13, 8]]}
}
```

Returns `{"values": [steps], "gradient": [steps, 6, 32, 36], "typical": [6, 32, 36], "cells_per_day": 4, ...}`.
`gradient[k]` is how much the mean of the target variable over the target cells on day k+1 changes per unit change in
each starting variable and square, in the same units as `perturbation`. `typical` is the model's typical day-to-day
departure for each variable and square, for comparing variables fairly.

### Conventions

| | |
|---|---|
| Variables (in order) | 2 m temperature (K), rain (mm/day), east–west wind (m/s), north–south wind (m/s), sea-level pressure (Pa), total water vapour (kg/m²) |
| Grid | 6.5–37.5°N, 65.5–100.5°E at 1°; cells are `[row, column]` from the south-west |
| `doy_sincos` | Sine and cosine of the day of the year of the last input day |
| `steps` | A whole number, up to 60 for `/simulate` |
| Errors | Malformed input returns a 422 with a clear message |

## Training

**1. Get the data.** Download `india_climate_train.nc` and `stats.json` (daily data for India, 2005–2021) from the
[dataset release](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/releases/tag/v1.0.0) into a folder outside
this repository, and point `MONSOON_DATA` at it (or edit `train/config.yaml`).

**2. Install the training tools.**

```bash
pip install -r requirements-dev.txt
```

**3. Prepare, train and export.**

```bash
python -m train.prepare_data                                     # cache, daily normals, fixed fields -> weights/
python -m train.fit_fallback --split final                       # the statistical fallback
python -m train.train --split dev --out runs/dev --quick         # a few minutes on CPU: checks the pipeline
python -m train.train --split final --out runs/final --export    # full training -> weights/twin.pt (GPU recommended)
python -m train.fit_calibration --split final --ckpt weights/twin.pt --out weights/calibration.json --no-blend --shock-all-days
```

Training runs in two stages: first one day ahead, then rollouts of 2, 4 and 8 days so that errors do not accumulate.
The `dev` split trains on 2005–2018, tunes on 2019 and tests on 2020–21. The `final` split trains on 2005–2020 and
tunes on 2021. To train on a free cloud GPU, run `scripts/pack_kaggle.ps1` and follow `kaggle/train_kaggle.ipynb`.
On Windows, `scripts\dock.ps1 <command>` runs any of these inside the Linux development image (`docker/Dockerfile`).

## Testing and evaluation

```bash
python -m pytest -q tests                                        # API contract, valid outputs, travel-speed limit, Trace
python -m eval.benchmark --model twin --split final --calib weights/calibration.json --shock-all-days
python -m eval.physics_exam                                      # the 11 physics checks over many days
python -m eval.reliability                                       # are the ensemble probabilities honest?
python tests/dashboard_smoke.py                                  # analyst view (needs a running simulator)
```

## Project structure

| Path | Contents |
|---|---|
| `serve.py` | The simulator service (`python serve.py --port 8000`) |
| `monsoonverse/` | The model, the fallback, sensitivity (Trace), unit conversions and calendar helpers |
| `weights/` | Trained model, calibration, daily normals and fixed fields (12 MB) |
| `web/` | The app: a small backend (`web/app.py`) and the interface (`web/static/`) |
| `dashboard/` | Impact, soil, ensemble and physics-check modules, and the analyst view |
| `train/` | Data preparation, training, fallback fitting and calibration |
| `eval/` | Benchmark, physics checks and ensemble reliability |
| `tests/` | Automated tests |
| `docs/` | Results, the two-page brief and its source |
| `docker/`, `docker-compose.yml` | Development image and production image (non-root, with health checks) |

The app and the analyst view never load the model. They request every forecast from the simulator over HTTP, at the
address in `dashboard/config.json` (or the `SIM_URL` environment variable).

## Limitations

- The grid is about 110 km, so it shows regional patterns, not individual cities or valleys.
- "Normal" weather comes from 2005–2020. Recent years have been warmer (2023 and 2024 were record warm), so on them
  long forecasts may lean slightly cool as departures fade back to the 2005–2020 normal.
- Changes saturate: very large changes (for example +30 °C) act like about +10 °C. **Design your own** limits each
  slider to the range where changes still matter and stay physically sensible.
- The weaker-monsoon-winds scenario spreads strongly in mid-monsoon but only weakly around onset (67% pass on that
  physics check).
- Rain does not respond as a mirror image to opposite changes, because rain cannot go below zero. This is real physics,
  not a fault.
- The soil model is a simple water bucket for comparing scenarios, not a crop-yield model.
- Trace covers up to 14 days ahead.

## Licence and credits

Code is released under the MIT licence; see [LICENSE](LICENSE). Weather data: modified ERA5 reanalysis (Copernicus
Climate Change Service, CC BY 4.0). Boundaries: Natural Earth (public domain), with the India outline from its India
point-of-view dataset. Font: Hanken Grotesk (SIL Open Font License).

<p align="center"><sub>Built by <a href="https://github.com/Divii2205">Divijaa</a></sub></p>
