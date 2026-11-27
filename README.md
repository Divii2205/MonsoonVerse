# MonsoonVerse

**A digital twin of India's daily weather.** MonsoonVerse reads the last three days of weather over India and simulates
the days ahead in about a third of a second. Change the starting conditions (a warmer Bay of Bengal, weaker monsoon
winds) and it shows how the following days turn out differently, and what that means for crops, heat, floods and wind
power.

![MonsoonVerse: a scenario with weaker monsoon winds, shown as the change against the baseline forecast](docs/img/scenario.png)

## What it does
| | |
|---|---|
| **Forecast** | Simulates 10–30 days ahead, day by day, for India on a ~110 km grid: temperature, rain, wind, pressure and moisture |
| **Scenarios** | Apply a local change anywhere and watch it spread: local on day 1, then outward, like real weather |
| **Impact** | Soil moisture and crop water stress by state, a Kharif sowing alert, IMD rain categories, heat stress, flood risk and wind-farm output |
| **Trace** | The reverse question: click a place and a day, and see which parts of today's weather decide what happens there, worked out exactly through the model |
| **Confidence** | Runs many slightly different simulations and gives a chance of heavy rain that has been checked against real outcomes |
| **Validation** | 11 built-in physics checks that run live on any starting day |

It runs on an ordinary computer: no GPU, no internet, about 310 MB of memory, ready in about 4 seconds.

## Quick start
**With Docker** (the simulator on port 8000 and the app on http://localhost:8501):
```bash
docker compose up --build
```

**With Python 3.10+:**
```bash
pip install -r requirements.txt -r dashboard/requirements.txt
python serve.py --port 8000          # the simulator
python -m web.app --port 8501        # the app  ->  http://localhost:8501
```
The app opens with a short guided tour. You can replay it any time with **Take the tour**.

## Using the app
![Impact view: change in soil moisture under the scenario, with crop water stress by state](docs/img/impact.png)

The map of India sits in the centre. Choose a starting day and a scenario on the left; key numbers appear on the
right; the timeline at the bottom plays the days forward. Teal always means the **baseline** forecast and amber always
means the **scenario**.

| Workspace | What you see |
|---|---|
| **Simulate** | Rain, temperature, wind, pressure and moisture with moving wind lines. View the baseline, the scenario, the difference, or swipe between the two |
| **Impact** | Soil moisture, crop water stress, rain against the seasonal normal (IMD categories), heat-stress days and flood risk, with a state-by-state ranking |
| **Trace** | Click a place: a glowing map of where its weather comes from, the reachable zone, which variables matter, and a **Push it** button that tests the answer with the full simulation |
| **Confidence** | Chance of heavy rain and of heat stress from 5–50 simulations, the spread between them, and how honest the chances are |
| **Validation** | The 11 physics checks on the chosen day, with the region each check looks at highlighted on the map |

Built-in scenarios: weaker monsoon winds over the Arabian Sea, a warmer Bay of Bengal (the two standard benchmark
scenarios), a Rajasthan heat dome, a moisture surge over the Ganges plains, and a low-pressure area in the Bay of
Bengal. **Design your own** lets you click the map to place any change.

### Trace the source
![Trace: where rain near Mumbai on day 5 comes from, with the reachable zone as a dashed box](docs/img/trace.png)

Most forecasts answer "what will happen?". Trace answers "**why** will it happen here?". Pick rain near Mumbai on
day 5, and MonsoonVerse works backwards through the model to measure how much a typical change in each variable, in
each square of today's weather, would move that rain. For a monsoon-onset day the answer is clear: about 70% comes from
the Arabian Sea to the south-west, mostly through moisture and rain already there.

- **It is exact, not a guess.** The model is small and differentiable, so the whole answer comes from one backward pass
  through it, about a second for 10 days on a CPU.
- **It shows the model's design.** The model moves information at most 4 squares (about 440 km) a day, so by day 5
  nothing further than about 2,200 km can matter. Trace draws that limit as a dashed box, and 100% of the influence
  always falls inside it.
- **It can be checked.** **Push it** applies the change that moves the target most for its size and runs the full
  simulation. For temperature and pressure the result matches the estimate to within about 10%. Rain responds less
  evenly, since it cannot fall below zero, and the app shows both numbers.

An analyst view with the same features on one scrolling page is also included:
`streamlit run dashboard/app.py` (run it from the repo root).

## How it works
```mermaid
flowchart LR
    A["Last 3 days<br/>6 variables, 32 × 36 grid"] --> B["Difference from the<br/>normal for the date"]
    B --> C["VAYU model, one day:<br/>a(t+1) = λ·a(t) + change"]
    C -->|repeat for each day| C
    C --> D["Back to real units,<br/>sharpen heavy rain"]
    D --> E["Forecast"]
    F["Simple fallback model"] -.->|used automatically if needed| E
```
- **It predicts the difference from normal.** For each day of the year MonsoonVerse knows the typical weather. The model
  predicts how today's departure from normal changes by tomorrow. Departures fade back towards normal unless something
  keeps them going, so long runs neither blow up nor drift.
- **Changes travel at a realistic speed.** The model (VAYU, about 0.3 million parameters) is built only from small
  3 × 3 filters and per-square layers. Information can move at most 4 grid squares (about 440 km) per day, so a change
  always starts local and then spreads. A change of zero gives exactly the same forecast.
- **Heavy rain stays sharp.** The model is trained to stay accurate over 8-day runs, and a separate output step keeps
  heavy-rain areas from being smoothed away.
- **It always answers.** If the model cannot run, a simple statistical fallback takes over, and every output is checked
  to be physically valid (no negative rain, sensible temperatures).

## Accuracy
Measured on days the model never saw during training. *Skill* compares the forecast error with the better of two simple
methods, "repeat yesterday" and "the normal for the date": 0 means no better, higher is better. Days 1, 4 and 8 are
combined.

| Method | Test period | Overall skill | Heavy-rain skill (> 10 mm/day) |
|---|---|---|---|
| Repeat yesterday | 2020–21 | −0.19 | −0.05 |
| Normal for the date | 2020–21 | −0.04 | −0.05 |
| Simple fallback (damped persistence) | 2020–21 | 0.07 | 0.03 |
| MonsoonVerse, trained 2005–2018 | 2020–21 | 0.14 | 0.13 |
| **MonsoonVerse, released model (trained 2005–2020)** | **2021** | **0.15** | **0.13** |

| Check | Result |
|---|---|
| Physics checks, 12 starting days each, 2020–21 | MonsoonVerse passes **92%**; the simple fallback passes 36% |
| Chance of heavy rain, checked on 2021 | Raw ensembles were overconfident; after calibration the Brier skill rose from −0.19 to **+0.24** |
| 30-day runs | India-average temperature stays within 2 °C of the normal for each date |
| Training years vs new years | Skill 0.15 vs 0.14: the model holds up on years it has not seen |
| Speed | About 0.3 s for a 10-day forecast on 4 CPU cores |

Full results: [physics checks](docs/PHYSICS_EXAM.md), [ensemble reliability](docs/RELIABILITY.md),
[experiment log](docs/EXPERIMENTS.md).

## API
The simulator is a small HTTP service. All values are in real units.

`POST /health` (or `GET`) returns `{"status": "ready", "model_name": "MonsoonVerse-VAYU"}` once the model is loaded.

`POST /simulate`
```json
{
  "init_states": "[3, 6, 32, 36] the last 3 days, oldest first",
  "doy_sincos": [0.42, -0.91],
  "steps": 10,
  "perturbation": "[6, 32, 36] change added to the last day, or null"
}
```
returns `{"rollout": [steps, 6, 32, 36], "inference_ms": 142.5}`.

`POST /sensitivity` (optional, used by Trace; the two endpoints above are unchanged by it)
```json
{
  "init_states": "[3, 6, 32, 36]", "doy_sincos": [0.42, -0.91], "steps": 10,
  "target": {"variable": 1, "cells": [[13, 7], [13, 8]]}
}
```
returns `{"values": [steps], "gradient": [steps, 6, 32, 36], "typical": [6, 32, 36], "cells_per_day": 4, ...}`.
`gradient[k]` is how much the mean of the target variable over the target cells on day k+1 changes per unit of change
in each starting variable and square, in the same units as `perturbation`. `typical` is the model's typical day-to-day
departure for each variable and square, for comparing variables fairly. Cells are `[row, column]` from the south-west.

Variables, in order: temperature at 2 m (K), rain (mm/day), east–west wind (m/s), north–south wind (m/s), sea-level
pressure (Pa), total water vapour (kg/m²). The grid covers 6.5–37.5°N and 65.5–100.5°E at 1°. `doy_sincos` is the
sine and cosine of the day of the year of the last input day. Up to 60 steps per request; malformed input gets a
clear 422 error.

## Train your own model
**1. Get the data.** Download `india_climate_train.nc` and `stats.json` (daily data for India, 2005–2021) from the
[dataset release](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/releases/tag/v1.0.0) into a folder outside
this repo, and point `MONSOON_DATA` at it (or edit `train/config.yaml`).

**2. Install the training tools.**
```bash
pip install -r requirements-dev.txt
```

**3. Prepare, train and export.**
```bash
python -m train.prepare_data                                     # cache, daily normals, fixed fields -> weights/
python -m train.fit_fallback --split final                       # the simple fallback model
python -m train.train --split dev --out runs/dev --quick         # a few minutes on CPU: checks the pipeline
python -m train.train --split final --out runs/final --export    # full training -> weights/twin.pt (GPU recommended)
python -m train.fit_calibration --split final --ckpt weights/twin.pt --out weights/calibration.json --no-blend --shock-all-days
```
Training runs in two stages: first one day ahead, then runs of 2, 4 and 8 days so that errors do not build up. The
`dev` split trains on 2005–2018 and tests on 2020–21; the `final` split trains on 2005–2020 and keeps 2021 for
calibration and testing. To train on a free cloud GPU, run `scripts/pack_kaggle.ps1` and follow
`kaggle/train_kaggle.ipynb`.

On Windows, `scripts\dock.ps1 <command>` runs any of these inside the Linux development image (`docker/Dockerfile`).

## Test and evaluate
```bash
python -m pytest -q tests                                        # API contract, valid outputs, travel-speed limit
python -m eval.benchmark --model twin --split final --calib weights/calibration.json --shock-all-days
python -m eval.physics_exam                                      # the 11 physics checks over many days
python -m eval.reliability                                       # are the ensemble chances honest?
python tests/dashboard_smoke.py                                  # analyst view (needs a running simulator)
```

## Project layout
| Path | Contents |
|---|---|
| `serve.py` | The simulator service (`python serve.py --port 8000`) |
| `monsoonverse/` | The model, the fallback, unit conversions and calendar helpers |
| `weights/` | Trained model, calibration, daily normals and fixed fields (12 MB) |
| `web/` | The app: a small backend (`web/app.py`) and the interface (`web/static/`) |
| `dashboard/` | Impact, soil, ensemble and physics-check modules, and the analyst view |
| `train/` | Data preparation, training, fallback fitting and calibration |
| `eval/` | Benchmark, physics checks and ensemble reliability |
| `tests/` | Automated tests |
| `docker/`, `docker-compose.yml` | Development image and production image (non-root, with health checks) |

The app and the analyst view never load the model. They get every forecast from the simulator over HTTP, at the
address in `dashboard/config.json` (or the `SIM_URL` environment variable).

## Limitations
- The grid is about 110 km, so it shows regional patterns, not individual cities or valleys.
- The weaker-monsoon-winds scenario spreads strongly in mid-monsoon but only weakly around onset (67% pass on that
  physics check).
- Rain does not respond as a mirror image to opposite changes, because rain cannot go below zero. This is real
  physics, not a fault.
- The soil model is a simple water bucket for comparing scenarios, not a crop-yield model.
- Trained on 2005–2020; very unusual seasons may be less accurate.

## Licence and credits
Code: MIT, see [LICENSE](LICENSE). Weather data: modified ERA5 reanalysis (Copernicus Climate Change Service,
CC BY 4.0). Boundaries: Natural Earth (public domain), India outline from its India point-of-view dataset. Font:
Hanken Grotesk (SIL Open Font License).
