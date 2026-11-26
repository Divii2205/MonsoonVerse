# MonsoonVerse

A fast, physics-aware **digital twin of India's daily weather** for Yugaantar DevForge, Track 2 "Multiverse of Monsoon".

- **Timeline Prime:** from the last 3 days of India's weather (6 variables on a 32 × 36 grid), roll forward 10+ days without exploding or blurring.
- **Multiverse:** apply a local shock (a warmer Bay of Bengal, weaker Arabian Sea winds…) and watch it ripple outward across India.

> Status: the server runs the trained VAYU neural twin (`weights/twin.pt`) with damped anomaly persistence as an
> automatic fallback. The 2-page brief is in progress.

## Results (local replica of the judge, organisers' scoring code)
Estimated automatic score out of 70 (RMSE skill 30 + heavy-rain CSI 15 + anti-blur 10 + shock causality 15):

| Model | Test year(s) | Score /70 | Mean skill (full marks 0.12) | Heavy-rain skill (full marks 0.10) | Shocks /15 |
|---|---|---|---|---|---|
| Persistence ("repeat yesterday") | 2020–21 | 19.6 | −0.186 | −0.047 | 11.2 |
| Climatology | 2020–21 | 10.0 | −0.042 | −0.054 | 0 |
| Damped anomaly persistence (fallback) | 2020–21 | 41.8 | 0.067 | 0.025 | 11.2 |
| VAYU, trained 2005–2018 | 2020–21 (unseen) | 68.1 | 0.137 | 0.127 | 13.1 |
| **VAYU shipped, trained 2005–2020** | **2021 (unseen)** | **67.8** | **0.149** | **0.129** | **12.8** |

Skill across years for the 2005–2018 model: 0.147–0.153 on training years, 0.137–0.141 on unseen years (the
fallback drops by a similar amount, so most of the gap is year-to-year difficulty, not overfitting). Heavy-rain skill
varies more between years (0.075–0.148). Server: ready in ~4 s, ~0.3 s per 10-day forecast on 4 CPUs, ~310 MB RAM.

## Repository layout (grows phase by phase)
| Path | What |
|---|---|
| `serve.py` | Inference server used by the judges (`python serve.py --port 8000`) |
| `docker/Dockerfile` | Linux dev image (CPU PyTorch + training libs + organisers' kit) |
| `docs/KIT_FACTS.md` | Verified rules from the organisers' kit that drive our design |
| `requirements.txt` / `requirements-dev.txt` | Server deps / training + eval deps |

## Data
Download `india_climate_train.nc` and `stats.json` from the
[team kit release](https://github.com/OfficialAbhinavSingh/yug-monsoon-kit/releases/tag/v1.0.0)
into a folder **outside** this repo (data files must never be committed). Below it is called `<DATA_DIR>`.

## Run the server
Locally (any machine where PyTorch loads):
```bash
pip install -r requirements.txt
python serve.py --port 8000
```

With Docker (what we use on Windows, and closest to the judges' sandbox):
```bash
docker build -t monsoonverse-dev -f docker/Dockerfile .
docker run --rm -p 8000:8000 -v "$PWD:/work:ro" monsoonverse-dev
```

## Validate
```bash
python -m monsoon_r1.schema_validator http://localhost:8000
python -c "from monsoon_r1.repo_scan import scan; import json; print(json.dumps(scan('.'), indent=1))"
```
In Docker, run the validator in the same container as the server (see `docs/KIT_FACTS.md`, "How we test").

## Prepare data and run the local judge
Paths and year splits are in `train/config.yaml` (`MONSOON_DATA` overrides the data folder).
On Windows, `scripts/dock.ps1` runs any command in the dev container with the repo at `/work` and the data folder at `/data`:
```powershell
.\scripts\dock.ps1 python -m train.prepare_data            # NetCDF -> cache, climatology, static fields
.\scripts\dock.ps1 python -m train.fit_fallback --split dev # damped-anomaly-persistence baseline
.\scripts\dock.ps1 python -m eval.local_judge --model dap   # replay the judge on held-out 2020-21 windows
.\scripts\dock.ps1 python -m pytest -q tests
```
`eval/local_judge.py` uses the organisers' own `monsoon_r1.scoring` functions and prints an estimated score
out of the 70 automatic points; every run is logged in `docs/EXPERIMENTS.md`.

## Train the neural twin (VAYU)
The model (`monsoonverse/net.py`, ~0.3 M parameters) predicts tomorrow's standardized anomaly from the last 3 days:
`a(t+1) = lambda * a(t) + source(...)`, built only from 3×3 depthwise convolutions and per-cell layers, so one day
moves information at most 4 grid cells (tested in `tests/test_causal_cone.py`).

```bash
python -m train.train --split dev --out runs/dev --quick     # minutes on CPU: checks the pipeline
python -m train.train --split dev --out runs/dev             # full: stage A (1-step) + rollout 2/4/8 days, GPU recommended
python -m eval.local_judge --model twin --ckpt runs/dev/twin.pt
python -m train.train --split final --out runs/final --export   # the shipped model -> weights/twin.pt
```
On Kaggle: run `scripts/pack_kaggle.ps1`, upload the zip plus the kit's data files as two datasets, and run
`kaggle/train_kaggle.ipynb` on a GPU (instructions inside the notebook).

## Dashboard (separate from the server)
`dashboard/` is a Streamlit + Plotly app that talks to the server **only over HTTP** (address and route in
`dashboard/config.json`), so every map comes from a live `/simulate` call:
A guided tour opens on the first visit (reopen it with **❓ Take the tour**), and the **Start here** tab explains everything.
- **① Forecast** (Timeline Prime): day slider over a large map of any variable (optional wind arrows), all days at a
  glance, and city time series.
- **② What-if** (Multiverse): choose a change (the judges' two shocks, three more presets, or design your own) → run →
  normal | what-if | difference maps, a ripple chart (local first, then spreading), and live physics checks.
- **③ Impact**: rain vs normal in IMD categories and share of farmland in deficit, heat-stress days, flood-risk squares,
  wind-power output for the Gujarat and Tamil Nadu belts, a regional table and plain-language "what changed" sentences.
- **④ Uncertainty**: 5–50 nudged simulations → chance of heavy rain, chance of heat stress, forecast spread.

```bash
pip install -r dashboard/requirements.txt
python serve.py --port 8000 &
streamlit run dashboard/app.py          # http://localhost:8501
```
On Windows with Docker: `.\scripts\demo.ps1`. Starting states come from `dashboard/showcase.npz` (10 real cases,
built by `python -m scripts.make_showcase`) or any date of the organisers' NetCDF (`MONSOON_NC`).

## Licence and data
Code: MIT. Training data: modified ERA5 reanalysis (Copernicus C3S, CC BY 4.0), provided by the organisers.
