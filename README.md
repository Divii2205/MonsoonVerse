# MonsoonVerse

A fast, physics-aware **digital twin of India's daily weather** for Yugaantar DevForge, Track 2 "Multiverse of Monsoon".

- **Timeline Prime:** from the last 3 days of India's weather (6 variables on a 32 × 36 grid), roll forward 10+ days without exploding or blurring.
- **Multiverse:** apply a local shock (a warmer Bay of Bengal, weaker Arabian Sea winds…) and watch it ripple outward across India.

> Status: Phase 1 (setup). The server currently runs a placeholder model; the neural twin, dashboard and brief arrive in later phases.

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

## Train
Coming in a later phase.

## Licence and data
Code: MIT. Training data: modified ERA5 reanalysis (Copernicus C3S, CC BY 4.0), provided by the organisers.
