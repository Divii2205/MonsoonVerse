# Kit facts (verified against yug-monsoon-kit v1.0.0)

Everything here was read from the kit's code (`monsoon_r1/*.py`, `docs/R1_CONTRACT.md`). It drives every design decision.

## Data
- `india_climate_train.nc`: variable `data` [6209, 6, 32, 36] (2005-01-01 → 2021-12-31 daily) and `static` [2, 32, 36] (`land_sea_mask` 0–1, `orography_m`). No NaNs; rain already clipped ≥ 0.
- Grid: 1° cells, lat 6.5 → 37.5 (row 0 = south), lon 65.5 → 100.5.
- Channels: 0 t2m K · 1 tp mm/day · 2 u10 m/s · 3 v10 m/s · 4 msl Pa · 5 tcwv kg/m².
- `stats.json` std (used by the grader for shock tests): t2m 13.46, tp 7.55, u10 2.90, v10 2.43, msl 619.0, tcwv 20.49.
- Training data comes from WeatherBench2 (1°); the hidden 2023–24 test windows come from ARCO-ERA5 (0.25°) averaged to the same grid. Small source shift.

## API
- `POST /health` → `{"status":"ready","model_name":...}`; polled every 2 s for up to 120 s.
- `POST /simulate`: `init_states` [3,6,32,36] oldest first; `doy_sincos` = [sin(2π·doy/365), cos(2π·doy/365)] of the **last input day**; `steps` (judge uses 10, max 14); `perturbation` [6,32,36] or null, added to `init_states[-1]`.
- Inputs arrive as nested lists **or** `{"b64","shape"}` (the validator sends both).
- Response `{"rollout": [steps,6,32,36], "inference_ms"}`; must decode to exactly (10,6,32,36); < 5.0 s per call; < 80 MB.
- Validity gate: finite, tp ≥ 0, t2m within [233.15, 333.15] K.

## Scoring (`scoring.py`)
| Part | Pts | Rule |
|---|---|---|
| RMSE skill | 30 | per channel 1 − RMSE / min(persistence, climatology); RMSE lat-weighted and **pooled over leads 1, 4, 8**; 30 · clip(mean / 0.12, 0, 1), mean over windows taken before clipping |
| Heavy-rain CSI | 15 | tp > 10 mm/day pooled over leads; (CSI − best ref) / (1 − best ref); 15 · clip(mean / 0.10, 0, 1) |
| Anti-blur | 10 | day-8 spatial variance ratio per channel, averaged over windows; credit clip(r / 0.4, 0, 1), zero above 2.5 |
| Causality | 15 | per shock ¼ each: nonzero (≥ 1e-3 std), localized (≥ 60 % of day-1 energy within 3 cells of the box), propagates (outside energy days 4–8 > 1.5 × day 1 and > 2 % of peak; < 5 % beyond 3 + 8k cells), stable (≤ 5 std anywhere). Null shock off by > 1e-3 std halves the total |
| Repo | 15 | anti-cheat 8 + code health 7 (see below) |
| Brief | 15 | human |

Shocks (`make_shock`): **warm_ocean** +3 K t2m and +15 % of current tcwv over lat 8–20, lon 82–94; **monsoon_stall** −40 % of current u10/v10 over lat 8–20, lon 65–75; **null** zeros. All three run on one real 2023–24 window.

Gate for Round 2: valid on all 8 calls, beat persistence at day 4, non-zero localized response to ≥ 1 shock.

## Repo scan traps (`repo_scan.py`)
- "Inference files" = any `.py` whose text contains the route string (slash + simulate, or simulate in quotes), plus its local imports. **Only `serve.py` may contain it**; dashboard and eval read the path from JSON config.
- In inference files: no weather-source names/URLs (weatherbench2, cdsapi, imdlib, arco-era5, open-meteo…), no date literals (including bare 8-digit `YYYYMMDD`), no `date(20…)`/`datetime(20…)` calls, no streamlit/gradio/plotly/matplotlib mentions — comments included.
- Any `.npy/.npz` with first dim > 400 and last dims (32, 36) is a critical archive flag; any `.nc/.grib/.zarr` in the folder is a warning. Data stays outside the repo folder.
- Health: training code with `.backward(`/`optimizer.step` not imported by the server (3), server free of UI (2), frontend present (1), README (0.5), weights > 1 KB (0.5).
- The kit itself is **not** copied into the repo (its `client.py` contains the route string, `build_dataset.py` contains URLs and dates).

## How we test (Windows note)
Windows Smart App Control blocks PyTorch and netCDF4 DLLs on the dev laptop, so Python work runs in the Docker image (`docker/Dockerfile`); heavy training can run on Kaggle/Colab.
