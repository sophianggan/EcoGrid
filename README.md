# EcoGrid

FastAPI service that schedules GPU jobs for the lowest-carbon or lowest-cost window using RAPIDS cuDF when available (pandas fallback for local dev).

## Features
- Rolling-window optimizer for carbon, price, or hybrid scores (configurable weights).
- RAPIDS/cuDF first; CPU fallback auto-detected.
- REST endpoints: `/schedule/optimize`, `/health`, `/metrics`.
- Dockerized on NVIDIA RAPIDS base image; sample `energy_grid.csv` included and auto-generated if missing.

## Local Run (CPU or GPU)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
```

Sample request:
```bash
curl -X POST http://127.0.0.1:8000/schedule/optimize \
  -H "Content-Type: application/json" \
  -d '{"job_name":"Train Llama-3","duration_hours":8,"optimize_for":"hybrid","price_weight":0.4}'
```
Browse: `http://127.0.0.1:8000/docs` (Swagger UI) or `http://127.0.0.1:8000/dashboard` for a simple HTML snapshot (add `?duration_hours=8` to change window).

## Docker (GPU path)
```bash
docker build -t ecogrid .
docker run --gpus all -p 8000:8000 ecogrid
```

## Tests
```bash
pytest
```

## API Notes
- `optimize_for`: `carbon` | `price` | `hybrid` (weighted).
- `price_weight`: 0–1 (only for hybrid; higher favors price).
- `refresh_data`: reloads `energy_grid.csv` for this call (placeholder for real feed refresh).
- `/metrics`: basic counters; `/health`: probe endpoint.
- Environment: set `GRID_DATA_URL` to a CSV (columns: timestamp, carbon_g_kwh, price_usd) to pull real grid data on startup; set `GRID_REFRESH_SECONDS` to a positive integer to enable periodic refresh from that URL.
