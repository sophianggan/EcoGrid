import asyncio
import logging
import os
from pathlib import Path
from typing import Literal, Optional

import httpx
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field, conint
import uvicorn

# Prefer RAPIDS when available; fall back to CPU for local demo environments.
try:
    import cudf  # type: ignore

    HAS_GPU = True
except ImportError:
    HAS_GPU = False
    print("GPU not detected. Falling back to pandas for demo runs.")


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)
logger = logging.getLogger("ecogrid")

app = FastAPI(title="EcoGrid")

CSV_PATH = Path(__file__).parent / "energy_grid.csv"
GRID_SOURCE_URL: Optional[str] = os.getenv("GRID_DATA_URL")
GRID_REFRESH_SECONDS = int(os.getenv("GRID_REFRESH_SECONDS", "0"))
METRICS = {
    "requests_total": 0,
    "optimization_runs": 0,
    "gpu_mode": 0,
    "cpu_mode": 0,
    "refresh_success": 0,
    "refresh_failures": 0,
}


def ensure_grid_csv() -> None:
    """Create a small sample dataset if one is not present."""
    if CSV_PATH.exists():
        return

    dates = pd.date_range(start="2025-12-16", periods=24, freq="h")
    carbon = [
        150,
        140,
        130,
        120,
        110,
        120,
        180,
        250,
        300,
        350,
        400,
        420,
        400,
        380,
        350,
        320,
        450,
        500,
        480,
        400,
        300,
        250,
        200,
        180,
    ]
    price = [
        0.08,
        0.07,
        0.07,
        0.07,
        0.06,
        0.06,
        0.09,
        0.11,
        0.12,
        0.14,
        0.16,
        0.17,
        0.16,
        0.15,
        0.13,
        0.12,
        0.15,
        0.18,
        0.17,
        0.14,
        0.12,
        0.10,
        0.09,
        0.08,
    ]
    pd.DataFrame(
        {"timestamp": dates, "carbon_g_kwh": carbon, "price_usd": price}
    ).to_csv(CSV_PATH, index=False)


def load_grid_data():
    """Load energy grid data into GPU memory when possible."""
    ensure_grid_csv()
    if HAS_GPU:
        return cudf.read_csv(CSV_PATH, parse_dates=["timestamp"])
    return pd.read_csv(CSV_PATH, parse_dates=["timestamp"])


grid_data = load_grid_data()


class JobRequest(BaseModel):
    job_name: str = Field(
        ..., description="Human-friendly job label", json_schema_extra={"example": "Train Llama-3"}
    )
    duration_hours: conint(gt=0, le=168) = Field(
        ..., description="Training runtime in hours", json_schema_extra={"example": 8}
    )
    optimize_for: Literal["carbon", "price", "hybrid"] = Field(
        "carbon",
        description="Optimization objective: lowest carbon, lowest price, or hybrid score.",
        json_schema_extra={"example": "hybrid"},
    )
    price_weight: float = Field(
        0.5,
        ge=0.0,
        le=1.0,
        description="Hybrid weighting; closer to 1 biases toward cost savings.",
        json_schema_extra={"example": 0.4},
    )
    refresh_data: bool = Field(
        False,
        description="Reload the grid CSV on this request (simulates periodic data refresh).",
        json_schema_extra={"example": False},
    )


def _refresh_data_if_requested(refresh: bool):
    global grid_data
    if refresh:
        grid_data = load_grid_data()


def _add_rollups(df, duration_hours: int):
    """Add rolling aggregates for carbon and price to a DataFrame (cuDF or pandas)."""
    df["rolling_carbon"] = df["carbon_g_kwh"].rolling(window=duration_hours).sum()
    df["rolling_price"] = df["price_usd"].rolling(window=duration_hours).sum()
    return df


def _normalize(series):
    span = series.max() - series.min()
    if span == 0:
        return series * 0
    return (series - series.min()) / span


def _rank_windows(df, duration_hours: int, top_n: int = 3):
    """Return top carbon- and price-friendly windows for a simple dashboard."""
    df = df.copy()
    df["start_index"] = df.index - duration_hours + 1
    df = df[df["start_index"] >= 0]
    carbon_best = (
        df.sort_values("rolling_carbon")[["start_index", "rolling_carbon"]]
        .head(top_n)
        .to_dict(orient="records")
    )
    price_best = (
        df.sort_values("rolling_price")[["start_index", "rolling_price"]]
        .head(top_n)
        .to_dict(orient="records")
    )
    return carbon_best, price_best


def _choose_window(df, optimize_for: str, price_weight: float):
    if optimize_for == "carbon":
        return df.nsmallest(1, "rolling_carbon").iloc[0]
    if optimize_for == "price":
        return df.nsmallest(1, "rolling_price").iloc[0]

    # Hybrid: lower combined normalized score wins
    carbon_score = _normalize(df["rolling_carbon"])
    price_score = _normalize(df["rolling_price"])
    df = df.copy()
    df["combined_score"] = (1 - price_weight) * carbon_score + price_weight * price_score
    return df.nsmallest(1, "combined_score").iloc[0]


def _backend_mode() -> str:
    if HAS_GPU:
        METRICS["gpu_mode"] += 1
        return "GPU"
    METRICS["cpu_mode"] += 1
    return "CPU"


@app.post("/schedule/optimize")
async def optimize_job(job: JobRequest):
    """
    Find the optimal start time for a training workload using rolling analysis.
    """
    METRICS["requests_total"] += 1
    _refresh_data_if_requested(job.refresh_data)

    if job.duration_hours > len(grid_data):
        raise HTTPException(
            status_code=400, detail="Job duration exceeds available forecast horizon."
        )

    # Work on a copy so repeated calls do not mutate the cached dataset.
    if HAS_GPU:
        df_gpu = _add_rollups(grid_data.copy(), job.duration_hours)
        df = df_gpu.to_pandas()
    else:
        df = _add_rollups(grid_data.copy(), job.duration_hours)

    best_window = _choose_window(df, job.optimize_for, job.price_weight)
    optimal_start_index = int(best_window.name) - job.duration_hours + 1
    optimal_start_time = df.iloc[optimal_start_index]["timestamp"]

    now_carbon = df["rolling_carbon"].dropna().iloc[0]
    optimized_carbon = best_window["rolling_carbon"]
    savings_percent = ((now_carbon - optimized_carbon) / now_carbon) * 100

    METRICS["optimization_runs"] += 1
    backend = _backend_mode()
    logger.info(
        "optimized_job",
        extra={
            "job_name": job.job_name,
            "duration": job.duration_hours,
            "mode": job.optimize_for,
            "backend": backend,
        },
    )

    return {
        "job": job.job_name,
        "recommendation": "SCHEDULED",
        "optimal_start_time": str(optimal_start_time),
        "carbon_score_total": float(optimized_carbon),
        "price_total": float(best_window["rolling_price"]),
        "efficiency_gain": f"{savings_percent:.1f}% reduction in carbon impact",
        "analysis_mode": backend,
        "objective": job.optimize_for,
    }


@app.get("/health")
async def health():
    return {"status": "ok", "backend": "GPU" if HAS_GPU else "CPU"}


@app.get("/metrics")
async def metrics():
    return METRICS


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard(duration_hours: int = 8):
    """Simple HTML view showing top carbon and price windows."""
    if duration_hours <= 0 or duration_hours > len(grid_data):
        raise HTTPException(status_code=400, detail="Invalid duration_hours")

    if HAS_GPU:
        df = _add_rollups(grid_data.copy(), duration_hours).to_pandas()
    else:
        df = _add_rollups(grid_data.copy(), duration_hours)

    carbon_best, price_best = _rank_windows(df, duration_hours)

    def render_rows(rows, column):
        items = []
        for row in rows:
            start_ts = df.iloc[int(row["start_index"])]["timestamp"]
            val = row[column]
            items.append(f"<tr><td>{start_ts}</td><td>{val:.2f}</td></tr>")
        return "\n".join(items)

    carbon_rows = render_rows(carbon_best, "rolling_carbon")
    price_rows = render_rows(price_best, "rolling_price")

    html = f"""
    <html>
      <head>
        <title>EcoGrid Dashboard</title>
        <style>
          body {{ font-family: Arial, sans-serif; margin: 24px; color: #0b1628; background: #f4f7fb; }}
          h1 {{ margin-bottom: 8px; }}
          .meta {{ color: #4f6275; margin-bottom: 16px; }}
          table {{ border-collapse: collapse; width: 100%; margin-bottom: 24px; background: white; }}
          th, td {{ border: 1px solid #d6deeb; padding: 8px; text-align: left; }}
          th {{ background: #e2e8f5; }}
        </style>
      </head>
      <body>
        <h1>EcoGrid – Carbon-Aware Scheduler</h1>
        <div class="meta">Backend: {"GPU" if HAS_GPU else "CPU"} • Window: {duration_hours}h</div>
        <h2>Top Carbon-Friendly Windows</h2>
        <table>
          <tr><th>Start Time</th><th>Total Carbon (g/kWh)</th></tr>
          {carbon_rows}
        </table>
        <h2>Top Price-Friendly Windows</h2>
        <table>
          <tr><th>Start Time</th><th>Total Price (USD)</th></tr>
          {price_rows}
        </table>
      </body>
    </html>
    """
    return HTMLResponse(content=html)


async def _fetch_and_store_grid() -> None:
    """Fetch remote CSV data and overwrite the local cache."""
    if not GRID_SOURCE_URL:
        return
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(GRID_SOURCE_URL)
            resp.raise_for_status()
        CSV_PATH.write_bytes(resp.content)
        METRICS["refresh_success"] += 1
        logger.info(
            "grid_data_refreshed",
            extra={"bytes": len(resp.content), "source": GRID_SOURCE_URL},
        )
        # Reload into memory after refresh.
        global grid_data
        grid_data = load_grid_data()
    except Exception as exc:  # noqa: BLE001
        METRICS["refresh_failures"] += 1
        logger.warning("grid_refresh_failed", extra={"error": str(exc)})


async def _refresh_loop():
    while True:
        await asyncio.sleep(GRID_REFRESH_SECONDS)
        await _fetch_and_store_grid()


@app.on_event("startup")
async def startup_tasks():
    if GRID_SOURCE_URL:
        await _fetch_and_store_grid()
        if GRID_REFRESH_SECONDS > 0:
            app.state.refresh_task = asyncio.create_task(_refresh_loop())


@app.on_event("shutdown")
async def shutdown_tasks():
    task = getattr(app.state, "refresh_task", None)
    if task:
        task.cancel()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
