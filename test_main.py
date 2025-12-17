import pandas as pd
from fastapi.testclient import TestClient

import main


client = TestClient(main.app)


def test_optimize_carbon_default():
    response = client.post(
        "/schedule/optimize",
        json={"job_name": "Train Llama-3", "duration_hours": 8},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["recommendation"] == "SCHEDULED"
    assert data["optimal_start_time"].startswith("2025-12-16 00:00:00")
    assert data["objective"] == "carbon"


def test_invalid_duration_rejected():
    response = client.post(
        "/schedule/optimize", json={"job_name": "bad", "duration_hours": 30}
    )
    assert response.status_code == 400
    assert "exceeds available forecast" in response.json()["detail"]


def test_hybrid_prefers_cheapest_when_carbon_equal():
    # Override grid data to control expected ranking.
    original = main.grid_data
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range(start="2025-01-01", periods=4, freq="h"),
            "carbon_g_kwh": [100, 100, 100, 100],
            "price_usd": [0.2, 0.1, 0.3, 0.4],
        }
    )
    main.grid_data = df
    try:
        response = client.post(
            "/schedule/optimize",
            json={
                "job_name": "cheap-first",
                "duration_hours": 2,
                "optimize_for": "hybrid",
                "price_weight": 0.8,
            },
        )
        assert response.status_code == 200
        data = response.json()
        # Best window is the first two hours (lowest price sum).
        assert data["optimal_start_time"].startswith("2025-01-01 00:00:00")
        assert data["objective"] == "hybrid"
    finally:
        main.grid_data = original
