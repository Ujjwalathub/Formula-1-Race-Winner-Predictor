"""
Unit tests for FastAPI REST Endpoints (/health, /predict).
"""

import pytest
from fastapi.testclient import TestClient
from src.api.app import app

client = TestClient(app)


def test_health_check_endpoint():
    """Verify /health endpoint returns 200 OK and healthy status."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "F1-Predict Engine" in data["service"]


def test_predict_endpoint_success():
    """Verify /predict endpoint returns predicted finishing positions for a valid race."""
    payload = {
        "season": 2024,
        "round_num": 1
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["season"] == 2024
    assert data["round_num"] == 1
    assert len(data["predictions"]) > 0

    first_driver = data["predictions"][0]
    assert "driver_id" in first_driver
    assert "predicted_finish_position" in first_driver
    assert first_driver["predicted_finish_position"] == 1
