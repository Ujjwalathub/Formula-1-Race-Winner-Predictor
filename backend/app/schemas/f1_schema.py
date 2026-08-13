"""
Pydantic Validation Schemas for F1-Predict API.

These schemas ensure incoming JSON payloads are perfectly formatted
before reaching the machine learning model, preventing runtime crashes.
"""

from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any
from datetime import datetime


class DriverFeatureInput(BaseModel):
    """
    Feature vector for a single driver in a race.
    
    This must match the exact features expected by the trained model.
    """
    driver_id: str = Field(..., description="Unique driver identifier")
    constructor_id: str = Field(..., description="Team/constructor identifier")
    circuit_id: str = Field(..., description="Circuit identifier")
    
    # Starting position
    grid: int = Field(
        ...,
        ge=1,
        le=20,
        description="Starting grid position (1-20)"
    )
    
    # Driver momentum features (rolling 5-race averages)
    driver_rolling_pos_5: float = Field(
        ...,
        description="Driver's average finish position (last 5 races)"
    )
    driver_rolling_pts_5: float = Field(
        ...,
        description="Driver's average points scored (last 5 races)"
    )
    
    # Constructor momentum features
    constructor_rolling_pos_5: float = Field(
        ...,
        description="Constructor's average finish position (last 5 races)"
    )
    constructor_rolling_pts_5: float = Field(
        ...,
        description="Constructor's average points scored (last 5 races)"
    )
    
    # Reliability features (rolling 10-race DNF rates)
    driver_dnf_rate_10: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Driver's DNF rate (last 10 races, 0.0-1.0)"
    )
    constructor_dnf_rate_10: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Constructor's DNF rate (last 10 races, 0.0-1.0)"
    )
    
    # Circuit characteristics
    circuit_grid_pos_corr: float = Field(
        ...,
        ge=-1.0,
        le=1.0,
        description="Circuit's grid-to-finish correlation (-1.0 to 1.0)"
    )
    
    # Qualifying sandbagging proxy
    q1_best_gap: float = Field(
        ...,
        description="Gap to Q1 best time (seconds, negative if faster)"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "driver_id": "hamilton",
                "constructor_id": "mercedes",
                "circuit_id": "monaco",
                "grid": 3,
                "driver_rolling_pos_5": 4.2,
                "driver_rolling_pts_5": 15.6,
                "constructor_rolling_pos_5": 3.8,
                "constructor_rolling_pts_5": 18.4,
                "driver_dnf_rate_10": 0.1,
                "constructor_dnf_rate_10": 0.05,
                "circuit_grid_pos_corr": 0.85,
                "q1_best_gap": 0.342
            }
        }


class RacePredictionRequest(BaseModel):
    """
    Request payload for predicting a full race result.
    
    Must contain exactly 20 drivers (full F1 grid).
    """
    season: int = Field(
        ...,
        ge=1950,
        le=2030,
        description="F1 season year"
    )
    round_num: int = Field(
        ...,
        ge=1,
        le=30,
        description="Grand Prix round number"
    )
    circuit_id: str = Field(
        ...,
        description="Circuit identifier for the race"
    )
    drivers: List[DriverFeatureInput] = Field(
        ...,
        description="List of 20 drivers with their feature vectors"
    )
    
    @field_validator('drivers')
    @classmethod
    def validate_driver_count(cls, v):
        """Ensure exactly 20 drivers are submitted (full F1 grid)."""
        if len(v) != 20:
            raise ValueError(
                f"Exactly 20 drivers required for a full grid prediction. "
                f"Received {len(v)} drivers."
            )
        return v
    
    @field_validator('drivers')
    @classmethod
    def validate_unique_drivers(cls, v):
        """Ensure no duplicate drivers in the grid."""
        driver_ids = [d.driver_id for d in v]
        if len(driver_ids) != len(set(driver_ids)):
            duplicates = [d for d in driver_ids if driver_ids.count(d) > 1]
            raise ValueError(f"Duplicate drivers found: {set(duplicates)}")
        return v
    
    @field_validator('drivers')
    @classmethod
    def validate_unique_grid_positions(cls, v):
        """Ensure no duplicate grid positions."""
        grid_positions = [d.grid for d in v]
        if len(grid_positions) != len(set(grid_positions)):
            duplicates = [g for g in grid_positions if grid_positions.count(g) > 1]
            raise ValueError(f"Duplicate grid positions found: {set(duplicates)}")
        return v
    
    class Config:
        json_schema_extra = {
            "example": {
                "season": 2024,
                "round_num": 1,
                "circuit_id": "bahrain",
                "drivers": [
                    {
                        "driver_id": "verstappen",
                        "constructor_id": "red_bull",
                        "circuit_id": "bahrain",
                        "grid": 1,
                        "driver_rolling_pos_5": 1.2,
                        "driver_rolling_pts_5": 24.8,
                        "constructor_rolling_pos_5": 1.4,
                        "constructor_rolling_pts_5": 22.6,
                        "driver_dnf_rate_10": 0.05,
                        "constructor_dnf_rate_10": 0.03,
                        "circuit_grid_pos_corr": 0.72,
                        "q1_best_gap": -0.523
                    }
                    # ... 19 more drivers
                ]
            }
        }


class DriverPrediction(BaseModel):
    """Predicted finishing position for a single driver."""
    driver_id: str
    constructor_id: str
    grid: int = Field(..., description="Starting grid position")
    predicted_position: int = Field(..., ge=1, le=20, description="Predicted finishing position (1-20)")
    predicted_continuous: float = Field(..., description="Raw continuous prediction before ranking")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Prediction confidence (optional)")


class RacePredictionResponse(BaseModel):
    """Response containing predicted race results."""
    season: int
    round_num: int
    circuit_id: str
    timestamp: datetime = Field(default_factory=datetime.now)
    predictions: List[DriverPrediction] = Field(..., description="Predicted finishing order (sorted by position)")
    metadata: Optional[Dict[str, Any]] = Field(None, description="Additional prediction metadata")
    
    class Config:
        json_schema_extra = {
            "example": {
                "season": 2024,
                "round_num": 1,
                "circuit_id": "bahrain",
                "timestamp": "2024-03-02T14:30:00",
                "predictions": [
                    {
                        "driver_id": "verstappen",
                        "constructor_id": "red_bull",
                        "grid": 1,
                        "predicted_position": 1,
                        "predicted_continuous": 1.23,
                        "confidence": 0.89
                    },
                    {
                        "driver_id": "perez",
                        "constructor_id": "red_bull",
                        "grid": 2,
                        "predicted_position": 2,
                        "predicted_continuous": 2.15,
                        "confidence": 0.82
                    }
                ],
                "metadata": {
                    "model_version": "1.0.0",
                    "cv_r2_mean": 0.168,
                    "test_mae": 3.33
                }
            }
        }


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status (healthy/unhealthy)")
    service: str = Field(..., description="Service name")
    version: str = Field(..., description="API version")
    models_loaded: bool = Field(..., description="Whether ML models are loaded in memory")
    timestamp: datetime = Field(default_factory=datetime.now)


class ModelInfoResponse(BaseModel):
    """Model metadata and performance metrics."""
    model_version: str
    training_date: Optional[str] = None
    cv_results: Optional[Dict[str, float]] = None
    test_performance: Optional[Dict[str, float]] = None
    features: Optional[List[str]] = None
    artifacts: Optional[Dict[str, str]] = None
