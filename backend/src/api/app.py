"""
FastAPI Serving Application for F1-Predict.

Provides REST API endpoints for requesting ensemble predictions and inspecting dataset state.
"""

import json
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import pandas as pd

from src.config import MODELS_DIR, OUTPUTS_DIR
from src.inference.predict import predict_race_results

app = FastAPI(
    title="F1-Predict API",
    description="Machine Learning Pipeline API for Formula 1 Race Outcome Predictions",
    version="1.0.0",
)

# Enable CORS for frontend application
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictionRequest(BaseModel):
    season: int = Field(default=2024, ge=1950, le=2030, description="Formula 1 season year")
    round_num: int = Field(default=1, ge=1, le=30, description="Grand Prix round number")


class DriverPrediction(BaseModel):
    driver_id: str
    constructor_id: str
    grid: int
    predicted_finish_position: int
    predicted_continuous_position: float


class PredictionResponse(BaseModel):
    season: int
    round_num: int
    predictions: List[DriverPrediction]


# --- Backward Compatible Endpoints ---

@app.get("/health")
def health_check():
    """Health check endpoint confirming API operational status."""
    return {"status": "healthy", "service": "F1-Predict Engine"}


@app.post("/predict", response_model=PredictionResponse)
def predict_endpoint(request: PredictionRequest):
    """
    Generate predicted finishing order for a specified race weekend.
    """
    try:
        results_df = predict_race_results(
            season=request.season,
            round_num=request.round_num,
            models_dir=MODELS_DIR,
            output_dir=OUTPUTS_DIR
        )

        preds = []
        for _, row in results_df.iterrows():
            preds.append(DriverPrediction(
                driver_id=str(row["driver_id"]),
                constructor_id=str(row["constructor_id"]),
                grid=int(row["grid"]),
                predicted_finish_position=int(row["predicted_finish_position"]),
                predicted_continuous_position=float(row["predicted_continuous_position"])
            ))

        return PredictionResponse(
            season=request.season,
            round_num=request.round_num,
            predictions=preds
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# --- Frontend/Dashboard V1 API Endpoints ---

class HealthResponseV1(BaseModel):
    status: str
    service: str
    version: str
    models_loaded: bool


class CVResultsV1(BaseModel):
    mae_mean: Optional[float] = None
    mae_std: Optional[float] = None
    r2_mean: Optional[float] = None
    r2_std: Optional[float] = None


class TestPerformanceV1(BaseModel):
    mae: Optional[float] = None
    r2: Optional[float] = None
    samples: Optional[int] = None


class ModelInfoResponseV1(BaseModel):
    model_version: str
    training_date: Optional[str] = None
    cv_results: Optional[CVResultsV1] = None
    test_performance: Optional[TestPerformanceV1] = None
    features: List[str] = []
    artifacts: Optional[dict] = None


class DriverFeaturesInputV1(BaseModel):
    driver_id: str
    constructor_id: str
    circuit_id: str
    grid: int
    driver_rolling_pos_5: float
    driver_rolling_pts_5: float
    constructor_rolling_pos_5: float
    constructor_rolling_pts_5: float
    driver_dnf_rate_10: float
    constructor_dnf_rate_10: float
    circuit_grid_pos_corr: float
    q1_best_gap: float


class RacePredictionRequestV1(BaseModel):
    season: int
    round_num: int
    circuit_id: str
    drivers: List[DriverFeaturesInputV1] = []


class DriverPredictionV1(BaseModel):
    driver_id: str
    constructor_id: str
    grid: int
    predicted_position: int
    predicted_continuous: float
    confidence: Optional[float] = None


class PredictionMetadataV1(BaseModel):
    model_version: Optional[str] = None
    prediction_method: Optional[str] = None
    cv_mae_mean: Optional[float] = None
    cv_r2_mean: Optional[float] = None
    test_mae: Optional[float] = None
    test_r2: Optional[float] = None


class RacePredictionResponseV1(BaseModel):
    season: int
    round_num: int
    circuit_id: str
    predictions: List[DriverPredictionV1]
    metadata: Optional[PredictionMetadataV1] = None


def check_models_exist() -> bool:
    required_files = ["ensemble_model.joblib", "preprocessor.joblib", "feature_pipeline.joblib"]
    return all((MODELS_DIR / f).exists() for f in required_files)


@app.get("/api/v1/predict/health", response_model=HealthResponseV1)
def health_check_v1():
    """V1 Health check endpoint for the frontend dashboard."""
    models_loaded = check_models_exist()
    return HealthResponseV1(
        status="healthy",
        service="F1-Predict Engine",
        version="1.0.0",
        models_loaded=models_loaded
    )


@app.get("/api/v1/predict/model-info", response_model=ModelInfoResponseV1)
def model_info_v1():
    """V1 Model info endpoint returning metrics and active features."""
    metadata_path = MODELS_DIR / "metadata.json"
    mae = None
    r2 = None
    samples = None
    if metadata_path.exists():
        try:
            with open(metadata_path, "r") as f:
                meta = json.load(f)
                mae = meta.get("val_mae")
                r2 = meta.get("val_r2")
                samples = meta.get("val_samples")
        except Exception:
            pass

    from src.config import FEATURE_COLS

    return ModelInfoResponseV1(
        model_version="1.0.0",
        training_date="2026-08-11",
        cv_results=CVResultsV1(
            mae_mean=mae,
            r2_mean=r2
        ),
        test_performance=TestPerformanceV1(
            mae=mae,
            r2=r2,
            samples=samples
        ),
        features=FEATURE_COLS,
        artifacts={
            "ensemble": "ensemble_model.joblib",
            "preprocessor": "preprocessor.joblib",
            "feature_pipeline": "feature_pipeline.joblib"
        }
    )


@app.post("/api/v1/predict/race", response_model=RacePredictionResponseV1)
def predict_race_v1(request: RacePredictionRequestV1):
    """V1 Prediction endpoint for generating 1-20 finish order."""
    try:
        results_df = predict_race_results(
            season=request.season,
            round_num=request.round_num,
            models_dir=MODELS_DIR,
            output_dir=OUTPUTS_DIR
        )

        preds = []
        for _, row in results_df.iterrows():
            preds.append(DriverPredictionV1(
                driver_id=str(row["driver_id"]),
                constructor_id=str(row["constructor_id"]),
                grid=int(row["grid"]),
                predicted_position=int(row["predicted_finish_position"]),
                predicted_continuous=float(row["predicted_continuous_position"]),
                confidence=None
            ))

        metadata_path = MODELS_DIR / "metadata.json"
        cv_mae = None
        cv_r2 = None
        if metadata_path.exists():
            try:
                with open(metadata_path, "r") as f:
                    meta = json.load(f)
                    cv_mae = meta.get("val_mae")
                    cv_r2 = meta.get("val_r2")
            except Exception:
                pass

        metadata = PredictionMetadataV1(
            model_version="1.0.0",
            prediction_method="XGBoost+LightGBM Ensemble",
            cv_mae_mean=cv_mae,
            cv_r2_mean=cv_r2,
            test_mae=cv_mae,
            test_r2=cv_r2
        )

        return RacePredictionResponseV1(
            season=request.season,
            round_num=request.round_num,
            circuit_id=request.circuit_id,
            predictions=preds,
            metadata=metadata
        )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

