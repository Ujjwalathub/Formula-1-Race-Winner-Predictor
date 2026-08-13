"""
Prediction API Endpoints.

Handles race prediction requests with full validation and error handling.
"""

from fastapi import APIRouter, HTTPException, status, Depends
from typing import List

from app.schemas.f1_schema import (
    RacePredictionRequest,
    RacePredictionResponse,
    DriverPrediction,
    HealthResponse,
    ModelInfoResponse
)
from app.services.model_runner import get_model_service, ModelService
from app.core.config import settings


router = APIRouter(
    prefix="/predict",
    tags=["predictions"],
    responses={
        404: {"description": "Not found"},
        503: {"description": "Service unavailable - models not loaded"}
    }
)


@router.get("/health", response_model=HealthResponse, status_code=status.HTTP_200_OK)
async def health_check(
    model_service: ModelService = Depends(get_model_service)
) -> HealthResponse:
    """
    Health check endpoint.
    
    Verifies that the API is running and models are loaded.
    """
    return HealthResponse(
        status="healthy" if model_service.is_loaded() else "unhealthy",
        service=settings.APP_NAME,
        version=settings.APP_VERSION,
        models_loaded=model_service.is_loaded()
    )


@router.get("/model-info", response_model=ModelInfoResponse, status_code=status.HTTP_200_OK)
async def get_model_info(
    model_service: ModelService = Depends(get_model_service)
) -> ModelInfoResponse:
    """
    Get model metadata and performance metrics.
    
    Returns information about the trained model, including:
    - Training and validation performance
    - Cross-validation results
    - Feature configuration
    - Model artifacts
    """
    if not model_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded"
        )
    
    info = model_service.get_model_info()
    metadata = info.get("metadata", {})
    
    # Extract CV results if available
    cv_results = None
    if "cross_validation" in metadata:
        cv = metadata["cross_validation"]
        cv_results = {
            "mae_mean": cv.get("mae_mean"),
            "mae_std": cv.get("mae_std"),
            "r2_mean": cv.get("r2_mean"),
            "r2_std": cv.get("r2_std")
        }
    
    # Extract test performance
    test_performance = None
    if any(k in metadata for k in ["val_mae", "val_r2"]):
        test_performance = {
            "mae": metadata.get("val_mae"),
            "r2": metadata.get("val_r2"),
            "samples": metadata.get("val_samples")
        }
    
    return ModelInfoResponse(
        model_version=settings.APP_VERSION,
        training_date=metadata.get("timestamp"),
        cv_results=cv_results,
        test_performance=test_performance,
        features=info.get("categorical_features", []) + info.get("numerical_features", []),
        artifacts=info.get("artifacts")
    )


@router.post("/race", response_model=RacePredictionResponse, status_code=status.HTTP_200_OK)
async def predict_race(
    request: RacePredictionRequest,
    model_service: ModelService = Depends(get_model_service)
) -> RacePredictionResponse:
    """
    Predict finishing positions for a full F1 race grid.
    
    ## Request Body
    Must contain:
    - season: F1 season year (1950+)
    - round_num: Grand Prix round number (1-30)
    - circuit_id: Circuit identifier
    - drivers: List of exactly 20 drivers with complete feature vectors
    
    ## Response
    Returns predicted finishing positions (1-20) for all drivers,
    sorted by predicted position.
    
    ## Error Handling
    - 400: Invalid request data (missing features, wrong driver count, etc.)
    - 422: Validation error (invalid field values)
    - 503: Models not loaded
    - 500: Internal prediction error
    
    ## Example
    ```json
    {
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
        // ... 19 more drivers
      ]
    }
    ```
    """
    # Check if models are loaded
    if not model_service.is_loaded():
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Models not loaded. Please wait for startup to complete."
        )
    
    try:
        # Convert Pydantic models to dict format
        drivers_data = [driver.model_dump() for driver in request.drivers]
        
        # Run prediction
        results_df = model_service.predict_race(
            drivers_data=drivers_data,
            season=request.season,
            round_num=request.round_num,
            circuit_id=request.circuit_id
        )
        
        # Format response
        predictions: List[DriverPrediction] = []
        for _, row in results_df.iterrows():
            predictions.append(DriverPrediction(
                driver_id=row["driver_id"],
                constructor_id=row["constructor_id"],
                grid=int(row["grid"]),
                predicted_position=int(row["predicted_position"]),
                predicted_continuous=float(row["predicted_continuous"]),
                confidence=None  # Optional: can add confidence intervals later
            ))
        
        # Get model metadata
        model_info = model_service.get_model_info()
        metadata = model_info.get("metadata", {})
        
        response_metadata = {
            "model_version": settings.APP_VERSION,
            "prediction_method": "XGBoost + LightGBM Ensemble",
            "cv_mae_mean": metadata.get("cross_validation", {}).get("mae_mean"),
            "cv_r2_mean": metadata.get("cross_validation", {}).get("r2_mean"),
            "test_mae": metadata.get("val_mae"),
            "test_r2": metadata.get("val_r2")
        }
        
        return RacePredictionResponse(
            season=request.season,
            round_num=request.round_num,
            circuit_id=request.circuit_id,
            predictions=predictions,
            metadata=response_metadata
        )
        
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid input data: {str(e)}"
        )
    except Exception as e:
        # Log the error in production
        print(f"Prediction error: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction failed: {str(e)}"
        )


@router.post(
    "/race/simple",
    response_model=RacePredictionResponse,
    status_code=status.HTTP_200_OK,
    summary="Simple prediction endpoint (compatibility)"
)
async def predict_race_simple(
    season: int,
    round_num: int,
    model_service: ModelService = Depends(get_model_service)
) -> RacePredictionResponse:
    """
    Simplified prediction endpoint for backward compatibility.
    
    ⚠️ This endpoint attempts to reconstruct the race state from historical data.
    For production use, prefer the /predict/race endpoint with explicit features.
    
    Args:
        season: F1 season year
        round_num: Grand Prix round number
    
    Returns:
        Predicted race results
    """
    # This would require integration with the existing predict.py logic
    # For now, raise a not implemented error
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail=(
            "Simple prediction endpoint not yet implemented. "
            "Please use /predict/race with explicit driver features."
        )
    )
