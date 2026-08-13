"""
Core Configuration for F1-Predict FastAPI Application.

Manages environment variables, file paths, and application settings.
"""

import os
from pathlib import Path
from typing import Optional
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings with environment variable support."""
    
    # Application Info
    APP_NAME: str = "F1-Predict API"
    APP_VERSION: str = "1.0.0"
    APP_DESCRIPTION: str = "Inference engine for F1 race predictions using ensemble ML"
    
    # API Configuration
    API_V1_PREFIX: str = "/api/v1"
    DEBUG: bool = False
    HOST: str = "0.0.0.0"
    PORT: int = 8000
    
    # CORS Settings
    CORS_ORIGINS: list = [
        "http://localhost:3000",  # Vite dev server default
        "http://localhost:5173",  # Vite alternative port
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "http://localhost:4173",  # Vite preview
        "http://localhost:8000",  # FastAPI docs / local
        "http://127.0.0.1:8000",
        "http://0.0.0.0:8000",
    ]
    CORS_ORIGIN_REGEX: str = r"https?://(localhost|127\.0\.0\.1|0\.0\.0\.0)(:\d+)?"
    CORS_ALLOW_CREDENTIALS: bool = True
    CORS_ALLOW_METHODS: list = ["GET", "POST", "PUT", "DELETE", "OPTIONS"]
    CORS_ALLOW_HEADERS: list = ["Content-Type", "Authorization", "Accept", "Origin", "X-Requested-With"]
    
    # File Paths
    BACKEND_DIR: Path = Path(__file__).resolve().parents[2]
    PROJECT_ROOT: Path = BACKEND_DIR.parent if (BACKEND_DIR.parent / "Data").exists() else BACKEND_DIR
    
    MODELS_DIR: Path = (
        BACKEND_DIR / "models"
        if (BACKEND_DIR / "models" / "ensemble_model.joblib").exists()
        else (PROJECT_ROOT / "models")
    )
    DATA_DIR: Path = PROJECT_ROOT / "Data" if (PROJECT_ROOT / "Data").exists() else BACKEND_DIR / "Data"
    OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs" if (PROJECT_ROOT / "outputs").exists() else BACKEND_DIR / "outputs"
    
    # Model Artifacts
    ENSEMBLE_MODEL_PATH: Path = MODELS_DIR / "ensemble_model.joblib"
    PREPROCESSOR_PATH: Path = MODELS_DIR / "preprocessor.joblib"
    FEATURE_PIPELINE_PATH: Path = MODELS_DIR / "feature_pipeline.joblib"
    METADATA_PATH: Path = MODELS_DIR / "metadata.json"
    
    # Feature Configuration
    CATEGORICAL_FEATURES: list = ["driver_id", "constructor_id", "circuit_id"]
    NUMERICAL_FEATURES: list = [
        "grid",
        "driver_rolling_pos_5",
        "driver_rolling_pts_5",
        "constructor_rolling_pos_5",
        "constructor_rolling_pts_5",
        "driver_dnf_rate_10",
        "constructor_dnf_rate_10",
        "circuit_grid_pos_corr",
        "q1_best_gap",
    ]
    
    # Prediction Settings
    GRID_SIZE: int = 20  # Standard F1 grid size
    TIE_BREAKING_WEIGHT: float = 0.05  # Grid position bias for tie-breaking
    
    class Config:
        env_file = ".env"
        case_sensitive = True


# Global settings instance
settings = Settings()


def validate_model_artifacts() -> dict:
    """
    Validate that all required model artifacts exist.
    
    Returns:
        Dictionary with validation results
        
    Raises:
        FileNotFoundError: If critical artifacts are missing
    """
    artifacts = {
        "ensemble_model": settings.ENSEMBLE_MODEL_PATH,
        "preprocessor": settings.PREPROCESSOR_PATH,
        "feature_pipeline": settings.FEATURE_PIPELINE_PATH,
        "metadata": settings.METADATA_PATH
    }
    
    missing = []
    for name, path in artifacts.items():
        if not path.exists():
            missing.append(f"{name} ({path})")
    
    if missing:
        raise FileNotFoundError(
            f"Missing required model artifacts:\n" + "\n".join(f"  - {m}" for m in missing) +
            f"\n\nPlease run 'python train.py' to generate model artifacts."
        )
    
    return {
        "status": "valid",
        "artifacts": {name: str(path) for name, path in artifacts.items()}
    }
