"""
Model Training & Artifact Registry Orchestrator.

Handles data loading, chronological feature engineering, time-series splitting,
preprocessor fitting, ensemble model training with era weighting, evaluation, and artifact serialization.
"""

import json
from pathlib import Path
from typing import Dict, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score

from src.config import (
    MODELS_DIR,
    FEATURE_COLS,
    TARGET_COL,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    TRAIN_VAL_CUTOFF_YEAR
)
from src.ingestion.loader import load_raw_data
from src.features.pipeline import FeaturePipeline
from src.features.encoders import build_preprocessor
from src.models.validation import create_chronological_split, generate_era_weights
from src.models.ensemble import F1EnsembleRegressor


def train_and_register_pipeline(
    data_dir: Path = None,
    models_dir: Path = MODELS_DIR,
    cutoff_year: int = TRAIN_VAL_CUTOFF_YEAR
) -> Tuple[F1EnsembleRegressor, Dict[str, float]]:
    """
    Executes end-to-end training pipeline and serializes joblib artifacts.

    Returns:
        Tuple[F1EnsembleRegressor, Dict[str, float]]: Trained ensemble model and evaluation metrics.
    """
    print("Layer 1: Ingesting raw F1 dataset...")
    df_raw = load_raw_data(data_dir=data_dir)

    print("Layer 2: Running Chronological Feature Engineering Pipeline...")
    feature_pipeline = FeaturePipeline()
    df_featured = feature_pipeline.fit_transform(df_raw)

    print(f"Layer 3: Splitting data chronologically (Cutoff Year: {cutoff_year})...")
    train_df, val_df = create_chronological_split(df_featured, cutoff_year=cutoff_year)

    X_train_raw = train_df[FEATURE_COLS]
    y_train = train_df[TARGET_COL].values
    train_seasons = train_df["season"]
    sample_weights = generate_era_weights(train_seasons)

    X_val_raw = val_df[FEATURE_COLS]
    y_val = val_df[TARGET_COL].values

    print("Building and fitting ColumnTransformer Preprocessor...")
    preprocessor = build_preprocessor(CATEGORICAL_FEATURES, NUMERICAL_FEATURES)
    X_train_trans = preprocessor.fit_transform(X_train_raw)
    X_val_trans = preprocessor.transform(X_val_raw)

    print("Training XGBoost & LightGBM Ensemble Engine with Era Weighting...")
    ensemble = F1EnsembleRegressor()
    ensemble.fit(X_train_trans, y_train, sample_weight=sample_weights)

    print("Evaluating model performance on Validation split...")
    val_preds = ensemble.predict(X_val_trans)
    val_mae = mean_absolute_error(y_val, val_preds)
    val_r2 = r2_score(y_val, val_preds)

    print(f"--> Validation Results (2023-Present): MAE = {val_mae:.4f} | R2 = {val_r2:.4f}")

    # Serialize artifacts
    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(ensemble, models_dir / "ensemble_model.joblib")
    joblib.dump(preprocessor, models_dir / "preprocessor.joblib")
    joblib.dump(feature_pipeline, models_dir / "feature_pipeline.joblib")

    metrics = {
        "val_mae": float(val_mae),
        "val_r2": float(val_r2),
        "train_samples": len(train_df),
        "val_samples": len(val_df),
    }

    with open(models_dir / "metadata.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"Artifacts successfully serialized to {models_dir}")
    return ensemble, metrics


if __name__ == "__main__":
    train_and_register_pipeline()
