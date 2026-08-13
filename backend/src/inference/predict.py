"""
Pre-Race Inference Engine & State Reconstruction.

Loads joblib model artifacts, reconstructs historical state up to Round N-1,
fetches Round N grid positions, runs feature pipeline, predicts outcome,
and converts continuous ensemble predictions into strict 1-20 integer predicted finishing order.
"""

from pathlib import Path
from typing import Optional, Dict, List
import joblib
import numpy as np
import pandas as pd

from src.config import MODELS_DIR, OUTPUTS_DIR, FEATURE_COLS
from src.ingestion.loader import load_raw_data
from src.features.pipeline import FeaturePipeline


def predict_race_results(
    season: int,
    round_num: int,
    models_dir: Path = MODELS_DIR,
    output_dir: Path = OUTPUTS_DIR,
    custom_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    """
    Predicts finishing order for specified race weekend.

    Args:
        season (int): Target race season (e.g. 2024).
        round_num (int): Target race round number (e.g. 1).
        models_dir (Path): Directory containing model joblib artifacts.
        output_dir (Path): Directory to save predicted CSV results.
        custom_df (Optional[pd.DataFrame]): Optional dataframe for testing.

    Returns:
        pd.DataFrame: Dataframe with drivers, starting grid, continuous prediction, and strict 1-20 predicted rank.
    """
    # Load serialized artifacts
    ensemble_model = joblib.load(models_dir / "ensemble_model.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")
    feature_pipeline = joblib.load(models_dir / "feature_pipeline.joblib")

    # Load master raw dataset up to requested race
    if custom_df is None:
        df_raw = load_raw_data()
    else:
        df_raw = custom_df.copy()

    # Filter data up to target season & round
    target_race_mask = (df_raw["season"] == season) & (df_raw["round"] == round_num)
    history_mask = (df_raw["season"] < season) | ((df_raw["season"] == season) & (df_raw["round"] <= round_num))

    history_df = df_raw[history_mask].copy()

    if target_race_mask.sum() == 0:
        raise ValueError(f"No race data found for Season {season}, Round {round_num}")

    # Run feature engineering pipeline on historical state
    df_featured = feature_pipeline.fit_transform(history_df)

    # Extract target race rows
    target_df = df_featured[(df_featured["season"] == season) & (df_featured["round"] == round_num)].copy()

    # Prepare feature matrix
    X_target = target_df[FEATURE_COLS]
    X_trans = preprocessor.transform(X_target)

    # Ensemble continuous predictions
    raw_predictions = ensemble_model.predict(X_trans)
    target_df["predicted_continuous_position"] = raw_predictions

    # Sort fractional predictions to produce strict 1-20 integer predicted finishing position
    target_df = target_df.sort_values("predicted_continuous_position", ascending=True).reset_index(drop=True)
    target_df["predicted_finish_position"] = range(1, len(target_df) + 1)

    # Select user-friendly presentation columns
    output_cols = [
        "season", "round", "race_name", "driver_id", "constructor_id",
        "grid", "predicted_finish_position", "predicted_continuous_position"
    ]
    if "position" in target_df.columns:
        output_cols.append("position")

    result_df = target_df[[c for c in output_cols if c in target_df.columns]].copy()

    # Save to submission CSV
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "submission_xgboost_final.csv"
    result_df.to_csv(csv_path, index=False)

    print(f"Predictions generated for Season {season} Round {round_num}:")
    print(result_df.head(10).to_string(index=False))
    print(f"Saved predicted grid to {csv_path}")

    return result_df
