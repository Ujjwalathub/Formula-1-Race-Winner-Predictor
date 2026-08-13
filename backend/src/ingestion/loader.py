"""
Data Loader Module for F1-Predict.

Reads raw historical F1 CSV datasets, performs schema validation,
and merges them into a clean relational DataFrame mirroring 3rd Normal Form (3NF).
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from src.config import (
    RESULTS_CSV,
    RACES_CSV,
    CIRCUITS_CSV,
    DRIVERS_CSV,
    CONSTRUCTORS_CSV,
    QUALIFYING_CSV,
)
from src.ingestion.schema import validate_raw_inputs


from src.features.qualifying import compute_qualifying_features


def load_raw_data(data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Loads raw CSV files, executes validation assertions, and merges race details onto results.

    Returns:
        pd.DataFrame: Merged relational DataFrame sorted by season, round, position.
    """
    res_path = data_dir / "results.csv" if data_dir else RESULTS_CSV
    races_path = data_dir / "races.csv" if data_dir else RACES_CSV
    circuits_path = data_dir / "circuits.csv" if data_dir else CIRCUITS_CSV
    drivers_path = data_dir / "drivers.csv" if data_dir else DRIVERS_CSV
    constructors_path = data_dir / "constructors.csv" if data_dir else CONSTRUCTORS_CSV
    qualifying_path = data_dir / "f1_qualifying_2000_2026.csv" if data_dir else QUALIFYING_CSV

    # Read CSVs
    results_df = pd.read_csv(res_path)
    races_df = pd.read_csv(races_path)
    drivers_df = pd.read_csv(drivers_path)
    constructors_df = pd.read_csv(constructors_path)
    circuits_df = pd.read_csv(circuits_path)

    # Validate raw schema integrity
    validate_raw_inputs(results_df, races_df, drivers_df, constructors_df, circuits_df)

    # Ensure numeric clean-up for target and grid
    results_df["position"] = pd.to_numeric(results_df["position"], errors="coerce")
    results_df["grid"] = pd.to_numeric(results_df["grid"], errors="coerce")

    # Merge race context (circuit_id, date, race_name) onto results
    merged_df = results_df.merge(
        races_df[["season", "round", "circuit_id", "date", "race_name"]],
        on=["season", "round"],
        how="left",
        suffixes=("", "_race")
    )

    # Merge driver DOB for exact age calculation
    merged_df = merged_df.merge(
        drivers_df[["driver_id", "dob"]],
        on="driver_id",
        how="left",
        suffixes=("", "_driver")
    )

    # Convert dates to datetime and compute driver age
    merged_df["date"] = pd.to_datetime(merged_df["date"], errors="coerce")
    merged_df["dob"] = pd.to_datetime(merged_df["dob"], errors="coerce")
    if "driver_dob" in merged_df.columns:
        merged_df["driver_dob"] = pd.to_datetime(merged_df["driver_dob"], errors="coerce")
        merged_df["dob"] = merged_df["dob"].fillna(merged_df["driver_dob"])

    merged_df["driver_age_days"] = (merged_df["date"] - merged_df["dob"]).dt.days
    merged_df["driver_age_years"] = merged_df["driver_age_days"] / 365.25

    # Handle DNFs and missing target positions
    merged_df = merged_df.dropna(subset=["position"])

    # Convert pit lane starts (grid == 0) to last grid spot for each race
    max_grid_per_race = merged_df.groupby(["season", "round"])["grid"].transform("max")
    merged_df["grid"] = np.where(merged_df["grid"] == 0, max_grid_per_race + 1, merged_df["grid"])
    merged_df["grid"] = np.where(merged_df["grid"].isna(), max_grid_per_race + 1, merged_df["grid"])

    # Categorize status labels into high-level reliability groups
    def categorize_status(status_string):
        status_string = str(status_string).lower()
        if "finished" in status_string or "lap" in status_string:
            return "Finished"
        if "collision" in status_string or "accident" in status_string or "spun" in status_string:
            return "Crash"
        return "Mechanical"

    merged_df["status_category"] = merged_df["status"].apply(categorize_status)

    # Sort chronologically to preserve strict time ordering for feature engineering
    merged_df = merged_df.sort_values(by=["season", "round", "position"]).reset_index(drop=True)

    # Drop text-heavy or redundant columns
    columns_to_drop = [
        "time_text",
        "position_text",
        "fastest_lap",
        "driver_code",
        "driver_dob",
    ]
    merged_df = merged_df.drop(columns=[col for col in columns_to_drop if col in merged_df.columns])

    # Ingest and process qualifying dataset (Dataset A) if present
    if qualifying_path.exists():
        try:
            qual_df = pd.read_csv(qualifying_path)
            qual_processed = compute_qualifying_features(qual_df)

            # Standardize string join key
            merged_df["race_name_clean"] = merged_df["race_name"].astype(str).str.lower().str.strip()
            qual_processed["race_name_clean"] = qual_processed["race_name"].astype(str).str.lower().str.strip()

            qual_cols = ["season", "round", "driver_id", "q1_best_gap"]
            if "qualifying_position" in qual_processed.columns:
                qual_cols.append("qualifying_position")

            merged_df = merged_df.merge(
                qual_processed[qual_cols],
                on=["season", "round", "driver_id"],
                how="left"
            )
        except Exception as e:
            print(f"Warning: Failed to process qualifying data: {e}")
            if "q1_best_gap" not in merged_df.columns:
                merged_df["q1_best_gap"] = pd.NA

    if "q1_best_gap" not in merged_df.columns:
        merged_df["q1_best_gap"] = pd.NA

    # Fill grid if missing with default 20
    merged_df["grid"] = pd.to_numeric(merged_df["grid"], errors="coerce").fillna(20).astype(int)

    return merged_df
