"""
Data Validation and Schema Checks for F1-Predict.

Uses Pydantic and Pandas assertions to enforce schema integrity and catch
missing critical identifiers prior to feature engineering.
"""

import pandas as pd
from pydantic import BaseModel, Field
from typing import Optional, List


class ResultRecord(BaseModel):
    season: int = Field(ge=1950, le=2030)
    round: int = Field(ge=1, le=30)
    driver_id: str
    constructor_id: str
    grid: int = Field(ge=0, le=30)
    position: Optional[float] = None
    status: str


class RaceRecord(BaseModel):
    season: int = Field(ge=1950, le=2030)
    round: int = Field(ge=1, le=30)
    race_name: str
    circuit_id: str
    date: str


def validate_dataframe_schema(df: pd.DataFrame, required_columns: List[str], df_name: str = "DataFrame") -> None:
    """
    Assert that all required columns are present and critical foreign keys contain no NaN values.
    """
    missing_cols = [col for col in required_columns if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Schema Validation Error in {df_name}: Missing required columns {missing_cols}")

    # Check critical foreign key columns for NaNs
    critical_id_cols = [col for col in ["season", "round", "driver_id", "constructor_id", "circuit_id"] if col in required_columns]
    for col in critical_id_cols:
        null_count = df[col].isnull().sum()
        if null_count > 0:
            raise ValueError(f"Schema Validation Error in {df_name}: Column '{col}' has {null_count} null values.")


def validate_raw_inputs(
    results_df: pd.DataFrame,
    races_df: pd.DataFrame,
    drivers_df: pd.DataFrame,
    constructors_df: pd.DataFrame,
    circuits_df: pd.DataFrame
) -> None:
    """Run comprehensive integrity checks across raw relational tables."""
    validate_dataframe_schema(results_df, ["season", "round", "driver_id", "constructor_id", "grid", "status"], "results.csv")
    validate_dataframe_schema(races_df, ["season", "round", "circuit_id", "date"], "races.csv")
    validate_dataframe_schema(drivers_df, ["driver_id"], "drivers.csv")
    validate_dataframe_schema(constructors_df, ["constructor_id"], "constructors.csv")
    validate_dataframe_schema(circuits_df, ["circuit_id"], "circuits.csv")
