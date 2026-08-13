"""
Unit tests for Data Ingestion & Storage Layer.
"""

import pytest
import pandas as pd
from src.ingestion.loader import load_raw_data
from src.ingestion.schema import validate_dataframe_schema


def test_raw_data_loader():
    df = load_raw_data()
    assert isinstance(df, pd.DataFrame)
    assert len(df) > 1000
    assert "season" in df.columns
    assert "round" in df.columns
    assert "driver_id" in df.columns
    assert "constructor_id" in df.columns
    assert "grid" in df.columns


def test_schema_validation_success():
    sample_df = pd.DataFrame({
        "season": [2024],
        "round": [1],
        "driver_id": ["verstappen"],
        "constructor_id": ["red_bull"],
        "grid": [1],
    })
    validate_dataframe_schema(sample_df, ["season", "round", "driver_id", "constructor_id", "grid"])


def test_schema_validation_failure():
    sample_df = pd.DataFrame({
        "season": [2024],
        "round": [1],
        "driver_id": [None],  # Null driver_id
    })
    with pytest.raises(ValueError):
        validate_dataframe_schema(sample_df, ["season", "round", "driver_id"])


def test_raw_data_loader_preprocessing(tmp_path):
    data_dir = tmp_path

    pd.DataFrame({
        "season": [2024, 2024],
        "round": [1, 1],
        "driver_id": ["driver_a", "driver_b"],
        "constructor_id": ["team_x", "team_y"],
        "grid": [0, 2],
        "position": [1, 2],
        "status": ["Engine", "Finished"],
        "driver_dob": ["1990-01-01", "1992-01-01"],
        "race_name": ["Grand Prix", "Grand Prix"],
        "date": ["2024-03-01", "2024-03-01"],
    }).to_csv(data_dir / "results.csv", index=False)

    pd.DataFrame({
        "season": [2024],
        "round": [1],
        "race_name": ["Grand Prix"],
        "date": ["2024-03-01"],
        "circuit_id": ["circuit_x"],
    }).to_csv(data_dir / "races.csv", index=False)

    pd.DataFrame({
        "driver_id": ["driver_a", "driver_b"],
        "dob": ["1990-01-01", "1992-01-01"],
    }).to_csv(data_dir / "drivers.csv", index=False)

    pd.DataFrame({
        "constructor_id": ["team_x", "team_y"]
    }).to_csv(data_dir / "constructors.csv", index=False)

    pd.DataFrame({
        "circuit_id": ["circuit_x"]
    }).to_csv(data_dir / "circuits.csv", index=False)

    df = load_raw_data(data_dir)

    assert df["position"].notna().all()
    assert df["grid"].tolist() == [3, 2]
    assert df["status_category"].tolist() == ["Mechanical", "Finished"]
    assert df["date"].dtype == "datetime64[ns]"
    assert df["dob"].dtype == "datetime64[ns]"
    assert "driver_age_years" in df.columns
    assert "time_text" not in df.columns
    assert "position_text" not in df.columns
    assert "fastest_lap" not in df.columns
    assert "driver_code" not in df.columns
    assert "driver_dob" not in df.columns
