"""
Unit tests for Feature Engineering Pipeline & Leakage Prevention.
"""

import pytest
import pandas as pd
import numpy as np
from src.features.pipeline import FeaturePipeline
from src.features.reliability import is_mechanical_failure
from src.features.qualifying import timestr_to_ms, compute_qualifying_features


def test_is_mechanical_failure():
    assert is_mechanical_failure("Engine failure") == 1.0
    assert is_mechanical_failure("Gearbox issue") == 1.0
    assert is_mechanical_failure("Finished") == 0.0
    assert is_mechanical_failure("+1 Lap") == 0.0


def test_chronological_feature_pipeline():
    sample_data = pd.DataFrame({
        "season": [2024, 2024, 2024, 2024, 2024, 2024],
        "round": [1, 1, 2, 2, 3, 3],
        "driver_id": ["hamilton", "verstappen", "hamilton", "verstappen", "hamilton", "verstappen"],
        "constructor_id": ["ferrari", "red_bull", "ferrari", "red_bull", "ferrari", "red_bull"],
        "circuit_id": ["bahrain", "bahrain", "jeddah", "jeddah", "melbourne", "melbourne"],
        "grid": [2, 1, 3, 1, 2, 1],
        "position": [2, 1, 4, 1, 1, 2],
        "points": [18, 25, 12, 25, 25, 18],
        "status": ["Finished", "Finished", "Finished", "Finished", "Finished", "Engine"]
    })

    pipeline = FeaturePipeline()
    featured_df = pipeline.fit_transform(sample_data)

    assert "driver_rolling_pos_5" in featured_df.columns
    assert "driver_rolling_pts_5" in featured_df.columns
    assert "driver_dnf_rate_10" in featured_df.columns
    assert "circuit_grid_pos_corr" in featured_df.columns

    # Verify shift(1) leakage prevention: Round 1 driver_rolling_pos_5 should be default (12.0)
    round1_hamilton = featured_df[(featured_df["round"] == 1) & (featured_df["driver_id"] == "hamilton")]
    assert round1_hamilton["driver_rolling_pos_5"].values[0] == 12.0


def test_qualifying_sandbagging_proxy():
    # Test time string parsing
    assert timestr_to_ms("1:30.556") == 90556.0
    assert timestr_to_ms("1:24.714") == 84714.0
    assert np.isnan(timestr_to_ms(""))
    assert np.isnan(timestr_to_ms(np.nan))

    # Test q1_best_gap calculation
    qual_df = pd.DataFrame({
        "season": [2024, 2024],
        "round": [1, 1],
        "race_name": ["Bahrain Grand Prix", "Bahrain Grand Prix"],
        "driver_id": ["verstappen", "hamilton"],
        "q1_time": ["1:31.200", "1:31.900"],
        "q2_time": ["1:30.500", "1:31.000"],
        "q3_time": ["1:29.800", "1:30.400"],
    })

    processed = compute_qualifying_features(qual_df)
    assert "q1_best_gap" in processed.columns

    # T_pole is min of all times = 1:29.800 = 89800 ms
    # verstappen q1_ms = 1:31.200 = 91200 ms -> gap = 91200 - 89800 = 1400.0 ms
    # hamilton q1_ms = 1:31.900 = 91900 ms -> gap = 91900 - 89800 = 2100.0 ms
    ver_gap = processed[processed["driver_id"] == "verstappen"]["q1_best_gap"].values[0]
    ham_gap = processed[processed["driver_id"] == "hamilton"]["q1_best_gap"].values[0]

    assert ver_gap == 1400.0
    assert ham_gap == 2100.0
