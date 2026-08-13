"""
Qualifying Data Processing & Sandbagging Proxy Module.

Parses qualifying timestrings (e.g. '1:30.556') into total milliseconds,
finds absolute session minimum lap time (T_pole) across Q1, Q2, and Q3,
and calculates the q1_best_gap sandbagging proxy feature.
"""

import re
import numpy as np
import pandas as pd
from typing import Optional, Union


def timestr_to_ms(time_val: Union[str, float, int]) -> float:
    """
    Converts a qualifying timestring (e.g. '1:30.556' or '88.556') to total milliseconds.

    Returns:
        float: Total milliseconds, or np.nan if unparseable/missing.
    """
    if pd.isna(time_val) or not isinstance(time_val, str):
        return np.nan

    time_str = str(time_val).strip()
    if not time_str or time_str.lower() in ["nan", "none", "\\n", "null", ""]:
        return np.nan

    # Format: MM:SS.sss or SS.sss
    try:
        if ":" in time_str:
            parts = time_str.split(":")
            minutes = float(parts[0])
            seconds = float(parts[1])
        else:
            minutes = 0.0
            seconds = float(time_str)

        total_ms = (minutes * 60.0 * 1000.0) + (seconds * 1000.0)
        return total_ms if total_ms > 0 else np.nan
    except (ValueError, IndexError):
        return np.nan


def compute_qualifying_features(qual_df: pd.DataFrame) -> pd.DataFrame:
    """
    Processes qualifying DataFrame to calculate time in ms and q1_best_gap.

    Formula:
        T_pole = min(q1_ms, q2_ms, q3_ms) across all drivers in a race session
        q1_best_gap = driver_q1_ms - T_pole
    """
    df = qual_df.copy()

    # Convert timestrings to milliseconds
    df["q1_ms"] = df["q1_time"].apply(timestr_to_ms) if "q1_time" in df.columns else np.nan
    df["q2_ms"] = df["q2_time"].apply(timestr_to_ms) if "q2_time" in df.columns else np.nan
    df["q3_ms"] = df["q3_time"].apply(timestr_to_ms) if "q3_time" in df.columns else np.nan

    # Calculate absolute session best (T_pole) per race (grouped by season and round/race_name)
    group_cols = ["season", "round"] if "round" in df.columns else ["season", "race_name"]

    # Calculate row-level min time across Q1, Q2, Q3 for each driver
    df["driver_min_ms"] = df[["q1_ms", "q2_ms", "q3_ms"]].min(axis=1)

    # Session pole time: minimum across all drivers in that race
    session_pole = df.groupby(group_cols)["driver_min_ms"].transform("min")

    # q1_best_gap = (q1_ms - session_pole) / 1000  -> convert to seconds
    df["q1_best_gap"] = (df["q1_ms"] - session_pole) / 1000.0

    return df
