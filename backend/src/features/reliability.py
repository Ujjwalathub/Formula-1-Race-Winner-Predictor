"""
Reliability Engine Module.

Calculates mechanical breakdown DNF rates over a 10-race rolling window
for drivers and constructors, mapping status flags to boolean failure metrics.
"""

import pandas as pd
from typing import List
from src.config import MECHANICAL_FAILURE_STATUSES


def is_mechanical_failure(status: str, failure_statuses: List[str] = MECHANICAL_FAILURE_STATUSES) -> float:
    """Check if the result status string indicates a mechanical failure/DNF."""
    if not isinstance(status, str):
        return 0.0
    status_lower = status.lower()
    for kw in failure_statuses:
        if kw.lower() in status_lower:
            return 1.0
    return 0.0


def compute_reliability_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Calculates 10-race mechanical failure DNF rates for drivers and constructors.

    Features generated:
    - driver_dnf_rate_10: Rolling 10-race DNF failure rate per driver (shift 1, window 10)
    - constructor_dnf_rate_10: Rolling 10-race DNF failure rate per constructor (shift 1, window 10)
    """
    df = df.copy()

    # Create boolean mechanical failure indicator
    df["is_mechanical_dnf"] = df["status"].apply(is_mechanical_failure)

    # Driver 10-race DNF rate
    df["driver_dnf_rate_10"] = (
        df.groupby("driver_id")["is_mechanical_dnf"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    )

    # Constructor 10-race DNF rate
    df["constructor_dnf_rate_10"] = (
        df.groupby("constructor_id")["is_mechanical_dnf"]
        .transform(lambda x: x.shift(1).rolling(10, min_periods=1).mean())
    )

    # Fill NaNs for early races with 0.1 baseline DNF rate
    df["driver_dnf_rate_10"] = df["driver_dnf_rate_10"].fillna(0.10)
    df["constructor_dnf_rate_10"] = df["constructor_dnf_rate_10"].fillna(0.10)

    return df
