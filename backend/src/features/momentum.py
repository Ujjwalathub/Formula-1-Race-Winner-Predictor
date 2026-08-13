"""
Driver and Constructor Momentum Feature Module.

Calculates rolling window metrics (averages of position and points) over the previous 5 rounds
for drivers and constructors, strictly shifted by 1 to prevent data leakage.
"""

import pandas as pd


def compute_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Computes 5-race rolling momentum for drivers and constructors.

    Assumes `df` is strictly sorted chronologically by season, round, and position.

    Features generated:
    - driver_rolling_pos_5: Rolling mean of driver finishing position (shift 1, window 5)
    - driver_rolling_pts_5: Rolling mean of driver points scored (shift 1, window 5)
    - constructor_rolling_pos_5: Rolling mean of constructor finishing position (shift 1, window 5)
    - constructor_rolling_pts_5: Rolling mean of constructor points scored (shift 1, window 5)
    """
    df = df.copy()

    # Ensure points is numeric
    df["points"] = pd.to_numeric(df.get("points", 0), errors="coerce").fillna(0)

    # Driver Momentum
    df["driver_rolling_pos_5"] = (
        df.groupby("driver_id")["position"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    )
    df["driver_rolling_pts_5"] = (
        df.groupby("driver_id")["points"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    )

    # Constructor Momentum
    df["constructor_rolling_pos_5"] = (
        df.groupby("constructor_id")["position"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    )
    df["constructor_rolling_pts_5"] = (
        df.groupby("constructor_id")["points"]
        .transform(lambda x: x.shift(1).rolling(5, min_periods=1).mean())
    )

    # Fill initial NaN values (first race of career/history) with realistic defaults
    df["driver_rolling_pos_5"] = df["driver_rolling_pos_5"].fillna(12.0)
    df["driver_rolling_pts_5"] = df["driver_rolling_pts_5"].fillna(0.0)
    df["constructor_rolling_pos_5"] = df["constructor_rolling_pos_5"].fillna(12.0)
    df["constructor_rolling_pts_5"] = df["constructor_rolling_pts_5"].fillna(0.0)

    return df
