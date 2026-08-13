"""
Circuit Volatility Mapper Module.

Calculates the historical Pearson correlation between starting grid position and final finishing position
per circuit_id to capture circuit predictability and overtaking difficulty.
"""

import pandas as pd
from typing import Dict


def compute_circuit_volatility(df: pd.DataFrame) -> Dict[str, float]:
    """
    Computes a mapping dictionary of circuit_id -> Pearson correlation(grid, position).

    Higher correlation implies grid position strongly predicts finish position (low overtaking, high predictability e.g., Monaco).
    Lower correlation implies high volatility/overtaking (e.g., Spa, Monza).
    """
    valid_df = df.dropna(subset=["grid", "position"]).copy()
    valid_df["grid"] = pd.to_numeric(valid_df["grid"], errors="coerce")
    valid_df["position"] = pd.to_numeric(valid_df["position"], errors="coerce")

    volatility_map: Dict[str, float] = {}

    for circuit_id, group in valid_df.groupby("circuit_id"):
        if len(group) >= 10:
            corr = group["grid"].corr(group["position"])
            volatility_map[circuit_id] = corr if not pd.isna(corr) else 0.50
        else:
            volatility_map[circuit_id] = 0.50

    return volatility_map


def apply_circuit_volatility(df: pd.DataFrame, volatility_map: Dict[str, float] = None) -> pd.DataFrame:
    """
    Applies the circuit volatility mapping to add the `circuit_grid_pos_corr` column.
    """
    df = df.copy()
    if volatility_map is None:
        volatility_map = compute_circuit_volatility(df)

    # Global median fallback
    global_median = pd.Series(list(volatility_map.values())).median() if volatility_map else 0.50

    df["circuit_grid_pos_corr"] = df["circuit_id"].map(volatility_map).fillna(global_median)
    return df
