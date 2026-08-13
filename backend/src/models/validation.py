"""
Time-Series Validation & Era Weighting Module.

Implements hard chronological train/validation splitting (Train: <2023, Val: >=2023)
and dynamic sample weight generation for era weighting.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict
from src.config import TRAIN_VAL_CUTOFF_YEAR, ERA_WEIGHTS


def create_chronological_split(
    df: pd.DataFrame,
    cutoff_year: int = TRAIN_VAL_CUTOFF_YEAR
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Splits dataset chronologically into train and validation sets.

    Train: season < cutoff_year (e.g. < 2023)
    Val: season >= cutoff_year (e.g. 2023 - Present)
    """
    train_mask = (df["season"] < cutoff_year) & (df["position"].notnull())
    val_mask = (df["season"] >= cutoff_year) & (df["position"].notnull())

    train_df = df[train_mask].copy()
    val_df = df[val_mask].copy()

    return train_df, val_df


def generate_era_weights(seasons: pd.Series, era_weights: Dict[str, float] = ERA_WEIGHTS) -> np.ndarray:
    """
    Generates sample weights array based on season:
    - Hybrid Era (2014+): 1.0 weight
    - V8 Era (2010 - 2013): 0.8 weight
    - Legacy Era (< 2010): 0.5 weight
    """
    weights = np.ones(len(seasons), dtype=float)

    hybrid_mask = seasons >= 2014
    v8_mask = (seasons >= 2010) & (seasons < 2014)
    legacy_mask = seasons < 2010

    weights[hybrid_mask] = era_weights.get("hybrid", 1.0)
    weights[v8_mask] = era_weights.get("v8", 0.8)
    weights[legacy_mask] = era_weights.get("legacy", 0.5)

    return weights
