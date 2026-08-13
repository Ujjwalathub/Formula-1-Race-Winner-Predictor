"""
Master Feature Engineering Pipeline Orchestrator.

Enforces strict chronological ordering to prevent data leakage, coordinates momentum,
reliability, qualifying, and circuit volatility modules, and prepares feature matrices.
"""

import pandas as pd
from typing import Dict, Tuple, Optional

from src.features.momentum import compute_momentum_features
from src.features.reliability import compute_reliability_features
from src.features.volatility import compute_circuit_volatility, apply_circuit_volatility
from src.features.qualifying import compute_qualifying_features
from src.config import QUALIFYING_CSV


class FeaturePipeline:
    """
    Chronological feature engineering pipeline for F1-Predict.
    """

    def __init__(self, qualifying_path: Optional[str] = None):
        self.volatility_map: Dict[str, float] = {}
        self.qualifying_path = qualifying_path or str(QUALIFYING_CSV)
        self.qualifying_data: Optional[pd.DataFrame] = None
        self._load_qualifying_data()
    
    def _load_qualifying_data(self) -> None:
        """Load and preprocess qualifying data."""
        try:
            self.qualifying_data = pd.read_csv(self.qualifying_path)
            # Compute qualifying features (q1_best_gap)
            self.qualifying_data = compute_qualifying_features(self.qualifying_data)
        except FileNotFoundError:
            print(f"Warning: Qualifying data not found at {self.qualifying_path}")
            self.qualifying_data = None
        except Exception as e:
            print(f"Warning: Error loading qualifying data: {e}")
            self.qualifying_data = None

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Executes feature extraction on historical dataset and fits reference mappings.

        Steps:
        1. Enforce chronological sort by season, round, position.
        2. Compute driver & constructor rolling 5-race momentum.
        3. Compute driver & constructor 10-race mechanical failure DNF rates.
        4. Merge qualifying features (q1_best_gap for sandbagging detection).
        5. Compute and map circuit volatility correlations.
        """
        # Step 1: Chronological Enforcement
        df_sorted = df.sort_values(["season", "round", "grid"], ascending=[True, True, True]).reset_index(drop=True)

        # Step 2: Momentum
        df_featured = compute_momentum_features(df_sorted)

        # Step 3: Reliability
        df_featured = compute_reliability_features(df_featured)
        
        # Step 4: Qualifying Features (Q1 Best Gap for Sandbagging Detection)
        if self.qualifying_data is not None:
            # Select relevant columns from qualifying data
            qual_cols = ['season', 'round', 'driver_id', 'q1_best_gap']
            # Filter to only the columns that exist
            qual_cols = [col for col in qual_cols if col in self.qualifying_data.columns]
            
            if 'q1_best_gap' in self.qualifying_data.columns:
                qual_features = self.qualifying_data[qual_cols].copy()
                
                # Merge qualifying features
                df_featured = df_featured.merge(
                    qual_features,
                    on=['season', 'round', 'driver_id'],
                    how='left'
                )
            else:
                df_featured['q1_best_gap'] = pd.NA
        else:
            # If no qualifying data, fill with NaN
            df_featured['q1_best_gap'] = pd.NA

        # Step 5: Circuit Volatility
        self.volatility_map = compute_circuit_volatility(df_featured)
        df_featured = apply_circuit_volatility(df_featured, self.volatility_map)

        return df_featured

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Applies feature extraction on new/unseen race data using fitted mappings.
        """
        df_sorted = df.sort_values(["season", "round", "grid"], ascending=[True, True, True]).reset_index(drop=True)
        df_featured = compute_momentum_features(df_sorted)
        df_featured = compute_reliability_features(df_featured)
        
        # Apply qualifying features
        if self.qualifying_data is not None and 'q1_best_gap' in self.qualifying_data.columns:
            qual_cols = ['season', 'round', 'driver_id', 'q1_best_gap']
            qual_cols = [col for col in qual_cols if col in self.qualifying_data.columns]
            qual_features = self.qualifying_data[qual_cols].copy()
            
            df_featured = df_featured.merge(
                qual_features,
                on=['season', 'round', 'driver_id'],
                how='left'
            )
        else:
            df_featured['q1_best_gap'] = pd.NA
        
        df_featured = apply_circuit_volatility(df_featured, self.volatility_map)
        return df_featured
