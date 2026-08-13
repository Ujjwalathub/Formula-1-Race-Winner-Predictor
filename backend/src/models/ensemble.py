"""
Ensemble Engine Module.

Combines XGBoost Regressor (Branch A) and LightGBM Regressor (Branch B)
via an arithmetic mean VotingRegressor.
"""

from typing import Dict, Optional
import numpy as np
from sklearn.ensemble import VotingRegressor
from sklearn.base import BaseEstimator, RegressorMixin

from src.models.xgboost_branch import build_xgboost_model
from src.models.lightgbm_branch import build_lightgbm_model


class F1EnsembleRegressor(BaseEstimator, RegressorMixin):
    """
    Ensemble regressor aggregating predictions of XGBoost and LightGBM models.
    """

    def __init__(
        self,
        xgb_params: Optional[Dict] = None,
        lgb_params: Optional[Dict] = None,
        weights: Optional[list] = None
    ):
        self.xgb_params = xgb_params
        self.lgb_params = lgb_params
        self.weights = weights or [0.45, 0.55]  # Favor LightGBM for outlier detection
        self.xgb_model = build_xgboost_model(xgb_params)
        self.lgb_model = build_lightgbm_model(lgb_params)
        self.voting_regressor = VotingRegressor(
            estimators=[
                ("xgb", self.xgb_model),
                ("lgb", self.lgb_model)
            ],
            weights=self.weights
        )

    def fit(self, X, y, sample_weight=None):
        """Fit both estimators on feature matrix X with sample_weight."""
        if sample_weight is not None:
            self.voting_regressor.fit(X, y, sample_weight=sample_weight)
        else:
            self.voting_regressor.fit(X, y)
        return self

    def predict(self, X) -> np.ndarray:
        """Calculate weighted arithmetic mean of Branch A and Branch B outputs."""
        return self.voting_regressor.predict(X)
