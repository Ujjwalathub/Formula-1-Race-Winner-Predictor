"""
XGBoost Branch Regressor Module.

Branch A of the ensemble predictive engine, optimized for MAE with level-wise tree growth.
"""

from typing import Dict, Optional
import numpy as np
import xgboost as xgb
from src.config import XGBOOST_DEFAULT_PARAMS


def build_xgboost_model(params: Optional[Dict] = None) -> xgb.XGBRegressor:
    """
    Instantiates an XGBoost Regressor configured for MAE optimization (`reg:absoluteerror`).
    """
    model_params = XGBOOST_DEFAULT_PARAMS.copy()
    if params:
        model_params.update(params)

    return xgb.XGBRegressor(**model_params)
