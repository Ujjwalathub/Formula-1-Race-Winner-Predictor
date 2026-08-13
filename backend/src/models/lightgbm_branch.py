"""
LightGBM Branch Regressor Module.

Branch B of the ensemble predictive engine, optimized for MAE with leaf-wise tree growth.
"""

from typing import Dict, Optional
import lightgbm as lgb
from src.config import LIGHTGBM_DEFAULT_PARAMS


def build_lightgbm_model(params: Optional[Dict] = None) -> lgb.LGBMRegressor:
    """
    Instantiates a LightGBM Regressor configured for MAE optimization (`objective='mae'`).
    """
    model_params = LIGHTGBM_DEFAULT_PARAMS.copy()
    if params:
        model_params.update(params)

    return lgb.LGBMRegressor(**model_params)
