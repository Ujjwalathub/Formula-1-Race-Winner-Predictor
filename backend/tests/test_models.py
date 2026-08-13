"""
Unit tests for Ensemble Models and Era Weighting.
"""

import pytest
import numpy as np
import pandas as pd

from src.models.validation import generate_era_weights, create_chronological_split
from src.models.ensemble import F1EnsembleRegressor


def test_era_weights():
    seasons = pd.Series([2024, 2015, 2012, 2008, 1995])
    weights = generate_era_weights(seasons)

    assert weights[0] == 1.0  # 2024 (Hybrid)
    assert weights[1] == 1.0  # 2015 (Hybrid)
    assert weights[2] == 0.8  # 2012 (V8)
    assert weights[3] == 0.5  # 2008 (Legacy)
    assert weights[4] == 0.5  # 1995 (Legacy)


def test_ensemble_regressor_fit_predict():
    X = np.random.randn(50, 10)
    y = np.random.uniform(1, 20, size=50)

    ensemble = F1EnsembleRegressor()
    ensemble.fit(X, y)
    preds = ensemble.predict(X)

    assert len(preds) == 50
    assert not np.isnan(preds).any()
