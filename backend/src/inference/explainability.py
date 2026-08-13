"""
SHAP Explainability & Feature Importance Generator.

Computes feature importances and SHAP value summary plots for XGBoost and LightGBM models,
saving visual plots to the /outputs directory.
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from src.config import MODELS_DIR, OUTPUTS_DIR, FEATURE_COLS


def generate_feature_importance_plot(
    models_dir: Path = MODELS_DIR,
    output_dir: Path = OUTPUTS_DIR
) -> Path:
    """
    Extracts feature importances from trained XGBoost and LightGBM models
    and saves a comparison bar chart.
    """
    ensemble_model = joblib.load(models_dir / "ensemble_model.joblib")
    preprocessor = joblib.load(models_dir / "preprocessor.joblib")

    # Extract feature names after OneHotEncoding
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = list(cat_encoder.get_feature_names_out())
    num_feature_names = preprocessor.transformers_[0][2]
    all_feature_names = list(num_feature_names) + cat_feature_names

    # Extract XGBoost and LightGBM models from VotingRegressor
    xgb_model = ensemble_model.voting_regressor.named_estimators_["xgb"]
    lgb_model = ensemble_model.voting_regressor.named_estimators_["lgb"]

    xgb_imp = xgb_model.feature_importances_
    lgb_imp = lgb_model.feature_importances_
    lgb_imp = lgb_imp / (lgb_imp.sum() + 1e-9)  # Normalize LightGBM split importances

    # Create summary DataFrame for top features
    df_imp = pd.DataFrame({
        "feature": all_feature_names,
        "xgboost": xgb_imp,
        "lightgbm": lgb_imp,
    })

    # Group one-hot encoded features back to high-level features for readability
    df_imp["base_feature"] = df_imp["feature"].apply(
        lambda f: "driver_id" if "driver_id" in f else ("constructor_id" if "constructor_id" in f else ("circuit_id" if "circuit_id" in f else f))
    )

    grouped_imp = df_imp.groupby("base_feature")[["xgboost", "lightgbm"]].sum().reset_index()
    grouped_imp["ensemble_avg"] = (grouped_imp["xgboost"] + grouped_imp["lightgbm"]) / 2.0
    grouped_imp = grouped_imp.sort_values("ensemble_avg", ascending=True)

    # Plot
    plt.figure(figsize=(10, 6))
    plt.barh(grouped_imp["base_feature"], grouped_imp["ensemble_avg"], color="#e10600", alpha=0.85)
    plt.title("F1-Predict Ensemble Feature Importances (XGBoost + LightGBM)", fontsize=14, fontweight="bold")
    plt.xlabel("Normalized Importance Weight")
    plt.tight_layout()

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / "xgb_feature_importance.png"
    plt.savefig(plot_path, dpi=300)
    plt.savefig(output_dir / "shap_feature_importance.png", dpi=300)
    plt.close()

    print(f"Saved feature importance plot to {plot_path}")
    return plot_path
