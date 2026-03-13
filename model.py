"""
Model training, evaluation, and persistence for the Airbnb Price Estimator.
"""

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
)
from xgboost import XGBRegressor

import config


# ── Training ──────────────────────────────────────────────────────────────

def train_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: dict | None = None,
) -> XGBRegressor:
    """
    Train an XGBoost regressor with the given (or default) hyperparameters.

    Returns the fitted model.
    """
    params = params or config.XGBOOST_PARAMS
    model = XGBRegressor(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train)],
        verbose=False,
    )
    print(f"XGBoost trained ({params['n_estimators']} trees, max_depth={params['max_depth']})")
    return model


# ── Evaluation ────────────────────────────────────────────────────────────

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, float]:
    """
    Evaluate a trained model and return a dict of metrics:
      MAPE, RMSE, R-squared, MAE.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "MAPE": round(mean_absolute_percentage_error(y_test, y_pred) * 100, 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 2),
        "R_squared": round(r2_score(y_test, y_pred), 4),
        "MAE": round(mean_absolute_error(y_test, y_pred), 2),
    }
    return metrics


def print_metrics(metrics: dict[str, float], model_name: str = "Model") -> None:
    """Pretty-print evaluation metrics."""
    print(f"\n{'=' * 45}")
    print(f"  {model_name} Evaluation")
    print(f"{'=' * 45}")
    print(f"  MAPE      : {metrics['MAPE']:.2f}%")
    print(f"  RMSE      : ${metrics['RMSE']:.2f}")
    print(f"  R-squared : {metrics['R_squared']:.4f}")
    print(f"  MAE       : ${metrics['MAE']:.2f}")
    print(f"{'=' * 45}\n")


# ── Feature importance ────────────────────────────────────────────────────

def get_feature_importance(
    model: XGBRegressor,
    feature_names: list[str],
) -> pd.DataFrame:
    """
    Return a DataFrame of feature importances sorted descending.
    Columns: feature, importance.
    """
    importances = model.feature_importances_
    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    })
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    return df


# ── Persistence ───────────────────────────────────────────────────────────

def save_model(model: Any, path: str | None = None) -> str:
    """Serialize model to disk with joblib. Returns the path used."""
    path = path or config.MODEL_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved -> {path}")
    return path


def load_model(path: str | None = None) -> Any:
    """Deserialize a model from disk."""
    path = path or config.MODEL_PATH
    model = joblib.load(path)
    print(f"Model loaded <- {path}")
    return model


# ── Model comparison ──────────────────────────────────────────────────────

def compare_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, dict[str, float]]:
    """
    Train and evaluate three models:
      - XGBoost (primary)
      - Random Forest
      - Linear Regression

    Returns a dict mapping model name -> metrics dict.
    """
    results: dict[str, dict[str, float]] = {}

    # XGBoost
    xgb = train_model(X_train, y_train)
    results["XGBoost"] = evaluate_model(xgb, X_test, y_test)
    print_metrics(results["XGBoost"], "XGBoost")

    # Random Forest
    rf = RandomForestRegressor(
        n_estimators=300,
        max_depth=12,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    results["RandomForest"] = evaluate_model(rf, X_test, y_test)
    print_metrics(results["RandomForest"], "Random Forest")

    # Linear Regression
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    results["LinearRegression"] = evaluate_model(lr, X_test, y_test)
    print_metrics(results["LinearRegression"], "Linear Regression")

    return results
