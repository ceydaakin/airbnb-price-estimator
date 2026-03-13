"""
CLI training script for the Airbnb Price Estimator.

Usage:
    python train.py
    python train.py --compare   # also train RF and LR baselines
"""

import argparse
import os

import joblib
import matplotlib
matplotlib.use("Agg")  # non-interactive backend for saving plots
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

import config
from data_preprocessing import load_data, clean_data, feature_engineering, get_feature_matrix
from model import (
    train_model,
    evaluate_model,
    print_metrics,
    get_feature_importance,
    save_model,
    compare_models,
)


def plot_feature_importance(importance_df: pd.DataFrame, save_path: str) -> None:
    """Create and save a horizontal bar chart of feature importance."""
    top = importance_df.head(15)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top["feature"][::-1], top["importance"][::-1], color="#FF5A5F")
    ax.set_xlabel("Importance")
    ax.set_title("Top 15 Feature Importances (XGBoost)")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f"Feature importance plot saved -> {save_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Airbnb price prediction model")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Also train and compare Random Forest and Linear Regression",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to listings CSV (defaults to config.RAW_DATA_PATH)",
    )
    args = parser.parse_args()

    # ── 1. Load and preprocess ────────────────────────────────────────
    print("\n[1/5] Loading data...")
    df = load_data(args.data)

    print("\n[2/5] Cleaning data...")
    df = clean_data(df)

    print("\n[3/5] Engineering features...")
    df = feature_engineering(df)

    print("\n[4/5] Building feature matrix...")
    X, y, encoder = get_feature_matrix(df, fit_encoder=True)

    # ── 2. Train / test split ─────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
    )
    print(f"Train: {X_train.shape[0]} samples | Test: {X_test.shape[0]} samples")

    # ── 3. Train XGBoost ──────────────────────────────────────────────
    print("\n[5/5] Training XGBoost model...")
    xgb_model = train_model(X_train, y_train)
    metrics = evaluate_model(xgb_model, X_test, y_test)
    print_metrics(metrics, "XGBoost")

    # ── 4. Save artifacts ─────────────────────────────────────────────
    save_model(xgb_model, config.MODEL_PATH)

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    joblib.dump(encoder, config.ENCODER_PATH)
    print(f"Encoder saved -> {config.ENCODER_PATH}")

    joblib.dump(list(X.columns), config.FEATURE_COLUMNS_PATH)
    print(f"Feature columns saved -> {config.FEATURE_COLUMNS_PATH}")

    # ── 5. Feature importance ─────────────────────────────────────────
    importance_df = get_feature_importance(xgb_model, list(X.columns))
    print("\nTop 10 features:")
    print(importance_df.head(10).to_string(index=False))

    plot_path = os.path.join(config.PLOTS_DIR, "feature_importance.png")
    plot_feature_importance(importance_df, plot_path)

    # ── 6. Optional model comparison ──────────────────────────────────
    if args.compare:
        print("\n--- Model Comparison ---")
        compare_models(X_train, y_train, X_test, y_test)

    print("\nTraining complete. Run the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
