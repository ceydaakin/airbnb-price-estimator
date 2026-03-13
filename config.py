"""
Configuration for Airbnb Price Estimator.
Centralizes data paths, model hyperparameters, and feature definitions.
"""

import os

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

RAW_DATA_PATH = os.path.join(DATA_DIR, "listings.csv")
MODEL_PATH = os.path.join(MODELS_DIR, "xgboost_model.joblib")
ENCODER_PATH = os.path.join(MODELS_DIR, "encoder.joblib")
FEATURE_COLUMNS_PATH = os.path.join(MODELS_DIR, "feature_columns.joblib")

# ---------------------------------------------------------------------------
# Train / test split
# ---------------------------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# XGBoost hyperparameters
# ---------------------------------------------------------------------------
XGBOOST_PARAMS = {
    "n_estimators": 500,
    "max_depth": 6,
    "learning_rate": 0.05,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "min_child_weight": 3,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
}

# ---------------------------------------------------------------------------
# Feature definitions
# ---------------------------------------------------------------------------
TARGET = "price"

NUMERICAL_FEATURES = [
    "latitude",
    "longitude",
    "accommodates",
    "bedrooms",
    "bathrooms",
    "amenities_count",
    "review_scores_rating",
    "number_of_reviews",
    "minimum_nights",
    "price_per_person",
    "distance_to_center",
]

CATEGORICAL_FEATURES = [
    "city",
    "neighbourhood",
    "room_type",
    "host_is_superhost",
    "instant_bookable",
    "amenities_bucket",
    "has_high_rating",
]

# ---------------------------------------------------------------------------
# City center coordinates (for distance_to_center feature)
# ---------------------------------------------------------------------------
CITY_CENTERS = {
    "New York": {"latitude": 40.7128, "longitude": -74.0060},
    "Los Angeles": {"latitude": 34.0522, "longitude": -118.2437},
}

# ---------------------------------------------------------------------------
# Outlier removal bounds
# ---------------------------------------------------------------------------
PRICE_MIN = 10
PRICE_MAX = 1500
