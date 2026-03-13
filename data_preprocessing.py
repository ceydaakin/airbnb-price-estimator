"""
Data preprocessing pipeline for Airbnb Price Estimator.

Functions:
    load_data        -- read CSV into DataFrame
    clean_data       -- remove outliers, handle missing values, fix types
    feature_engineering -- create derived features
    get_feature_matrix -- encode categoricals, return X and y
"""

import numpy as np
import pandas as pd
import category_encoders as ce

import config


# ── Loading ───────────────────────────────────────────────────────────────

def load_data(filepath: str | None = None) -> pd.DataFrame:
    """Load the raw listings CSV into a DataFrame."""
    filepath = filepath or config.RAW_DATA_PATH
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows from {filepath}")
    return df


# ── Cleaning ──────────────────────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw listings data:
      - Remove price outliers (< $10 or > $1500)
      - Handle missing values
      - Convert boolean columns to proper types
    """
    df = df.copy()
    initial_len = len(df)

    # ---- Price outlier removal ----
    df = df[(df[config.TARGET] >= config.PRICE_MIN) & (df[config.TARGET] <= config.PRICE_MAX)]
    removed = initial_len - len(df)
    if removed:
        print(f"Removed {removed} price outliers ({removed / initial_len * 100:.1f}%)")

    # ---- Missing values ----
    # Numerical: fill with median
    for col in ["bedrooms", "bathrooms", "accommodates", "amenities_count",
                 "review_scores_rating", "number_of_reviews", "minimum_nights"]:
        if col in df.columns and df[col].isna().any():
            median_val = df[col].median()
            n_missing = df[col].isna().sum()
            df[col] = df[col].fillna(median_val)
            print(f"  Filled {n_missing} missing '{col}' with median ({median_val})")

    # Categorical: fill with mode or 'Unknown'
    for col in ["neighbourhood", "room_type", "city"]:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown")

    # Boolean columns
    for col in ["host_is_superhost", "instant_bookable"]:
        if col in df.columns:
            df[col] = df[col].astype(bool)

    # Ensure numeric types
    for col in ["bedrooms", "accommodates", "amenities_count",
                 "number_of_reviews", "minimum_nights"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)

    for col in ["bathrooms", "review_scores_rating", "latitude", "longitude", "price"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop any remaining rows that have NaN in critical columns
    critical = [config.TARGET, "latitude", "longitude"]
    df = df.dropna(subset=[c for c in critical if c in df.columns])

    print(f"Clean data: {len(df)} rows remaining")
    return df.reset_index(drop=True)


# ── Feature engineering ───────────────────────────────────────────────────

def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in kilometres between two points."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create derived features:
      - price_per_person
      - has_high_rating  (rating >= 4.5)
      - amenities_bucket (low / medium / high)
      - log_price
      - distance_to_center (km from city centre)
    """
    df = df.copy()

    # price_per_person
    df["price_per_person"] = (
        df["price"] / df["accommodates"].clip(lower=1)
    ).round(2)

    # has_high_rating
    df["has_high_rating"] = df["review_scores_rating"] >= 4.5

    # amenities_bucket
    df["amenities_bucket"] = pd.cut(
        df["amenities_count"],
        bins=[0, 10, 25, 100],
        labels=["low", "medium", "high"],
        include_lowest=True,
    ).astype(str)

    # log_price  (used as potential alternative target; kept as feature for exploration)
    df["log_price"] = np.log1p(df["price"])

    # distance_to_center
    df["distance_to_center"] = df.apply(
        lambda row: _haversine_km(
            row["latitude"],
            row["longitude"],
            config.CITY_CENTERS.get(row.get("city", ""), config.CITY_CENTERS["New York"])["latitude"],
            config.CITY_CENTERS.get(row.get("city", ""), config.CITY_CENTERS["New York"])["longitude"],
        ),
        axis=1,
    ).round(3)

    print(f"Feature engineering complete. Shape: {df.shape}")
    return df


# ── Feature matrix construction ──────────────────────────────────────────

def get_feature_matrix(
    df: pd.DataFrame,
    encoder: ce.TargetEncoder | None = None,
    fit_encoder: bool = True,
) -> tuple[pd.DataFrame, pd.Series, ce.TargetEncoder]:
    """
    Build the feature matrix X and target vector y.

    Parameters
    ----------
    df : DataFrame
        Must already have feature-engineered columns.
    encoder : TargetEncoder or None
        If provided and fit_encoder=False, transform using this encoder.
    fit_encoder : bool
        If True, fit a new encoder on the data.

    Returns
    -------
    X : DataFrame   – feature matrix
    y : Series      – target
    encoder : TargetEncoder  – fitted encoder (for saving / reuse)
    """
    y = df[config.TARGET].copy()

    # Select feature columns that actually exist
    num_cols = [c for c in config.NUMERICAL_FEATURES if c in df.columns]
    cat_cols = [c for c in config.CATEGORICAL_FEATURES if c in df.columns]

    X_num = df[num_cols].copy()
    X_cat = df[cat_cols].copy()

    # Ensure categoricals are strings
    for col in cat_cols:
        X_cat[col] = X_cat[col].astype(str)

    # Encode categorical features using target encoding
    if fit_encoder or encoder is None:
        encoder = ce.TargetEncoder(cols=cat_cols, smoothing=1.0)
        X_cat_encoded = encoder.fit_transform(X_cat, y)
    else:
        X_cat_encoded = encoder.transform(X_cat)

    X = pd.concat([X_num, X_cat_encoded], axis=1)

    # Fill any remaining NaN with 0
    X = X.fillna(0)

    print(f"Feature matrix: {X.shape[1]} features, {X.shape[0]} samples")
    return X, y, encoder
