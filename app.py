"""
Streamlit web interface for the Airbnb Price Estimator.

Run with:
    streamlit run app.py
"""

import os

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from data_preprocessing import load_data, clean_data, feature_engineering

# ── Page config ───────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Airbnb Price Estimator",
    page_icon="🏠",
    layout="wide",
)

# ── Cached resource loaders ───────────────────────────────────────────────

@st.cache_resource
def load_trained_model():
    """Load the serialised XGBoost model."""
    return joblib.load(config.MODEL_PATH)


@st.cache_resource
def load_encoder():
    """Load the fitted target encoder."""
    return joblib.load(config.ENCODER_PATH)


@st.cache_resource
def load_feature_columns():
    """Load the ordered list of feature column names."""
    return joblib.load(config.FEATURE_COLUMNS_PATH)


@st.cache_data
def load_listing_data():
    """Load and preprocess the listings dataset for comparisons."""
    df = load_data()
    df = clean_data(df)
    df = feature_engineering(df)
    return df


# ── Neighbourhood lookup ──────────────────────────────────────────────────

NEIGHBOURHOODS = {
    "New York": [
        "Manhattan", "Brooklyn", "Queens", "Bronx", "Staten Island",
        "Williamsburg", "Harlem", "East Village", "Chelsea", "SoHo",
        "Upper West Side", "Lower East Side", "Midtown", "Astoria",
        "Park Slope",
    ],
    "Los Angeles": [
        "Hollywood", "Venice", "Santa Monica", "Downtown LA", "Silver Lake",
        "Echo Park", "Koreatown", "West Hollywood", "Beverly Hills",
        "Mar Vista", "Los Feliz", "Highland Park", "Culver City",
        "Westwood", "Pasadena",
    ],
}

CITY_DEFAULT_COORDS = {
    "New York": {"latitude": 40.7128, "longitude": -74.0060},
    "Los Angeles": {"latitude": 34.0522, "longitude": -118.2437},
}


# ── Helpers ───────────────────────────────────────────────────────────────

def _haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


def build_input_row(inputs: dict) -> pd.DataFrame:
    """Build a single-row DataFrame matching the training feature matrix."""
    center = config.CITY_CENTERS[inputs["city"]]
    distance = _haversine_km(
        inputs["latitude"], inputs["longitude"],
        center["latitude"], center["longitude"],
    )

    row = {
        "latitude": inputs["latitude"],
        "longitude": inputs["longitude"],
        "accommodates": inputs["accommodates"],
        "bedrooms": inputs["bedrooms"],
        "bathrooms": inputs["bathrooms"],
        "amenities_count": inputs["amenities_count"],
        "review_scores_rating": inputs["review_scores_rating"],
        "number_of_reviews": inputs["number_of_reviews"],
        "minimum_nights": inputs["minimum_nights"],
        "price_per_person": inputs.get("price_per_person", 0),
        "distance_to_center": round(distance, 3),
        "city": inputs["city"],
        "neighbourhood": inputs["neighbourhood"],
        "room_type": inputs["room_type"],
        "host_is_superhost": inputs["host_is_superhost"],
        "instant_bookable": inputs["instant_bookable"],
        "amenities_bucket": (
            "low" if inputs["amenities_count"] <= 10
            else "medium" if inputs["amenities_count"] <= 25
            else "high"
        ),
        "has_high_rating": inputs["review_scores_rating"] >= 4.5,
    }

    return pd.DataFrame([row])


def predict_price(model, encoder, feature_cols, input_row: pd.DataFrame) -> float:
    """Run prediction on a single input row."""
    cat_cols = [c for c in config.CATEGORICAL_FEATURES if c in input_row.columns]
    num_cols = [c for c in config.NUMERICAL_FEATURES if c in input_row.columns]

    for col in cat_cols:
        input_row[col] = input_row[col].astype(str)

    X_cat = encoder.transform(input_row[cat_cols])
    X_num = input_row[num_cols]
    X = pd.concat([X_num.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)

    # Reorder to match training columns
    for col in feature_cols:
        if col not in X.columns:
            X[col] = 0
    X = X[feature_cols]

    prediction = model.predict(X)[0]
    return max(10, round(float(prediction), 2))


def find_similar_listings(df: pd.DataFrame, inputs: dict, n: int = 5) -> pd.DataFrame:
    """Find the n most similar listings from the dataset."""
    subset = df[df["city"] == inputs["city"]].copy()
    if len(subset) == 0:
        subset = df.copy()

    # Simple similarity: euclidean distance on key numeric features
    subset = subset.copy()
    subset["_sim_score"] = (
        (subset["bedrooms"] - inputs["bedrooms"]).abs() * 2
        + (subset["bathrooms"] - inputs["bathrooms"]).abs()
        + (subset["accommodates"] - inputs["accommodates"]).abs()
        + (subset["room_type"] != inputs["room_type"]).astype(int) * 5
    )

    similar = subset.nsmallest(n, "_sim_score")
    display_cols = [
        "neighbourhood", "room_type", "bedrooms", "bathrooms",
        "accommodates", "amenities_count", "review_scores_rating", "price",
    ]
    return similar[[c for c in display_cols if c in similar.columns]].reset_index(drop=True)


# ── Check that model artifacts exist ──────────────────────────────────────

def artifacts_ready() -> bool:
    return all(
        os.path.isfile(p)
        for p in [config.MODEL_PATH, config.ENCODER_PATH, config.FEATURE_COLUMNS_PATH]
    )


# ── Main app ──────────────────────────────────────────────────────────────

def main() -> None:
    st.title("Airbnb Price Estimator")
    st.markdown("Predict nightly prices for Airbnb listings using machine learning.")

    if not artifacts_ready():
        st.error(
            "Model artifacts not found. Please train the model first:\n\n"
            "```bash\n"
            "python data/download_data.py   # generate sample data\n"
            "python train.py                # train model\n"
            "```"
        )
        return

    # Load resources
    model = load_trained_model()
    encoder = load_encoder()
    feature_cols = load_feature_columns()
    df = load_listing_data()

    # ── Sidebar: input form ───────────────────────────────────────────
    st.sidebar.header("Listing Details")

    city = st.sidebar.selectbox("City", list(NEIGHBOURHOODS.keys()))
    neighbourhood = st.sidebar.selectbox("Neighbourhood", NEIGHBOURHOODS[city])
    room_type = st.sidebar.selectbox(
        "Room Type", ["Entire home/apt", "Private room", "Shared room"]
    )

    bedrooms = st.sidebar.slider("Bedrooms", 0, 5, 1)
    bathrooms = st.sidebar.slider("Bathrooms", 1.0, 3.0, 1.0, step=0.5)
    accommodates = st.sidebar.slider("Accommodates", 1, 10, 2)
    amenities_count = st.sidebar.slider("Amenities Count", 5, 45, 20)
    review_score = st.sidebar.slider("Review Score (1-5)", 1.0, 5.0, 4.5, step=0.1)
    number_of_reviews = st.sidebar.number_input("Number of Reviews", 0, 600, 20)
    minimum_nights = st.sidebar.number_input("Minimum Nights", 1, 365, 2)
    superhost = st.sidebar.toggle("Superhost", value=False)
    instant_book = st.sidebar.toggle("Instant Bookable", value=True)

    # Use city-center coords (a real app would have neighbourhood-level coords)
    coords = CITY_DEFAULT_COORDS[city]

    inputs = {
        "city": city,
        "neighbourhood": neighbourhood,
        "room_type": room_type,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "accommodates": accommodates,
        "amenities_count": amenities_count,
        "review_scores_rating": review_score,
        "number_of_reviews": number_of_reviews,
        "minimum_nights": minimum_nights,
        "host_is_superhost": superhost,
        "instant_bookable": instant_book,
        "latitude": coords["latitude"],
        "longitude": coords["longitude"],
        "price_per_person": 0,  # will be overwritten after prediction
    }

    # ── Prediction ────────────────────────────────────────────────────
    input_row = build_input_row(inputs)
    predicted = predict_price(model, encoder, feature_cols, input_row)

    # Compute price_per_person after prediction for display
    price_per_person = predicted / max(1, accommodates)

    # ── Main area ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Predicted Nightly Price", f"${predicted:,.0f}")
    with col2:
        low = round(predicted * 0.85, 0)
        high = round(predicted * 1.15, 0)
        st.metric("Price Range (±15%)", f"${low:,.0f} - ${high:,.0f}")
    with col3:
        st.metric("Price per Person", f"${price_per_person:,.0f}")

    st.divider()

    # ── Feature importance ────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs([
        "Feature Importance", "Similar Listings", "Price Distribution",
    ])

    with tab1:
        st.subheader("What Drives the Price?")
        importances = model.feature_importances_
        imp_df = pd.DataFrame({
            "feature": feature_cols,
            "importance": importances,
        }).sort_values("importance", ascending=True).tail(12)

        fig = px.bar(
            imp_df,
            x="importance",
            y="feature",
            orientation="h",
            title="Top Feature Importances",
            color="importance",
            color_continuous_scale="Reds",
        )
        fig.update_layout(showlegend=False, yaxis_title="", height=450)
        st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.subheader("Similar Listings")
        similar = find_similar_listings(df, inputs, n=5)
        if len(similar) > 0:
            st.dataframe(
                similar.style.format({"price": "${:,.0f}", "review_scores_rating": "{:.1f}"}),
                use_container_width=True,
            )
            avg_price = similar["price"].mean()
            st.info(
                f"Average price of similar listings: **${avg_price:,.0f}** | "
                f"Your prediction: **${predicted:,.0f}**"
            )
        else:
            st.warning("No similar listings found.")

    with tab3:
        st.subheader(f"Price Distribution — {neighbourhood}")
        hood_data = df[
            (df["city"] == city) & (df["neighbourhood"] == neighbourhood)
        ]["price"]

        if len(hood_data) < 3:
            # Fall back to city-level data
            hood_data = df[df["city"] == city]["price"]
            st.caption(f"Showing city-level distribution (limited data for {neighbourhood})")

        fig2 = go.Figure()
        fig2.add_trace(go.Histogram(
            x=hood_data, nbinsx=30, name="Listings",
            marker_color="#FF5A5F", opacity=0.7,
        ))
        fig2.add_vline(
            x=predicted, line_dash="dash", line_color="blue",
            annotation_text=f"Predicted: ${predicted:,.0f}",
        )
        fig2.update_layout(
            xaxis_title="Nightly Price ($)",
            yaxis_title="Count",
            title=f"Price Distribution — {neighbourhood}, {city}",
            height=400,
        )
        st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
