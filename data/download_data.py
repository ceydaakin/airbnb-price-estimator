"""
Download or generate Airbnb listing data.

Usage:
    python data/download_data.py          # generate synthetic sample data
    python data/download_data.py --download  # print instructions for real data
"""

import os
import sys
import argparse

import numpy as np
import pandas as pd

# Allow running from project root or from data/ directory
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config


# ── Real data download helpers ────────────────────────────────────────────

INSIDE_AIRBNB_URLS = {
    "New York": "http://data.insideairbnb.com/united-states/ny/new-york-city/2024-01-05/data/listings.csv.gz",
    "Los Angeles": "http://data.insideairbnb.com/united-states/ca/los-angeles/2024-01-03/data/listings.csv.gz",
}


def print_download_instructions() -> None:
    """Print instructions for manually downloading Inside Airbnb data."""
    print("=" * 70)
    print("INSIDE AIRBNB DATA DOWNLOAD INSTRUCTIONS")
    print("=" * 70)
    print()
    print("1. Visit http://insideairbnb.com/get-the-data")
    print("2. Select a city (e.g. New York City, Los Angeles)")
    print("3. Download the 'listings.csv.gz' (detailed) file")
    print("4. Extract the CSV and place it in the data/ directory")
    print()
    print("Alternatively, you can use the URLs below (may change over time):")
    for city, url in INSIDE_AIRBNB_URLS.items():
        print(f"  {city}: {url}")
    print()
    print("After downloading, combine city files into a single listings.csv")
    print("with an added 'city' column, or run generate_sample_data() instead.")
    print("=" * 70)


def data_exists(filepath: str | None = None) -> bool:
    """Return True if the processed listing CSV already exists."""
    path = filepath or config.RAW_DATA_PATH
    return os.path.isfile(path) and os.path.getsize(path) > 0


# ── Synthetic data generator ──────────────────────────────────────────────

# Neighbourhood definitions per city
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

ROOM_TYPES = ["Entire home/apt", "Private room", "Shared room"]
ROOM_TYPE_WEIGHTS = [0.55, 0.40, 0.05]

# Bounding boxes (lat_min, lat_max, lon_min, lon_max)
CITY_BOUNDS = {
    "New York": (40.49, 40.92, -74.26, -73.70),
    "Los Angeles": (33.70, 34.34, -118.67, -118.15),
}


def _random_price(
    rng: np.random.Generator,
    room_type: str,
    bedrooms: int,
    city: str,
) -> float:
    """Generate a realistic price based on listing attributes."""
    base = {
        "Entire home/apt": 150,
        "Private room": 75,
        "Shared room": 40,
    }[room_type]

    # City multiplier
    city_mult = {"New York": 1.15, "Los Angeles": 1.0}[city]

    # Bedroom bonus
    bedroom_bonus = bedrooms * 30

    price = (base + bedroom_bonus) * city_mult
    # Add noise (log-normal-ish)
    noise = rng.lognormal(mean=0, sigma=0.25)
    price = price * noise
    return round(max(50, min(500, price)), 2)


def generate_sample_data(
    n_listings: int = 2000,
    output_path: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Create a realistic synthetic Airbnb dataset for New York and Los Angeles.

    Parameters
    ----------
    n_listings : int
        Total number of listings to generate.
    output_path : str or None
        Where to save the CSV.  Defaults to config.RAW_DATA_PATH.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(seed)
    output_path = output_path or config.RAW_DATA_PATH

    cities = ["New York", "Los Angeles"]
    n_per_city = n_listings // len(cities)

    rows = []
    listing_id = 1

    for city in cities:
        lat_min, lat_max, lon_min, lon_max = CITY_BOUNDS[city]
        neighbourhoods = NEIGHBOURHOODS[city]

        for _ in range(n_per_city):
            room_type = rng.choice(ROOM_TYPES, p=ROOM_TYPE_WEIGHTS)
            bedrooms = int(rng.choice([0, 1, 1, 1, 2, 2, 3, 3, 4, 5]))
            bathrooms = float(rng.choice([1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.5, 3.0]))

            if room_type == "Shared room":
                accommodates = int(rng.integers(1, 5))
            else:
                accommodates = int(rng.integers(1, min(bedrooms * 3 + 2, 11)))
                accommodates = max(1, accommodates)

            neighbourhood = rng.choice(neighbourhoods)
            latitude = round(float(rng.uniform(lat_min, lat_max)), 6)
            longitude = round(float(rng.uniform(lon_min, lon_max)), 6)

            amenities_count = int(rng.integers(5, 45))

            # Higher-rated listings are more common
            review_scores_rating = round(
                float(np.clip(rng.normal(4.5, 0.5), 2.0, 5.0)), 2
            )
            number_of_reviews = int(rng.exponential(scale=40))
            number_of_reviews = max(0, min(number_of_reviews, 600))

            host_is_superhost = bool(rng.random() < 0.25)
            instant_bookable = bool(rng.random() < 0.45)
            minimum_nights = int(rng.choice([1, 1, 1, 2, 2, 3, 5, 7, 14, 30]))

            price = _random_price(rng, room_type, bedrooms, city)

            rows.append(
                {
                    "id": listing_id,
                    "city": city,
                    "neighbourhood": neighbourhood,
                    "latitude": latitude,
                    "longitude": longitude,
                    "room_type": room_type,
                    "accommodates": accommodates,
                    "bedrooms": bedrooms,
                    "bathrooms": bathrooms,
                    "amenities_count": amenities_count,
                    "review_scores_rating": review_scores_rating,
                    "number_of_reviews": number_of_reviews,
                    "host_is_superhost": host_is_superhost,
                    "instant_bookable": instant_bookable,
                    "minimum_nights": minimum_nights,
                    "price": price,
                }
            )
            listing_id += 1

    df = pd.DataFrame(rows)

    # Introduce a small amount of missing data for realism
    missing_indices_rating = rng.choice(len(df), size=int(len(df) * 0.05), replace=False)
    missing_indices_bedrooms = rng.choice(len(df), size=int(len(df) * 0.02), replace=False)
    df.loc[missing_indices_rating, "review_scores_rating"] = np.nan
    df.loc[missing_indices_bedrooms, "bedrooms"] = np.nan

    # Save
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} synthetic listings -> {output_path}")
    print(f"  Cities: {df['city'].value_counts().to_dict()}")
    print(f"  Price range: ${df['price'].min():.0f} - ${df['price'].max():.0f}")
    print(f"  Mean price:  ${df['price'].mean():.0f}")

    return df


# ── CLI entry point ───────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Airbnb data downloader / generator")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Print instructions for downloading real Inside Airbnb data",
    )
    parser.add_argument(
        "--n-listings",
        type=int,
        default=2000,
        help="Number of synthetic listings to generate (default: 2000)",
    )
    args = parser.parse_args()

    if args.download:
        print_download_instructions()
    else:
        if data_exists():
            print(f"Data already exists at {config.RAW_DATA_PATH}")
            overwrite = input("Overwrite? (y/N): ").strip().lower()
            if overwrite != "y":
                print("Aborted.")
                return
        generate_sample_data(n_listings=args.n_listings)


if __name__ == "__main__":
    main()
