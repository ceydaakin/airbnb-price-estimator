# Product Requirements Document (PRD)
## Airbnb Price Estimator

### 1. Overview
A machine learning application that predicts Airbnb listing prices based on location, property features, and amenities. The tool helps hosts set competitive prices and helps guests evaluate whether a listing is fairly priced.

### 2. Problem Statement
Airbnb hosts often struggle to price their listings optimally. Overpricing leads to low occupancy, while underpricing leaves revenue on the table. Guests lack a benchmark to evaluate whether a listing's price is reasonable for its features and location. Existing pricing tools are either expensive or lack transparency in their methodology.

### 3. Goals & Objectives
- Build a predictive model that estimates listing prices with < 20% mean absolute percentage error (MAPE)
- Provide an intuitive interface where users input listing features and receive a price estimate
- Show feature importance so hosts understand what drives pricing
- Support multiple cities/markets

### 4. Target Users
| User Type | Description |
|-----------|-------------|
| New Hosts | First-time Airbnb hosts who need guidance on initial pricing |
| Experienced Hosts | Hosts looking to optimize pricing for new or underperforming listings |
| Guests | Travelers who want to verify if a listing is fairly priced |
| Real Estate Investors | Investors evaluating short-term rental income potential |

### 5. Tech Stack
- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, XGBoost
- **Feature Engineering:** Category Encoders, Scikit-learn pipelines
- **Visualization:** Matplotlib, Seaborn, Plotly
- **Frontend:** Streamlit or Flask
- **Data Source:** Inside Airbnb (public dataset)

### 6. Features & Requirements

#### 6.1 MVP (Phase 1)
| ID | Feature | Priority | Description |
|----|---------|----------|-------------|
| F1 | Data Pipeline | P0 | Ingest and clean Inside Airbnb dataset for at least 2 major cities |
| F2 | Feature Engineering | P0 | Extract meaningful features: location (lat/lon, neighborhood), room type, bedrooms, bathrooms, amenities count, review scores, host response rate |
| F3 | Price Prediction Model | P0 | Train XGBoost model with hyperparameter tuning, achieving < 20% MAPE |
| F4 | Web Interface - Input Form | P0 | User inputs listing details (location, room type, bedrooms, amenities, etc.) |
| F5 | Web Interface - Price Output | P0 | Display predicted price with confidence interval |
| F6 | Feature Importance | P1 | Show which factors most influence the predicted price |
| F7 | Price Comparison | P1 | Show how the prediction compares to similar listings in the area |

#### 6.2 Phase 2
| ID | Feature | Priority | Description |
|----|---------|----------|-------------|
| F8 | Seasonal Pricing | P2 | Adjust predictions based on time of year and local events |
| F9 | Multi-City Support | P2 | Expand to 10+ cities with city-specific models |
| F10 | Amenity Recommendations | P2 | Suggest amenities to add for the biggest price increase |
| F11 | Price Range Visualization | P2 | Histogram of similar listing prices with predicted price highlighted |

### 7. Data Schema

```
Listing:
  - id (int)
  - city (str)
  - neighbourhood (str)
  - latitude (float)
  - longitude (float)
  - property_type (str)
  - room_type (str: Entire home, Private room, Shared room)
  - accommodates (int)
  - bedrooms (int)
  - bathrooms (float)
  - beds (int)
  - amenities (list[str])
  - amenities_count (int)
  - review_scores_rating (float)
  - number_of_reviews (int)
  - host_is_superhost (bool)
  - instant_bookable (bool)
  - minimum_nights (int)
  - price (float) -- target variable
```

### 8. Model Requirements
- **Algorithm:** XGBoost as primary, with Scikit-learn Random Forest and Linear Regression as baselines
- **Evaluation Metrics:** MAPE, RMSE, R-squared
- **Target Performance:** MAPE < 20%, R-squared > 0.65
- **Cross-validation:** 5-fold CV on training set
- **Train/Test Split:** 80/20 stratified by city and room type
- **Feature Selection:** Remove features with > 40% missing values; impute remainder

### 9. Non-Functional Requirements
- Prediction response time < 2 seconds
- Model should be retrained monthly with updated data
- Application should handle concurrent users (up to 50 for MVP)
- All model artifacts (trained model, scaler, encoder) must be versioned and serialized

### 10. Success Metrics
- Model MAPE < 20% on held-out test set
- R-squared > 0.65
- User can get a prediction within 2 seconds of form submission
- Support at least 2 cities at launch

### 11. Risks & Mitigations
| Risk | Impact | Mitigation |
|------|--------|------------|
| Data quality issues (missing values, outliers) | High | Robust preprocessing pipeline with outlier detection |
| Model overfitting to specific markets | Medium | Cross-validation, regularization, per-city evaluation |
| Data staleness | Medium | Monthly data refresh pipeline |
| Inside Airbnb data availability | High | Cache datasets locally, monitor for source changes |

### 12. Timeline
| Phase | Duration | Deliverables |
|-------|----------|--------------|
| Phase 1 (MVP) | 3 weeks | Data pipeline + trained model + web interface for 2 cities |
| Phase 2 | 3 weeks | Seasonal adjustments, multi-city, amenity recommendations |
| Phase 3 | Ongoing | Model retraining, new cities, user feedback integration |
