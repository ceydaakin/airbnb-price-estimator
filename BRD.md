# Business Requirements Document (BRD)
## Airbnb Price Estimator

### 1. Executive Summary
This project builds a machine learning-powered pricing tool for Airbnb listings. By analyzing historical listing data — including location, property features, amenities, and reviews — the system predicts optimal nightly prices. It serves both hosts seeking to maximize revenue and guests looking to evaluate pricing fairness.

### 2. Business Objectives
1. **Host Revenue Optimization:** Enable hosts to price listings within 20% of market-optimal rates, reducing both overpricing (vacancy loss) and underpricing (revenue loss).
2. **Market Transparency:** Give guests and investors a data-driven benchmark for evaluating Airbnb listing prices.
3. **Actionable Insights:** Provide hosts with clear explanations of what drives pricing in their market (feature importance), enabling strategic property improvements.
4. **Portfolio Tool:** Offer real estate investors a quick screening tool for evaluating short-term rental income potential across markets.

### 3. Business Problem
- New Airbnb hosts have no reliable, free tool to determine competitive pricing for their first listing.
- Existing dynamic pricing tools (e.g., Beyond Pricing, PriceLabs) charge monthly fees and are designed for professional property managers, not casual hosts.
- Guests have no objective way to assess whether a listing is priced fairly relative to its features.
- Pricing decisions are often based on gut feeling rather than data, leading to suboptimal outcomes.

### 4. Stakeholders
| Stakeholder | Role | Interest |
|-------------|------|----------|
| Project Owner | Product Lead | Model accuracy and user experience |
| Data Scientist | Developer | Feature engineering, model training, evaluation |
| Frontend Developer | Developer | Web interface and user interaction |
| Airbnb Hosts | End User | Accurate pricing recommendations |
| Airbnb Guests | End User | Fair price validation |
| Real Estate Investors | End User | Market income estimation |

### 5. Scope

#### 5.1 In Scope
- Data ingestion and cleaning from Inside Airbnb public datasets
- Feature engineering from listing attributes, amenities, and reviews
- Training and evaluating multiple ML models (XGBoost, Random Forest, Linear Regression)
- Web-based interface for price prediction input/output
- Feature importance visualization
- Support for at least 2 major cities at launch

#### 5.2 Out of Scope
- Real-time integration with Airbnb API (not publicly available)
- Dynamic pricing (adjusting prices automatically on Airbnb)
- Booking or reservation management
- Host account management or authentication
- Mobile application
- Monetization or paid features

### 6. Business Rules
1. Price predictions must always include a confidence range (e.g., $120-$160), not just a point estimate.
2. Listings with extreme prices (< $10 or > $5,000/night) should be excluded from training data as outliers.
3. Models must be evaluated separately per city to ensure geographic accuracy.
4. Feature importance must be recalculated with each model retraining.
5. The system should clearly indicate which city/market a prediction applies to.
6. No personally identifiable host information should be displayed to end users.

### 7. Functional Requirements
| ID | Requirement | Acceptance Criteria |
|----|-------------|-------------------|
| BR-01 | System loads and cleans Airbnb listing data | Pipeline processes raw CSV into clean DataFrame with < 5% data loss |
| BR-02 | Model predicts nightly price | MAPE < 20% on test set across all supported cities |
| BR-03 | User inputs listing features via form | Form includes: city, neighborhood, room type, bedrooms, bathrooms, amenities, accommodates |
| BR-04 | System returns price estimate | Predicted price + confidence interval displayed within 2 seconds |
| BR-05 | Feature importance is shown | Top 10 features displayed with relative importance scores |
| BR-06 | Comparable listings shown | 5-10 similar listings displayed with actual prices for context |

### 8. Non-Functional Requirements
| ID | Requirement | Target |
|----|-------------|--------|
| NFR-01 | Prediction latency | < 2 seconds |
| NFR-02 | Model accuracy | MAPE < 20%, R-squared > 0.65 |
| NFR-03 | Data freshness | Model retrained monthly |
| NFR-04 | Availability | 99% uptime during business hours |
| NFR-05 | Scalability | Support 50 concurrent users |

### 9. Assumptions
- Inside Airbnb will continue to provide free, regularly updated datasets.
- Listing features (bedrooms, location, amenities) are the primary price drivers (not host reputation alone).
- Users will self-select their city; the system does not auto-detect location.
- A single XGBoost model per city will provide sufficient accuracy.

### 10. Constraints
- Data: Limited to publicly available Inside Airbnb datasets (no access to Airbnb internal data).
- Budget: Open-source tools only; no paid ML platforms or APIs.
- Timeline: MVP within 3 weeks.
- Team: 1-2 developers.
- Legal: No scraping of Airbnb directly; only using pre-collected public datasets.

### 11. Dependencies
| Dependency | Type | Risk Level |
|------------|------|------------|
| Inside Airbnb dataset availability | External | Medium |
| XGBoost / Scikit-learn libraries | Technical | Low |
| Streamlit / Flask framework | Technical | Low |
| Cloud hosting for deployment | Infrastructure | Low |

### 12. Cost-Benefit Analysis
| Item | Cost | Benefit |
|------|------|---------|
| Development (3 weeks) | Developer time | Automated pricing intelligence |
| Cloud hosting | ~$15/month (small VM) | Always-available predictions |
| Data storage | Minimal (CSV-based) | No database costs for MVP |
| **Total Monthly** | **~$15/month** | **Helps hosts optimize $1000s in annual revenue** |

### 13. Success Criteria
- Trained model achieves MAPE < 20% and R-squared > 0.65 on test data.
- Web interface is live and functional for at least 2 cities within 3 weeks.
- Price predictions are returned within 2 seconds.
- Feature importance explanations are clear and actionable (validated by 3+ test users).
- At least 5 test users (hosts or guests) rate the tool as "useful" or "very useful."
