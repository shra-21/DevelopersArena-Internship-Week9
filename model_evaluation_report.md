# 📊 Model Evaluation Report — House Price Prediction

> **Week 9: Introduction to Machine Learning** | Developers Arena Python Internship  
> **Dataset:** `house_data.csv` (300 properties × 8 columns) | **Target:** `Price`

---

## 1. Executive Summary

This report documents the methodology, model training, cross-validation, and evaluation results for predicting residential property prices using supervised regression models.

```text
HOUSE PRICE PREDICTION MODEL — SUMMARY
----------------------------------------
Best Model      : Polynomial Regression (degree=2)
Test MAE        : 714,824.89  (MAPE: 3.81%)
Test RMSE       : 895,626.83
Test R² Score   : 0.9944  (5-Fold CV R²: 0.9919)
Baseline OLS R² : 0.9406  (MAE: 2,188,736.34)
Best Features   : Area, Location (City Center / Suburb / Rural)
```

**Core Discovery:** While an additive Multiple Linear Regression model achieves strong baseline accuracy (`R² = 0.9406`), exploratory analysis revealed that price per square foot depends heavily on **Location tier**. Expanding features with degree-2 polynomial & interaction terms (`Area × Location`) reduces Mean Absolute Error by **67.3%** (from `2,188,736.34` down to `714,824.89`) and raises out-of-sample `R²` to **`0.9944`**.

---

## 2. Dataset Overview & Exploratory Findings

| Metric / Attribute | Observed Value |
|---|---|
| **Total Records** | `300` unique properties (`PROP0001`–`PROP0300`) |
| **Columns** | `8` (`Property_ID`, `Area`, `Bedrooms`, `Bathrooms`, `Age`, `Location`, `Property_Type`, `Price`) |
| **Missing Values / Duplicates** | `0` missing values across all columns; `0` duplicate rows |
| **Area (sq ft)** | Min `520`, Median `2,738`, Mean `2,759.70`, Max `4,999` |
| **Bedrooms / Bathrooms** | Bedrooms `1–5` (mean `3.03`), Bathrooms `1–3` (mean `2.03`) |
| **Property Age (years)** | `0–49` years (mean `25.00`, median `25.50`) |
| **Price Range** | Min `3,695,000`, Median `22,365,000`, Mean `24,883,658.33`, Max `58,700,000` |

### Average Price by Location & Property Type

| Segment | Count | Mean Price | Median Price | Min Price | Max Price |
|---|---:|---:|---:|---:|---:|
| **City Center** | 97 | 33,149,794 | 34,970,000 | 5,530,000 | 58,700,000 |
| **Suburb** | 105 | 25,108,071 | 24,030,000 | 5,212,500 | 44,790,000 |
| **Rural** | 98 | 16,461,429 | 16,052,500 | 3,695,000 | 29,670,000 |
| **Apartment** | 91 | 27,124,203 | 25,642,500 | 5,650,000 | 56,260,000 |
| **Villa** | 102 | 24,989,853 | 21,810,000 | 3,695,000 | 57,310,000 |
| **House** | 107 | 22,876,916 | 20,575,000 | 5,385,000 | 58,700,000 |

### Numeric Pearson Correlations with `Price`
- `Area`: **`r = 0.796`** (strongest single numeric predictor)
- `Bedrooms`: **`r = 0.202`**
- `Age`: **`r = -0.131`** (older properties command slightly lower prices)
- `Bathrooms`: **`r = -0.030`**

---

## 3. Methodology

1. **Data Preparation (Day 2):**
   - Dropped non-predictive identifier `Property_ID`.
   - Verified zero nulls and implemented defensive `SimpleImputer` (`median` for numeric, `most_frequent` for categorical).
   - One-Hot Encoded `Location` (`City Center` baseline → `Location_Rural`, `Location_Suburb`) and `Property_Type` (`Apartment` baseline → `Property_Type_House`, `Property_Type_Villa`) with `drop_first=True`, producing an **8-feature matrix** `(300, 8)`.
   - Split data via `train_test_split(..., test_size=0.20, random_state=42)` into **240 training** and **60 testing** records.
2. **From-Scratch Implementation (Day 3):**
   - Implemented **Simple Linear Regression** (`Price ~ Area`: `Price = 7,889.31 * Area + 3,162,013.16`), **Multiple Linear Regression via Normal Equation**, and **Multiple Linear Regression via Z-score-standardized Gradient Descent** (`lr=0.05`, `1,500` iterations).
   - Both scratch Multiple LR implementations achieved identical test metrics (`R² = 0.940637`, `MAE = 2,188,736.34`), matching `sklearn.linear_model.LinearRegression` within a max prediction difference of `0.00006418`.
3. **Model Expansion & Cross-Validation (Days 4–6):**
   - Evaluated `Simple LR`, `Multiple Linear Regression`, `Polynomial Regression (degree=2)`, `DecisionTreeRegressor (max_depth=6, min_samples_leaf=3)`, and `RandomForestRegressor (n_estimators=200)` using both the 60-property holdout test set and **5-Fold Cross-Validation**.

---

## 4. Model Performance Comparison

| Model | Test MAE | Test MSE | Test RMSE | Test R² | Test MAPE | 5-Fold CV R² | 5-Fold CV MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Simple LR (Area Only)** | 6,008,382.41 | 57,161,898,244,305 | 7,560,548.81 | 0.5986 | 25.55% | 0.6196 | 6,152,910.97 |
| **Multiple Linear Regression** | 2,188,736.34 | 8,454,330,868,277 | 2,907,633.21 | 0.9406 | 13.16% | 0.9473 | 2,095,268.35 |
| **Polynomial Regression (deg=2)** | **714,824.89** | **802,147,424,074** | **895,626.83** | **0.9944** | **3.81%** | **0.9919** | **841,264.45** |
| **Decision Tree (max_depth=6)** | 2,671,780.36 | 12,224,590,143,529 | 3,496,368.14 | 0.9142 | 13.63% | 0.9406 | 2,341,938.35 |
| **Random Forest (200 trees)** | 1,478,660.83 | 4,184,608,421,214 | 2,045,631.55 | 0.9706 | 6.28% | 0.9758 | 1,484,351.42 |

### Key Takeaways from Model Comparison
- Adding `Location`, `Bedrooms`, `Bathrooms`, `Age`, and `Property_Type` to `Area` boosts test `R²` from `0.5986` to `0.9406`.
- A single `DecisionTreeRegressor` (`max_depth=6`) suffers from axis-aligned step-function approximation on continuous `Area` (`R² = 0.9142`), whereas averaging 200 trees in `RandomForestRegressor` improves `R²` to `0.9706` and cuts MAE to `1,478,660.83`.
- **Polynomial Regression (`degree=2`)** captures the continuous `Area × Location` price-per-sq-ft slope interaction directly, achieving **`R² = 0.9944`** and **`MAPE = 3.81%`** on unseen test data (and `0.9919` across 5-fold CV).

---

## 5. Coefficient Analysis & Feature Importance

### Multiple Linear Regression Coefficients (Intercept = `9,180,515.51`)

| Feature | Linear Coefficient | Interpretation |
|---|---:|---|
| `Location_Rural` | `-16,728,131.05` | Rural properties price ~16.73M lower than City Center (average additive offset) |
| `Location_Suburb` | `-8,633,012.01` | Suburban properties price ~8.63M lower than City Center |
| `Bedrooms` | `+1,585,708.74` | Each additional bedroom adds ~1.59M |
| `Property_Type_House` | `-607,903.67` | Minor offset relative to Apartment baseline |
| `Bathrooms` | `+454,594.04` | Each additional bathroom adds ~455K |
| `Age` | `-82,443.68` | Each year of building age reduces value by ~82.4K |
| `Property_Type_Villa` | `+63,724.97` | Minor offset relative to Apartment baseline |
| `Area` | `+7,558.96` | Blended average marginal value per sq ft across all locations |

### Feature Importance Consensus (Random Forest & Polynomial Permutation Importance)

| Feature | Random Forest Importance | Polynomial Permutation R² Drop | Rank |
|---|---:|---:|---:|
| `Area` | `0.6918` | `1.3786` | 1 |
| `Location_Rural` | `0.2028` | `0.9896` | 2 |
| `Location_Suburb` | `0.0733` | `0.2113` | 3 |
| `Bedrooms` | `0.0198` | `0.0578` | 4 |
| `Age` | `0.0084` | `0.0186` | 5 |
| `Bathrooms` | `0.0021` | `0.0053` | 6 |
| `Property_Type_Villa` | `0.0011` | `0.0002` | 7 |
| `Property_Type_House` | `0.0008` | `0.0002` | 8 |

---

## 6. Visual Diagnostics & Sample Predictions

![Predictions vs Actual and Residual Diagnostics](predictions_vs_actual.png)

- **Actual vs. Predicted Plot (Left):** Multiple Linear Regression exhibits systematic over-prediction on low-priced properties and under-prediction at the extremes due to unmodeled `Area × Location` slope differences. Polynomial Regression (`degree=2`) aligns tightly along the `y = x` diagonal.
- **Residual Plot (Right):** Polynomial residuals cluster tightly around `0` without curvature, confirming specification adequacy.

### Sample Test-Set Predictions (`Polynomial Regression deg=2`)

| Property ID | Area | Bedrooms | Location | Property Type | Actual Price | Linear Reg Pred | Poly (deg=2) Pred | Poly Error % |
|---|---:|---:|---|---|---:|---:|---:|---:|
| `PROP0204` | 623 | 1 | City Center | House | 8,930,000 | 15,074,813 | 10,525,080 | 17.86% |
| `PROP0267` | 3,457 | 1 | Rural | Villa | 18,085,000 | 19,163,671 | 17,549,450 | 2.96% |
| `PROP0153` | 4,378 | 5 | City Center | Villa | 53,980,000 | 49,321,255 | 54,568,569 | 1.09% |
| `PROP0234` | 2,862 | 1 | Suburb | Apartment | 21,615,000 | 21,543,274 | 21,491,824 | 0.57% |
| `PROP0110` | 3,167 | 5 | City Center | House | 41,170,000 | 39,288,467 | 40,427,957 | 1.80% |
| `PROP0006` | 4,318 | 3 | Rural | House | 24,790,000 | 29,201,113 | 24,483,656 | 1.24% |
| `PROP0176` | 3,663 | 2 | Suburb | House | 30,172,500 | 30,099,857 | 30,685,305 | 1.70% |

---

## 7. Limitations & Recommendations

1. **Sample Size (`n = 300`):** While `300` records yield low cross-validation variance (`CV R² = 0.9919`), expanding the dataset with neighborhood micro-location, amenities, and transaction dates would improve real-world robustness.
2. **Regularization for Higher Degrees:** Degree-2 polynomial expansion (`44` terms from `8` base features) works cleanly without overfitting (`Train/CV` gap is only `0.0025` R²); for `degree >= 3`, apply `Ridge` or `Lasso` regularization to guard against variance inflation.
3. **Production Deployment:** Package the `PolynomialFeatures(degree=2) + LinearRegression` pipeline inside a `scikit-learn` `Pipeline` + `ColumnTransformer` so incoming raw property dictionaries undergo identical encoding and transformation without data leakage.
