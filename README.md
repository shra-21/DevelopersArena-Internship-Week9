# 🏠 Week 9: House Price Prediction (Introduction to Machine Learning)

> *Developers Arena Python Internship — Supervised Regression, From-Scratch OLS & Gradient Descent, scikit-learn Modeling & Evaluation*

---

## Project Overview
This project builds, evaluates, and interprets end-to-end machine learning regression models to predict residential property prices from **300 real estate records** (`house_data.csv`) across structural attributes (`Area`, `Bedrooms`, `Bathrooms`, `Age`) and categorical segments (`Location`, `Property_Type`).

### Objectives & Curriculum Coverage (Days 1–7)
- **Day 1 — Exploratory Data Analysis:** Audit schema, missing values (`0`), duplicates (`0`), price distributions, and `Area × Location` relationships.
- **Day 2 — Data Preparation:** Apply defensive imputation, one-hot encode `Location` and `Property_Type`, and perform an **80/20 train-test split** (`240` train / `60` test).
- **Day 3 — Linear Regression From Scratch:** Implement Simple Linear Regression (`Area` only), Multiple Linear Regression (Normal Equation), and Z-score-standardized Gradient Descent in pure NumPy.
- **Day 4 — scikit-learn & Cross-Validation:** Train `sklearn.linear_model.LinearRegression`, verify equivalence with scratch OLS (`max diff = 0.000064`), and run **5-Fold Cross-Validation**.
- **Day 5 — Model Evaluation:** Quantify performance via **MAE, MSE, RMSE, R², and MAPE** and visualize predictions vs. actual values (`predictions_vs_actual.png`).
- **Day 6 — Model Improvement:** Compare **Polynomial Regression (`degree=2`)**, **Decision Tree Regressor**, and **Random Forest Regressor**.
- **Day 7 — Interpretation & Validation:** Analyze linear coefficients, Random Forest & Permutation feature importance, run custom property inference tests, and execute automated assertion checks.

---

## Setup Instructions
1. **Navigate to the project directory:**
   ```bash
   cd house-price-prediction
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Execute or open the notebook (`house_price_prediction.ipynb`):**
   ```bash
   python -m nbconvert --to notebook --execute --inplace house_price_prediction.ipynb
   ```
   *(Or open `house_price_prediction.ipynb` in JupyterLab / VS Code and click **Run All**.)*

---

## Code Structure
```text
house-price-prediction/
├── house_price_prediction.ipynb       # Executed 7-day ML workflow notebook (22 cells)
├── house_data.csv                     # Real estate dataset (300 rows x 8 columns)
├── model_evaluation_report.md         # Full methodology, metrics & interpretation report
├── predictions_vs_actual.png          # Required actual vs. predicted & residual plot
├── requirements.txt                   # pandas, numpy, matplotlib, seaborn, scikit-learn, nbconvert
├── screenshots/                       # Supporting EDA, convergence, comparison & importance visuals
│   ├── 01_eda_relationships.png       # Day 1: Price histogram, Area vs Price, Boxplots & Heatmap
│   ├── 02_gradient_descent_convergence.png  # Day 3: Gradient Descent MSE learning curve
│   ├── 03_model_comparison.png        # Day 6: R² & MAE benchmark across 5 models
│   └── 04_feature_importance.png      # Day 7: Polynomial permutation & RF feature importance
└── README.md                          # Project documentation, setup & testing evidence
```

---

## Visual Documentation & Key Findings

### 1. Predictions vs. Actual Values & Residual Diagnostics (`predictions_vs_actual.png`)
![Predictions vs Actual and Residual Diagnostics](predictions_vs_actual.png)
- **Multiple Linear Regression (Blue):** Achieves `R² = 0.9406` (`MAE = 2,188,736.34`), but shows curved residual errors at extreme prices because it assumes a single global price-per-sq-ft slope.
- **Polynomial Regression `degree=2` (Orange):** Captures `Area × Location` slope interactions, achieving **`R² = 0.9944`** and **`MAE = 714,824.89`** (`MAPE = 3.81%`).

### 2. Exploratory Relationships (`screenshots/01_eda_relationships.png`)
![Day 1 EDA Relationships](screenshots/01_eda_relationships.png)
- `Area` correlates most strongly with `Price` (`r = 0.796`), while `Location` separates properties into three distinct price-per-sq-ft trajectories (`City Center` mean `33.15M` > `Suburb` `25.11M` > `Rural` `16.46M`).

### 3. Model Performance Benchmark (`screenshots/03_model_comparison.png`)
![Day 6 Model Comparison](screenshots/03_model_comparison.png)

| Model | Test MAE | Test RMSE | Test R² | 5-Fold CV R² |
|---|---:|---:|---:|---:|
| Simple LR (`Area` only) | 6,008,382.41 | 7,560,548.81 | 0.5986 | 0.6196 |
| Multiple Linear Regression | 2,188,736.34 | 2,907,633.21 | 0.9406 | 0.9473 |
| **Polynomial Regression (`deg=2`)** | **714,824.89** | **895,626.83** | **0.9944** | **0.9919** |
| Decision Tree (`max_depth=6`) | 2,671,780.36 | 3,496,368.14 | 0.9142 | 0.9406 |
| Random Forest (`200` trees) | 1,478,660.83 | 2,045,631.55 | 0.9706 | 0.9758 |

### 4. Feature Importance & Driver Analysis (`screenshots/04_feature_importance.png`)
![Day 7 Feature Importance](screenshots/04_feature_importance.png)
- Both **Permutation Importance** (Polynomial Regression) and **Random Forest Importance** identify **`Area`** and **`Location`** (`Location_Rural`, `Location_Suburb`) as the dominant price drivers, followed by **`Bedrooms`** and **`Age`**.

---

## Technical Details
- **From-Scratch Algorithms (`NumPy`):** `SimpleLinearRegressionScratch` (covariance/variance closed-form) and `MultipleLinearRegressionScratch` (Normal Equation via `np.linalg.pinv` + standardized Gradient Descent with MSE loss tracking).
- **Scikit-Learn Pipeline:** `SimpleImputer`, `pd.get_dummies(drop_first=True)`, `train_test_split(test_size=0.20, random_state=42)`, `KFold(n_splits=5, shuffle=True, random_state=42)`, `PolynomialFeatures(degree=2)`, `LinearRegression`, `DecisionTreeRegressor`, `RandomForestRegressor`, and `permutation_importance`.
- **Full Evaluation Report:** See [model_evaluation_report.md](model_evaluation_report.md) for complete metric tables, regression coefficients, sample test predictions, and deployment recommendations.

---

## Testing Evidence
The final validation cell in [house_price_prediction.ipynb](house_price_prediction.ipynb) executes automated `assert` checks after training and visualization export:
- **Data Integrity:** `df.shape == (300, 8)`, zero missing values, and exact `240` / `60` train-test split sizes.
- **Scratch vs. `scikit-learn` Equivalence:** `max_diff < 1e-4` (observed `0.00006418`).
- **Model Accuracy Gates:** Verified `Multiple LR R² > 0.90` (`0.9406`), `Random Forest R² > 0.95` (`0.9706`), and `Polynomial Regression R² > 0.99` (`0.9944`).
- **Synthetic Inference Sanity Test:** Verified `predict_house_price(2500, 3, 2, 5, ...)` preserves location pricing hierarchy (`City Center > Suburb > Rural > 0`):
  - `City Center | Apartment` → `30,968,030`
  - `Suburb | House` → `23,968,609`
  - `Rural | Villa` → `16,521,406`
- **Deliverable Export Verification:** Confirmed existence and non-empty file sizes (`> 5 KB`) for `predictions_vs_actual.png` and all 4 charts in `screenshots/`.
