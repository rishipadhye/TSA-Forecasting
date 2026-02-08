# TSA Passenger Forecasting

**Intermediate Technical Assessment – Time Series & Machine Learning**

This repository contains a fully reproducible pipeline for forecasting daily TSA passenger volumes using historical data, engineered time-series features, and gradient boosting models.  
The focus of this project is on **feature engineering, methodology, and reproducibility**, rather than purely optimizing accuracy.

---

## Project Structure

TSA-Forecasting/
│
├── data/
│ ├── tsa_train.csv # Historical TSA passenger volumes
│ ├── tsa_test.csv # Future dates for forecasting
│ └── external/
│ └── holidays_us.csv # Generated holiday & travel window features
│
├── src/
│ ├── make_features.py # Core feature engineering logic
│ ├── fetch_holidays.py # External holiday feature generation
│ ├── train.py # Model training + validation
│ ├── predict.py # Recursive forecasting on test dates
│ ├── evaluate.py # Metrics and visualization
│ ├── models/
│ │ └── model.joblib # Trained model bundle
│ └── reports/
│ ├── validation_predictions.csv
│ ├── test_predictions.csv
│ ├── validation_actual_vs_pred.png
│ ├── test_predictions_plot.png
│ └── feature_importance.png
│
├── report.md 
└── README.md


---

## Modeling Overview

### Goal
Forecast daily TSA passenger volumes using historical trends, seasonality, and external signals.

### Approach
- Time-series–aware feature engineering
- Tree-based gradient boosting (LightGBM)
- Recursive day-by-day forecasting for future dates
- No test data leakage (honor system compliant)

---

## Feature Engineering

Features are generated in `make_features.py` and include:

### Calendar & Seasonality
- Day of week, month, quarter, year
- Weekend indicators
- Month start/end
- Seasonal proxies (summer, winter break)

### Lagged & Rolling Features
- Lagged passenger volumes (7, 14, 28, 56, 365, 372 days)
- Rolling statistics (mean, std, min, max)
- Year-over-year differences and ratios

All lagged and rolling features are **shifted** to prevent leakage.

### External Data (Reproducible)
Generated via `fetch_holidays.py`:
- US Federal holidays
- Days to next / since previous holiday
- Major travel windows (Thanksgiving, Christmas/New Year, July 4th, etc.)

---

## Model

- LightGBM Regressor  

Why LightGBM?
- Handles nonlinear relationships well
- Robust to missing values
- Strong performance on tabular time-series features
- Fast and interpretable via feature importance

---

## Validation Strategy

- **Time-based split** (no random shuffling)
- Training: show historical dates
- Validation: later dates within the training range
- Prevents information leakage and mirrors real-world usage

---

## Forecasting Method

Forecasts are generated using **recursive inference** (`predict.py`):

1. Predict the next day
2. Append prediction to history
3. Recompute features
4. Predict the following day
5. Repeat until all future dates are forecasted

This simulates real production forecasting behavior.

---

## Evaluation Metrics

Since this is a regression task, multiple metrics are used:

- **MAE** – Mean Absolute Error
- **RMSE** – Root Mean Squared Error
- **MAPE** – Mean Absolute Percentage Error
- **Tolerance-based accuracy** (percentage of predictions within ±X%)
- **Precision (error-band precision)** using scikit-learn

Evaluation results and plots are generated via `evaluate.py`.

---

## How to Run the Project

### 1. Install dependencies
```bash
pip install pandas numpy matplotlib joblib scikit-learn lightgbm

python src/fetch_holidays.py \
  --train_csv data/tsa_train.csv \
  --test_csv data/tsa_test.csv \
  --out_csv data/external/holidays_us.csv

python src/train.py \
  --train_csv data/tsa_train.csv \
  --holidays_csv data/external/holidays_us.csv \
  --model_out src/models/model.joblib \
  --plots_dir src/reports

python src/predict.py \
  --train_csv data/tsa_train.csv \
  --test_csv data/tsa_test.csv \
  --model_path src/models/model.joblib \
  --holidays_csv data/external/holidays_us.csv \
  --out_csv src/reports/test_predictions.csv \
  --plot_path src/reports/test_predictions_plot.png

python src/evaluate.py \
  --val_csv src/reports/validation_predictions.csv \
  --test_pred_csv src/reports/test_predictions.csv \
  --test_csv data/tsa_test.csv \
  --out_dir src/reports

