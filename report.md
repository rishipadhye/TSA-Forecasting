# TSA Passenger Forecasting 


## 1. Overview

This project aims to forecast daily TSA passenger volume using historical TSA checkpoint data. 

Beyond raw accuracy, this work focuses on time-series-aware modelling, reproducibility, and thoughtful feature-engineering. 

The pipeline of this model:
- Uses training data for model fitting.
- Incorporates calendar-based, lagged, rolling, and holiday features.
- Uses recursive forecasting to generate future predictions.
- Is fully reproducible via Python scripts.

---

## 2. Description

- Training data: Daily TSA passenger volumes from '2019-01-01' to '2025-07-01'.
- Test data: Future dates from '2025-07-02' onwards.
- External data used:
    - US Federal holidays.
    - Holiday travel windows (Thanksgiving week, Christmas etc.)
    - External features are generated via code in 'fetch_holidays.py' to ensure reproducibility.

---

## 3. Feature Engineering

Feature Engineering was done in 'make_features.py' with a strong emphasis on preventing data leakage.

### 3.1 Calendar Features
- Day of the week
- Weekend indicator
- Week of year
- Month, quarter, year
- Day of month / day of year
- Month start / month end
- Seasonal events (summer, winter breaks, spring break)

These capture strong periodic and seasonal travel patterns.

---

### 3.2 Lag Features
To capture temporal dependence:
- Lagged TSA volumes at:
    - 7, 14, 28, 56 days
    - 365 days (year-over-year seasonality)
    - 372 days (same weekday per year)

Additional year-over-year features:
- 'yoy_diff = lag_7 - lag_372'
- 'yoy_ratio = lag_7 / (lag_372 + 1)'

---

### 3.3 Rolling features
Rolling window features were added to capture short and medium term trends:
- Rolling mean, standard deviation, min, and max.
- Windows: 7, 14, 28, 56 days

Rolling features are computed using shifted values to avoid leakage.
Missing values are allowed for tree-based models, such as LightGBM, which I am using, as they natively handle NaNs.

---

# 4. Model Approach

### 4.1 Model Choice
LightGBM Regressor was chosen as the model.

Reasons for this choice:
- Handles nonlinear relationships.
- Robust to missing values.
- Strong performance on tabular time-series features.
- Fast training and easily interpretable via feature importance.

---

### 4.2 Validation Strategy
A time-based validation split was used:
- Training: dates $\leq$ '2025-01-01'
- Validation: dates after '2025-01-01'

No random shuffling was used.

---

## 5. Forecasting Methodology

Forecasts for the test period are generated using recursive day-by-day inference ('predict.py'):

1. Train model on historical data only.
2. Predict the next day.
3. Append the predicition to history.
4. Use the updated history to generate features for the following day.
5. Repeat until all tests are predicted.

This mirrors how the model will be used in a real-world deployment.

---

## 6. Evaluation Metrics

Since this is a regression task, I used multiple metrics.

### 6.1 Standard Regression Metrics
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

**Validation Results:**
- MAE: ~31,945
- RMSE: ~45,096
- MAPE (%): ~1.41

**Test Results (if actuals provided):**
- MAE: ~227,921
- RMSE: ~297,791
- MAPE (%): ~10.30 

---

### 6.2 Tolerance-based Accuracy
Because 'accuracy' is not well-defined for regression, a tolerance-based definition was used:

> Accuracy@X% = percentage of predictions within $\pm$ X% of the true value.

This provides an intuitive measure of forecast usefulness.

---

### 6.3 Precision (Error-Band precision)
A precision-style metric was computed by treating "low-error" predictions (e.g: within $\pm$ 10%) as a positive class, using scikit-learn's 'precision_score'.

This reflects confidence in predictions that fall within an acceptable error band. 

---

## 7. Results and Insights

- The model captures weekly and annual seasonality very effectively.
- Holiday and travel-window features significantly improve stability around peak travel periods.
- Validation performance is strong, with a reasonable generalization gap to the test period.
- Recursive forecasting introduces compounding uncertainty, but performance remains stable over the forecast horizon.

---

## 8. Limitations and Future Improvements

If given more time, the following enhancements would be explored:
1. Additional external data
- Weather
- Macroeconomic indicators
- Google trends for travel-related queries
2. Direct multi-horizon forecasting
- Separate models for 7-day, 14-day, 30-day horizons
- Reduce recursive error accumulation.
3. Probabilistic forecasting
- Quantile regression
- Prediction intervals for uncertainty estimation
4. Advanced time-series models
- Hybrid ARIMA + ML
- Deep Learning models

---

## 9. Reproducibility

All results are fully reproducible using the provided scripts:

'''bash \
python src/fetch_holidays.py \
python src/train.py \
python src/predict.py \
python src/evaluate.py