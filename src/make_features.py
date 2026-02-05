import numpy as np
import pandas as pd

DATE_COL = "Date"
TARGET_COL = "Volume"

LAGS = [7, 14, 28, 56, 365]
ROLL_WINDOWS = [7, 14, 28, 56]

def to_datetime(series):
    return pd.to_datetime(series, errors="coerce")

def ensure_sorted(df):
    df = df.copy()
    df[DATE_COL] = to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL)
    df = df.reset_index(drop=True)
    return df

def enforce_daily_index(df):
    df = df.copy()
    df[DATE_COL] = to_datetime(df[DATE_COL])

    start = df[DATE_COL].min()
    end = df[DATE_COL].max()
    full_range = pd.date_range(start, end, freq="D")

    df = (
        df.set_index(DATE_COL)
          .reindex(full_range)
          .reset_index()
          .rename(columns={"index": DATE_COL})
    )
    return df

def add_calendar_features(df):
    df = df.copy()
    d = to_datetime(df[DATE_COL])

    df["day_of_week"] = d.dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["week_of_year"] = d.dt.isocalendar().week.astype(int)

    df["month"] = d.dt.month
    df["quarter"] = d.dt.quarter
    df["day_of_month"] = d.dt.day
    df["day_of_year"] = d.dt.dayofyear
    df["year"] = d.dt.year

    df["is_month_start"] = d.dt.is_month_start.astype(int)
    df["is_month_end"] = d.dt.is_month_end.astype(int)

    # Simple, explainable travel season proxies
    df["is_summer"] = d.dt.month.isin([6, 7, 8]).astype(int)
    df["is_winter_break"] = d.dt.month.isin([12, 1]).astype(int)
    df["is_spring_break_proxy"] = d.dt.month.isin([3]).astype(int)

    return df


def add_lag_features(df):
    df = df.copy()

    for lag in LAGS:
        df[f"lag_{lag}"] = df[TARGET_COL].shift(lag)

    # Same weekday last year (365 + 7)
    df["lag_372"] = df[TARGET_COL].shift(372)
    df["yoy_diff"] = df["lag_7"] - df["lag_372"]
    df["yoy_ratio"] = df["lag_7"] / (df["lag_372"] + 1)

    return df


def add_rolling_features(df):
    df = df.copy()
    s = df[TARGET_COL]

    for w in ROLL_WINDOWS:
        min_p = max(2, w // 3)
        df[f"roll_mean_{w}"] = s.shift(1).rolling(w).mean()
        df[f"roll_std_{w}"] = s.shift(1).rolling(w).std()
        df[f"roll_min_{w}"] = s.shift(1).rolling(w).min()
        df[f"roll_max_{w}"] = s.shift(1).rolling(w).max()

    df["diff_1"] = s.diff(1)
    df["diff_7"] = s.diff(7)

    return df

def make_features(df, external_df=None):
    df = ensure_sorted(df)
    df = enforce_daily_index(df)

    # Merge external features if provided
    if external_df is not None:
        ext = external_df.copy()
        ext[DATE_COL] = to_datetime(ext[DATE_COL])
        df = df.merge(ext, on=DATE_COL, how="left")

    df = add_calendar_features(df)

    if TARGET_COL in df.columns:
        df = add_lag_features(df)
        df = add_rolling_features(df)

    return df


def get_feature_columns(df):
    exclude = {DATE_COL, TARGET_COL}
    features = []

    for col in df.columns:
        if col not in exclude and pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)

    return features


def split_xy(df):
    features = get_feature_columns(df)
    df = df.dropna(subset=features + [TARGET_COL])

    X = df[features]
    y = df[TARGET_COL]

    return X, y
