import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from joblib import load
from make_features import make_features, DATE_COL, TARGET_COL

def to_datetime(series):
    return pd.to_datetime(series, errors="coerce")

def plot_predictions(dates, preds, actual=None, out_path=None):
    plt.figure()
    plt.plot(dates, preds, label="Predicted")
    if actual is not None:
        plt.plot(dates, actual, label="Actual")
    plt.title("TSA Forecast")
    plt.xlabel("Date")
    plt.ylabel("TSA Volume")
    plt.legend()
    plt.tight_layout()
    if out_path is not None:
        plt.savefig(out_path, dpi=150)
        plt.close()
    else:
        plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="data/tsa_train.csv")
    parser.add_argument("--test_csv", default="data/tsa_test.csv")
    parser.add_argument("--holidays_csv", default=None, help="Optional: data/external/holidays_us.csv")
    parser.add_argument("--model_path", default="models/model.joblib")
    parser.add_argument("--out_csv", default="reports/test_predictions.csv")
    parser.add_argument("--plot_path", default="reports/test_predictions_plot.png")
    args = parser.parse_args()
    bundle = load(args.model_path)
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    train_df = pd.read_csv(args.train_csv)
    test_df = pd.read_csv(args.test_csv)
    train_df[DATE_COL] = to_datetime(train_df[DATE_COL])
    test_df[DATE_COL] = to_datetime(test_df[DATE_COL])
    train_df = train_df.sort_values(DATE_COL).reset_index(drop=True)
    test_df = test_df.sort_values(DATE_COL).reset_index(drop=True)
    test_actual = None
    if TARGET_COL in test_df.columns:
        test_actual = test_df[TARGET_COL].copy()
    test_future = pd.DataFrame({
        DATE_COL: test_df[DATE_COL].values,
        TARGET_COL: np.nan
    })
    holidays_df = None
    if args.holidays_csv is not None and os.path.exists(args.holidays_csv):
        holidays_df = pd.read_csv(args.holidays_csv)
        holidays_df[DATE_COL] = to_datetime(holidays_df[DATE_COL])
    history = pd.concat([train_df[[DATE_COL, TARGET_COL]], test_future], ignore_index=True)
    history = history.sort_values(DATE_COL).reset_index(drop=True)
    preds = []
    forecast_dates = list(test_future[DATE_COL].values)
    for d in forecast_dates:
        feat = make_features(history, external_df=holidays_df)
        row = feat[feat[DATE_COL] == d]
        if len(row) != 1:
            raise ValueError("Could not find exactly one feature row for date: %s" % str(d))
        X_row = row[feature_cols]
        model_name = bundle.get("model_name", "")
        if X_row.isna().any(axis=1).iloc[0]:
            if str(model_name).startswith("lightgbm"):
                pass
            else:
                X_row = X_row.fillna(0)
        y_hat = float(model.predict(X_row)[0])
        preds.append(y_hat)
        history.loc[history[DATE_COL] == d, TARGET_COL] = y_hat
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)

    out = pd.DataFrame({
        DATE_COL: forecast_dates,
        "predicted_volume": preds
    })
    out.to_csv(args.out_csv, index=False)
    print("Wrote predictions to:", args.out_csv)
    os.makedirs(os.path.dirname(args.plot_path) or ".", exist_ok=True)
    if test_actual is not None:
        plot_predictions(forecast_dates, preds, actual=test_actual.values, out_path=args.plot_path)
    else:
        plot_predictions(forecast_dates, preds, actual=None, out_path=args.plot_path)
    print("Saved plot to:", args.plot_path)

if __name__ == "__main__":
    main()
