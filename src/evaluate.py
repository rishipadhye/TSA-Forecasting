import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score

DATE_COL = "Date"
TARGET_COL = "Volume"

def to_datetime(series):
    return pd.to_datetime(series, errors="coerce")

def mae(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))

def rmse(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(1.0, np.abs(y_true))
    return float(np.mean(np.abs(y_true - y_pred) / denom) * 100.0)

def tolerance_accuracy(y_true, y_pred, tolerance=0.10):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rel_err = np.abs(y_pred - y_true) / np.maximum(1.0, np.abs(y_true))
    return np.mean(rel_err <= tolerance)

def error_band_precision(y_true, y_pred, tolerance=0.10):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rel_err = np.abs(y_pred - y_true) / np.maximum(1.0, np.abs(y_true))
    actual_good = rel_err <= tolerance
    predicted_good = rel_err <= tolerance 
    return precision_score(actual_good, predicted_good)

def ensure_dir(path):
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)

def plot_series(dates, series_list, labels, title, ylab, out_path):
    plt.figure()
    for s, lab in zip(series_list, labels):
        plt.plot(dates, s, label=lab)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(ylab)
    plt.legend()
    plt.tight_layout()
    ensure_dir(out_path)
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_residuals(dates, residuals, title, out_path):
    plt.figure()
    plt.plot(dates, residuals, label="Residual (actual - pred)")
    plt.axhline(0.0, linewidth=1)
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Residual")
    plt.legend()
    plt.tight_layout()
    ensure_dir(out_path)
    plt.savefig(out_path, dpi=150)
    plt.close()

def eval_predictions(df, actual_col, pred_col, label):
    y_true = df[actual_col].values
    y_pred = df[pred_col].values
    mae_val = mae(y_true, y_pred)
    rmse_val = rmse(y_true, y_pred)
    mape_val = mape(y_true, y_pred)
    acc_5 = tolerance_accuracy(y_true, y_pred, tolerance=0.05)
    acc_10 = tolerance_accuracy(y_true, y_pred, tolerance=0.10)
    prec_10 = error_band_precision(y_true, y_pred, tolerance=0.10)

    print(f"\n[{label}]")
    print(f"MAE: {mae_val:,.2f}")
    print(f"RMSE: {rmse_val:,.2f}")
    print(f"MAPE(%): {mape_val:.2f}")
    print(f"Accuracy @ ±5%:  {acc_5:.2f}%")
    print(f"Accuracy @ ±10%: {acc_10:.2f}%")
    print(f"Precision@10%: {prec_10:.2f}")
    return {
        "MAE": mae_val,
        "RMSE": rmse_val,
        "MAPE(%)": mape_val,
        "Accuracy@5%": acc_5,
        "Accuracy@10%": acc_10,
    }

def evaluate_validation(val_csv, out_dir):
    if not os.path.exists(val_csv):
        print("Validation file not found:", val_csv)
        print("Run train.py first to generate reports/validation_predictions.csv")
        return
    df = pd.read_csv(val_csv)
    df[DATE_COL] = to_datetime(df[DATE_COL])
    df = df.sort_values(DATE_COL).reset_index(drop=True)
    if "actual" not in df.columns or "predicted" not in df.columns:
        raise ValueError("validation_predictions.csv must contain columns: Date, actual, predicted")
    eval_predictions(df, "actual", "predicted", "Validation")
    plot_series(
        df[DATE_COL],
        [df["actual"], df["predicted"]],
        ["Actual", "Predicted"],
        "Validation: Actual vs Predicted",
        "TSA Volume",
        os.path.join(out_dir, "val_actual_vs_pred.png"),
    )
    residuals = df["actual"] - df["predicted"]
    plot_residuals(
        df[DATE_COL],
        residuals,
        "Validation Residuals (actual - predicted)",
        os.path.join(out_dir, "val_residuals.png"),
    )

def evaluate_test(test_csv, test_pred_csv, out_dir):
    if not os.path.exists(test_pred_csv):
        print("Test predictions file not found:", test_pred_csv)
        print("Run predict.py first to generate reports/test_predictions.csv")
        return
    pred = pd.read_csv(test_pred_csv)
    pred[DATE_COL] = to_datetime(pred[DATE_COL])
    pred = pred.sort_values(DATE_COL).reset_index(drop=True)
    if "predicted_volume" not in pred.columns:
        raise ValueError("test_predictions.csv must contain columns: Date, predicted_volume")
    plot_series(
        pred[DATE_COL],
        [pred["predicted_volume"]],
        ["Predicted"],
        "Test Forecast (Predicted Only)",
        "TSA Volume",
        os.path.join(out_dir, "test_forecast.png"),
    )
    if test_csv is None or (not os.path.exists(test_csv)):
        print("\n[Test] No test_csv provided/found; skipping metric evaluation against actuals.")
        return
    test = pd.read_csv(test_csv)
    test[DATE_COL] = to_datetime(test[DATE_COL])
    test = test.sort_values(DATE_COL).reset_index(drop=True)
    if TARGET_COL not in test.columns:
        print("\n[Test] tsa_test.csv has no Volume column; skipping metric evaluation.")
        return
    merged = pred.merge(test[[DATE_COL, TARGET_COL]], on=DATE_COL, how="left")
    if merged[TARGET_COL].isna().all():
        print("\n[Test] No actual Volume values matched on Date; skipping metric evaluation.")
        return
    merged = merged.dropna(subset=[TARGET_COL])
    eval_predictions(
        merged.rename(columns={TARGET_COL: "actual"}),
        "actual",
        "predicted_volume",
        "Test (if provided actuals)"
    )
    plot_series(
        merged[DATE_COL],
        [merged[TARGET_COL], merged["predicted_volume"]],
        ["Actual", "Predicted"],
        "Test: Actual vs Predicted",
        "TSA Volume",
        os.path.join(out_dir, "test_pred_vs_actual.png"),
    )
    residuals = merged[TARGET_COL] - merged["predicted_volume"]
    plot_residuals(
        merged[DATE_COL],
        residuals,
        "Test Residuals (actual - predicted)",
        os.path.join(out_dir, "test_residuals.png"),
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--val_csv", default="reports/validation_predictions.csv")
    parser.add_argument("--test_pred_csv", default="reports/test_predictions.csv")
    parser.add_argument("--test_csv", default="data/tsa_test.csv")
    parser.add_argument("--out_dir", default="reports")
    args = parser.parse_args()
    evaluate_validation(args.val_csv, args.out_dir)
    evaluate_test(args.test_csv, args.test_pred_csv, args.out_dir)
    print("\nSaved plots to:", args.out_dir)

if __name__ == "__main__":
    main()