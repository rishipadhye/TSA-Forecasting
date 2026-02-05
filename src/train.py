import argparse
import os
import numpy as np
import pandas as pd
from joblib import dump
import matplotlib.pyplot as plt
from make_features import make_features, get_feature_columns, DATE_COL, TARGET_COL

def mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.maximum(1.0, np.abs(y_true))
    return np.mean(np.abs(y_true - y_pred) / denom) * 100.0

def time_split(df, cutoff_date):
    df = df.copy()
    df[DATE_COL] = pd.to_datetime(df[DATE_COL])
    train_df = df[df[DATE_COL] <= cutoff_date].copy()
    val_df = df[df[DATE_COL] > cutoff_date].copy()
    return train_df, val_df

def pick_model(random_state=42):
    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        n_estimators=2500,
        learning_rate=0.02,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.0,
        reg_lambda=1.0,
        random_state=random_state,
        n_jobs=-1
    )
    return model, "lightgbm.LGBMRegressor"

def plot_validation(dates, y_true, y_pred, out_path):
    """
    Saves a line plot of actual vs predicted validation values.
    """
    plt.figure()
    plt.plot(dates, y_true, label="Actual")
    plt.plot(dates, y_pred, label="Predicted")
    plt.title("Validation: Actual vs Predicted")
    plt.xlabel("Date")
    plt.ylabel("TSA Volume")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def plot_feature_importance(model, feature_cols, out_path):
    if not hasattr(model, "feature_importances_"):
        return False
    importances = model.feature_importances_
    if importances is None:
        return False
    order = np.argsort(importances)[::-1][:40]  # Top 40
    top_cols = [feature_cols[i] for i in order]
    top_imp = importances[order]
    plt.figure(figsize=(8, 10))
    plt.barh(top_cols[::-1], top_imp[::-1])
    plt.title("Top Feature Importances")
    plt.xlabel("Importance")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    return True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="data/tsa_train.csv")
    parser.add_argument("--holidays_csv", default=None, help="Optional: data/external/holidays_us.csv")
    parser.add_argument(
        "--cutoff_date",
        default="2025-01-01",
        help="Validation starts AFTER this date. Example: 2025-01-01 means val is 2025-01-02+"
    )
    parser.add_argument("--model_out", default="models/model.joblib")
    parser.add_argument("--plots_dir", default="reports")
    parser.add_argument("--random_state", type=int, default=42)
    args = parser.parse_args()
    train_raw = pd.read_csv(args.train_csv)
    train_raw[DATE_COL] = pd.to_datetime(train_raw[DATE_COL])
    holidays_df = None
    if args.holidays_csv is not None and os.path.exists(args.holidays_csv):
        holidays_df = pd.read_csv(args.holidays_csv)
        holidays_df[DATE_COL] = pd.to_datetime(holidays_df[DATE_COL])
    else:
        if args.holidays_csv is not None:
            print("Note: holidays_csv not found, training without holidays:", args.holidays_csv)
    feat_all = make_features(train_raw, external_df=holidays_df)
    cutoff = pd.to_datetime(args.cutoff_date)
    feat_train, feat_val = time_split(feat_all, cutoff_date=cutoff)
    feature_cols = get_feature_columns(feat_all)
    feat_train = feat_train.dropna(subset=feature_cols + [TARGET_COL])
    feat_val = feat_val.dropna(subset=feature_cols + [TARGET_COL])
    X_train = feat_train[feature_cols]
    y_train = feat_train[TARGET_COL]
    X_val = feat_val[feature_cols]
    y_val = feat_val[TARGET_COL]
    print("Rows: train =", len(X_train), "val =", len(X_val))
    print("Num features:", len(feature_cols))
    model, model_name = pick_model(random_state=args.random_state)
    print("Model:", model_name)
    if model_name.startswith("lightgbm"):
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            eval_metric="l1"
        )
    else:
        model.fit(X_train, y_train)
    y_pred = model.predict(X_val)
    mae = float(np.mean(np.abs(y_val - y_pred)))
    rmse = float(np.sqrt(np.mean((y_val - y_pred) ** 2)))
    mape_val = float(mape(y_val, y_pred))
    print(f"Validation MAE:  {mae:,.2f}")
    print(f"Validation RMSE: {rmse:,.2f}")
    print(f"Validation MAPE: {mape_val:.2f}%")
    out_dir = os.path.dirname(args.model_out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    bundle = {
        "model": model,
        "feature_cols": feature_cols,
        "model_name": model_name,
        "cutoff_date": str(cutoff.date()),
        "date_col": DATE_COL,
        "target_col": TARGET_COL,
    }
    dump(bundle, args.model_out)
    print("Saved model bundle to:", args.model_out)
    os.makedirs(args.plots_dir, exist_ok=True)
    val_plot = os.path.join(args.plots_dir, "validation_actual_vs_pred.png")
    plot_validation(feat_val[DATE_COL], y_val, y_pred, val_plot)
    print("Saved:", val_plot)
    imp_plot = os.path.join(args.plots_dir, "feature_importance.png")
    if plot_feature_importance(model, feature_cols, imp_plot):
        print("Saved:", imp_plot)
    else:
        print("Feature importance not available for this model; skipped.")
    preview_csv = os.path.join(args.plots_dir, "validation_predictions.csv")
    pd.DataFrame({
        DATE_COL: feat_val[DATE_COL].values,
        "actual": y_val.values,
        "predicted": y_pred
    }).to_csv(preview_csv, index=False)
    print("Saved:", preview_csv)

if __name__ == "__main__":
    main()
