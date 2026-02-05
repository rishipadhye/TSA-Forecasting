import argparse
import os
import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

DATE_COL = "Date"

def to_datetime(series):
    return pd.to_datetime(series, errors="coerce")

def load_date_range(train_csv, test_csv, date_col=DATE_COL, buffer_days=30):
    train = pd.read_csv(train_csv)
    test = pd.read_csv(test_csv)
    train[date_col] = to_datetime(train[date_col])
    test[date_col] = to_datetime(test[date_col])
    start = min(train[date_col].min(), test[date_col].min()) - pd.Timedelta(days=buffer_days)
    end = max(train[date_col].max(), test[date_col].max()) + pd.Timedelta(days=buffer_days)
    dates = pd.date_range(start, end, freq="D")
    return pd.DataFrame({date_col: dates})

def build_federal_holidays(df_dates, date_col=DATE_COL):
    df = df_dates.copy()
    cal = USFederalHolidayCalendar()
    hol = cal.holidays(start=df[date_col].min(), end=df[date_col].max())
    hol = pd.Series(hol)
    hol_dt = pd.to_datetime(hol.dt.date)  # normalize to date
    df["is_federal_holiday"] = df[date_col].dt.normalize().isin(hol_dt).astype(int)
    return df

def add_holiday_proximity(df, holiday_flag_col="is_federal_holiday", date_col=DATE_COL):
    out = df.copy()
    out = out.sort_values(date_col).reset_index(drop=True)
    holiday_dates = out.loc[out[holiday_flag_col] == 1, date_col].dt.normalize().to_list()
    if len(holiday_dates) == 0:
        out["days_to_next_holiday"] = np.nan
        out["days_since_prev_holiday"] = np.nan
        return out
    holiday_dates = pd.to_datetime(pd.Series(holiday_dates)).sort_values().reset_index(drop=True)
    dates = out[date_col].dt.normalize().to_numpy()
    hol_np = holiday_dates.to_numpy()
    idx_next = np.searchsorted(hol_np, dates, side="left")
    idx_prev = np.searchsorted(hol_np, dates, side="right") - 1
    days_to_next = []
    days_since_prev = []
    for i, d in enumerate(dates):
        if idx_next[i] >= len(hol_np):
            days_to_next.append(np.nan)
        else:
            days_to_next.append(int((hol_np[idx_next[i]] - d).astype("timedelta64[D]") / np.timedelta64(1, "D")))

        if idx_prev[i] < 0:
            days_since_prev.append(np.nan)
        else:
            days_since_prev.append(int((d - hol_np[idx_prev[i]]).astype("timedelta64[D]") / np.timedelta64(1, "D")))
    out["days_to_next_holiday"] = days_to_next
    out["days_since_prev_holiday"] = days_since_prev
    return out

def nth_weekday_of_month(year, month, weekday, n):
    first = pd.Timestamp(year=year, month=month, day=1)
    offset = (weekday - first.dayofweek) % 7
    day = 1 + offset + (n - 1) * 7
    return pd.Timestamp(year=year, month=month, day=day)

def last_weekday_of_month(year, month, weekday):
    last = (pd.Timestamp(year=year, month=month, day=1) + pd.offsets.MonthEnd(1)).normalize()
    offset = (last.dayofweek - weekday) % 7
    return (last - pd.Timedelta(days=offset)).normalize()

def thanksgiving_date(year):
    return nth_weekday_of_month(year, 11, weekday=3, n=4)  

def memorial_day_date(year):
    return last_weekday_of_month(year, 5, weekday=0)  

def labor_day_date(year):
    return nth_weekday_of_month(year, 9, weekday=0, n=1)  

def add_travel_windows(df, date_col=DATE_COL):
    out = df.copy()
    out[date_col] = to_datetime(out[date_col])
    years = out[date_col].dt.year.unique()

    out["thanksgiving_week"] = 0
    out["xmas_newyear_window"] = 0
    out["memorial_day_window"] = 0
    out["july4_window"] = 0
    out["labor_day_window"] = 0
    norm = out[date_col].dt.normalize()
    for y in years:
        tg = thanksgiving_date(int(y))
        tg_monday = (tg - pd.Timedelta(days=tg.dayofweek)).normalize()
        tg_sunday = (tg_monday + pd.Timedelta(days=6)).normalize()
        out.loc[(norm >= tg_monday) & (norm <= tg_sunday), "thanksgiving_week"] = 1
        dec20 = pd.Timestamp(year=int(y), month=12, day=20).normalize()
        jan5_next = pd.Timestamp(year=int(y) + 1, month=1, day=5).normalize()
        out.loc[(norm >= dec20) & (norm <= jan5_next), "xmas_newyear_window"] = 1
        md = memorial_day_date(int(y)).normalize()
        md_start = (md - pd.Timedelta(days=3)).normalize()  # Friday
        out.loc[(norm >= md_start) & (norm <= md), "memorial_day_window"] = 1
        j2 = pd.Timestamp(year=int(y), month=7, day=2).normalize()
        j6 = pd.Timestamp(year=int(y), month=7, day=6).normalize()
        out.loc[(norm >= j2) & (norm <= j6), "july4_window"] = 1
        ld = labor_day_date(int(y)).normalize()
        ld_start = (ld - pd.Timedelta(days=3)).normalize()  # Friday
        out.loc[(norm >= ld_start) & (norm <= ld), "labor_day_window"] = 1
    out["is_major_travel_window"] = (
        (out["thanksgiving_week"] == 1)
        | (out["xmas_newyear_window"] == 1)
        | (out["memorial_day_window"] == 1)
        | (out["july4_window"] == 1)
        | (out["labor_day_window"] == 1)
    ).astype(int)
    return out
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_csv", default="data/tsa_train.csv")
    parser.add_argument("--test_csv", default="data/tsa_test.csv")
    parser.add_argument("--out_csv", default="data/external/holidays_us.csv")
    parser.add_argument("--buffer_days", type=int, default=30)
    args = parser.parse_args()
    df_dates = load_date_range(args.train_csv, args.test_csv, buffer_days=args.buffer_days)
    df = build_federal_holidays(df_dates)
    df = add_holiday_proximity(df, holiday_flag_col="is_federal_holiday")
    df = add_travel_windows(df)
    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print("Wrote:", args.out_csv)
    print("Rows:", len(df), "| Columns:", list(df.columns))

if __name__ == "__main__":
    main()
