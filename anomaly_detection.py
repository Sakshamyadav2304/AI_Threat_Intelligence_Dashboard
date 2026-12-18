# Finds days with unusual report activity using two methods:
# 1. Rolling Z-score on daily report count
# 2. Isolation Forest on daily report count and average severity

import pandas as pd
from sklearn.ensemble import IsolationForest

from preprocessing import load_and_prepare


def daily_counts(df: pd.DataFrame) -> pd.DataFrame:
    daily = df.groupby("date").agg(
        report_count=("id", "count"),
        avg_severity=("severity_score", "mean"),
    )
    daily.index = pd.to_datetime(daily.index)

    # add missing dates with 0 reports so every day in the range is present
    all_days = pd.date_range(daily.index.min(), daily.index.max())
    daily = daily.reindex(all_days, fill_value=0)
    daily.index.name = "date"
    daily = daily.reset_index()
    return daily


def zscore_anomalies(daily: pd.DataFrame, window=7, threshold=2.0) -> pd.DataFrame:
    daily = daily.copy()
    # shift(1) so each day is compared with the previous 7 days only, not including itself
    daily["rolling_mean"] = daily["report_count"].rolling(window, min_periods=3).mean().shift(1)
    daily["rolling_std"] = daily["report_count"].rolling(window, min_periods=3).std().shift(1)
    daily["zscore"] = (daily["report_count"] - daily["rolling_mean"]) / daily["rolling_std"].replace(0, float("nan"))
    daily["is_anomaly_zscore"] = daily["zscore"].abs() > threshold
    return daily


def isolation_forest_anomalies(daily: pd.DataFrame, contamination=0.07) -> pd.DataFrame:
    daily = daily.copy()
    features = daily[["report_count", "avg_severity"]].fillna(0)
    model = IsolationForest(contamination=contamination, random_state=42)
    daily["is_anomaly_iforest"] = model.fit_predict(features) == -1
    return daily


if __name__ == "__main__":
    df = load_and_prepare()
    daily = daily_counts(df)
    daily = zscore_anomalies(daily)
    daily = isolation_forest_anomalies(daily)

    flagged = daily[daily["is_anomaly_zscore"] | daily["is_anomaly_iforest"]]
    print(f"Flagged {len(flagged)} anomalous days out of {len(daily)}")
    print(flagged[["date", "report_count", "avg_severity", "is_anomaly_zscore", "is_anomaly_iforest"]])
