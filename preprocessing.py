# Text cleaning and feature engineering used by the classifier and the dashboard.

import re
import pandas as pd


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_prepare(csv_path="threat_reports.csv") -> pd.DataFrame:
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    df["clean_text"] = df["report_text"].apply(clean_text)
    df["date"] = df["timestamp"].dt.date
    df["hour"] = df["timestamp"].dt.hour
    df["weekday"] = df["timestamp"].dt.day_name()

    # numeric severity for the anomaly detection module
    severity_map = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}
    df["severity_score"] = df["severity"].map(severity_map)
    return df


if __name__ == "__main__":
    df = load_and_prepare()
    print(df[["timestamp", "location", "category", "severity", "clean_text"]].head())
