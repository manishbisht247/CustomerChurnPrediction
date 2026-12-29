"""Serializable feature preparation shared by training and inference."""

import re

import pandas as pd


def normalize_column_name(name: object) -> str:
    """Convert a source column name to a stable snake_case identifier."""
    normalized = re.sub(r"\W+", "_", str(name).strip().lower())
    return re.sub(r"_+", "_", normalized).strip("_")


def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize columns and apply the feature engineering used by the model."""
    features = data.copy()
    features.columns = [normalize_column_name(column) for column in features.columns]
    if len(set(features.columns)) != len(features.columns):
        raise ValueError("Feature column names are not unique after normalization")
    features = features.drop(columns=["churn"], errors="ignore")
    features = features.drop(
        columns=[
            "total_day_charge",
            "total_eve_charge",
            "total_night_charge",
            "total_intl_charge",
            "state",
            "area_code",
        ],
        errors="ignore",
    )
    features["minutes_per_day_call"] = features["total_day_minutes"] / (
        features["total_day_calls"] + 1
    )
    features["minutes_per_eve_call"] = features["total_eve_minutes"] / (
        features["total_eve_calls"] + 1
    )
    features["minutes_per_night_call"] = features["total_night_minutes"] / (
        features["total_night_calls"] + 1
    )
    features["total_minutes"] = (
        features["total_day_minutes"]
        + features["total_eve_minutes"]
        + features["total_night_minutes"]
    )
    features["total_calls"] = (
        features["total_day_calls"]
        + features["total_eve_calls"]
        + features["total_night_calls"]
    )
    features["high_service_calls"] = (
        features["customer_service_calls"] >= 4
    ).astype(int)
    features["day_minutes_ratio"] = features["total_day_minutes"] / (
        features["total_minutes"] + 1
    )
    return features
