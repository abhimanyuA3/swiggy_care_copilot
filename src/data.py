"""Part A: Data loading, auditing, and cleaning utilities for Swiggy Care Copilot."""
from __future__ import annotations

import os
from typing import Any, Dict

import numpy as np
import pandas as pd


def read_orders(path: str = os.path.join("data", "raw", "orders.csv")) -> pd.DataFrame:
    """Load the orders CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def read_tickets(path: str = os.path.join("data", "raw", "tickets.csv")) -> pd.DataFrame:
    """Load the care tickets CSV file into a pandas DataFrame."""
    return pd.read_csv(path)


def audit_orders(df: pd.DataFrame) -> Dict[str, Any]:
    """Return structural, missingness, duplication, and numeric summary metrics for orders."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_values": df.isna().sum().to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "describe": df.describe(),
    }


def compute_iqr_bounds(series: pd.Series) -> Dict[str, float]:
    """Compute Q1, Q3, IQR, and 1.5*IQR fences for a numeric series."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    return {
        "q1": q1,
        "q3": q3,
        "iqr": iqr,
        "lower_fence": q1 - 1.5 * iqr,
        "upper_fence": q3 + 1.5 * iqr,
    }


def clean_orders(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw orders: deduplicate, parse order_date, impute missing values, and flag high-value outliers."""
    cleaned = df.drop_duplicates(keep="first").copy()

    # Parse order_date explicitly (DD-MM-YYYY in raw data; also tolerate YYYY-MM-DD if already serialized)
    if not pd.api.types.is_datetime64_any_dtype(cleaned["order_date"]):
        sample = str(cleaned["order_date"].dropna().iloc[0]) if len(cleaned["order_date"].dropna()) else ""
        if len(sample) == 10 and sample[2] == "-" and sample[5] == "-":
            cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%d-%m-%Y")
        else:
            cleaned["order_date"] = pd.to_datetime(cleaned["order_date"], format="%Y-%m-%d")

    # Impute missing numeric fields with the median (robust to skew and outliers)
    rating_median = float(cleaned["restaurant_rating"].median()) if cleaned["restaurant_rating"].notna().any() else 4.1
    age_median = float(cleaned["customer_age"].median()) if cleaned["customer_age"].notna().any() else 41.0
    cleaned["restaurant_rating"] = cleaned["restaurant_rating"].fillna(rating_median)
    cleaned["customer_age"] = cleaned["customer_age"].fillna(age_median)

    # Flag order_value_inr outliers using the 1.5 * IQR rule instead of dropping rows
    bounds = compute_iqr_bounds(cleaned["order_value_inr"])
    cleaned["is_high_value_order"] = (
        (cleaned["order_value_inr"] < bounds["lower_fence"])
        | (cleaned["order_value_inr"] > bounds["upper_fence"])
    )

    cleaned = cleaned.reset_index(drop=True)
    return cleaned


if __name__ == "__main__":
    raw_df = read_orders()
    cleaned_df = clean_orders(raw_df)
    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    out_path = os.path.join("data", "processed", "orders_clean.csv")
    cleaned_df.to_csv(out_path, index=False)
    print(f"Saved cleaned orders: {cleaned_df.shape} -> {out_path}")
