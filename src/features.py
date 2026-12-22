"""Part A: Feature engineering for Swiggy Care Copilot orders."""
from __future__ import annotations

import os
from typing import Dict, List

import numpy as np
import pandas as pd

DISTANCE_BINS: List[float] = [0.0, 3.0, 6.0, 9.0, float("inf")]
DISTANCE_LABELS: List[str] = ["short", "medium", "long", "very_long"]

MEMBERSHIP_ORDER: Dict[str, int] = {"Basic": 0, "Silver": 1, "Gold": 2}

ONE_HOT_CATEGORIES: Dict[str, List[str]] = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": [
        "Biryani",
        "Chinese",
        "Desserts",
        "Fast Food",
        "North Indian",
        "South Indian",
    ],
    "payment_mode": ["Card", "Cash on Delivery", "UPI", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build deterministic order-level features from a cleaned orders DataFrame."""
    feat = df.copy()

    # Ensure order_date is datetime even if loaded back from CSV
    if not pd.api.types.is_datetime64_any_dtype(feat["order_date"]):
        feat["order_date"] = pd.to_datetime(feat["order_date"])

    # Date-time features
    feat["order_month"] = feat["order_date"].dt.month.astype(int)
    feat["order_dayofweek"] = feat["order_date"].dt.day_of_week.astype(int)
    feat["is_weekend"] = (feat["order_dayofweek"] >= 5).astype(int)

    # Derived delivery and monetary features
    feat["delay_min"] = (feat["actual_delivery_min"] - feat["promised_eta_min"]).astype(float)
    feat["delay_ratio"] = feat["delay_min"] / feat["promised_eta_min"].replace(0, np.nan)
    feat["delay_ratio"] = feat["delay_ratio"].fillna(0.0)
    feat["value_per_item"] = feat["order_value_inr"] / feat["items_count"].replace(0, np.nan)
    feat["value_per_item"] = feat["value_per_item"].fillna(0.0)

    # Distance bands covering [0, inf) so every order lands in a band
    feat["distance_band"] = pd.cut(
        feat["delivery_distance_km"],
        bins=DISTANCE_BINS,
        labels=DISTANCE_LABELS,
        include_lowest=True,
        right=True,
    ).astype(str)

    # Ordinal encoding for membership_level preserving Basic < Silver < Gold
    feat["membership_level_code"] = feat["membership_level"].map(MEMBERSHIP_ORDER).astype(int)

    # Deterministic one-hot columns for nominal attributes (works identically for 1 row or N rows)
    for col, categories in ONE_HOT_CATEGORIES.items():
        for cat in categories:
            feat[f"{col}_{cat}"] = (feat[col] == cat).astype(int)

    # Convert boolean flag to int for downstream numeric pipelines while keeping compatibility
    if "is_high_value_order" in feat.columns:
        feat["is_high_value_order"] = feat["is_high_value_order"].astype(bool)

    return feat


SEGMENT_VALUES: List[int] = [0, 1, 2]

DROP_FOR_MODEL: List[str] = [
    "order_id",
    "customer_id",
    "order_date",
    "refund_requested",
    "city",
    "city_tier",
    "cuisine_category",
    "membership_level",
    "payment_mode",
    "weather",
    "distance_band",
    "segment",
]


def prepare_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Convert a segmented order-features DataFrame into a fixed numeric feature matrix X."""
    work = df.copy()
    if "is_high_value_order" in work.columns:
        work["is_high_value_order"] = work["is_high_value_order"].astype(int)

    for band in DISTANCE_LABELS:
        work[f"distance_band_{band}"] = (work["distance_band"].astype(str) == band).astype(int)

    for seg in SEGMENT_VALUES:
        work[f"segment_{seg}"] = (work["segment"].astype(int) == seg).astype(int)

    feature_cols = [c for c in work.columns if c not in DROP_FOR_MODEL]
    return work[feature_cols].astype(float)


if __name__ == "__main__":
    clean_path = os.path.join("data", "processed", "orders_clean.csv")
    clean_df = pd.read_csv(clean_path)
    features_df = build_features(clean_df)
    out_path = os.path.join("data", "processed", "orders_features.csv")
    features_df.to_csv(out_path, index=False)
    print(f"Saved features: {features_df.shape} -> {out_path}")
