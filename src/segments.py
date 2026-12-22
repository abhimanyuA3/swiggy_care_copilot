"""Part B: Customer segmentation with K-Means for Swiggy Care Copilot."""
from __future__ import annotations

import os
from typing import Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

SEGMENT_COLS: List[str] = [
    "orders_last_90d",
    "avg_order_value_inr",
    "customer_tenure_days",
]
CHOSEN_K: int = 3


def build_customer_table(orders_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate orders to one row per customer_id with segmentation features."""
    cust = (
        orders_df.groupby("customer_id", as_index=False)[SEGMENT_COLS]
        .first()
        .sort_values("customer_id")
        .reset_index(drop=True)
    )
    return cust


def evaluate_k_range(
    scaled_x: np.ndarray, k_min: int = 2, k_max: int = 6
) -> List[Dict[str, float]]:
    """Run K-Means across K=k_min..k_max and record inertia and silhouette score."""
    results = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = km.fit_predict(scaled_x)
        sil = float(silhouette_score(scaled_x, labels))
        results.append(
            {
                "k": int(k),
                "inertia": float(km.inertia_),
                "silhouette": sil,
            }
        )
    return results


def run_segmentation(
    features_path: str = os.path.join("data", "processed", "orders_features.csv"),
    k: int = CHOSEN_K,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, List[Dict[str, float]]]:
    """Fit customer segments, join onto orders_features, and persist outputs."""
    orders_df = pd.read_csv(features_path)
    cust_df = build_customer_table(orders_df)

    scaler = StandardScaler()
    scaled_x = scaler.fit_transform(cust_df[SEGMENT_COLS])

    k_eval = evaluate_k_range(scaled_x, k_min=2, k_max=6)

    final_km = KMeans(n_clusters=k, random_state=42, n_init=10)
    cust_df["segment"] = final_km.fit_predict(scaled_x).astype(int)

    cust_segments = cust_df[["customer_id", "segment"]].copy()
    orders_model = orders_df.merge(cust_segments, on="customer_id", how="left")

    # Segment profile summary
    cust_stats = (
        cust_df.groupby("segment")
        .agg(
            customers=("customer_id", "count"),
            mean_orders_last_90d=("orders_last_90d", "mean"),
            mean_avg_order_value_inr=("avg_order_value_inr", "mean"),
            mean_customer_tenure_days=("customer_tenure_days", "mean"),
        )
        .reset_index()
    )
    order_stats = (
        orders_model.groupby("segment")
        .agg(orders=("order_id", "count"), order_refund_rate=("refund_requested", "mean"))
        .reset_index()
    )
    profile_df = cust_stats.merge(order_stats, on="segment")

    os.makedirs(os.path.join("data", "processed"), exist_ok=True)
    os.makedirs("models", exist_ok=True)

    orders_model.to_csv(os.path.join("data", "processed", "orders_model.csv"), index=False)
    cust_segments.to_csv(os.path.join("data", "processed", "customer_segments.csv"), index=False)
    joblib.dump(
        {"scaler": scaler, "kmeans": final_km, "feature_cols": SEGMENT_COLS, "k": k},
        os.path.join("models", "segmenter.pkl"),
    )

    return orders_model, cust_segments, profile_df, k_eval


if __name__ == "__main__":
    orders_model, cust_seg, profile, k_eval = run_segmentation()
    print(f"Customers: {len(cust_seg)}, Orders: {orders_model.shape}")
    print("\nK-Means evaluation (K=2..6):")
    for row in k_eval:
        print(f"  K={row['k']}: inertia={row['inertia']:.2f}, silhouette={row['silhouette']:.4f}")
    print("\nSegment profile (K=3):")
    print(profile.to_string(index=False))
