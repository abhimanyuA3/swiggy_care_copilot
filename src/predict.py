"""Parts B and F: Real-time and batch refund-risk inference for Swiggy Care Copilot."""
from __future__ import annotations

import os
import time
from typing import Any, Dict, Union

import joblib
import numpy as np
import pandas as pd

from src.data import compute_iqr_bounds
from src.features import build_features, prepare_model_features
from src.segments import SEGMENT_COLS

RISK_THRESHOLD: float = 0.2

DEFAULT_SEGMENTS_CSV = os.path.join("data", "processed", "customer_segments.csv")
DEFAULT_SEGMENTER_PKL = os.path.join("models", "segmenter.pkl")
DEFAULT_CLEAN_CSV = os.path.join("data", "processed", "orders_clean.csv")

_MODEL_CACHE: Dict[str, Any] = {}
_SEG_LOOKUP_CACHE: Dict[str, int] | None = None
_SEGMENTER_CACHE: Dict[str, Any] | None = None
_UPPER_VALUE_FENCE: float | None = None


def load_model(version: str = "v2") -> Any:
    """Load serialized refund-risk model ('v1' or 'v2') using joblib."""
    norm = version.lower().strip()
    if norm in ("v1", "model_v1", "model_v1.pkl"):
        path = os.path.join("models", "model_v1.pkl")
    elif norm in ("v2", "model_v2", "model_v2.pkl"):
        path = os.path.join("models", "model_v2.pkl")
    else:
        raise ValueError(f"Unknown model version '{version}'. Expected 'v1' or 'v2'.")

    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = joblib.load(path)
    return _MODEL_CACHE[path]


def _get_segment_lookup() -> Dict[str, int]:
    """Load customer_id -> segment mapping from data/processed/customer_segments.csv."""
    global _SEG_LOOKUP_CACHE
    if _SEG_LOOKUP_CACHE is None:
        seg_df = pd.read_csv(DEFAULT_SEGMENTS_CSV)
        _SEG_LOOKUP_CACHE = dict(zip(seg_df["customer_id"], seg_df["segment"].astype(int)))
    return _SEG_LOOKUP_CACHE


def _get_segmenter() -> Dict[str, Any]:
    """Load fallback K-Means segmenter bundle for unseen customers."""
    global _SEGMENTER_CACHE
    if _SEGMENTER_CACHE is None:
        _SEGMENTER_CACHE = joblib.load(DEFAULT_SEGMENTER_PKL)
    return _SEGMENTER_CACHE


def _get_upper_value_fence() -> float:
    """Compute or cache the clean dataset upper IQR fence for order_value_inr."""
    global _UPPER_VALUE_FENCE
    if _UPPER_VALUE_FENCE is None:
        if os.path.exists(DEFAULT_CLEAN_CSV):
            df_c = pd.read_csv(DEFAULT_CLEAN_CSV, usecols=["order_value_inr"])
            _UPPER_VALUE_FENCE = compute_iqr_bounds(df_c["order_value_inr"])["upper_fence"]
        else:
            _UPPER_VALUE_FENCE = 705.0
    return _UPPER_VALUE_FENCE


def _attach_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Attach customer segments via lookup, falling back to segmenter.pkl if unseen."""
    out = df.copy()
    seg_map = _get_segment_lookup()
    mapped = out["customer_id"].map(seg_map)
    if mapped.isna().any():
        bundle = _get_segmenter()
        missing_mask = mapped.isna()
        scaled = bundle["scaler"].transform(out.loc[missing_mask, SEGMENT_COLS])
        mapped.loc[missing_mask] = bundle["kmeans"].predict(scaled)
    out["segment"] = mapped.astype(int)
    return out


def _prepare_inference_matrix(df: pd.DataFrame, model: Any) -> pd.DataFrame:
    """Build Part A features, attach segments, and align columns to the model."""
    work = df.copy()
    if "is_high_value_order" not in work.columns:
        fence = _get_upper_value_fence()
        work["is_high_value_order"] = work["order_value_inr"] > fence
    feat_df = build_features(work)
    seg_df = _attach_segments(feat_df)
    X = prepare_model_features(seg_df)
    if hasattr(model, "feature_names_in_"):
        X = X[list(model.feature_names_in_)]
    return X


def predict_one(order_dict: Dict[str, Any], version: str = "v2") -> float:
    """Predict refund-request probability for a single cleaned order dictionary."""
    model = load_model(version)
    df = pd.DataFrame([order_dict])
    X = _prepare_inference_matrix(df, model)
    return float(model.predict_proba(X)[0, 1])


def predict_batch(
    input_csv: str,
    output_csv: str | None = None,
    version: str = "v2",
) -> pd.DataFrame:
    """Predict refund-request probabilities for all orders in input_csv."""
    model = load_model(version)
    df = pd.read_csv(input_csv)
    X = _prepare_inference_matrix(df, model)
    probs = model.predict_proba(X)[:, 1].astype(float)

    result = pd.DataFrame(
        {
            "order_id": df["order_id"] if "order_id" in df.columns else np.arange(len(df)),
            "customer_id": df["customer_id"] if "customer_id" in df.columns else "",
            "refund_risk_prob": probs,
            "is_high_risk": (probs >= RISK_THRESHOLD).astype(bool),
        }
    )
    if output_csv:
        os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
        result.to_csv(output_csv, index=False)
    return result


if __name__ == "__main__":
    clean_df = pd.read_csv(DEFAULT_CLEAN_CSV)
    input_cols = [c for c in clean_df.columns if c != "refund_requested"]

    # Agreement check across 20 orders before CSV serialization
    batch_df = predict_batch(DEFAULT_CLEAN_CSV, os.path.join("data", "processed", "batch_predictions.csv"))
    max_diff = 0.0
    for i in range(20):
        row_dict = clean_df.iloc[i][input_cols].to_dict()
        p_one = predict_one(row_dict)
        p_batch = float(batch_df.iloc[i]["refund_risk_prob"])
        max_diff = max(max_diff, abs(p_one - p_batch))
    print(f"20-order predict_one vs predict_batch max abs diff: {max_diff:.3e}")

    # Timing benchmark: 100 predict_one calls vs 1 predict_batch call (4,000 orders)
    sample_dicts = [clean_df.iloc[i][input_cols].to_dict() for i in range(100)]
    t0 = time.perf_counter()
    for d in sample_dicts:
        predict_one(d)
    t1 = time.perf_counter()
    avg_one_ms = ((t1 - t0) / 100.0) * 1000.0

    t2 = time.perf_counter()
    predict_batch(DEFAULT_CLEAN_CSV, os.path.join("data", "processed", "batch_predictions.csv"))
    t3 = time.perf_counter()
    total_batch_ms = (t3 - t2) * 1000.0
    per_order_batch_ms = total_batch_ms / len(clean_df)

    print(f"100 predict_one avg: {avg_one_ms:.3f} ms/order")
    print(f"predict_batch (4000 orders): {total_batch_ms:.3f} ms total ({per_order_batch_ms:.4f} ms/order)")
