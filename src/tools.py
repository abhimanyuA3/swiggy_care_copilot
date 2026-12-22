"""Part E: Plain Python tool functions for the Swiggy Care Copilot agent."""
from __future__ import annotations

import os
import re
from typing import Any, Dict

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDERS_CLEAN_PATH = os.path.join("data", "processed", "orders_clean.csv")
ORDER_ID_PATTERN = re.compile(r"^ORD\d{6}$")

_ORDERS_CACHE: pd.DataFrame | None = None


def _load_clean_orders() -> pd.DataFrame:
    """Load and cache the cleaned orders table."""
    global _ORDERS_CACHE
    if _ORDERS_CACHE is None:
        _ORDERS_CACHE = pd.read_csv(ORDERS_CLEAN_PATH)
    return _ORDERS_CACHE


def _validate_and_find_order(order_id: str) -> tuple[Dict[str, Any] | None, Dict[str, Any] | None]:
    """Validate ORD###### format and look up the order row."""
    if not isinstance(order_id, str) or not ORDER_ID_PATTERN.fullmatch(order_id.strip()):
        return None, {
            "error": f"Malformed order ID '{order_id}'. Expected 'ORD' followed by exactly six digits (e.g. ORD000266)."
        }
    oid = order_id.strip()
    df = _load_clean_orders()
    match = df[df["order_id"] == oid]
    if match.empty:
        return None, {"error": f"Order '{oid}' was not found in the orders database."}
    return match.iloc[0].to_dict(), None


def get_order_details(order_id: str) -> Dict[str, Any]:
    """Look up order details in orders_clean.csv by ORD###### ID, returning an error dict if invalid or missing."""
    row, err = _validate_and_find_order(order_id)
    if err:
        return err
    promised = int(row["promised_eta_min"])
    actual = int(row["actual_delivery_min"])
    return {
        "order_id": str(row["order_id"]),
        "city": str(row["city"]),
        "payment_mode": str(row["payment_mode"]),
        "promised_eta_min": promised,
        "actual_delivery_min": actual,
        "delay_min": actual - promised,
        "order_value_inr": int(row["order_value_inr"]),
        "membership_level": str(row["membership_level"]),
    }


def check_delay_compensation(order_id: str) -> Dict[str, Any]:
    """Apply Policy P01 (30+ min delay: INR 50; 60+ min delay: INR 100; else INR 0) to an order."""
    row, err = _validate_and_find_order(order_id)
    if err:
        return err
    delay_min = int(row["actual_delivery_min"]) - int(row["promised_eta_min"])
    if delay_min >= 60:
        compensation_inr = 100
    elif delay_min >= 30:
        compensation_inr = 50
    else:
        compensation_inr = 0
    return {
        "order_id": str(row["order_id"]),
        "delay_min": delay_min,
        "compensation_inr": compensation_inr,
        "policy_id": "P01",
    }


def predict_refund_risk(order_id: str) -> Dict[str, Any]:
    """Compute refund-request risk probability for an order using Part A features and model_v2.pkl."""
    row, err = _validate_and_find_order(order_id)
    if err:
        return err
    order_input = {k: v for k, v in row.items() if k != "refund_requested"}
    prob = float(predict_one(order_input, version="v2"))
    return {
        "order_id": str(row["order_id"]),
        "risk_probability": prob,
        "threshold": RISK_THRESHOLD,
        "is_high_risk": bool(prob >= RISK_THRESHOLD),
    }


def search_policy(query: str) -> Dict[str, Any]:
    """Search the Care Policy Handbook via Part D semantic retrieval and return the top-3 chunks."""
    results = retrieve(query, k=3)
    return {
        "query": query,
        "results": [
            {
                "chunk_id": r["chunk_id"],
                "policy_id": r["policy_id"],
                "score": float(r["score"]),
                "text": r["text"],
            }
            for r in results
        ],
    }
