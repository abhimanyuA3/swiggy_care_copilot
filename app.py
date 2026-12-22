"""Part F: FastAPI service exposing refund-risk prediction, ticket triage, and the Care Copilot agent."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from src.agent import run_agent
from src.memory import Memory
from src.predict import RISK_THRESHOLD, load_model, predict_one
from src.text import classify_ticket

MODEL_VERSION = "v2"

app = FastAPI(
    title="Swiggy Care Copilot API",
    description="Refund-risk prediction, ticket triage, and policy-grounded care agent.",
    version="1.0.0",
)

SESSIONS: Dict[str, Memory] = {}


class OrderPredictRequest(BaseModel):
    """Cleaned-order fields required by predict_one (all fields except refund_requested)."""

    order_id: str = Field(..., min_length=1)
    customer_id: str = Field(..., min_length=1)
    order_date: str = Field(..., min_length=8)
    order_hour: int = Field(..., ge=0, le=23)
    city: str = Field(..., min_length=1)
    city_tier: Literal["Metro", "Tier-2"]
    cuisine_category: Literal[
        "North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"
    ]
    membership_level: Literal["Basic", "Silver", "Gold"]
    payment_mode: Literal["UPI", "Card", "Cash on Delivery", "Wallet"]
    weather: Literal["Clear", "Rain"]
    items_count: int = Field(..., ge=1)
    order_value_inr: int = Field(..., gt=0)
    delivery_distance_km: float = Field(..., gt=0)
    promised_eta_min: int = Field(..., gt=0)
    actual_delivery_min: int = Field(..., gt=0)
    restaurant_rating: float = Field(..., ge=1.0, le=5.0)
    customer_age: float = Field(..., ge=18.0, le=120.0)
    customer_tenure_days: int = Field(..., ge=0)
    orders_last_90d: int = Field(..., ge=0)
    avg_order_value_inr: int = Field(..., gt=0)
    is_high_value_order: Optional[bool] = None

    @field_validator("order_date")
    @classmethod
    def validate_order_date(cls, v: str) -> str:
        for fmt in ("%Y-%m-%d", "%d-%m-%Y"):
            try:
                datetime.strptime(v.strip(), fmt)
                return v.strip()
            except ValueError:
                continue
        raise ValueError("order_date must be YYYY-MM-DD or DD-MM-YYYY")


class OrderPredictResponse(BaseModel):
    order_id: str
    risk_probability: float
    risk_threshold: float
    is_high_risk: bool


class TriageRequest(BaseModel):
    ticket_text: str = Field(..., min_length=1)

    @field_validator("ticket_text")
    @classmethod
    def non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("ticket_text must not be empty or whitespace")
        return v


class TriageResponse(BaseModel):
    category: str
    confidence: float


class AskRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)

    @field_validator("message", "session_id")
    @classmethod
    def non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Field must not be empty or whitespace")
        return v.strip()


class AskResponse(BaseModel):
    session_id: str
    answer: str
    trace: List[Dict[str, Any]]


@app.get("/health")
def health() -> Dict[str, Any]:
    """Return service health status and loaded refund-risk model version."""
    load_model(MODEL_VERSION)
    return {
        "status": "ok",
        "model_version": MODEL_VERSION,
        "risk_threshold": RISK_THRESHOLD,
    }


@app.post("/predict-risk", response_model=OrderPredictResponse)
def predict_risk_endpoint(payload: OrderPredictRequest) -> OrderPredictResponse:
    """Score refund risk for a single cleaned order."""
    try:
        order_dict = payload.model_dump()
        if order_dict["is_high_value_order"] is None:
            order_dict.pop("is_high_value_order")
        prob = predict_one(order_dict, version=MODEL_VERSION)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return OrderPredictResponse(
        order_id=payload.order_id,
        risk_probability=round(prob, 6),
        risk_threshold=RISK_THRESHOLD,
        is_high_risk=bool(prob >= RISK_THRESHOLD),
    )


@app.post("/triage", response_model=TriageResponse)
def triage_endpoint(payload: TriageRequest) -> TriageResponse:
    """Classify an incoming care ticket into one of six queues."""
    category, confidence = classify_ticket(payload.ticket_text)
    return TriageResponse(category=category, confidence=round(confidence, 6))


@app.post("/ask", response_model=AskResponse)
def ask_endpoint(payload: AskRequest) -> AskResponse:
    """Route a customer message through the Care Copilot agent with per-session Memory."""
    session = SESSIONS.setdefault(payload.session_id, Memory())
    result = run_agent(payload.message, session=session)
    return AskResponse(
        session_id=payload.session_id,
        answer=result["answer"],
        trace=result["trace"],
    )
