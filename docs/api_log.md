# API Request Log and Batch vs Real-Time Benchmark (Part F)

## 1. Local Server Startup Command

```bash
uvicorn app:app --host 127.0.0.1 --port 8000
```

All calls below were sent over HTTP to `http://127.0.0.1:8000` while the local Uvicorn server was running.

## 2. Health Check (`GET /health`)

- **Response (`200 OK`, `7.41 ms`)**:
```json
{
  "status": "ok",
  "model_version": "v2",
  "risk_threshold": 0.2
}
```

## 3. `POST /predict-risk` (3 Calls: 2 Valid + 1 Invalid)

### Call 1 — High-Risk Order (`ORD000266`, `200 OK`, `30.89 ms`)
**Request:**
```json
{
  "order_id": "ORD000266",
  "customer_id": "C0861",
  "order_date": "2026-05-08",
  "order_hour": 22,
  "city": "Bengaluru",
  "city_tier": "Metro",
  "cuisine_category": "North Indian",
  "membership_level": "Gold",
  "payment_mode": "UPI",
  "weather": "Clear",
  "items_count": 2,
  "order_value_inr": 406,
  "delivery_distance_km": 2.5,
  "promised_eta_min": 30,
  "actual_delivery_min": 134,
  "restaurant_rating": 3.7,
  "customer_age": 35.0,
  "customer_tenure_days": 899,
  "orders_last_90d": 15,
  "avg_order_value_inr": 338,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "order_id": "ORD000266",
  "risk_probability": 0.805178,
  "risk_threshold": 0.2,
  "is_high_risk": true
}
```

### Call 2 — Low-Risk Order (`ORD000002`, `200 OK`, `15.66 ms`)
**Request:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Rain",
  "items_count": 6,
  "order_value_inr": 688,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "order_id": "ORD000002",
  "risk_probability": 0.072954,
  "risk_threshold": 0.2,
  "is_high_risk": false
}
```

### Call 3 — Invalid Payload (`weather="Storm"`, `order_value_inr=-100`, `422 Unprocessable Content`, `5.72 ms`)
**Request:**
```json
{
  "order_id": "ORD000002",
  "customer_id": "C0973",
  "order_date": "2026-06-02",
  "order_hour": 16,
  "city": "Hyderabad",
  "city_tier": "Metro",
  "cuisine_category": "Fast Food",
  "membership_level": "Silver",
  "payment_mode": "UPI",
  "weather": "Storm",
  "items_count": 6,
  "order_value_inr": -100,
  "delivery_distance_km": 3.5,
  "promised_eta_min": 29,
  "actual_delivery_min": 37,
  "restaurant_rating": 3.2,
  "customer_age": 26.0,
  "customer_tenure_days": 347,
  "orders_last_90d": 8,
  "avg_order_value_inr": 811,
  "is_high_value_order": false
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "literal_error",
      "loc": ["body", "weather"],
      "msg": "Input should be 'Clear' or 'Rain'",
      "input": "Storm",
      "ctx": {"expected": "'Clear' or 'Rain'"}
    },
    {
      "type": "greater_than",
      "loc": ["body", "order_value_inr"],
      "msg": "Input should be greater than 0",
      "input": -100,
      "ctx": {"gt": 0}
    }
  ]
}
```

## 4. `POST /triage` (3 Calls: 2 Valid + 1 Invalid)

### Call 1 — Missing Item Ticket (`200 OK`, `3279.33 ms`, includes initial lazy-load of `all-MiniLM-L6-v2`)
**Request:**
```json
{
  "ticket_text": "My butter naan was missing from the bag!"
}
```
**Response:**
```json
{
  "category": "wrong_or_missing_item",
  "confidence": 0.575873
}
```

### Call 2 — Payment Failure Ticket (`200 OK`, `30.72 ms`)
**Request:**
```json
{
  "ticket_text": "Money got debited via UPI but order was not confirmed"
}
```
**Response:**
```json
{
  "category": "payment_failure",
  "confidence": 0.912574
}
```

### Call 3 — Invalid Blank Ticket (`422 Unprocessable Content`, `6.09 ms`)
**Request:**
```json
{
  "ticket_text": "   "
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "ticket_text"],
      "msg": "Value error, ticket_text must not be empty or whitespace",
      "input": "   ",
      "ctx": {"error": {}}
    }
  ]
}
```

## 5. `POST /ask` (3 Calls: 2 Valid + 1 Invalid)

### Call 1 — Order Delay & Compensation (`200 OK`, `43.36 ms`)
**Request:**
```json
{
  "session_id": "api-sess-1",
  "message": "ORD000266 was delivered so late, what do I get?"
}
```
**Response:**
```json
{
  "session_id": "api-sess-1",
  "answer": "Order ORD000266 (Bengaluru, UPI) had promised ETA 30 min and actual delivery 134 min (delay 104 min). Under Policy P01, delay compensation is INR 100. Refund risk is 0.805 (high). [P01]",
  "trace": [
    {
      "thought": "Perceived order ID ORD000266 (category=wrong_or_missing_item). Call get_order_details first to validate existence and fetch delivery timings.",
      "action": "get_order_details",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "city": "Bengaluru",
        "payment_mode": "UPI",
        "promised_eta_min": 30,
        "actual_delivery_min": 134,
        "delay_min": 104,
        "order_value_inr": 406,
        "membership_level": "Gold"
      }
    },
    {
      "thought": "Order ORD000266 found; check Policy P01 delay compensation.",
      "action": "check_delay_compensation",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "delay_min": 104,
        "compensation_inr": 100,
        "policy_id": "P01"
      }
    },
    {
      "thought": "Score refund risk for ORD000266 using model_v2.",
      "action": "predict_refund_risk",
      "action_input": {"order_id": "ORD000266"},
      "observation": {
        "order_id": "ORD000266",
        "risk_probability": 0.8051784634590149,
        "threshold": 0.2,
        "is_high_risk": true
      }
    }
  ]
}
```

### Call 2 — Policy Lookup (`200 OK`, `51.73 ms`)
**Request:**
```json
{
  "session_id": "api-sess-1",
  "message": "How long does a card refund take?"
}
```
**Response:**
```json
{
  "session_id": "api-sess-1",
  "answer": "Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02]",
  "trace": [
    {
      "thought": "No order ID present (category=refund_status); search the Care Policy Handbook.",
      "action": "search_policy",
      "action_input": {"query": "How long does a card refund take?"},
      "observation": {
        "query": "How long does a card refund take?",
        "results": [
          {
            "chunk_id": "P02",
            "policy_id": "P02",
            "score": 0.7221834143282811,
            "text": "## P02 - Refund Timelines\nApproved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed."
          },
          {
            "chunk_id": "P01",
            "policy_id": "P01",
            "score": 0.378956395862451,
            "text": "## P01 - Late Delivery Compensation\nWhen an order arrives 30 minutes or more after the promised ETA, the customer receives a 50 INR wallet credit. When it arrives 60 minutes or more after the promised ETA, the credit is 100 INR. Credits are added automatically within 24 hours and do not need a request."
          },
          {
            "chunk_id": "P05",
            "policy_id": "P05",
            "score": 0.37238788624707025,
            "text": "## P05 - Failed Payments with Amount Deducted\nIf money is deducted but the order is not confirmed, the amount is reversed automatically within 48 hours. If the reversal has not appeared after 48 hours, the customer should contact care with the transaction reference."
          }
        ]
      }
    }
  ]
}
```

### Call 3 — Invalid Blank Message (`422 Unprocessable Content`, `15.90 ms`)
**Request:**
```json
{
  "session_id": "api-sess-1",
  "message": "   "
}
```
**Response:**
```json
{
  "detail": [
    {
      "type": "value_error",
      "loc": ["body", "message"],
      "msg": "Value error, Field must not be empty or whitespace",
      "input": "   ",
      "ctx": {"error": {}}
    }
  ]
}
```

## 6. Batch vs Real-Time Inference Benchmark (`src/predict.py`)

- **Agreement check**: Across 20 orders compared in-memory before CSV serialization, the maximum absolute probability difference between `predict_one` and `predict_batch` is **`0.000e+00`** (well within `1e-9`).

| Inference Mode | Workload | Total Time | Per-Order Time |
|---|---|---:|---:|
| Real-time (`predict_one`) | 100 sequential single-order calls | 811.0 ms (avg 8.110 ms) | **8.110 ms / order** |
| Batch (`predict_batch`) | 1 vectorized call over all 4,000 orders | 28.196 ms | **0.0070 ms / order** |

**Use-case guidance**: Real-time `predict_one` (~8.1 ms/order) should serve live care-agent chats (`/ask`), interactive agent consoles (`/predict-risk`), and instant checkout/dispatch risk alerts where one order arrives at a time. Batch `predict_batch` (over 1,100x faster per order via vectorized pandas and XGBoost matrix scoring) should run scheduled nightly or hourly sweeps across thousands of delivered orders to generate proactive care-outreach lists and daily ops dashboards.
