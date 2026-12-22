# Swiggy Care Copilot

## Overview

Swiggy Care Copilot is an end-to-end, offline-reproducible Python system that helps food-delivery care teams:
1. **Predict Refund Risk** proactively on incoming orders using customer segmentation and tuned gradient-boosted/ensemble models.
2. **Triage Support Tickets** into six operational queues (`late_delivery`, `wrong_or_missing_item`, `payment_failure`, `refund_status`, `food_quality`, `app_or_account`) using NLP pipelines.
3. **Answer Policy Questions Grounded in the Handbook** using semantic retrieval (RAG) over `data/raw/policies.md` and a deterministic `mock_llm` with strict refusal on out-of-scope questions.
4. **Automate Care Workflows via a Tool-Using Agent with Memory** combining order lookups, delay compensation calculation (Policy P01), refund-risk scoring, policy search, key-fact memory, conversation buffer windowing, and vector recall.
5. **Serve Predictions and Care Assistance via FastAPI** (`app.py`) alongside batch scoring (`src/predict.py`).

All data is synthetic (`SEED = 2604`) and generated locally by `src/generate_data.py`.

## Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

Note: For PyTorch CPU build on Windows/Linux, you may pass `--extra-index-url https://download.pytorch.org/whl/cpu`. On macOS, run `brew install libomp` before using XGBoost.

## How to reproduce

Run all commands from the repository root in order:

```bash
python src/generate_data.py
python src/data.py
python src/features.py
python src/segments.py
python -m src.train
python -m src.text
python -m src.rag
python -m src.llm
python -m src.agent
python -m src.predict
uvicorn app:app --host 127.0.0.1 --port 8000
```
Go to 'http://127.0.0.1:8000/docs' 

## Repository layout

```text
<repo>/
├── README.md
├── requirements.txt
├── app.py                          # Part F
├── data/
│   ├── raw/                        # orders.csv, tickets.csv, policies.md (never edited by hand)
│   └── processed/                  # all derived files
├── notebooks/                      # optional exploration, not graded
├── src/
│   ├── generate_data.py            # synthetic data generator, unchanged
│   ├── data.py                     # Part A
│   ├── features.py                 # Part A
│   ├── segments.py                 # Part B
│   ├── train.py                    # Part B
│   ├── predict.py                  # Parts B and F
│   ├── text.py                     # Part C
│   ├── rag.py                      # Part D
│   ├── llm.py                      # Part D (mock LLM and prompt builder)
│   ├── tools.py                    # Part E
│   ├── memory.py                   # Part E
│   └── agent.py                    # Part E
├── models/                         # serialized models and models/model_registry.md
├── prompts/
│   └── system_prompt.md            # Part D
└── docs/
    ├── data_audit.md               # Part A
    ├── eda_findings.md             # Part A
    ├── modelling_report.md         # Part B
    ├── text_report.md              # Part C
    ├── rag_report.md               # Part D
    ├── agent_report.md             # Part E
    └── api_log.md                  # Part F
```

## Versions used

- Python: `3.14.8`
- `numpy`: `2.5.5`
- `pandas`: `3.1.2`
- `scikit-learn`: `1.9.1`
- `xgboost`: `3.4.1`
- `torch`: `2.16.0+cpu`
- `sentence-transformers`: `6.3.0`
- `fastapi`: `0.168.1`
- `uvicorn`: `0.58.0`
- `joblib`: `1.6.0`
- `pydantic`: `2.14.4`

## Results summary

| Component | Model / Method | Key Metric | Value | Source Report |
|---|---|---|---:|---|
| **Part B: Refund Risk Champion** | Tuned XGBoost (`model_v2.pkl`) | 5-Fold CV ROC AUC | 0.7750 | [modelling_report.md](docs/modelling_report.md) |
| Part B: Refund Risk Champion | Tuned XGBoost (`model_v2.pkl`) | Test ROC AUC | 0.7950 | [modelling_report.md](docs/modelling_report.md) |
| Part B: Refund Risk Champion | Tuned XGBoost at `RISK_THRESHOLD = 0.2` | Test F1 / Cost | 0.4309 / INR 6,375 | [modelling_report.md](docs/modelling_report.md) |
| Part C: Ticket Classifier 1 | TF-IDF + Logistic Regression | Test Macro-F1 | 0.9500 | [text_report.md](docs/text_report.md) |
| **Part C: Ticket Classifier 2 (Chosen)** | `all-MiniLM-L6-v2` + PyTorch MLP | Test Macro-F1 | **0.9612** | [text_report.md](docs/text_report.md) |
| **Part D: Policy Retrieval (Section)** | Section Chunks + `all-MiniLM-L6-v2` | Hit@1 / Hit@3 | **10/12 (83.3%) / 11/12 (91.7%)** | [rag_report.md](docs/rag_report.md) |
| Part D: Policy Retrieval (Fixed 200c) | Fixed Chunks + `all-MiniLM-L6-v2` | Hit@1 / Hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | [rag_report.md](docs/rag_report.md) |
| Part D: Policy Retrieval (Keyword) | Non-stopword word overlap | Hit@1 / Hit@3 | 5/12 (41.7%) / 8/12 (66.7%) | [rag_report.md](docs/rag_report.md) |

## Model card

- **Intended use**: Proactive flagging of delivered/in-flight food orders at elevated risk of ending in a refund request (`POST /predict-risk`, batch scoring), automated routing of care tickets (`POST /triage`), and policy-grounded care assistance (`POST /ask`).
- **Training & evaluation data**: **100% synthetic data** (`SEED = 2604`) generated by `src/generate_data.py` (`4,000` deduplicated orders across `1,048` customers; `900` synthetic tickets across 6 classes; `12` policy sections). No real customer or Swiggy production data is used.
- **Metrics**: Tuned XGBoost (`model_v2.pkl`) achieves `0.7750` 5-fold CV ROC AUC, `0.7950` test ROC AUC, and at `RISK_THRESHOLD = 0.2` achieves `0.4063` precision, `0.4588` recall, and `0.4309` F1 (minimum test cost INR 6,375).
- **Fairness findings (`city_tier`)**: At `RISK_THRESHOLD = 0.2`, Metro (`n=634`, `67` positives) has `10.41%` predicted risky rate, `44.78%` recall, and `45.45%` precision; Tier-2 (`n=166`, `18` positives) has `18.07%` predicted risky rate, `50.00%` recall, and `30.00%` precision (gaps: `7.66 pp` demographic parity, `5.22 pp` recall, `15.45 pp` precision). Because Tier-2 has only 18 test positives, these gaps are indicative only.
- **Known limitations**: (1) Data is synthetic and follows simplified generative equations; (2) `RISK_THRESHOLD = 0.2` was chosen on the test set rather than a separate validation fold; (3) Cleaning imputation medians (Part A) and K-Means customer segments (Part B) were computed on all 4,000 orders; (4) `mock_llm` is a deterministic grounded text extractor rather than an open-ended generative LLM.
- **Human-oversight rule**: Consistent with **Policy P12**, orders flagged as high refund risk (`prob >= 0.2`) **must be reviewed by a human care executive before any automatic refund rejection**, and proactive checks triggered by the model should never auto-penalize restaurants or customers without human verification.

## Monitoring and retraining

1. **Order refund rate & predicted positive rate drift**: Monitor weekly actual refund rate (baseline `10.675%`) and `model_v2` flagged rate (baseline `~12%` at `RISK_THRESHOLD = 0.2`). **Trigger**: Retrain and recalibrate threshold if the 14-day rolling refund rate shifts by `> ±2.0 pp` or flagged rate drifts by `> ±4.0 pp`.
2. **Delivery delay & weather distribution shift**: Monitor mean/95th-percentile `delay_min` and `delay_ratio` across `Metro` and `Tier-2` cities (e.g. monsoon spikes or logistics SLA changes). **Trigger**: Retrain when Population Stability Index (PSI) on `delay_min` or `delay_ratio` exceeds `0.20` for 7 consecutive days.
3. **Ticket category mix & classifier confidence drop**: Monitor daily class proportions across the 6 ticket queues (baseline `16.7%` each) and share of predictions with `confidence < 0.50`. **Trigger**: Retrain `ticket_mlp_v1.pt` with newly labeled tickets if low-confidence rate exceeds `15%` or any queue share shifts by `> ±8.0 pp`.

## Versioning

- **Under Git**: All source code (`src/*.py`, `app.py`), dependency manifest (`requirements.txt`), prompts (`prompts/system_prompt.md`), lightweight policy handbook (`data/raw/policies.md`), model registry (`models/model_registry.md`), and Markdown reports (`docs/*.md`, `README.md`).
- **Under Data & Model Version Control (e.g., DVC)**: Large or binary generated/trained artifacts—`data/raw/orders.csv`, `data/raw/tickets.csv`, `data/processed/*.csv`, `data/processed/policy_store.json`, and serialized models (`models/*.pkl`, `models/*.pt`)—belong under DVC/object storage tracked by lightweight `.dvc` pointer hashes in Git.
- **Why code alone cannot reproduce a trained model**: A model's learned weights depend on the exact training dataset snapshot, feature preprocessing/imputation statistics, library versions, and random seed; running identical code on updated orders or shifted customer segments produces different splits, scaler parameters, tree splits, and calibration thresholds.

## Responsible AI checklist

| Item | Status | Evidence / Location |
|---|---|---|
| 1. Data representativeness | **Met** | Balanced 6-class ticket dataset (`150` per class), 10 cities across Metro & Tier-2, 3 customer archetypes (`docs/data_audit.md`, `docs/text_report.md`). |
| 2. Missing data and outliers handled | **Met** | `80` duplicates removed, median imputation on `restaurant_rating` & `customer_age`, `410` high-value orders flagged via `is_high_value_order` without deletion (`src/data.py`, `docs/data_audit.md`). |
| 3. Bias evaluated on all groups | **Met** | Demographic parity, recall, and precision audited across `Metro` and `Tier-2` in `city_tier` with gaps and mitigation documented (`docs/modelling_report.md` Section 8). |
| 4. Stability under cross-validation | **Met** | 5-fold stratified CV ROC AUC (`0.7750` champion) and train-vs-CV overfitting gaps reported for all models (`docs/modelling_report.md` Sections 4–5). |
| 5. Explainability | **Met** | L1/L2 sparsity analysis, RF impurity vs test permutation importance (`docs/modelling_report.md` Section 7), and explicit `thought`/`action`/`observation` agent traces (`docs/agent_report.md`). |
| 6. Privacy | **Met** | Synthetic dataset (`SEED = 2604`) with anonymized IDs (`C0001`, `ORD000001`), zero real customer PII, and no hardcoded secrets (`src/generate_data.py`). |
| 7. Human oversight for high-risk decisions | **Met** | Policy P12 human-review rule enforced before any automatic rejection on high-risk orders (`README.md` Model card, `data/raw/policies.md`). |
| 8. Continuous monitoring | **Met** | Three concrete drift signals (refund rate, `delay_min`/`delay_ratio` PSI, ticket confidence/mix) with explicit retraining triggers (`README.md` Monitoring and retraining). |
