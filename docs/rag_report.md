# Policy Retrieval & Grounded Answers (RAG) Report (Part D)

All numbers below are generated directly from `src/rag.py` and `src/llm.py` on `data/raw/policies.md` (`all-MiniLM-L6-v2`, 384-d embeddings).

## 1. Chunking Comparison (`src/rag.py`)

- **Section chunker (`chunk_sections`)**: **12** chunks (`P01` through `P12`, one per policy section with policy ID preserved).
- **Fixed-size 200-char chunker (`chunk_fixed_size`)**: **15** chunks (`FIXED_00` through `FIXED_14`).

### Three Fixed-Size Chunks Split Mid-Word / Mid-Sentence

1. **`FIXED_01` (`[200:400]`)**: begins with `' more after the promised ETA...'` (splitting `'60 minutes or'` / `' more'`) and ends with `'...to the original paym'` (cutting `'payment'` in half).
2. **`FIXED_04` (`[800:1000]`)**: begins mid-sentence `', whichever the customer prefers.'` (detached from `P03`'s refund/replacement offer) and ends with `'...receive a ref'` (cutting `'refund'` in half).
3. **`FIXED_09` (`[1800:2000]`)**: begins mid-word `'ked up it cannot be cancelled.'` (splitting `'picked'`) and ends with `'...Discounts are not co'` (splitting `'combinable'`).

**Impact on meaning**: Arbitrary character boundaries break words (destroying token/subword embeddings like `'paym'` or `'ref'`), sever conditions from their policy rules (for example separating `P03`'s `"whichever the customer prefers"` from `"refund... or replacement"`), and mix adjacent policies (`P06`/`P07`, `P08`/`P09`) inside one chunk.

## 2. Embeddings and Cosine Similarity Verification

- Both chunk sets embed to `(12, 384)` and `(15, 384)` matrices (asserted `384` columns in `src/rag.py`).
- Custom `cosine_sim(a, b)` verified against `sklearn.metrics.pairwise.cosine_similarity` across 35 vector pairs:
  - **Largest absolute difference**: `4.441e-16` (well within the `1e-6` tolerance).
- Section-chunk store persisted as plain JSON (`chunk_id`, `policy_id`, `text`, `vector`) at `data/processed/policy_store.json`.

## 3. Retrieval Evaluation on 12 In-Scope Questions

| Method | Hit@1 | Hit@3 |
|---|---:|---:|
| **Section Chunker + Embeddings (`all-MiniLM-L6-v2`)** | **10 / 12 (83.3%)** | **11 / 12 (91.7%)** |
| **Fixed-Size 200-Char Chunker + Embeddings** | **10 / 12 (83.3%)** | **11 / 12 (91.7%)** |
| **Keyword Overlap Baseline (Stopwords Removed)** | **5 / 12 (41.7%)** | **8 / 12 (66.7%)** |

### Per-Question Top-1 Results and Failure Analysis

| # | Question | Expected | Section Semantic (Score) | Fixed Semantic | Keyword Top-1 (Overlap) | Why Keyword Failed / Semantic Failed |
|---:|---|---|---|---|---|---|
| 1 | My food reached after an hour, do I get anything for the wait? | `P01` | `P04` (0.4460) | `FIXED_04` (`P03,P04`) | `P04` (2) | Semantic & keyword missed `P01`: `"an hour"` + `"food"` matched `P04` (`"1 hour"`, `"food"`), while `P01` uses `"60 minutes"` without `"food"`. |
| 2 | How long until the money is back in my bank account after cancelling? | `P02` | **`P02`** (0.5340) | **`FIXED_02`** (`P02`) | `P05` (1) | Keyword failed: vocabulary gap (`"bank account"` vs `"payment method"` / `"business days"` in `P02`; `"money"` matched `P05`). |
| 3 | They forgot to include my raita | `P03` | **`P03`** (0.3080) | **`FIXED_03`** (`P02,P03`) | `P01` (0) | Keyword failed: zero word overlap (`"forgot"`, `"raita"` vs `"missing"`, `"item"` in `P03`). |
| 4 | The biryani was stone cold and soggy when it arrived | `P04` | **`P04`** (0.2763) | **`FIXED_04`** (`P03,P04`) | **`P04`** (1) | Both succeeded (`"cold"` overlaps directly). |
| 5 | Amount debited from my UPI but the order did not go through | `P05` | **`P05`** (0.5190) | **`FIXED_05`** (`P04,P05`) | `P02` (2) | Keyword failed: vocabulary gap (`"debited"`, `"did not go through"` vs `"deducted"`, `"not confirmed"` in `P05`). |
| 6 | Can I pay by cash for a 3000 rupee order? | `P06` | **`P06`** (0.5507) | **`FIXED_07`** (`P06,P07`) | `P01` (1) | Keyword failed: `"pay"` / `"rupee"` miss `"Cash on Delivery"` / `"INR"` phrasing; `"order"` tied and picked `P01`. |
| 7 | I changed my mind right after placing the order, any charge? | `P07` | **`P07`** (0.4088) | **`FIXED_08`** (`P07`) | **`P07`** (3) | Both succeeded (`"placing"`, `"order"`, `"charge"`). |
| 8 | Can I use two coupons together? | `P08` | **`P08`** (0.4246) | **`FIXED_09`** (`P07,P08`) | `P01` (0) | Keyword failed: vocabulary gap (`"two coupons"` vs `"one promo code"` in `P08`). |
| 9 | I got a new SIM and need to update my registered number | `P09` | **`P09`** (0.4905) | **`FIXED_10`** (`P08,P09`) | **`P09`** (2) | Both succeeded (`"registered"`, `"number"`). |
| 10 | The app freezes whenever I open the cart | `P10` | **`P10`** (0.5306) | **`FIXED_12`** (`P10,P11`) | **`P10`** (1) | Both succeeded (`"app"`). |
| 11 | Do Gold members pay delivery fee on small orders? | `P11` | **`P11`** (0.6623) | `FIXED_07` (`P06,P07`) | **`P11`** (4) | Section & keyword succeeded; fixed chunk missed due to `"orders"` / `"pay"` boundary split. |
| 12 | Nobody solved my issue for three days, who do I talk to? | `P12` | `P03` (0.3322) | **`FIXED_14`** (`P12`) | `P02` (1) | Section semantic missed `P12`: `"three days"` vs `"48 hours"` and `"talk to"` lacked `"escalated"` / `"executive"` phrasing. |

## 4. Prompt Design, `MIN_SCORE`, and Hallucination Check (`src/llm.py`)

- **Chosen threshold**: **`MIN_SCORE = 0.20`**.
- **Evidence**: Across the 12 in-scope queries, top-1 section cosine scores range from `0.2763` (#4) to `0.6623` (#11). Across the 3 out-of-scope queries, top-1 scores range from `0.0207` to `0.1381`. Placing `MIN_SCORE = 0.20` cleanly separates all out-of-scope queries (`<= 0.1381`) from all in-scope queries (`>= 0.2763`).

### All 15 Queries Tested (`answer(query)`)

| Type | Query | Top-1 Chunk | Top-1 Score | Expected | Grounded Output / Refusal |
|---|---|---|---:|---|---|
| In-scope #1 | My food reached after an hour, do I get anything for the wait? | `P04` | 0.4460 | `P01` | Answered `[P04]` (wrong top-1 policy, not refused) |
| In-scope #2 | How long until the money is back in my bank account after cancelling? | `P02` | 0.5340 | `P02` | Answered `[P02]` (correct) |
| In-scope #3 | They forgot to include my raita | `P03` | 0.3080 | `P03` | Answered `[P03]` (correct) |
| In-scope #4 | The biryani was stone cold and soggy when it arrived | `P04` | 0.2763 | `P04` | Answered `[P04]` (correct) |
| In-scope #5 | Amount debited from my UPI but the order did not go through | `P05` | 0.5190 | `P05` | Answered `[P05]` (correct) |
| In-scope #6 | Can I pay by cash for a 3000 rupee order? | `P06` | 0.5507 | `P06` | Answered `[P06]` (correct) |
| In-scope #7 | I changed my mind right after placing the order, any charge? | `P07` | 0.4088 | `P07` | Answered `[P07]` (correct) |
| In-scope #8 | Can I use two coupons together? | `P08` | 0.4246 | `P08` | Answered `[P08]` (correct) |
| In-scope #9 | I got a new SIM and need to update my registered number | `P09` | 0.4905 | `P09` | Answered `[P09]` (correct) |
| In-scope #10 | The app freezes whenever I open the cart | `P10` | 0.5306 | `P10` | Answered `[P10]` (correct) |
| In-scope #11 | Do Gold members pay delivery fee on small orders? | `P11` | 0.6623 | `P11` | Answered `[P11]` (correct) |
| In-scope #12 | Nobody solved my issue for three days, who do I talk to? | `P03` | 0.3322 | `P12` | Answered `[P03]` (wrong top-1 policy, not refused) |
| **OOS #1** | What is the capital of Australia? | `P11` | **0.0207** | Refusal | `No policy found for this question.` |
| **OOS #2** | Recommend a good laptop under 60000 rupees | `P10` | **0.1381** | Refusal | `No policy found for this question.` |
| **OOS #3** | How do I invest in mutual funds? | `P02` | **0.0462** | Refusal | `No policy found for this question.` |

- **In-scope accuracy**: `10 / 12` returned the exact expected policy ID (`0 / 12` wrongly refused by `MIN_SCORE = 0.20`).
- **Out-of-scope refusal**: `3 / 3` cleanly refused with `No policy found for this question.`.

## 5. RAG vs Fine-Tuning

Retrieval-augmented generation (RAG) suits Swiggy's care policy handbook far better than fine-tuning because operational thresholds—such as the 30-minute (INR 50) and 60-minute (INR 100) late-delivery rules in `P01` or the 2,000 INR Cash-on-Delivery cap in `P06`—change frequently as promotions and SLAs evolve. With RAG, updating `policies.md` and re-embedding 12 short sections takes less than a second, immediately keeping answers accurate and traceable to an explicit policy citation without risking stale memorized numbers or expensive model retraining. By contrast, a trained supervised model is the better tool for **refund-risk prediction (Part B)** and **ticket routing (Part C)**. Predicting whether an order will end in a refund requires learning quantitative statistical patterns across numerical features (`delay_ratio`, `restaurant_rating`, `customer_tenure_days`), while fast ticket routing needs calibrated multi-class probabilities over noisy customer phrasing—tasks that retrieval over static documents cannot solve.
