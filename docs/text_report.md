# Ticket Text Classification Report (Part C)

All numbers below come directly from `src/text.py` on `data/raw/tickets.csv` (`N = 900`, `SEED = 2604`, `random_state = 42`).

## 1. Text Cleaning and Preprocessing (`src/text.py`)

`clean_text(s)` executes in order: lowercasing -> regex removal of URLs, order references (`order #ORD000123`), `@mentions`, and `#hashtags` -> removal of punctuation and digits -> whitespace tokenization. Verified across all **900** tickets with zero remaining URLs, mentions, hashtags, order references, digits, or punctuation.

### Five Original vs Cleaned Ticket Examples

| Ticket ID | Original Text | Cleaned Form (`clean_text`) |
|---|---|---|
| `T0261` | `incomplete order delivered, the raita is absent https://help.example.com/t/6474` | `incomplete order delivered the raita is absent` |
| `T0814` | `kyc verification is stuck and I cannot continue @support #worstservice` | `kyc verification is stuck and i cannot continue` |
| `T0542` | `how many more days will the refund take to reflect, also why is my dinner so delayed, please help order #ORD003456` | `how many more days will the refund take to reflect also why is my dinner so delayed please help` |
| `T0161` | `GOT PANEER INSTEAD OF CHICKEN, WRONG ITEM DELIVERED, THIS IS URGENT` | `got paneer instead of chicken wrong item delivered this is urgent` |
| `T0545` | `I was promised a refund but nothing has come back to my account, very disappointed!!!` | `i was promised a refund but nothing has come back to my account very disappointed` |

### Stemming vs Lemmatization (`preprocess`)

`preprocess(s)` removes scikit-learn's `ENGLISH_STOP_WORDS` and applies **stemming** (`_simple_stem`). Three corpus words where stemming differs from lemmatization:

| Original Corpus Word | Stemming Output (`preprocess`) | Lemmatization Output |
|---|---|---|
| `arrived` | `arriv` | `arrive` |
| `freezing` | `freez` | `freeze` |
| `received` | `receiv` | `receive` |

**Why stemming suits this care-routing task**: Support tickets are short, noisy strings where speed and collapsing inflected variants (`delay`/`delayed`, `deliver`/`delivered`, `wait`/`waiting`) into one feature matter more than producing dictionary-valid lemmas for human reading. Stemming requires zero POS tagging or external lexical corpus lookups, keeps vocabulary compact (`174` tokens), and runs deterministically offline.

## 2. Bag of Words, TF-IDF, and Manual Calculation

Computed over the 900 preprocessed tickets:

| Matrix | Vocabulary Size | Shape | Zero Cells (%) |
|---|---:|---|---:|
| Bag of Words (`CountVectorizer`) | 174 | `(900, 174)` | 96.21% |
| TF-IDF (`TfidfVectorizer`) | 174 | `(900, 174)` | 96.21% |

### Step-by-Step `tfidf_manual` Check

Chosen ticket: `doc_index = 0` (`T0545`):
- Raw: `"I was promised a refund but nothing has come back to my account, very disappointed!!!"`
- Preprocessed tokens (`5` total terms): `['promis', 'refund', 'come', 'account', 'disappoint']`
- Target term: `"refund"`
  1. Term Frequency: `TF = count("refund") / total_terms = 1 / 5 = 0.200000`
  2. Document Frequency: `docs_with_term("refund") = 129` out of `N = 900` tickets
  3. Inverse Document Frequency: `IDF = ln(900 / 129) = ln(6.976744) = 1.942582`
  4. Manual TF-IDF: `TF * IDF = 0.200000 * 1.942582 = 0.388516`
- `tfidf_manual(corpus, 0, "refund")` returns **`0.388516`** (exact match).

**Top 5 Highest-Scoring Terms in Ticket `T0545` (`doc_index = 0`)**:

| Rank | Term | `tfidf_manual` Score |
|---:|---|---:|
| 1 | `come` | 0.716704 |
| 2 | `promis` | 0.562682 |
| 3 | `account` | 0.522548 |
| 4 | `disappoint` | 0.507943 |
| 5 | `refund` | 0.388516 |

## 3. Class Balance (`data/raw/tickets.csv`)

| Category | Total Count | Train (80%) | Test (20%) |
|---|---:|---:|---:|
| `app_or_account` | 150 | 120 | 30 |
| `food_quality` | 150 | 120 | 30 |
| `late_delivery` | 150 | 120 | 30 |
| `payment_failure` | 150 | 120 | 30 |
| `refund_status` | 150 | 120 | 30 |
| `wrong_or_missing_item` | 150 | 120 | 30 |
| **Total** | **900** | **720** | **180** |

## 4. Classifier 1: TF-IDF + Logistic Regression (`models/ticket_tfidf_v1.pkl`)

Vectorizer fitted strictly on the 720 training tickets. **Test Macro-F1 = `0.9500`**.

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `app_or_account` | 0.9032 | 0.9333 | 0.9180 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9355 | 0.9667 | 0.9508 | 30 |
| `payment_failure` | 0.9375 | 1.0000 | 0.9677 | 30 |
| `refund_status` | 1.0000 | 0.9000 | 0.9474 | 30 |
| `wrong_or_missing_item` | 0.9355 | 0.9667 | 0.9508 | 30 |

### 6 x 6 Confusion Matrix (Classifier 1)

| True \ Pred | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| `app_or_account` | 28 | 0 | 1 | 1 | 0 | 0 | 30 |
| `food_quality` | 1 | 28 | 0 | 0 | 0 | 1 | 30 |
| `late_delivery` | 1 | 0 | 29 | 0 | 0 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 1 | 27 | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## 5. Classifier 2: `all-MiniLM-L6-v2` Embeddings + PyTorch MLP (`models/ticket_mlp_v1.pt`)

- **Embedding matrix**: `(900, 384)` (asserted `384` columns in code) over lightly cleaned (`clean_text`) tickets.
- **Architecture**: `Linear(384, 128) -> ReLU -> Dropout(0.3) -> Linear(128, 6)` with `nn.CrossEntropyLoss()`.
- **Optimization & Regularization**: `Adam(lr=1e-3, weight_decay=1e-4)` for `100` epochs using the 5-step training loop (`zero_grad`, forward, loss, backward, step). Both `Dropout(0.3)` and `weight_decay=1e-4` prevent the 128-unit hidden layer from memorizing training-set phrasing on 720 samples.

### Training Loss History (Every 10 Epochs)

| Epoch | Cross-Entropy Loss |
|---:|---:|
| 10 | 1.6916 |
| 20 | 1.5242 |
| 30 | 1.3018 |
| 40 | 1.0498 |
| 50 | 0.7937 |
| 60 | 0.5861 |
| 70 | 0.4283 |
| 80 | 0.3355 |
| 90 | 0.2653 |
| 100 | 0.2189 |

- **Train vs Test Overfitting Assessment**: Training loss decreases smoothly from `1.6916` (epoch 10) to `0.2189` (epoch 100) without rebounding, and test evaluation in `model.eval()` (`torch.no_grad()`) achieves **Macro-F1 = `0.9612`** compared to **Train Macro-F1 = `0.9625`**. The negligible `0.0013` train–test gap shows that Dropout and weight decay kept the MLP well-regularized with practically no overfitting.

### Per-Class Metrics and 6 x 6 Confusion Matrix (Classifier 2)

| Category | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `app_or_account` | 0.9091 | 1.0000 | 0.9524 | 30 |
| `food_quality` | 1.0000 | 0.9333 | 0.9655 | 30 |
| `late_delivery` | 0.9655 | 0.9333 | 0.9492 | 30 |
| `payment_failure` | 1.0000 | 1.0000 | 1.0000 | 30 |
| `refund_status` | 0.9333 | 0.9333 | 0.9333 | 30 |
| `wrong_or_missing_item` | 0.9667 | 0.9667 | 0.9667 | 30 |

| True \ Pred | `app_or_account` | `food_quality` | `late_delivery` | `payment_failure` | `refund_status` | `wrong_or_missing_item` | Row Sum |
|---|---:|---:|---:|---:|---:|---:|---:|
| `app_or_account` | 30 | 0 | 0 | 0 | 0 | 0 | 30 |
| `food_quality` | 1 | 28 | 0 | 0 | 1 | 0 | 30 |
| `late_delivery` | 1 | 0 | 28 | 0 | 1 | 0 | 30 |
| `payment_failure` | 0 | 0 | 0 | 30 | 0 | 0 | 30 |
| `refund_status` | 1 | 0 | 0 | 0 | 28 | 1 | 30 |
| `wrong_or_missing_item` | 0 | 0 | 1 | 0 | 0 | 29 | 30 |

## 6. Comparison, Error Analysis, and Routing Choice

### Side-by-Side F1 Comparison

| Metric / Category | Classifier 1 (TF-IDF + LogReg) | Classifier 2 (Embeddings + MLP) |
|---|---:|---:|
| `app_or_account` F1 | 0.9180 | **0.9524** |
| `food_quality` F1 | 0.9655 | 0.9655 |
| `late_delivery` F1 | **0.9508** | 0.9492 |
| `payment_failure` F1 | 0.9677 | **1.0000** |
| `refund_status` F1 | **0.9474** | 0.9333 |
| `wrong_or_missing_item` F1 | 0.9508 | **0.9667** |
| **Macro-F1** | 0.9500 | **0.9612** |
| Test Errors (out of 180) | 9 | **7** |

### Error Analysis (All 7 Errors of the Better Classifier: Embeddings + MLP)

| Ticket ID | Classifier | Ticket Text | True Category | Predicted Category | Likely Cause |
|---|---|---|---|---|---|
| `T0661` | Classifier 2 | `food quality was terrible, soggy and undercooked, also unable to update my delivery address in the application, kindly resolve` | `food_quality` | `app_or_account` | **Second distracting complaint**: trailing clause (`unable to update my delivery address in the application`) carries strong `app_or_account` phrasing. |
| `T0010` | Classifier 2 | `My order is very late, it was supposed to arrive 54 minutes ago, also where is my refund!!! https://help.example.com/t/4665` | `late_delivery` | `refund_status` | **Second distracting complaint**: trailing `also where is my refund` directly matches `refund_status` templates. |
| `T0596` | Classifier 2 | `Cancelled my order last week and the money has not returned, also they packed the wrong item and forgot the extra side, this is urgent!!!` | `refund_status` | `wrong_or_missing_item` | **Second distracting complaint + vocabulary overlap**: trailing clause about wrong item and forgotten extra side outweighs the cancellation prefix. |
| `T0514` | Classifier 2 | `cancelled my order last week and the money has not returned, also the app crashes every time I open the cart, thanks order #ORD000755 @support #worstservice` | `refund_status` | `app_or_account` | **Second distracting complaint**: strong app-crash clause (`app crashes every time I open the cart`) dominates the sentence embedding. |
| `T0177` | Classifier 2 | `MY COLD COFFEE WAS NOT IN THE PACKAGE AT ALL, ALSO THE DELIVERY PARTNER IS TAKING FOREVER AND THE TRACKER IS STUCK order #ORD000288 @support #worstservice` | `wrong_or_missing_item` | `late_delivery` | **Second distracting complaint**: long trailing clause about delivery partner and stuck tracker shifts semantic similarity to `late_delivery`. |
| `T0646` | Classifier 2 | `The food was cold and tasted stale when it arrived, also i was promised a refund but nothing has come back to my account, this is urgent!!!` | `food_quality` | `refund_status` | **Second distracting complaint**: explicit `promised a refund ... account` clause overrides the opening food-quality complaint. |
| `T0091` | Classifier 2 | `the delivery partner is taking forever and the tracker is stuck, also the promo code field does not load and the screen goes blank` | `late_delivery` | `app_or_account` | **Second distracting complaint**: trailing `promo code field does not load and the screen goes blank` is uniquely diagnostic of `app_or_account`. |

### Classifier Selection for Parts E and F

**Chosen classifier**: **Classifier 2 (`all-MiniLM-L6-v2` Embeddings + PyTorch MLP, `models/ticket_mlp_v1.pt`)** is used in `classify_ticket(text)`. It achieves the higher test Macro-F1 (`0.9612` vs `0.9500`), makes fewer test errors (`7` vs `9`), achieves `1.0000` F1 on `payment_failure` and `0.9524` on `app_or_account`, and generalizes cleanly to paraphrased or unseen wording because it operates on dense 384-d semantic embeddings that are already loaded for Parts D and E.
