# Care Agent Report (Part E)

All results below are captured directly from `src/tools.py`, `src/memory.py`, and `src/agent.py`.

## 1. Agent Architecture and Reasoning Rule Table (`src/agent.py`)

`run_agent(message, session)` executes four ordered stages—**Perceive -> Reason -> Act -> Observe**—and records every step in `trace` with keys `thought`, `action`, `action_input`, and `observation`.

### Explicit Reasoning Rule Table

| Condition in Perceive / Reason | Validation / Routing Action | Tools / Memory Used |
|---|---|---|
| Message is empty or whitespace-only | Refuse immediately | None (`action="refuse"`) |
| Malformed order ID (e.g. `ORD00026`) | Refuse immediately | None (`action="refuse"`) |
| Memory recall query (`"earlier"`, `"what did i ask"`) | Read vector memory BEFORE adding turn | `Memory.recall(k=2)` -> `[MEMORY]` chunk first |
| Profile / key-fact query (`"my name"`, `"which order"`, `"remind me"`) | Read key facts safely with `.get()` | `Memory.key_facts` -> `[MEMORY]` chunk first |
| Greeting-only intro (`"Hi, I am Aarav from Pune."`) | Extract name & city, greet politely | `Memory.update_key_facts` -> `[MEMORY]` |
| Well-formed order ID `ORD######` (or remembered `last_order_id` on delay/compensation follow-up) | Validate via `get_order_details`; stop on `"error"` | `get_order_details` -> (if found) `check_delay_compensation`, `predict_refund_risk` |
| Policy / support question without order ID | Semantic search over `policies.md` | `search_policy(query)` (refuse if top score < `MIN_SCORE = 0.20`) |

## 2. Validation Behaviour (Three Refusal Cases)

1. **Empty / whitespace-only message (`"   "`)**:
   - Tools called: `[]` (none)
   - Trace action: `refuse`
   - Answer: `Please enter a non-empty care question or order ID so I can help you.`
2. **Malformed order ID (`"Where is ORD00026?"`)**:
   - Tools called: `[]` (none)
   - Trace action: `refuse`
   - Answer: `The order ID 'ORD00026' appears malformed. Please provide a valid ID formatted as ORD followed by six digits (for example, ORD000266).`
3. **Unknown well-formed order ID (`"ORD999999 never reached me"`)**:
   - Tools called: `['get_order_details']` (called exactly once; returns `{"error": "Order 'ORD999999' was not found in the orders database."}`; no other tool called)
   - Answer: `Sorry, I could not find order ORD999999 in our records. Please double-check the order ID and try again.`

## 3. 12-Turn Scripted Session Transcript (`MAX_CONTEXT_TOKENS = 150`)

| Turn | User Text | Tools Called | Buffer Tokens (Window / Total) | Older Turns Dropped? | Top Recalled Turn (Vector Memory) | AI Answer |
|---:|---|---|---|---|---|---|
| 1 | `Hi, I am Aarav from Pune.` | `[]` (`update_key_facts`) | 25 / 25 | No | None | Hello Aarav from Pune! I have noted your details. How can I help with your Swiggy order today? [MEMORY] |
| 2 | `My order ORD000266 was very late.` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | 62 / 62 | No | Turn 1 (0.152) | Order ORD000266 (Bengaluru, UPI) had promised ETA 30 min and actual delivery 134 min (delay 104 min). Under Policy P01, delay compensation is INR 100. Refund risk is 0.805 (high). [P01] |
| 3 | `Will I get any compensation for it?` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` (from remembered `ORD000266`) | 100 / 100 | No | Turn 2 (0.113) | Order ORD000266 (Bengaluru, UPI) had promised ETA 30 min and actual delivery 134 min (delay 104 min). Under Policy P01, delay compensation is INR 100. Refund risk is 0.805 (high). [P01] |
| 4 | `Also what is the refund timeline for UPI?` | `search_policy` | 149 / 155 | Yes | Turn 2 (0.271) | Refund Timelines Approved refunds go back to the original payment method. Wallet refunds are instant, UPI refunds take 2 to 3 business days, and card refunds take 5 to 7 business days. Refund timelines start when the refund is approved, not when the order was placed. [P02] |
| 5 | `Can I use two promo codes next time?` | `search_policy` | 132 / 194 | Yes | Turn 2 (0.240) | Promo Codes and Discounts Only one promo code can be applied to an order. Expired or minimum-value-not-met codes are rejected at checkout. Discounts are not combinable with wallet cashback offers. [P08] |
| 6 | `How do I change my registered mobile number?` | `search_policy` | 141 / 241 | Yes | Turn 5 (0.220) | Account and Mobile Number Changes The registered mobile number can be changed from the account settings after verifying a one-time password sent to the existing number. Accounts locked after repeated failed sign-in attempts are unlocked after identity verification. [P09] |
| 7 | `Do Gold members get free delivery?` | `search_policy` | 127 / 282 | Yes | Turn 2 (0.192) | Gold Membership Benefits Gold members get free delivery on orders above 199 INR and priority handling of care tickets. Membership is granted to customers with 12 or more orders in the last 90 days. [P11] |
| 8 | `The app freezes on the cart page.` | `search_policy` | 131 / 325 | Yes | Turn 2 (0.188) | App Problems For crashes, freezing or blank screens, customers should update the app to the latest version and clear its cache. If the problem continues, care logs a technical ticket and shares the ticket number. [P10] |
| 9 | `What is the cancellation fee after the restaurant accepts?` | `search_policy` | 138 / 379 | Yes | Turn 4 (0.324) | Order Cancellation An order can be cancelled free of charge within 60 seconds of placing it. After the restaurant accepts the order, a cancellation fee equal to 50 percent of the order value applies. Once the order is picked up it cannot be cancelled. [P07] |
| 10 | `Is Cash on Delivery allowed for a 2500 rupee order?` | `search_policy` | 142 / 424 | Yes | Turn 7 (0.420) | Cash on Delivery Rules Cash on Delivery is available only for orders up to 2000 INR. Orders above 2000 INR must be paid online. Customers with repeated refused deliveries may lose the cash option. [P06] |
| 11 | `Remind me which order I complained about and what is my name?` | `[]` (`read_key_facts`) | 126 / 451 | Yes | Turn 2 (0.492) | Your name is Aarav (from Pune) and the order you complained about is ORD000266. [MEMORY] |
| 12 | `What did I ask earlier about changing my number?` | `[]` (`memory_recall`) | 142 / 476 | Yes | **Turn 6 (0.555)** | In Turn 6 (similarity 0.555), you asked: "How do I change my registered mobile number?" [MEMORY] |

- **Memory attribution**:
  - **Turn 3**: `key_facts["last_order_id"]` supplied `ORD000266` (104 min delay, INR 100, `[P01]`).
  - **Turn 11**: `key_facts` supplied `name = Aarav`, `city = Pune`, and `last_order_id = ORD000266` after older turns were dropped from the 150-token buffer window (`126 / 451` tokens retained).
  - **Turn 12**: `vector_turns` recalled **Turn 6** (`"How do I change my registered mobile number?"`, cosine similarity **`0.555`**).

## 4. Eight Single-Message Scenario Evaluation

| # | Message | Tools Called | Delay / Compensation / Policy | Matches Expected? |
|---:|---|---|---|---|
| 1 | `ORD000266 was delivered so late, what do I get?` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | `delay 104 min`, `INR 100`, `[P01]` (promised 30, actual 134) | **Yes** |
| 2 | `Order ORD000047 arrived late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | `delay 58 min`, `INR 50`, `[P01]` (promised 41, actual 99) | **Yes** |
| 3 | `ORD000009 reached after a long wait` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | `delay 30 min`, `INR 50`, `[P01]` (promised 37, actual 67) | **Yes** |
| 4 | `ORD000001 was a bit late` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | `delay 29 min`, `INR 0`, `[P01]` (promised 31, actual 60) | **Yes** |
| 5 | `ORD000002 was fine, just checking the status` | `get_order_details`, `check_delay_compensation`, `predict_refund_risk` | `delay 8 min`, `INR 0`, `[P01]` (promised 29, actual 37) | **Yes** |
| 6 | `ORD999999 never reached me` | `get_order_details` (only) | Not-found error -> polite refusal | **Yes** |
| 7 | `Where is ORD00026?` | None | Malformed ID rejected -> polite refusal | **Yes** |
| 8 | `How long does a card refund take?` | `search_policy` | Policy `[P02]` cited (5 to 7 business days) | **Yes** |

## 5. Single Agent vs Multi-Agent Architecture

We built a **single agent** here because the care workflow has only four lightweight, synchronous tools, a deterministic rule table, and a 12-section policy store—so one Perceive–Reason–Act–Observe loop keeps latency low, state shared in a single `Memory` object, and debugging straightforward without inter-agent orchestration overhead. I would split into **several agents** if the system expanded to execute stateful write actions (issuing live bank refunds, contacting riders/restaurants), required specialized compliance verification, or grew to dozens of conflicting tools. In a multi-agent design, I would split into: (1) a **Triage & Intake Agent** (classifies tickets, validates IDs, extracts key facts, and hands off `{category, order_id, user_intent}`), (2) an **Order & Risk Specialist Agent** (runs order lookup, Policy P01 compensation, and `model_v2` scoring, handing off `{order_summary, compensation_inr, risk_prob}`), and (3) a **Policy & Response Agent** (retrieves handbook rules, enforces groundings/refusals, and formats the final customer reply).
