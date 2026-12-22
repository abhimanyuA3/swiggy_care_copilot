"""Part E: Perceive-Reason-Act-Observe Care Copilot agent with tools and memory."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from src.llm import MIN_SCORE, REFUSAL_TEXT, build_prompt, mock_llm
from src.memory import Memory
from src.text import classify_ticket
from src.tools import (
    ORDER_ID_PATTERN,
    check_delay_compensation,
    get_order_details,
    predict_refund_risk,
    search_policy,
)

_ORD_TOKEN_RE = re.compile(r"#?(ORD\d*)\b", re.IGNORECASE)
_DELAY_HINT_RE = re.compile(
    r"\b(late|delay|delayed|compensation|wait|waiting|eta|arrived|status|refund)\b",
    re.IGNORECASE,
)
_RECALL_QUESTION_RE = re.compile(
    r"\b(what did i ask|earlier|previously|before|asked earlier)\b",
    re.IGNORECASE,
)
_KEYFACT_QUESTION_RE = re.compile(
    r"\b(remind me|what is my name|my name|which order|complained about|from which city)\b",
    re.IGNORECASE,
)
_GREETING_ONLY_RE = re.compile(
    r"^\s*(hi|hello|hey|good\s+\w+)[,!.\s]+(i am|my name is)\s+[A-Za-z]+(?:\s+from\s+[A-Za-z]+)?[.!\s]*$",
    re.IGNORECASE,
)


def _format_key_facts(key_facts: Dict[str, Any]) -> str:
    """Safely format key_facts using .get() defaults."""
    name = key_facts.get("name", "unknown")
    city = key_facts.get("city", "unknown")
    last_ord = key_facts.get("last_order_id", "none")
    return f"Customer name: {name}; city: {city}; last order complained about: {last_ord}."


def run_agent(message: str, session: Optional[Memory] = None) -> Dict[str, Any]:
    """Execute Perceive -> Reason -> Act -> Observe stages and return final answer and trace."""
    if session is None:
        session = Memory()

    trace: List[Dict[str, Any]] = []

    # 1. PERCEIVE
    raw_text = "" if message is None else str(message)
    stripped = raw_text.strip()
    if not stripped:
        trace.append(
            {
                "thought": "Input message is empty or whitespace-only; reject politely without calling any tool.",
                "action": "refuse",
                "action_input": {"message": raw_text},
                "observation": "Validation failed: empty message.",
            }
        )
        ans = "Please enter a non-empty care question or order ID so I can help you."
        return {
            "answer": ans,
            "trace": trace,
            "category": None,
            "confidence": 0.0,
            "tools_called": [],
            "recalled_turns": [],
            "buffer_stats": session.buffer_token_stats(),
        }

    ord_tokens = _ORD_TOKEN_RE.findall(stripped)
    malformed_tokens = [tok for tok in ord_tokens if not ORDER_ID_PATTERN.fullmatch(tok.upper())]
    valid_tokens = [tok.upper() for tok in ord_tokens if ORDER_ID_PATTERN.fullmatch(tok.upper())]

    category, confidence = classify_ticket(stripped)
    perceived = {
        "raw_text": stripped,
        "valid_order_ids": valid_tokens,
        "malformed_order_ids": malformed_tokens,
        "ticket_category": category,
        "confidence": confidence,
    }

    # 2. VALIDATION & REASONING
    if malformed_tokens:
        trace.append(
            {
                "thought": (
                    f"Perceived malformed order ID {malformed_tokens[0]} (category={category}). "
                    "Must reject politely without calling any tool."
                ),
                "action": "refuse",
                "action_input": {"order_id": malformed_tokens[0]},
                "observation": "Validation failed: order ID must be ORD followed by exactly six digits.",
            }
        )
        ans = (
            f"The order ID '{malformed_tokens[0]}' appears malformed. Please provide a valid ID "
            "formatted as ORD followed by six digits (for example, ORD000266)."
        )
        session.add_user_turn(stripped)
        session.add_ai_turn(ans)
        return {
            "answer": ans,
            "trace": trace,
            "category": category,
            "confidence": confidence,
            "tools_called": [],
            "recalled_turns": [],
            "buffer_stats": session.buffer_token_stats(),
        }

    # Recall vector memory BEFORE adding the current turn so current text does not self-match
    recalled_turns = session.recall(stripped, k=2)
    history_window = session.history_for_prompt()

    is_recall_q = bool(_RECALL_QUESTION_RE.search(stripped))
    is_keyfact_q = bool(_KEYFACT_QUESTION_RE.search(stripped))
    is_greeting = bool(_GREETING_ONLY_RE.match(stripped))

    # Determine order ID (explicit in message, or remembered for delay/compensation follow-up)
    remembered_ord = session.key_facts.get("last_order_id")
    active_order_id: Optional[str] = valid_tokens[0] if valid_tokens else None
    if active_order_id is None and remembered_ord and not is_keyfact_q and not is_recall_q:
        if _DELAY_HINT_RE.search(stripped) and "refund timeline" not in stripped.lower() and "card refund" not in stripped.lower():
            # Only bind remembered order when asking about "it" / compensation / order status rather than general policy
            if re.search(r"\b(it|my order|compensation|for this|that order)\b", stripped, re.IGNORECASE):
                active_order_id = remembered_ord

    tools_called: List[str] = []
    context_chunks: List[Dict[str, Any]] = []

    # 3. ACT
    if is_recall_q:
        thought = "User is asking about an earlier turn; consult vector memory recall and key facts."
        trace.append(
            {
                "thought": thought,
                "action": "memory_recall",
                "action_input": {"query": stripped, "k": 2},
                "observation": recalled_turns,
            }
        )
        if recalled_turns:
            top_rec = recalled_turns[0]
            mem_text = (
                f"In Turn {top_rec['turn']} (similarity {top_rec['score']:.3f}), you asked: "
                f"\"{top_rec['text']}\""
            )
        else:
            mem_text = "No prior conversation turns are stored in vector memory yet."
        context_chunks.append({"tag": "MEMORY", "text": mem_text})

    elif is_keyfact_q:
        thought = "User is asking about remembered profile/order details; read key_facts safely via .get()."
        kf_summary = _format_key_facts(session.key_facts)
        trace.append(
            {
                "thought": thought,
                "action": "read_key_facts",
                "action_input": {},
                "observation": dict(session.key_facts),
            }
        )
        context_chunks.append(
            {
                "tag": "MEMORY",
                "text": (
                    f"Your name is {session.key_facts.get('name', 'unknown')} "
                    f"(from {session.key_facts.get('city', 'unknown')}) and the order you "
                    f"complained about is {session.key_facts.get('last_order_id', 'none')}."
                ),
            }
        )

    elif is_greeting and active_order_id is None:
        # Update key facts cleanly so greeting response acknowledges name and city
        session.update_key_facts(stripped)
        name = session.key_facts.get("name", "there")
        city = session.key_facts.get("city", "")
        loc_part = f" from {city}" if city else ""
        trace.append(
            {
                "thought": "Greeting with customer introduction detected; record key facts and greet politely.",
                "action": "update_key_facts",
                "action_input": {"text": stripped},
                "observation": dict(session.key_facts),
            }
        )
        context_chunks.append(
            {
                "tag": "MEMORY",
                "text": f"Hello {name}{loc_part}! I have noted your details. How can I help with your Swiggy order today?",
            }
        )

    elif active_order_id is not None:
        # Rule: any well-formed order ID (or remembered order on compensation/delay follow-up) calls get_order_details first
        thought_1 = (
            f"Perceived order ID {active_order_id} (category={category}). "
            "Call get_order_details first to validate existence and fetch delivery timings."
        )
        details = get_order_details(active_order_id)
        tools_called.append("get_order_details")
        trace.append(
            {
                "thought": thought_1,
                "action": "get_order_details",
                "action_input": {"order_id": active_order_id},
                "observation": details,
            }
        )

        if "error" in details:
            # Validation Rule 3: stop immediately on not-found, no other tools called
            ans = (
                f"Sorry, I could not find order {active_order_id} in our records. "
                "Please double-check the order ID and try again."
            )
            session.add_user_turn(stripped)
            session.add_ai_turn(ans)
            return {
                "answer": ans,
                "trace": trace,
                "category": category,
                "confidence": confidence,
                "tools_called": tools_called,
                "recalled_turns": recalled_turns,
                "buffer_stats": session.buffer_token_stats(),
            }

        # Order exists: call check_delay_compensation and predict_refund_risk
        comp = check_delay_compensation(active_order_id)
        tools_called.append("check_delay_compensation")
        trace.append(
            {
                "thought": f"Order {active_order_id} found; check Policy P01 delay compensation.",
                "action": "check_delay_compensation",
                "action_input": {"order_id": active_order_id},
                "observation": comp,
            }
        )

        risk = predict_refund_risk(active_order_id)
        tools_called.append("predict_refund_risk")
        trace.append(
            {
                "thought": f"Score refund risk for {active_order_id} using model_v2.",
                "action": "predict_refund_risk",
                "action_input": {"order_id": active_order_id},
                "observation": risk,
            }
        )

        risk_label = "high" if risk["is_high_risk"] else "low"
        summary_text = (
            f"Order {details['order_id']} ({details['city']}, {details['payment_mode']}) had promised ETA "
            f"{details['promised_eta_min']} min and actual delivery {details['actual_delivery_min']} min "
            f"(delay {comp['delay_min']} min). Under Policy {comp['policy_id']}, delay compensation is "
            f"INR {comp['compensation_inr']}. Refund risk is {risk['risk_probability']:.3f} ({risk_label})."
        )
        context_chunks.append({"tag": comp["policy_id"], "text": summary_text})

    else:
        # Policy question without order ID -> search_policy
        thought = f"No order ID present (category={category}); search the Care Policy Handbook."
        pol_res = search_policy(stripped)
        tools_called.append("search_policy")
        trace.append(
            {
                "thought": thought,
                "action": "search_policy",
                "action_input": {"query": stripped},
                "observation": pol_res,
            }
        )
        results = pol_res["results"]
        if results and results[0]["score"] >= MIN_SCORE:
            context_chunks.extend(results)
        else:
            context_chunks = []

    # Include key facts and recalled turns as supporting context chunks when not already primary
    if context_chunks and context_chunks[0].get("tag") != "MEMORY":
        kf_text = _format_key_facts(session.key_facts)
        context_chunks.append({"tag": "MEMORY", "text": kf_text})
        if recalled_turns:
            rec_str = "; ".join(f"Turn {r['turn']}: {r['text']}" for r in recalled_turns)
            context_chunks.append({"tag": "MEMORY", "text": f"Recalled turns: {rec_str}"})

    # 4. OBSERVE -> build_prompt + mock_llm
    prompt = build_prompt(stripped, chunks=context_chunks, history=history_window)
    final_answer = mock_llm(prompt)

    session.add_user_turn(stripped)
    session.add_ai_turn(final_answer)

    return {
        "answer": final_answer,
        "trace": trace,
        "perceived": perceived,
        "category": category,
        "confidence": confidence,
        "tools_called": tools_called,
        "recalled_turns": recalled_turns,
        "buffer_stats": session.buffer_token_stats(),
    }


if __name__ == "__main__":
    print("=== VALIDATION CASES ===")
    for label, msg in [
        ("Empty", "   "),
        ("Malformed ID", "Where is ORD00026?"),
        ("Unknown ID", "ORD999999 never reached me"),
    ]:
        out = run_agent(msg, Memory())
        print(f"[{label}] tools={out['tools_called']} | ans={out['answer']}")

    print("\n=== 8 SINGLE-MESSAGE SCENARIOS ===")
    scenarios = [
        (1, "ORD000266 was delivered so late, what do I get?"),
        (2, "Order ORD000047 arrived late"),
        (3, "ORD000009 reached after a long wait"),
        (4, "ORD000001 was a bit late"),
        (5, "ORD000002 was fine, just checking the status"),
        (6, "ORD999999 never reached me"),
        (7, "Where is ORD00026?"),
        (8, "How long does a card refund take?"),
    ]
    for sid, msg in scenarios:
        out = run_agent(msg, Memory())
        print(f"Scenario {sid}: tools={out['tools_called']} | ans={out['answer']}")

    print("\n=== 12-TURN SCRIPTED CONVERSATION ===")
    turns = [
        "Hi, I am Aarav from Pune.",
        "My order ORD000266 was very late.",
        "Will I get any compensation for it?",
        "Also what is the refund timeline for UPI?",
        "Can I use two promo codes next time?",
        "How do I change my registered mobile number?",
        "Do Gold members get free delivery?",
        "The app freezes on the cart page.",
        "What is the cancellation fee after the restaurant accepts?",
        "Is Cash on Delivery allowed for a 2500 rupee order?",
        "Remind me which order I complained about and what is my name?",
        "What did I ask earlier about changing my number?",
    ]
    mem = Memory()
    for t_num, msg in enumerate(turns, 1):
        out = run_agent(msg, mem)
        bstat = out["buffer_stats"]
        top_rec = out["recalled_turns"][0] if out["recalled_turns"] else None
        rec_info = f"Turn {top_rec['turn']} ({top_rec['score']:.3f})" if top_rec else "none"
        print(
            f"T{t_num:02d} | User: {msg}\n"
            f"    Tools: {out['tools_called']} | BufTokens: {bstat['window_tokens']}/{bstat['total_tokens']} | Dropped: {bstat['older_turns_dropped']} | TopRecall: {rec_info}\n"
            f"    AI: {out['answer']}"
        )
