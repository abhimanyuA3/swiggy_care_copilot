"""Part D: Prompt builder, deterministic mock LLM, and grounded policy answering."""
from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from src.rag import IN_SCOPE_EVAL, OUT_OF_SCOPE_EVAL, retrieve

MIN_SCORE: float = 0.20
REFUSAL_TEXT: str = "No policy found for this question."
SYSTEM_PROMPT_PATH: str = os.path.join("prompts", "system_prompt.md")


def _load_static_sections() -> Dict[str, str]:
    """Load Goal, Constraint, Format, and Example sections from prompts/system_prompt.md."""
    if os.path.exists(SYSTEM_PROMPT_PATH):
        with open(SYSTEM_PROMPT_PATH, "r", encoding="utf-8") as f:
            raw = f.read()
    else:
        raw = ""

    sections: Dict[str, str] = {}
    headers = ["Goal", "Constraint", "Format", "Example"]
    pattern = re.compile(r"^(Goal|Constraint|Format|Example):\s*$", re.MULTILINE)
    matches = list(pattern.finditer(raw))
    for idx, m in enumerate(matches):
        name = m.group(1)
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw)
        sections[name] = raw[start:end].strip()

    defaults = {
        "Goal": "Answer the customer's Swiggy care question accurately and concisely using only the provided Context.",
        "Constraint": (
            "- Answer ONLY from the Context provided below.\n"
            "- Cite the source tag in square brackets (e.g., [P01] or [MEMORY]).\n"
            "- Say plainly 'No policy found for this question.' when the context does not contain the answer.\n"
            "- Keep the answer under 80 words."
        ),
        "Format": "A concise plain-text answer under 80 words ending with [SOURCE_TAG], or exactly 'No policy found for this question.'",
        "Example": (
            "Example 1:\nContext: [P01] Delay >= 30 min gives 50 INR wallet credit.\n"
            "Answer: Orders delayed 30+ minutes receive a 50 INR wallet credit. [P01]\n\n"
            "Example 2:\nContext: INSUFFICIENT\nAnswer: No policy found for this question."
        ),
    }
    for h in headers:
        if h not in sections or not sections[h]:
            sections[h] = defaults[h]
    return sections


def _format_chunk_line(chunk: Dict[str, Any] | str) -> str:
    """Format a retrieved policy, tool, or memory chunk with its [TAG] prefix."""
    if isinstance(chunk, str):
        text = chunk.strip()
        if text.startswith("["):
            return text
        return f"[CONTEXT] {text}"

    tag = str(chunk.get("tag") or chunk.get("policy_id") or chunk.get("chunk_id") or "CONTEXT").strip("[]")
    body = " ".join(str(chunk.get("text", "")).splitlines()).strip()
    return f"[{tag}] {body}"


def build_prompt(
    query: str,
    chunks: Optional[List[Dict[str, Any] | str]],
    history: Optional[List[Dict[str, str]] | str] = None,
) -> str:
    """Build a structured prompt with Goal, Context, Constraint, Format, and Example sections."""
    static = _load_static_sections()

    if not chunks:
        context_block = "INSUFFICIENT"
    else:
        lines = [_format_chunk_line(c) for c in chunks]
        if history:
            if isinstance(history, str):
                hist_str = history.strip()
            else:
                hist_str = " | ".join(
                    f"{t.get('role', 'user')}: {t.get('text', '')}" for t in history
                )
            if hist_str:
                lines.append(f"Conversation History: {hist_str}")
        context_block = "\n".join(lines)

    prompt = (
        f"Goal:\n{static['Goal']}\nQuery: {query}\n\n"
        f"Context:\n{context_block}\n\n"
        f"Constraint:\n{static['Constraint']}\n\n"
        f"Format:\n{static['Format']}\n\n"
        f"Example:\n{static['Example']}\n"
    )
    return prompt


def mock_llm(prompt: str) -> str:
    """Deterministic local LLM stub: builds a grounded <80-word answer from the first Context chunk."""
    m = re.search(r"Context:\s*\n(.*?)\n\s*Constraint:", prompt, flags=re.DOTALL)
    if not m:
        return REFUSAL_TEXT

    ctx_block = m.group(1).strip()
    if not ctx_block or ctx_block.upper().startswith("INSUFFICIENT"):
        return REFUSAL_TEXT

    first_line = ""
    for line in ctx_block.splitlines():
        s = line.strip()
        if s and not s.startswith("Conversation History:"):
            first_line = s
            break

    if not first_line or first_line.upper() == "INSUFFICIENT":
        return REFUSAL_TEXT

    tag_match = re.match(r"^\[([A-Za-z0-9_-]+)\]\s*(.+)$", first_line)
    if not tag_match:
        return REFUSAL_TEXT

    tag = tag_match.group(1)
    body = tag_match.group(2).strip()
    # Strip markdown section heading prefix such as "## P01 - Late Delivery Compensation"
    body = re.sub(r"^##\s*P\d{2}\s*-\s*[^A-Z0-9]*", "", body).strip()
    # If heading title remained before sentence, remove the title prefix before the actual sentence if helpful,
    # while keeping full informative content under 80 words.
    body = re.sub(r"^##\s*P\d{2}\s*-\s*", "", body).strip()

    words = body.split()
    max_body_words = 75
    if len(words) > max_body_words:
        words = words[:max_body_words]
        trimmed = " ".join(words).rstrip(".,;:") + "..."
    else:
        trimmed = " ".join(words)

    return f"{trimmed} [{tag}]"


def answer(query: str, k: int = 3, history: Optional[List[Dict[str, str]] | str] = None) -> str:
    """Retrieve policy chunks, check MIN_SCORE threshold, build prompt, and run mock_llm."""
    results = retrieve(query, k=k)
    if not results or results[0]["score"] < MIN_SCORE:
        prompt = build_prompt(query, chunks=[], history=history)
        return mock_llm(prompt)
    prompt = build_prompt(query, chunks=results, history=history)
    return mock_llm(prompt)


if __name__ == "__main__":
    print(f"Using MIN_SCORE = {MIN_SCORE}\n")
    print("=== 12 IN-SCOPE QUERIES ===")
    in_correct = 0
    in_refused = 0
    for qid, q, expected in IN_SCOPE_EVAL:
        top = retrieve(q, k=3)[0]
        ans = answer(q)
        if ans == REFUSAL_TEXT:
            in_refused += 1
        if f"[{expected}]" in ans:
            in_correct += 1
        print(f"#{qid:2d} (exp={expected}, top={top['policy_id']}@{top['score']:.4f}): {ans}")

    print("\n=== 3 OUT-OF-SCOPE QUERIES ===")
    oos_refused = 0
    for q in OUT_OF_SCOPE_EVAL:
        top = retrieve(q, k=3)[0]
        ans = answer(q)
        if ans == REFUSAL_TEXT:
            oos_refused += 1
        print(f"OOS (top={top['policy_id']}@{top['score']:.4f}) '{q}' -> {ans}")

    print(f"\nSummary: in_correct={in_correct}/12, in_refused={in_refused}/12, oos_refused={oos_refused}/3")
