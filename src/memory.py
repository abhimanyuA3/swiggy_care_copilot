"""Part E: Conversation buffer, key-fact memory, and vector recall with context-window guard."""
from __future__ import annotations

import re
from typing import Any, Dict, List

import numpy as np

from src.rag import cosine_sim
from src.text import get_embedder

MAX_CONTEXT_TOKENS: int = 150

_NAME_RE = re.compile(r"(?:\bmy name is|\bi am)\s+([A-Za-z]+)", re.IGNORECASE)
_CITY_RE = re.compile(r"\bfrom\s+([A-Za-z]+)", re.IGNORECASE)
_VALID_ORD_RE = re.compile(r"\b(ORD\d{6})\b", re.IGNORECASE)


class Memory:
    """Three-component agent memory: conversation buffer, key facts dict, and vector recall."""

    def __init__(self, max_context_tokens: int = MAX_CONTEXT_TOKENS) -> None:
        self.max_context_tokens = max_context_tokens
        self.buffer: List[Dict[str, str]] = []
        self.key_facts: Dict[str, Any] = {}
        self.vector_turns: List[Dict[str, Any]] = []
        self.user_turn_count: int = 0

    @staticmethod
    def count_tokens(text: str) -> int:
        """Approximate token count as whitespace-separated words."""
        return len(text.split())

    def update_key_facts(self, user_text: str) -> None:
        """Extract customer name, city, and valid order ID into key_facts."""
        name_m = _NAME_RE.search(user_text)
        if name_m:
            candidate = name_m.group(1).strip()
            if candidate.lower() not in {"from", "waiting", "very", "calling", "asking"}:
                self.key_facts["name"] = candidate

        city_m = _CITY_RE.search(user_text)
        if city_m:
            self.key_facts["city"] = city_m.group(1).strip()

        ord_m = _VALID_ORD_RE.search(user_text)
        if ord_m:
            self.key_facts["last_order_id"] = ord_m.group(1).upper()

    def add_user_turn(self, text: str) -> int:
        """Record a user turn in buffer, key_facts, and vector memory; return 1-based user turn number."""
        self.user_turn_count += 1
        self.buffer.append({"role": "user", "text": text})
        self.update_key_facts(text)

        embedder = get_embedder()
        vec = embedder.encode([text], convert_to_numpy=True, show_progress_bar=False)[0]
        self.vector_turns.append(
            {
                "turn": self.user_turn_count,
                "text": text,
                "vector": np.asarray(vec, dtype=np.float32),
            }
        )
        return self.user_turn_count

    def add_ai_turn(self, text: str) -> None:
        """Record an AI response turn in the conversation buffer."""
        self.buffer.append({"role": "AI", "text": text})

    def history_for_prompt(self) -> List[Dict[str, str]]:
        """Return the most recent buffer turns fitting within MAX_CONTEXT_TOKENS."""
        selected_rev: List[Dict[str, str]] = []
        used_tokens = 0
        for turn in reversed(self.buffer):
            t_len = self.count_tokens(turn["text"])
            if used_tokens + t_len <= self.max_context_tokens:
                selected_rev.append(turn)
                used_tokens += t_len
            else:
                break
        return list(reversed(selected_rev))

    def buffer_token_stats(self) -> Dict[str, Any]:
        """Report total buffer tokens, windowed tokens, and whether older turns were dropped."""
        total_tokens = sum(self.count_tokens(t["text"]) for t in self.buffer)
        window = self.history_for_prompt()
        window_tokens = sum(self.count_tokens(t["text"]) for t in window)
        return {
            "total_turns": len(self.buffer),
            "window_turns": len(window),
            "total_tokens": total_tokens,
            "window_tokens": window_tokens,
            "older_turns_dropped": len(window) < len(self.buffer),
        }

    def recall(self, query: str, k: int = 2) -> List[Dict[str, Any]]:
        """Return the top-k most similar stored user turns by cosine similarity."""
        if not self.vector_turns:
            return []
        embedder = get_embedder()
        q_vec = embedder.encode([query], convert_to_numpy=True, show_progress_bar=False)[0]
        scored = []
        for entry in self.vector_turns:
            score = cosine_sim(q_vec, entry["vector"])
            scored.append(
                {
                    "turn": entry["turn"],
                    "text": entry["text"],
                    "score": float(score),
                }
            )
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]
