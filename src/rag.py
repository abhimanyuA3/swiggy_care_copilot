"""Part D: Policy chunking, embedding store, cosine similarity, and retrieval."""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity as sk_cosine_similarity

from src.text import get_embedder

DEFAULT_POLICIES_PATH = os.path.join("data", "raw", "policies.md")
DEFAULT_STORE_PATH = os.path.join("data", "processed", "policy_store.json")

_STORE_CACHE: Optional[List[Dict[str, Any]]] = None

IN_SCOPE_EVAL: List[Tuple[int, str, str]] = [
    (1, "My food reached after an hour, do I get anything for the wait?", "P01"),
    (2, "How long until the money is back in my bank account after cancelling?", "P02"),
    (3, "They forgot to include my raita", "P03"),
    (4, "The biryani was stone cold and soggy when it arrived", "P04"),
    (5, "Amount debited from my UPI but the order did not go through", "P05"),
    (6, "Can I pay by cash for a 3000 rupee order?", "P06"),
    (7, "I changed my mind right after placing the order, any charge?", "P07"),
    (8, "Can I use two coupons together?", "P08"),
    (9, "I got a new SIM and need to update my registered number", "P09"),
    (10, "The app freezes whenever I open the cart", "P10"),
    (11, "Do Gold members pay delivery fee on small orders?", "P11"),
    (12, "Nobody solved my issue for three days, who do I talk to?", "P12"),
]

OUT_OF_SCOPE_EVAL: List[str] = [
    "What is the capital of Australia?",
    "Recommend a good laptop under 60000 rupees",
    "How do I invest in mutual funds?",
]


def chunk_sections(policies_path: str = DEFAULT_POLICIES_PATH) -> List[Dict[str, Any]]:
    """Split policies.md into one chunk per policy section (P01..P12), preserving IDs."""
    with open(policies_path, "r", encoding="utf-8") as f:
        text = f.read()

    parts = re.split(r"(?=^## P\d{2}\b)", text, flags=re.MULTILINE)
    chunks: List[Dict[str, Any]] = []
    for part in parts:
        stripped = part.strip()
        m = re.match(r"^## (P\d{2})\b", stripped)
        if m:
            pid = m.group(1)
            chunks.append({"chunk_id": pid, "policy_id": pid, "text": stripped})
    return chunks


def chunk_fixed_size(
    policies_path: str = DEFAULT_POLICIES_PATH, size: int = 200
) -> List[Dict[str, Any]]:
    """Split the full policy handbook text into fixed-size 200-character chunks."""
    with open(policies_path, "r", encoding="utf-8") as f:
        text = f.read()

    section_chunks = chunk_sections(policies_path)
    chunks: List[Dict[str, Any]] = []
    for idx, start in enumerate(range(0, len(text), size)):
        end = min(start + size, len(text))
        snippet = text[start:end]
        # Track overlapping policy sections for evaluation
        overlapping_pids = []
        for sec in section_chunks:
            sec_start = text.find(sec["text"])
            sec_end = sec_start + len(sec["text"])
            if max(start, sec_start) < min(end, sec_end):
                overlapping_pids.append(sec["policy_id"])
        chunks.append(
            {
                "chunk_id": f"FIXED_{idx:02d}",
                "start": start,
                "end": end,
                "overlapping_policies": overlapping_pids,
                "text": snippet,
            }
        )
    return chunks


def cosine_sim(a: Sequence[float] | np.ndarray, b: Sequence[float] | np.ndarray) -> float:
    """Compute cosine similarity from dot product and vector magnitudes."""
    va = np.asarray(a, dtype=np.float64)
    vb = np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
    if denom == 0.0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def build_and_save_store(
    policies_path: str = DEFAULT_POLICIES_PATH,
    store_path: str = DEFAULT_STORE_PATH,
) -> List[Dict[str, Any]]:
    """Embed section chunks with all-MiniLM-L6-v2 and persist to plain JSON."""
    chunks = chunk_sections(policies_path)
    embedder = get_embedder()
    vectors = embedder.encode([c["text"] for c in chunks], convert_to_numpy=True, show_progress_bar=False)
    assert vectors.shape[1] == 384, f"Expected 384 dimensions, got {vectors.shape[1]}"

    store: List[Dict[str, Any]] = []
    for chunk, vec in zip(chunks, vectors):
        store.append(
            {
                "chunk_id": chunk["chunk_id"],
                "policy_id": chunk["policy_id"],
                "text": chunk["text"],
                "vector": [float(x) for x in vec],
            }
        )

    os.makedirs(os.path.dirname(store_path) or ".", exist_ok=True)
    with open(store_path, "w", encoding="utf-8") as f:
        json.dump(store, f, indent=2)

    global _STORE_CACHE
    _STORE_CACHE = store
    return store


def load_store(store_path: str = DEFAULT_STORE_PATH) -> List[Dict[str, Any]]:
    """Load the persisted policy vector store from disk."""
    global _STORE_CACHE
    if _STORE_CACHE is not None and store_path == DEFAULT_STORE_PATH:
        return _STORE_CACHE
    if not os.path.exists(store_path):
        return build_and_save_store(DEFAULT_POLICIES_PATH, store_path)
    with open(store_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if store_path == DEFAULT_STORE_PATH:
        _STORE_CACHE = data
    return data


def retrieve(
    query: str,
    k: int = 3,
    store: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Retrieve the top-k policy chunks sorted by descending cosine similarity."""
    if store is None:
        store = load_store()
    embedder = get_embedder()
    q_vec = embedder.encode([query], convert_to_numpy=True, show_progress_bar=False)[0]

    scored = []
    for entry in store:
        score = cosine_sim(q_vec, entry["vector"])
        scored.append(
            {
                "chunk_id": entry["chunk_id"],
                "policy_id": entry.get("policy_id", entry["chunk_id"]),
                "text": entry["text"],
                "score": float(score),
            }
        )
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def keyword_retrieve(
    query: str,
    chunks: List[Dict[str, Any]],
    k: int = 3,
) -> List[Dict[str, Any]]:
    """Score chunks by overlap count of non-stopword lowercased query words."""
    q_words = {
        w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in ENGLISH_STOP_WORDS
    }
    scored = []
    for entry in chunks:
        c_words = set(re.findall(r"[a-z0-9]+", entry["text"].lower()))
        overlap = len(q_words & c_words)
        scored.append(
            {
                "chunk_id": entry["chunk_id"],
                "policy_id": entry.get("policy_id", entry["chunk_id"]),
                "text": entry["text"],
                "score": float(overlap),
            }
        )
    scored.sort(key=lambda r: r["score"], reverse=True)
    return scored[:k]


def evaluate_rag() -> Dict[str, Any]:
    """Run all Part D checks: chunkers, cosine verification, retrieval eval, and OOS scores."""
    sec_store = build_and_save_store()
    fixed_chunks = chunk_fixed_size()
    embedder = get_embedder()
    fixed_vecs = embedder.encode(
        [c["text"] for c in fixed_chunks], convert_to_numpy=True, show_progress_bar=False
    )
    assert fixed_vecs.shape[1] == 384, f"Expected 384 columns, got {fixed_vecs.shape[1]}"

    fixed_store = []
    for c, v in zip(fixed_chunks, fixed_vecs):
        fixed_store.append({**c, "vector": v})

    # Verify cosine_sim against sklearn on >= 20 vector pairs
    rng = np.random.default_rng(42)
    max_diff = 0.0
    for i in range(25):
        a = sec_store[i % len(sec_store)]["vector"]
        b = fixed_vecs[(i * 3) % len(fixed_vecs)]
        ours = cosine_sim(a, b)
        sk = float(sk_cosine_similarity([a], [b])[0, 0])
        max_diff = max(max_diff, abs(ours - sk))
    # Also add random pairs
    for _ in range(10):
        a = rng.normal(size=384)
        b = rng.normal(size=384)
        max_diff = max(max_diff, abs(cosine_sim(a, b) - float(sk_cosine_similarity([a], [b])[0, 0])))
    assert max_diff < 1e-6, f"Cosine diff too large: {max_diff}"

    # Evaluate 12 in-scope queries
    sec_hit1 = sec_hit3 = 0
    fix_hit1 = fix_hit3 = 0
    kw_hit1 = kw_hit3 = 0
    eval_rows = []

    for qid, question, expected in IN_SCOPE_EVAL:
        sec_res = retrieve(question, k=3, store=sec_store)
        fix_res_all = []
        q_vec = embedder.encode([question], convert_to_numpy=True, show_progress_bar=False)[0]
        for entry in fixed_store:
            fix_res_all.append(
                {
                    "chunk_id": entry["chunk_id"],
                    "overlapping_policies": entry["overlapping_policies"],
                    "score": cosine_sim(q_vec, entry["vector"]),
                    "text": entry["text"],
                }
            )
        fix_res_all.sort(key=lambda r: r["score"], reverse=True)
        fix_res = fix_res_all[:3]
        kw_res = keyword_retrieve(question, sec_store, k=3)

        if sec_res[0]["policy_id"] == expected:
            sec_hit1 += 1
        if any(r["policy_id"] == expected for r in sec_res):
            sec_hit3 += 1

        if expected in fix_res[0]["overlapping_policies"]:
            fix_hit1 += 1
        if any(expected in r["overlapping_policies"] for r in fix_res):
            fix_hit3 += 1

        if kw_res[0]["policy_id"] == expected:
            kw_hit1 += 1
        if any(r["policy_id"] == expected for r in kw_res):
            kw_hit3 += 1

        eval_rows.append(
            {
                "id": qid,
                "question": question,
                "expected": expected,
                "sec_top1": sec_res[0]["policy_id"],
                "sec_top1_score": sec_res[0]["score"],
                "fix_top1": f"{fix_res[0]['chunk_id']} ({','.join(fix_res[0]['overlapping_policies'])})",
                "fix_top1_ok": expected in fix_res[0]["overlapping_policies"],
                "kw_top1": kw_res[0]["policy_id"],
                "kw_top1_score": kw_res[0]["score"],
            }
        )

    oos_rows = []
    for q in OUT_OF_SCOPE_EVAL:
        r = retrieve(q, k=3, store=sec_store)
        oos_rows.append({"question": q, "top1_id": r[0]["policy_id"], "top1_score": r[0]["score"]})

    return {
        "n_section_chunks": len(sec_store),
        "n_fixed_chunks": len(fixed_chunks),
        "fixed_chunks": fixed_chunks,
        "cosine_max_diff": max_diff,
        "sec_hit1": sec_hit1,
        "sec_hit3": sec_hit3,
        "fix_hit1": fix_hit1,
        "fix_hit3": fix_hit3,
        "kw_hit1": kw_hit1,
        "kw_hit3": kw_hit3,
        "eval_rows": eval_rows,
        "oos_rows": oos_rows,
    }


if __name__ == "__main__":
    res = evaluate_rag()
    print(f"Section chunks: {res['n_section_chunks']} | Fixed chunks: {res['n_fixed_chunks']}")
    print(f"Max cosine_sim abs diff vs sklearn: {res['cosine_max_diff']:.3e}")
    print(
        f"Section hit@1={res['sec_hit1']}/12 ({res['sec_hit1']/12*100:.1f}%), hit@3={res['sec_hit3']}/12 ({res['sec_hit3']/12*100:.1f}%)"
    )
    print(
        f"Fixed   hit@1={res['fix_hit1']}/12 ({res['fix_hit1']/12*100:.1f}%), hit@3={res['fix_hit3']}/12 ({res['fix_hit3']/12*100:.1f}%)"
    )
    print(
        f"Keyword hit@1={res['kw_hit1']}/12 ({res['kw_hit1']/12*100:.1f}%), hit@3={res['kw_hit3']}/12 ({res['kw_hit3']/12*100:.1f}%)"
    )
    print("\nIn-scope top-1 breakdown:")
    for r in res["eval_rows"]:
        print(
            f"  #{r['id']:2d} exp={r['expected']} | sec={r['sec_top1']} ({r['sec_top1_score']:.4f}) | fix={r['fix_top1']} ok={r['fix_top1_ok']} | kw={r['kw_top1']} ({int(r['kw_top1_score'])})"
        )
    print("\nOut-of-scope top-1 scores:")
    for r in res["oos_rows"]:
        print(f"  '{r['question']}' -> {r['top1_id']} ({r['top1_score']:.4f})")
    print("\nSample mid-word fixed chunks:")
    for c in res["fixed_chunks"]:
        t = c["text"]
        if not t[0].isspace() or not t[-1].isspace():
            print(f"  {c['chunk_id']} [{c['start']}:{c['end']}]: {repr(t)}")
