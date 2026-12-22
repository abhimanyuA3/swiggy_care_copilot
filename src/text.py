"""Part C: Ticket text cleaning, TF-IDF analysis, and ticket routing classifiers."""
from __future__ import annotations

import math
import os
import re
from typing import Any, Dict, List, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import (
    ENGLISH_STOP_WORDS,
    CountVectorizer,
    TfidfVectorizer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

RANDOM_STATE = 42
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_ORDER_REF_RE = re.compile(r"\border\s*#?\s*ord\d+\b|#?ord\d+\b", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_RE = re.compile(r"#\w+")
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")

_EMBEDDER_CACHE = None
_TFIDF_CLF_CACHE = None
_MLP_BUNDLE_CACHE = None


def get_embedder():
    """Lazily load and cache the local SentenceTransformer model (all-MiniLM-L6-v2)."""
    global _EMBEDDER_CACHE
    if _EMBEDDER_CACHE is None:
        from sentence_transformers import SentenceTransformer

        try:
            _EMBEDDER_CACHE = SentenceTransformer(EMBEDDING_MODEL_NAME, local_files_only=True)
        except Exception:
            _EMBEDDER_CACHE = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _EMBEDDER_CACHE


def clean_text(s: str) -> str:
    """Lowercase, strip URLs/order refs/mentions/hashtags/punctuation/digits, and tokenise."""
    if not isinstance(s, str):
        s = "" if s is None else str(s)
    text = s.lower()
    text = _URL_RE.sub(" ", text)
    text = _ORDER_REF_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = _HASHTAG_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    tokens = text.split()
    return " ".join(tokens)


def _simple_stem(word: str) -> str:
    """Lightweight deterministic suffix stemmer for English care-ticket tokens."""
    if len(word) <= 3:
        return word
    for suffix, repl in [
        ("ational", "ate"),
        ("iveness", "ive"),
        ("fulness", "ful"),
        ("ization", "ize"),
        ("ations", "ate"),
        ("ation", "ate"),
        ("ments", "ment"),
        ("ment", ""),
        ("ness", ""),
        ("able", ""),
        ("ible", ""),
        ("ies", "i"),
        ("ied", "i"),
        ("ying", "y"),
        ("ing", ""),
        ("ers", "er"),
        ("ed", ""),
        ("ly", ""),
        ("es", ""),
        ("s", ""),
    ]:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)] + repl
    return word


def preprocess(s: str) -> str:
    """Clean text, remove English stop words, and stem remaining tokens."""
    tokens = clean_text(s).split()
    kept = [_simple_stem(t) for t in tokens if t not in ENGLISH_STOP_WORDS]
    return " ".join(kept)


def tfidf_manual(corpus: Sequence[str], doc_index: int, term: str) -> float:
    """Compute TF-IDF = (count_in_doc / total_terms) * log(N / docs_with_term)."""
    doc_tokens = corpus[doc_index].split() if isinstance(corpus[doc_index], str) else list(corpus[doc_index])
    if not doc_tokens:
        return 0.0
    term_count = sum(1 for tok in doc_tokens if tok == term)
    if term_count == 0:
        return 0.0
    tf = term_count / len(doc_tokens)

    total_docs = len(corpus)
    docs_with_term = 0
    for doc in corpus:
        toks = doc.split() if isinstance(doc, str) else list(doc)
        if term in toks:
            docs_with_term += 1
    if docs_with_term == 0:
        return 0.0
    idf = math.log(total_docs / docs_with_term)
    return float(tf * idf)


class TicketMLP(nn.Module):
    """Two-layer MLP classifier over 384-d sentence embeddings."""

    def __init__(self, input_dim: int = 384, hidden_dim: int = 128, num_classes: int = 6, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def run_text_pipeline(tickets_path: str = os.path.join("data", "raw", "tickets.csv")) -> Dict[str, Any]:
    """Run Part C BoW/TF-IDF analysis, train both ticket classifiers, and save artifacts."""
    df = pd.read_csv(tickets_path)
    df["cleaned_text"] = df["ticket_text"].apply(clean_text)
    df["preprocessed_text"] = df["ticket_text"].apply(preprocess)

    # BoW and TF-IDF matrix stats on full preprocessed corpus
    corpus = df["preprocessed_text"].tolist()
    bow_vec = CountVectorizer()
    bow_mat = bow_vec.fit_transform(corpus)
    tfidf_vec = TfidfVectorizer()
    tfidf_mat = tfidf_vec.fit_transform(corpus)

    bow_zero_pct = 100.0 * (1.0 - bow_mat.nnz / (bow_mat.shape[0] * bow_mat.shape[1]))
    tfidf_zero_pct = 100.0 * (1.0 - tfidf_mat.nnz / (tfidf_mat.shape[0] * tfidf_mat.shape[1]))

    # Class balance
    class_counts = df["category"].value_counts().sort_index().to_dict()
    labels = sorted(df["category"].unique().tolist())

    # 80/20 stratified split (random_state=42)
    idx_all = np.arange(len(df))
    idx_train, idx_test = train_test_split(
        idx_all, test_size=0.2, stratify=df["category"], random_state=RANDOM_STATE
    )

    train_df = df.iloc[idx_train].reset_index(drop=True)
    test_df = df.iloc[idx_test].reset_index(drop=True)

    # Classifier 1: TF-IDF + LogisticRegression (fitted on training tickets only)
    tfidf_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer()),
            ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]
    )
    tfidf_pipe.fit(train_df["preprocessed_text"], train_df["category"])
    c1_pred = tfidf_pipe.predict(test_df["preprocessed_text"])
    c1_report = classification_report(
        test_df["category"], c1_pred, labels=labels, output_dict=True, zero_division=0
    )
    c1_macro_f1 = float(f1_score(test_df["category"], c1_pred, average="macro"))
    c1_cm = confusion_matrix(test_df["category"], c1_pred, labels=labels)

    os.makedirs("models", exist_ok=True)
    joblib.dump(tfidf_pipe, os.path.join("models", "ticket_tfidf_v1.pkl"))

    # Classifier 2: all-MiniLM-L6-v2 embeddings + PyTorch MLP
    embedder = get_embedder()
    embeddings = embedder.encode(df["cleaned_text"].tolist(), convert_to_numpy=True, show_progress_bar=False)
    assert embeddings.shape[1] == 384, f"Expected 384 columns, got {embeddings.shape[1]}"

    label_to_idx = {lbl: i for i, lbl in enumerate(labels)}
    idx_to_label = {i: lbl for i, lbl in enumerate(labels)}

    X_train_emb = torch.tensor(embeddings[idx_train], dtype=torch.float32)
    y_train_idx = torch.tensor([label_to_idx[c] for c in train_df["category"]], dtype=torch.long)
    X_test_emb = torch.tensor(embeddings[idx_test], dtype=torch.float32)
    y_test_idx = torch.tensor([label_to_idx[c] for c in test_df["category"]], dtype=torch.long)

    torch.manual_seed(RANDOM_STATE)
    mlp = TicketMLP(input_dim=384, hidden_dim=128, num_classes=len(labels), dropout=0.3)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)

    loss_history = []
    epochs = 100
    mlp.train()
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad()                      # 1. clear gradients
        logits = mlp(X_train_emb)                  # 2. forward pass
        loss = criterion(logits, y_train_idx)      # 3. compute loss
        loss.backward()                            # 4. backward pass
        optimizer.step()                           # 5. parameter update
        if epoch % 10 == 0:
            loss_history.append({"epoch": epoch, "loss": float(loss.item())})

    mlp.eval()
    with torch.no_grad():
        train_logits = mlp(X_train_emb)
        train_preds = torch.argmax(train_logits, dim=1).numpy()
        train_macro_f1 = float(f1_score(y_train_idx.numpy(), train_preds, average="macro"))

        test_logits = mlp(X_test_emb)
        test_preds_idx = torch.argmax(test_logits, dim=1).numpy()
        c2_pred = [idx_to_label[int(i)] for i in test_preds_idx]

    c2_report = classification_report(
        test_df["category"], c2_pred, labels=labels, output_dict=True, zero_division=0
    )
    c2_macro_f1 = float(f1_score(test_df["category"], c2_pred, average="macro"))
    c2_cm = confusion_matrix(test_df["category"], c2_pred, labels=labels)

    torch.save(
        {
            "state_dict": mlp.state_dict(),
            "labels": labels,
            "input_dim": 384,
            "hidden_dim": 128,
            "dropout": 0.3,
        },
        os.path.join("models", "ticket_mlp_v1.pt"),
    )

    # Collect misclassified examples
    c1_errors = []
    c2_errors = []
    for i in range(len(test_df)):
        row = test_df.iloc[i]
        true_cat = row["category"]
        if c1_pred[i] != true_cat:
            c1_errors.append(
                {
                    "classifier": "Classifier 1 (TF-IDF + LogReg)",
                    "ticket_id": row["ticket_id"],
                    "ticket_text": row["ticket_text"],
                    "true_category": true_cat,
                    "predicted_category": c1_pred[i],
                }
            )
        if c2_pred[i] != true_cat:
            c2_errors.append(
                {
                    "classifier": "Classifier 2 (Embeddings + MLP)",
                    "ticket_id": row["ticket_id"],
                    "ticket_text": row["ticket_text"],
                    "true_category": true_cat,
                    "predicted_category": c2_pred[i],
                }
            )

    return {
        "df": df,
        "corpus": corpus,
        "vocab_size": len(bow_vec.vocabulary_),
        "bow_shape": bow_mat.shape,
        "tfidf_shape": tfidf_mat.shape,
        "bow_zero_pct": bow_zero_pct,
        "tfidf_zero_pct": tfidf_zero_pct,
        "class_counts": class_counts,
        "labels": labels,
        "c1_report": c1_report,
        "c1_macro_f1": c1_macro_f1,
        "c1_cm": c1_cm,
        "c2_report": c2_report,
        "c2_macro_f1": c2_macro_f1,
        "c2_train_macro_f1": train_macro_f1,
        "c2_cm": c2_cm,
        "loss_history": loss_history,
        "c1_errors": c1_errors,
        "c2_errors": c2_errors,
    }


def _load_mlp_bundle():
    global _MLP_BUNDLE_CACHE
    if _MLP_BUNDLE_CACHE is None:
        bundle = torch.load(os.path.join("models", "ticket_mlp_v1.pt"), map_location="cpu", weights_only=True)
        model = TicketMLP(
            input_dim=bundle["input_dim"],
            hidden_dim=bundle["hidden_dim"],
            num_classes=len(bundle["labels"]),
            dropout=bundle["dropout"],
        )
        model.load_state_dict(bundle["state_dict"])
        model.eval()
        _MLP_BUNDLE_CACHE = (model, bundle["labels"])
    return _MLP_BUNDLE_CACHE


def _load_tfidf_clf():
    global _TFIDF_CLF_CACHE
    if _TFIDF_CLF_CACHE is None:
        _TFIDF_CLF_CACHE = joblib.load(os.path.join("models", "ticket_tfidf_v1.pkl"))
    return _TFIDF_CLF_CACHE


def classify_ticket(text: str) -> Tuple[str, float]:
    """Classify a customer ticket into (category, confidence) using the chosen Classifier 2 (Embeddings + MLP)."""
    cleaned = clean_text(text)
    if not cleaned:
        return ("app_or_account", 0.0)
    embedder = get_embedder()
    vec = embedder.encode([cleaned], convert_to_numpy=True, show_progress_bar=False)
    model, labels = _load_mlp_bundle()
    with torch.no_grad():
        logits = model(torch.tensor(vec, dtype=torch.float32))
        probs = torch.softmax(logits, dim=1).numpy()[0]
    best_idx = int(np.argmax(probs))
    return (str(labels[best_idx]), float(probs[best_idx]))


if __name__ == "__main__":
    res = run_text_pipeline()
    print(f"Vocab size: {res['vocab_size']}")
    print(f"BoW shape: {res['bow_shape']}, zero%: {res['bow_zero_pct']:.2f}%")
    print(f"TF-IDF shape: {res['tfidf_shape']}, zero%: {res['tfidf_zero_pct']:.2f}%")
    print("Class counts:", res["class_counts"])
    print(f"Classifier 1 (TF-IDF + LogReg) Macro-F1: {res['c1_macro_f1']:.4f}")
    print(f"Classifier 2 (Embeddings + MLP) Train Macro-F1: {res['c2_train_macro_f1']:.4f}, Test Macro-F1: {res['c2_macro_f1']:.4f}")
    print("Classifier 1 errors:", len(res["c1_errors"]), "| Classifier 2 errors:", len(res["c2_errors"]))
    print("Loss history:", res["loss_history"])
    print("Test classify_ticket:", classify_ticket("my order has not arrived and it is late"))
