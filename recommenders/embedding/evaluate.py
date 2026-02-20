#!/usr/bin/env python3
"""Temporal holdout evaluation for the embedding-based recommender.

Same evaluation methodology as the popularity and similarity evaluators
(temporal split, same candidate pool, same metrics), but uses semantic
embeddings to score candidates instead of hand-crafted features.

How it works:
    1. Split reading history into train/test by date (same as other evaluators).
    2. Build a user taste vector: take the embeddings of all training books the
       user rated >= threshold, average them weighted by rating strength
       (5-star contributes more than 4-star). This single vector represents
       "what kind of books does this user love?" in embedding space.
    3. Score each test candidate by cosine similarity between its embedding
       and the user taste vector.
    4. Rank by similarity score, compute Precision@K, Recall@K, NDCG@K.

Key difference from the similarity baseline:
    The similarity baseline can only match on exact author names and genre
    labels -- it has no understanding of what a book is actually *about*.
    Embeddings encode semantic meaning from the book's description, so two
    books about "cognitive biases in decision-making" will be close in
    embedding space even if they have different authors and different genre
    labels. This is the first recommender that understands content.

What we're looking for:
    NDCG > 0.77 (the similarity baseline). If embeddings can't beat simple
    author/genre matching, the added complexity and API cost aren't worth it.

Books without embeddings:
    Books that had no description (and therefore no embedding) are scored 0.
    This penalises the embedding model for missing coverage, which is fair --
    a recommender that can only rank 78% of candidates is less useful than
    one that ranks all of them.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommenders.common import (
    book_id,
    load_json,
    ndcg_at_k,
    precision_at_k,
    read_books,
    recall_at_k,
    save_json,
    temporal_split,
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate embedding recommender with temporal holdout")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched books JSON")
    parser.add_argument("--embeddings", default="data/embeddings.json", help="Path to embedding cache")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of latest books as test set")
    parser.add_argument("--top-k", type=int, default=25, help="Top-K for metrics")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to count as relevant")
    parser.add_argument("--metrics-out", default="data/recommenders/embedding/metrics.json", help="Metrics output path")
    args = parser.parse_args()

    # Only evaluate on read-shelf books (to-read books have no ratings).
    books = read_books(load_json(args.history))
    embeddings = load_json(args.embeddings)
    train, test, cutoff = temporal_split(books, test_fraction=args.test_fraction)

    # Build user taste vector: weighted average of embeddings for highly-rated
    # training books. Higher ratings contribute more weight.
    taste_vectors = []
    taste_weights = []
    train_with_embedding = 0
    for book in train:
        rating = book.get("user_rating")
        if rating is None or rating < args.positive_threshold:
            continue
        bid = book_id(book)
        if bid not in embeddings:
            continue
        train_with_embedding += 1
        weight = float(rating - (args.positive_threshold - 1))
        taste_vectors.append(np.array(embeddings[bid]) * weight)
        taste_weights.append(weight)

    if not taste_vectors:
        raise ValueError("No training books have embeddings. Cannot build taste vector.")

    user_taste = np.sum(taste_vectors, axis=0) / sum(taste_weights)

    # Score test candidates by cosine similarity to the user taste vector.
    candidates = list(test)
    candidate_count = len(candidates)
    if candidate_count == 0:
        raise ValueError("No test candidates found.")

    relevant_ids = {
        book_id(b)
        for b in candidates
        if (b.get("user_rating") is not None and int(b["user_rating"]) >= args.positive_threshold)
    }
    relevance_by_id = {book_id(b): float(b.get("user_rating") or 0.0) for b in candidates}

    # Score and rank candidates.
    scored = []
    candidates_with_embedding = 0
    for book in candidates:
        bid = book_id(book)
        if bid in embeddings:
            candidates_with_embedding += 1
            score = cosine_similarity(user_taste, np.array(embeddings[bid]))
        else:
            score = 0.0
        scored.append({
            "book_id": bid,
            "title": book.get("title"),
            "author": book.get("author"),
            "score": score,
            "average_rating": book.get("average_rating"),
        })

    scored.sort(key=lambda x: (x["score"], x.get("average_rating") or 0.0), reverse=True)
    ranked = scored[:min(args.top_k, candidate_count)]
    ranked_ids = [row["book_id"] for row in ranked]

    k = args.top_k
    metrics = {
        "model": "embedding",
        "config": {
            "test_fraction": args.test_fraction,
            "top_k": k,
            "positive_threshold": args.positive_threshold,
            "embedding_model": "text-embedding-3-small",
        },
        "split": {
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "train_count": len(train),
            "test_count": len(test),
            "relevant_test_count": len(relevant_ids),
            "train_with_embedding": train_with_embedding,
            "candidates_with_embedding": candidates_with_embedding,
        },
        "results": {
            "precision_at_k": round(precision_at_k(ranked_ids, relevant_ids, k), 6),
            "recall_at_k": round(recall_at_k(ranked_ids, relevant_ids, k), 6),
            "ndcg_at_k": round(ndcg_at_k(ranked_ids, relevance_by_id, k), 6),
            "coverage": round((len(ranked_ids) / candidate_count) if candidate_count else 0.0, 6),
            "hits_at_k": sum(1 for bid in ranked_ids[:k] if bid in relevant_ids),
        },
    }

    save_json(args.metrics_out, metrics)
    print(f"Wrote metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
