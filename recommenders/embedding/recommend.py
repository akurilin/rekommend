#!/usr/bin/env python3
"""Embedding-based recommender.

Scores candidate books by semantic similarity to the user's reading taste,
using OpenAI text-embedding-3-small vectors.

How it works:
    1. Build a user taste vector from the training portion of reading history:
       take the embeddings of all books rated >= threshold, average them
       weighted by rating strength (5-star contributes more than 4-star).
    2. Score each candidate by cosine similarity between its embedding and
       the user taste vector.
    3. Sort by similarity score, return the top K.

Why this is better than the similarity baseline:
    The similarity baseline can only match on exact author names and genre
    labels. This recommender understands what a book is actually *about*
    via its description embedding, so it can surface books by new authors
    in unfamiliar genres as long as the content is semantically similar to
    what the user has loved.

Books without embeddings:
    Candidates missing embeddings (no description available) get score 0.
    They'll appear at the bottom of the ranking. This is a fair penalty --
    a recommender that can't score every candidate is less useful.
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
    parser = argparse.ArgumentParser(description="Embedding-based recommender")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched read history JSON")
    parser.add_argument("--candidates", default="data/to_read.enriched.json", help="Path to candidate books JSON")
    parser.add_argument("--embeddings", default="data/embeddings.json", help="Path to embedding cache")
    parser.add_argument("--top-k", type=int, default=25, help="Number of recommendations to output")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Temporal holdout fraction")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to treat as positive")
    parser.add_argument("--output", default="data/recommenders/embedding/recs.json", help="Output JSON path")
    args = parser.parse_args()

    history = load_json(args.history)
    embeddings = load_json(args.embeddings)
    train, _, cutoff = temporal_split(history, test_fraction=args.test_fraction)

    # Build user taste vector from positively-rated training books.
    taste_vectors = []
    taste_weights = []
    for book in train:
        rating = book.get("user_rating")
        if rating is None or rating < args.positive_threshold:
            continue
        bid = book_id(book)
        if bid not in embeddings:
            continue
        weight = float(rating - (args.positive_threshold - 1))
        taste_vectors.append(np.array(embeddings[bid]) * weight)
        taste_weights.append(weight)

    if not taste_vectors:
        raise ValueError("No training books have embeddings. Cannot build taste vector.")

    user_taste = np.sum(taste_vectors, axis=0) / sum(taste_weights)

    # Score and rank candidates.
    candidates = load_json(args.candidates)
    scored = []
    for book in candidates:
        bid = book_id(book)
        if bid in embeddings:
            score = cosine_similarity(user_taste, np.array(embeddings[bid]))
        else:
            score = 0.0
        scored.append({
            "book_id": bid,
            "title": book.get("title"),
            "author": book.get("author"),
            "score": round(score, 6),
            "average_rating": book.get("average_rating"),
            "date_added": book.get("date_added"),
        })

    scored.sort(key=lambda x: (x["score"], x.get("average_rating") or 0.0), reverse=True)
    recs = scored[:args.top_k]

    save_json(
        args.output,
        {
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "top_k": args.top_k,
            "recommendations": recs,
            "stats": {
                "train_books": len(train),
                "taste_books_used": len(taste_vectors),
                "total_candidates": len(candidates),
                "candidates_with_embedding": sum(1 for b in candidates if book_id(b) in embeddings),
            },
        },
    )
    print(f"Wrote {len(recs)} recommendations to {args.output}")


if __name__ == "__main__":
    main()
