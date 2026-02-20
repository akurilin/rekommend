#!/usr/bin/env python3
"""Hybrid ranking recommender.

Combines signals from all three existing recommenders (embedding similarity,
author/genre similarity, popularity) plus metadata features into a learned
logistic regression ranker.

How it works:
    1. Train a logistic regression on the user's rated reading history using
       7 features extracted from the three base recommenders.
    2. Score each to_read candidate with the trained model's predict_proba.
    3. Sort by predicted probability, return the top K.

Why this is better than individual recommenders:
    Each base recommender uses a single signal with hand-tuned weights. The
    hybrid learns the optimal blend from actual reading behaviour. It can
    discover that e.g. author identity matters more than embedding similarity,
    or that shorter books in familiar genres are preferred -- patterns that
    no single recommender captures.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from recommenders.common import (
    book_id,
    build_similarity_profile,
    load_json,
    save_json,
    temporal_split,
)
from recommenders.hybrid.evaluate import (
    FEATURE_NAMES,
    compute_normalization_stats,
    cosine_similarity,
    extract_features,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid ranking recommender")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched read history JSON")
    parser.add_argument("--candidates", default="data/to_read.enriched.json", help="Path to candidate books JSON")
    parser.add_argument("--embeddings", default="data/embeddings.json", help="Path to embedding cache")
    parser.add_argument("--top-k", type=int, default=25, help="Number of recommendations to output")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Temporal holdout fraction")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to treat as positive")
    parser.add_argument("--output", default="data/recommenders/hybrid/recs.json", help="Output JSON path")
    args = parser.parse_args()

    history = load_json(args.history)
    embeddings = load_json(args.embeddings)
    train, _, cutoff = temporal_split(history, test_fraction=args.test_fraction)

    # Build user taste vector (same as embedding recommender).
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

    user_taste = None
    if taste_vectors:
        user_taste = np.sum(taste_vectors, axis=0) / sum(taste_weights)

    # Build similarity profile.
    profile = build_similarity_profile(train, positive_threshold=args.positive_threshold)

    # Load candidates and compute normalisation stats from train + candidates.
    candidates = load_json(args.candidates)
    all_books = train + candidates
    page_min, page_max, year_min, year_max, genre_max = compute_normalization_stats(all_books)

    # Build training data from rated train books.
    X_train_list = []
    y_train_list = []
    for book in train:
        rating = book.get("user_rating")
        if rating is None:
            continue
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        X_train_list.append(features)
        y_train_list.append(1 if rating >= args.positive_threshold else 0)

    X_train = np.array(X_train_list)
    y_train = np.array(y_train_list)

    # Standardise and train.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Score and rank candidates.
    scored = []
    for book in candidates:
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        features_scaled = scaler.transform(features.reshape(1, -1))
        score = float(model.predict_proba(features_scaled)[0, 1])
        scored.append({
            "book_id": book_id(book),
            "title": book.get("title"),
            "author": book.get("author"),
            "score": round(score, 6),
            "average_rating": book.get("average_rating"),
            "date_added": book.get("date_added"),
        })

    scored.sort(key=lambda x: (x["score"], x.get("average_rating") or 0.0), reverse=True)
    recs = scored[:args.top_k]

    # Learned feature weights for transparency.
    coef = model.coef_[0]
    feature_weights = {name: round(float(w), 6) for name, w in zip(FEATURE_NAMES, coef)}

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
            "model_info": {
                "feature_weights": feature_weights,
                "intercept": round(float(model.intercept_[0]), 6),
            },
        },
    )
    print(f"Wrote {len(recs)} recommendations to {args.output}")


if __name__ == "__main__":
    main()
