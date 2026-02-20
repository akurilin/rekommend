#!/usr/bin/env python3
"""Hybrid ranking recommender.

Combines signals from all three existing recommenders (embedding similarity,
author/genre similarity, popularity) plus metadata features into a learned
logistic regression ranker.

How it works:
    1. Train a logistic regression on the user's rated reading history using
       7 features extracted from the three base recommenders.
    2. Also incorporate swiped to-read books as additional training examples
       (interested = positive, not interested = negative).
    3. Score each unswiped to-read candidate with the trained model's
       predict_proba.
    4. Sort by predicted probability, return the top K.
    5. Append a snapshot to the training log for tracking model evolution.

Why this is better than individual recommenders:
    Each base recommender uses a single signal with hand-tuned weights. The
    hybrid learns the optimal blend from actual reading behaviour. It can
    discover that e.g. author identity matters more than embedding similarity,
    or that shorter books in familiar genres are preferred -- patterns that
    no single recommender captures.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

from recommenders.common import (
    book_id,
    build_similarity_profile,
    load_json,
    read_books,
    save_json,
    swiped_books,
    temporal_split,
    to_read_books,
    training_label,
)
from recommenders.hybrid.evaluate import (
    FEATURE_NAMES,
    compute_normalization_stats,
    cosine_similarity,
    extract_features,
)

TRAINING_LOG_PATH = ROOT / "data" / "recommenders" / "training_log.json"


def append_training_snapshot(
    model: LogisticRegression,
    scaler: StandardScaler,
    n_rated: int,
    n_swipe_interested: int,
    n_swipe_not_interested: int,
    cv_auc_mean: float,
    cv_auc_std: float,
    top_recs: list[dict],
    candidates_remaining: int,
) -> None:
    """Append a training snapshot to the training log."""
    coef = model.coef_[0]
    feature_weights = {name: round(float(w), 6) for name, w in zip(FEATURE_NAMES, coef)}

    snapshot = {
        "timestamp": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
        "training_composition": {
            "rated_books": n_rated,
            "swipe_interested": n_swipe_interested,
            "swipe_not_interested": n_swipe_not_interested,
        },
        "feature_weights": feature_weights,
        "intercept": round(float(model.intercept_[0]), 6),
        "cv_auc": {"mean": round(cv_auc_mean, 4), "std": round(cv_auc_std, 4)},
        "top_5_recommendations": [
            {"title": r["title"], "author": r["author"], "score": r["score"]}
            for r in top_recs[:5]
        ],
        "candidates_remaining": candidates_remaining,
    }

    log = []
    if TRAINING_LOG_PATH.exists():
        log = json.loads(TRAINING_LOG_PATH.read_text(encoding="utf-8"))
    log.append(snapshot)
    save_json(TRAINING_LOG_PATH, log)
    print(f"Appended training snapshot to {TRAINING_LOG_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid ranking recommender")
    parser.add_argument("--library", default="data/books.enriched.json", help="Path to merged book library JSON")
    parser.add_argument("--embeddings", default="data/embeddings.json", help="Path to embedding cache")
    parser.add_argument("--top-k", type=int, default=25, help="Number of recommendations to output")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Temporal holdout fraction")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to treat as positive")
    parser.add_argument("--output", default="data/recommenders/hybrid/recs.json", help="Output JSON path")
    args = parser.parse_args()

    library = load_json(args.library)
    embeddings = load_json(args.embeddings)
    history = read_books(library)
    train, _, cutoff = temporal_split(history, test_fraction=args.test_fraction)

    # Collect swiped to-read books as additional training examples.
    swiped = swiped_books(to_read_books(library))

    # Build user taste vector from positively-labeled books (ratings + interested swipes).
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

    # Interested-swiped books also contribute to taste vector (weight 1).
    for book in swiped:
        if not book.get("interested"):
            continue
        bid = book_id(book)
        if bid not in embeddings:
            continue
        taste_vectors.append(np.array(embeddings[bid]))
        taste_weights.append(1.0)

    user_taste = None
    if taste_vectors:
        user_taste = np.sum(taste_vectors, axis=0) / sum(taste_weights)

    # Build similarity profile — inject synthetic user_rating on interested-swiped books
    # so build_similarity_profile picks them up.
    profile_books = list(train)
    for book in swiped:
        if book.get("interested"):
            synthetic = dict(book)
            synthetic["user_rating"] = args.positive_threshold
            profile_books.append(synthetic)
    profile = build_similarity_profile(profile_books, positive_threshold=args.positive_threshold)

    # Filter candidates to unswiped to-read books only.
    candidates = [b for b in to_read_books(library) if b.get("interested") is None]
    all_books = train + swiped + candidates
    page_min, page_max, year_min, year_max, genre_max = compute_normalization_stats(all_books)

    # Build training data from rated train books + swiped to-read books.
    X_train_list = []
    y_train_list = []
    n_rated = 0
    n_swipe_interested = 0
    n_swipe_not_interested = 0

    for book in train:
        label = training_label(book, positive_threshold=args.positive_threshold)
        if label is None:
            continue
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        X_train_list.append(features)
        y_train_list.append(label)
        n_rated += 1

    for book in swiped:
        label = training_label(book, positive_threshold=args.positive_threshold)
        if label is None:
            continue
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        X_train_list.append(features)
        y_train_list.append(label)
        if label == 1:
            n_swipe_interested += 1
        else:
            n_swipe_not_interested += 1

    X_train = np.array(X_train_list)
    y_train = np.array(y_train_list)

    # Standardise and train.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Cross-validation AUC for training log.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
    cv_auc_mean = float(np.mean(cv_scores))
    cv_auc_std = float(np.std(cv_scores))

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
                "swiped_books": len(swiped),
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

    # Append training snapshot to log.
    append_training_snapshot(
        model=model,
        scaler=scaler,
        n_rated=n_rated,
        n_swipe_interested=n_swipe_interested,
        n_swipe_not_interested=n_swipe_not_interested,
        cv_auc_mean=cv_auc_mean,
        cv_auc_std=cv_auc_std,
        top_recs=recs,
        candidates_remaining=len(candidates),
    )


if __name__ == "__main__":
    main()
