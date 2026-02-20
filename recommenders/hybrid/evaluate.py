#!/usr/bin/env python3
"""Temporal holdout evaluation for the hybrid ranking recommender.

Same evaluation methodology as all other evaluators (temporal split, same
candidate pool, same metrics), but trains a logistic regression on features
extracted from the three existing recommenders to learn an optimal blend.

How it works:
    1. Split reading history into train/test by date (same as other evaluators).
    2. Build component signals:
       - User taste vector from embeddings (same as embedding recommender).
       - Similarity profile from author/genre weights (same as similarity recommender).
    3. For each rated training book, extract 7 features combining all signals.
    4. Train a logistic regression to predict positive ratings (>= 4 stars).
    5. Score each test candidate using the trained model's predict_proba.
    6. Rank by predicted probability, compute Precision@K, Recall@K, NDCG@K.

Why logistic regression:
    With only ~225 rated training books, a simple linear model is the right
    complexity level. It can learn the optimal weights for combining signals
    without overfitting. class_weight='balanced' handles the ~5.6:1 positive/
    negative imbalance. StandardScaler ensures the L2 penalty treats all
    features fairly regardless of their natural scale.

Features (7):
    1. embedding_cosine_sim  - cosine similarity to user taste vector
    2. author_score          - decomposed author component from similarity
    3. genre_score           - decomposed genre component from similarity
    4. popularity_score      - global Goodreads average_rating / 5.0
    5. page_count_norm       - page count normalised to [0, 1]
    6. publish_year_norm     - publish year normalised to [0, 1]
    7. genre_count           - number of genres normalised to [0, 1]

What we're looking for:
    NDCG > 0.7856 (the embedding baseline). The hybrid should be able to
    discover a better blend than any single signal, since it can combine
    semantic understanding (embeddings) with concrete features (author, genre,
    metadata) and learn the weights from actual reading behaviour.
"""
import argparse
import sys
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
    genres_for,
    load_json,
    ndcg_at_k,
    normalize_author,
    normalize_text,
    popularity_score,
    precision_at_k,
    read_books,
    recall_at_k,
    save_json,
    swiped_books,
    temporal_split,
    to_read_books,
    training_label,
)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    dot = np.dot(a, b)
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm == 0:
        return 0.0
    return float(dot / norm)


def extract_features(
    book: dict,
    user_taste: np.ndarray | None,
    embeddings: dict,
    profile,
    page_min: float,
    page_max: float,
    year_min: float,
    year_max: float,
    genre_max: float,
) -> np.ndarray:
    """Extract 7 features for a single book."""
    bid = book_id(book)

    # Feature 1: embedding cosine similarity
    if user_taste is not None and bid in embeddings:
        emb_sim = cosine_similarity(user_taste, np.array(embeddings[bid]))
    else:
        emb_sim = 0.0

    # Feature 2: author score (decomposed from similarity_score)
    author = normalize_text(normalize_author(book.get("author", "")))
    author_w = profile.author_weights.get(author, 0.0)
    author_score = author_w / profile.total_author_weight if profile.total_author_weight > 0 else 0.0

    # Feature 3: genre score (decomposed from similarity_score)
    genre_weights = [profile.genre_weights.get(g, 0.0) for g in genres_for(book)]
    genre_w = sum(genre_weights)
    genre_score = genre_w / profile.total_genre_weight if profile.total_genre_weight > 0 else 0.0

    # Feature 4: popularity score (average_rating / 5.0)
    pop_score = popularity_score(book) / 5.0

    # Feature 5: page count normalised
    meta = book.get("metadata") or {}
    pages = meta.get("page_count")
    if pages is not None and page_max > page_min:
        page_norm = (float(pages) - page_min) / (page_max - page_min)
        page_norm = max(0.0, min(1.0, page_norm))
    else:
        page_norm = 0.5

    # Feature 6: publish year normalised
    year = meta.get("publish_year")
    if year is not None and year_max > year_min:
        year_norm = (float(year) - year_min) / (year_max - year_min)
        year_norm = max(0.0, min(1.0, year_norm))
    else:
        year_norm = 0.5

    # Feature 7: genre count normalised
    n_genres = len(genres_for(book))
    genre_count_norm = (n_genres / genre_max) if genre_max > 0 else 0.0

    return np.array([emb_sim, author_score, genre_score, pop_score, page_norm, year_norm, genre_count_norm])


FEATURE_NAMES = [
    "embedding_cosine_sim",
    "author_score",
    "genre_score",
    "popularity_score",
    "page_count_norm",
    "publish_year_norm",
    "genre_count",
]


def compute_normalization_stats(books: list[dict]) -> tuple[float, float, float, float, float]:
    """Compute min/max for page count, publish year, and max genre count from a set of books."""
    pages = []
    years = []
    genre_counts = []
    for book in books:
        meta = book.get("metadata") or {}
        pc = meta.get("page_count")
        if pc is not None:
            pages.append(float(pc))
        yr = meta.get("publish_year")
        if yr is not None:
            years.append(float(yr))
        genre_counts.append(len(genres_for(book)))

    page_min = min(pages) if pages else 0.0
    page_max = max(pages) if pages else 1.0
    year_min = min(years) if years else 0.0
    year_max = max(years) if years else 1.0
    genre_max = float(max(genre_counts)) if genre_counts else 1.0
    return page_min, page_max, year_min, year_max, genre_max


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hybrid ranking recommender with temporal holdout")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched books JSON")
    parser.add_argument("--embeddings", default="data/embeddings.json", help="Path to embedding cache")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of latest books as test set")
    parser.add_argument("--top-k", type=int, default=25, help="Top-K for metrics")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to count as relevant")
    parser.add_argument("--metrics-out", default="data/recommenders/hybrid/metrics.json", help="Metrics output path")
    args = parser.parse_args()

    # Only evaluate on read-shelf books (to-read books have no ratings).
    library = load_json(args.history)
    books = read_books(library)
    embeddings = load_json(args.embeddings)
    train, test, cutoff = temporal_split(books, test_fraction=args.test_fraction)

    # Collect swiped to-read books as additional training examples.
    swiped = swiped_books(to_read_books(library))

    # Build user taste vector (same as embedding recommender).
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

    # Build similarity profile — inject synthetic user_rating on interested-swiped books.
    profile_books = list(train)
    for book in swiped:
        if book.get("interested"):
            synthetic = dict(book)
            synthetic["user_rating"] = args.positive_threshold
            profile_books.append(synthetic)
    profile = build_similarity_profile(profile_books, positive_threshold=args.positive_threshold)

    # Compute normalisation stats from all books (train + test + swiped) to keep
    # feature ranges consistent between training and scoring.
    all_books = train + test + swiped
    page_min, page_max, year_min, year_max, genre_max = compute_normalization_stats(all_books)

    # Build training data: rated books from train split + swiped to-read books.
    X_train_list = []
    y_train_list = []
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

    X_train = np.array(X_train_list)
    y_train = np.array(y_train_list)

    n_pos = int(y_train.sum())
    n_neg = len(y_train) - n_pos
    print(f"Training: {len(y_train)} rated books ({n_pos} positive, {n_neg} negative)")

    # Standardise features.
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train logistic regression.
    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    # Cross-validation for diagnostic AUC.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="roc_auc")
    cv_auc_mean = float(np.mean(cv_scores))
    cv_auc_std = float(np.std(cv_scores))
    print(f"5-fold CV AUC: {cv_auc_mean:.4f} +/- {cv_auc_std:.4f}")

    # Score test candidates.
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

    # Extract features and score with the trained model.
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
            "score": score,
            "average_rating": book.get("average_rating"),
        })

    scored.sort(key=lambda x: (x["score"], x.get("average_rating") or 0.0), reverse=True)
    ranked = scored[:min(args.top_k, candidate_count)]
    ranked_ids = [row["book_id"] for row in ranked]

    k = args.top_k
    # Learned feature weights.
    coef = model.coef_[0]
    feature_weights = {name: round(float(w), 6) for name, w in zip(FEATURE_NAMES, coef)}

    metrics = {
        "model": "hybrid",
        "config": {
            "test_fraction": args.test_fraction,
            "top_k": k,
            "positive_threshold": args.positive_threshold,
            "classifier": "LogisticRegression(class_weight='balanced', max_iter=1000)",
            "features": FEATURE_NAMES,
        },
        "split": {
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "train_count": len(train),
            "test_count": len(test),
            "relevant_test_count": len(relevant_ids),
            "train_with_embedding": train_with_embedding,
            "training_samples": len(y_train),
            "training_positive": n_pos,
            "training_negative": n_neg,
        },
        "results": {
            "precision_at_k": round(precision_at_k(ranked_ids, relevant_ids, k), 6),
            "recall_at_k": round(recall_at_k(ranked_ids, relevant_ids, k), 6),
            "ndcg_at_k": round(ndcg_at_k(ranked_ids, relevance_by_id, k), 6),
            "coverage": round((len(ranked_ids) / candidate_count) if candidate_count else 0.0, 6),
            "hits_at_k": sum(1 for bid in ranked_ids[:k] if bid in relevant_ids),
        },
        "model_info": {
            "feature_weights": feature_weights,
            "intercept": round(float(model.intercept_[0]), 6),
            "cv_auc_mean": round(cv_auc_mean, 6),
            "cv_auc_std": round(cv_auc_std, 6),
        },
    }

    save_json(args.metrics_out, metrics)
    print(f"Wrote metrics to {args.metrics_out}")

    # Summary.
    print(f"\nResults:")
    print(f"  NDCG@{k}:      {metrics['results']['ndcg_at_k']}")
    print(f"  Precision@{k}: {metrics['results']['precision_at_k']}")
    print(f"  Recall@{k}:    {metrics['results']['recall_at_k']}")
    print(f"  Hits@{k}:      {metrics['results']['hits_at_k']}")
    print(f"\nLearned feature weights:")
    for name, w in feature_weights.items():
        print(f"  {name:25s} {w:+.6f}")


if __name__ == "__main__":
    main()
