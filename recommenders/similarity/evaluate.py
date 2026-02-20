#!/usr/bin/env python3
"""Temporal holdout evaluation for the author/genre similarity baseline.

Same evaluation methodology as the popularity evaluator (see that file's
docstring for the full explanation of temporal splits and metrics), but
applied to the similarity recommender instead.

Key difference from the popularity evaluation:
    The popularity model ignores the training set entirely -- it just sorts by
    global rating. This model actually *learns* from training data: it builds
    a user taste profile (author weights, genre weights) from books the user
    rated highly in the training period, then uses that profile to score and
    rank the held-out test candidates.

    This means the similarity model's results are sensitive to what's in the
    training set, while the popularity model's are not. Both use the same
    temporal split and candidate pool so the metrics are directly comparable.

What we're looking for:
    If this model's NDCG is higher than the popularity baseline's, it means
    that knowing the user's specific taste in authors and genres helps rank
    their future reads better than just going by what's globally popular.
    That would validate that personalization adds value even with simple
    features, before we invest in embeddings.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommenders.common import (
    book_id,
    build_similarity_profile,
    load_json,
    ndcg_at_k,
    precision_at_k,
    rank_books,
    read_books,
    recall_at_k,
    save_json,
    similarity_score,
    temporal_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate author/genre similarity baseline with temporal holdout")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched books JSON")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of latest books as test set")
    parser.add_argument("--top-k", type=int, default=25, help="Top-K for metrics")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to count as relevant")
    parser.add_argument("--metrics-out", default="data/recommenders/similarity/metrics.json", help="Metrics output path")
    args = parser.parse_args()

    # Only evaluate on read-shelf books (to-read books have no ratings).
    books = read_books(load_json(args.history))
    train, test, cutoff = temporal_split(books, test_fraction=args.test_fraction)

    # The test set acts as our candidate pool.
    candidates = list(test)
    candidate_count = len(candidates)
    if candidate_count == 0:
        raise ValueError("No test candidates found. Check dates in history data.")

    # "Relevant" means the user actually rated it >= threshold (default 4).
    relevant_ids = {
        book_id(b)
        for b in candidates
        if (b.get("user_rating") is not None and int(b["user_rating"]) >= args.positive_threshold)
    }
    # For NDCG we need graded relevance (the actual rating), not just binary.
    relevance_by_id = {book_id(b): float(b.get("user_rating") or 0.0) for b in candidates}

    # Build user profile from training data, then rank test candidates.
    profile = build_similarity_profile(train, positive_threshold=args.positive_threshold)
    ranked = rank_books(
        candidates,
        scorer=lambda b: similarity_score(b, profile),
        top_k=min(args.top_k, candidate_count),
    )
    ranked_ids = [row["book_id"] for row in ranked]

    k = args.top_k
    metrics = {
        "model": "author_genre_similarity",
        "config": {
            "test_fraction": args.test_fraction,
            "top_k": k,
            "positive_threshold": args.positive_threshold,
        },
        "split": {
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "train_count": len(train),
            "test_count": len(test),
            "relevant_test_count": len(relevant_ids),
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
