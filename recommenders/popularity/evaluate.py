#!/usr/bin/env python3
"""Temporal holdout evaluation for the popularity baseline.

We can't test the recommender on to-read books because we haven't read them
yet. Instead we simulate the scenario using past reading history:

    1. Sort all read books by date.
    2. The oldest 80% become the training set (not actually used by the
       popularity model, but establishes the time boundary).
    3. The newest 20% become test "candidates" -- books the recommender must
       rank, where we already know the user's actual ratings.
    4. The recommender ranks these candidates by Goodreads average_rating.
    5. We compare that ranking against reality.

Why a time-based split instead of random?
    A recommender can only use past behaviour to predict the future. A random
    split would let the model "peek" at future books to inform earlier
    predictions, which is cheating (called data leakage).

Metrics computed:
    - Precision@K:  Of the top K recommendations, what fraction did the user
                    actually rate 4+ stars? Measures "when we recommend, are
                    we right?"
    - Recall@K:     Of all books the user rated 4+ in the test set, what
                    fraction appeared in the top K? Measures "how much of what
                    the user likes did we find?"
    - NDCG@K:       Normalized Discounted Cumulative Gain. Cares about
                    ordering -- a 5-star book ranked #1 scores higher than a
                    5-star book ranked #20. Measures "did we put the user's
                    favourites at the very top?"
    - Coverage:     Fraction of test candidates that appear in the top K.
    - Hits@K:       Raw count of relevant books in the top K.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommenders.common import (
    book_id,
    load_json,
    ndcg_at_k,
    popularity_score,
    precision_at_k,
    rank_books,
    read_books,
    recall_at_k,
    save_json,
    temporal_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate popularity baseline with temporal holdout")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched books JSON")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Fraction of latest books as test set")
    parser.add_argument("--top-k", type=int, default=25, help="Top-K for metrics")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to count as relevant")
    parser.add_argument("--metrics-out", default="data/recommenders/popularity/metrics.json", help="Metrics output path")
    args = parser.parse_args()

    # Only evaluate on read-shelf books (to-read books have no ratings).
    books = read_books(load_json(args.history))
    train, test, cutoff = temporal_split(books, test_fraction=args.test_fraction)

    # The test set acts as our candidate pool -- books we need to rank.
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

    # Rank candidates by global popularity (average_rating).
    ranked = rank_books(candidates, scorer=popularity_score, top_k=min(args.top_k, candidate_count))
    ranked_ids = [row["book_id"] for row in ranked]

    k = args.top_k
    metrics = {
        "model": "popularity",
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
