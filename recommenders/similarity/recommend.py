#!/usr/bin/env python3
"""Author/genre similarity baseline recommender.

Unlike the popularity baseline (which ignores the user entirely), this
recommender learns a simple profile of the user's taste from their reading
history and uses it to score candidates.

How it works:
    1. Build a user profile from training books rated >= 4 stars.
       - Tally up which authors the user liked and how much (a 5-star book
         contributes more weight than a 4-star book).
       - Do the same for genres.
    2. Score each candidate book with a weighted combination:
         50% author overlap  -- is this by an author the user has loved?
         40% genre overlap   -- does it match genres the user gravitates to?
         10% popularity      -- small nudge toward globally well-rated books.
    3. Sort candidates by score, return the top K.

Why this exists:
    This is the second baseline. The popularity baseline asks "what does
    everyone like?" -- this one asks "what does *this user* like?" It captures
    simple content-based signals (author, genre) without any fancy ML. If a
    future embedding-based model can't beat this, the embeddings aren't adding
    value over straightforward feature matching.

Why these weights (50/40/10)?
    Author identity is the strongest signal in reading taste: people re-read
    favourite authors. Genre is the next strongest but noisier (e.g. "fiction"
    is too broad to be useful on its own). Popularity gets a small weight as
    a tiebreaker so we don't recommend obscure low-rated books just because
    the author or genre matches.

Limitations:
    - Can only recommend books by authors or in genres the user has already
      encountered. Completely novel discoveries are invisible to it.
    - Genre labels from metadata APIs are inconsistent and sometimes missing.
    - The 50/40/10 weights are hand-tuned, not learned from data.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommenders.common import (
    build_similarity_profile,
    effective_date,
    load_json,
    rank_books,
    save_json,
    similarity_score,
    temporal_split,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Author/genre similarity baseline recommender")
    parser.add_argument("--history", default="data/books.enriched.json", help="Path to enriched read history JSON")
    parser.add_argument("--candidates", default="data/to_read.json", help="Path to candidate books JSON")
    parser.add_argument("--top-k", type=int, default=25, help="Number of recommendations to output")
    parser.add_argument("--test-fraction", type=float, default=0.2, help="Temporal holdout fraction")
    parser.add_argument("--positive-threshold", type=int, default=4, help="Min user rating to treat as positive")
    parser.add_argument("--output", default="data/recommenders/similarity/recs.json", help="Output JSON path")
    args = parser.parse_args()

    # Build a user taste profile from the training portion of reading history.
    # Only books rated >= positive_threshold contribute to the profile.
    history = load_json(args.history)
    train, _, cutoff = temporal_split(history, test_fraction=args.test_fraction)
    profile = build_similarity_profile(train, positive_threshold=args.positive_threshold)

    # Score and rank the candidate books against the user profile.
    candidates = load_json(args.candidates)
    recs = rank_books(
        candidates,
        scorer=lambda b: similarity_score(b, profile),
        top_k=args.top_k,
    )
    save_json(
        args.output,
        {
            "cutoff_date": cutoff.strftime("%Y-%m-%d"),
            "top_k": args.top_k,
            "recommendations": recs,
            "profile_stats": {
                "train_books": len(train),
                "train_books_with_dates": sum(1 for b in train if effective_date(b) is not None),
                "author_weight_mass": profile.total_author_weight,
                "genre_weight_mass": profile.total_genre_weight,
            },
        },
    )
    print(f"Wrote {len(recs)} recommendations to {args.output}")


if __name__ == "__main__":
    main()
