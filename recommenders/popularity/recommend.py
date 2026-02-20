#!/usr/bin/env python3
"""Popularity baseline recommender.

This is the simplest possible recommender. It ranks candidate books solely by
their Goodreads average_rating -- the global rating across all Goodreads users.
It knows nothing about the individual user's taste.

Why this exists:
    Every recommender system needs a naive baseline to compare against. If a
    fancier model can't beat "just sort by what everyone likes", the added
    complexity isn't earning its keep. This establishes the floor.

What it calculates:
    For each candidate book, the score is simply its average_rating (a float
    from 0 to 5). Candidates are sorted highest-first, and the top-K are
    returned as recommendations.

Limitations:
    - Ignores user preferences entirely.
    - Goodreads ratings cluster tightly (most books land between 3.5 and 4.5),
      so there is very little discriminative power between candidates.
    - Popular mainstream books will always outrank niche titles the user might
      love.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recommenders.common import load_json, popularity_score, rank_books, save_json, to_read_books


def main() -> None:
    parser = argparse.ArgumentParser(description="Popularity baseline recommender")
    parser.add_argument("--library", default="data/books.enriched.json", help="Path to merged book library JSON")
    parser.add_argument("--top-k", type=int, default=25, help="Number of recommendations to output")
    parser.add_argument("--output", default="data/recommenders/popularity/recs.json", help="Output JSON path")
    args = parser.parse_args()

    candidates = to_read_books(load_json(args.library))
    recs = rank_books(candidates, scorer=popularity_score, top_k=args.top_k)
    save_json(args.output, recs)
    print(f"Wrote {len(recs)} recommendations to {args.output}")


if __name__ == "__main__":
    main()
