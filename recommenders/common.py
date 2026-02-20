#!/usr/bin/env python3
"""Shared utilities used by all recommenders.

Contains:
    - Data I/O (load_json, save_json)
    - Text normalisation helpers for matching books across data sources
    - Scoring functions (popularity_score, similarity_score)
    - User profile construction (build_similarity_profile)
    - Ranking (rank_books)
    - Temporal train/test splitting (temporal_split)
    - Evaluation metrics (precision_at_k, recall_at_k, ndcg_at_k)

Every recommender imports from here so that metrics, splitting, and ranking
logic are consistent across evaluations and directly comparable.
"""
import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any


def load_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_books(books: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only books on the 'read' shelf."""
    return [b for b in books if "read" in (b.get("shelves") or [])]


def to_read_books(books: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only books on the 'to-read' shelf."""
    return [b for b in books if "to-read" in (b.get("shelves") or [])]


def training_label(book: dict[str, Any], positive_threshold: int = 4) -> int | None:
    """Return 1 (positive) / 0 (negative) / None (unlabeled).

    Priority: user_rating > interested swipe > unlabeled.
    """
    rating = book.get("user_rating")
    if rating is not None:
        return 1 if rating >= positive_threshold else 0
    interested = book.get("interested")
    if interested is not None:
        return 1 if interested else 0
    return None


def swiped_books(books: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return books that have been swiped (interested is not None)."""
    return [b for b in books if b.get("interested") is not None]


def save_json(path: str | Path, payload: Any) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def normalize_author(author: str) -> str:
    # Goodreads exports often use "Last, First".
    if "," in author:
        left, right = [p.strip() for p in author.split(",", 1)]
        if left and right:
            return f"{right} {left}"
    return author.strip()


def parse_goodreads_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%b %d, %Y")
    except ValueError:
        return None


def parse_iso_date(value: str | None) -> datetime | None:
    """Parse a YYYY-MM-DD date string (used by swiped_at)."""
    if not value:
        return None
    try:
        return datetime.strptime(value.strip(), "%Y-%m-%d")
    except ValueError:
        return None


def book_id(book: dict[str, Any]) -> str:
    return f"{normalize_text(book.get('title', ''))}|{normalize_text(book.get('author', ''))}"


def effective_date(book: dict[str, Any]) -> datetime | None:
    return (
        parse_goodreads_date(book.get("date_read"))
        or parse_goodreads_date(book.get("date_added"))
        or parse_iso_date(book.get("swiped_at"))
    )


def genres_for(book: dict[str, Any]) -> list[str]:
    meta = book.get("metadata") or {}
    raw = meta.get("genres") or []
    return [normalize_text(x) for x in raw if isinstance(x, str) and x.strip()]


def popularity_score(book: dict[str, Any]) -> float:
    """Score a book by its global Goodreads average_rating (0-5).

    This is intentionally the simplest possible scoring function -- a naive
    baseline that assumes globally popular books are universally good.
    """
    return float(book.get("average_rating") or 0.0)


@dataclass
class SimilarityProfile:
    """A simple representation of a user's reading taste.

    Built from books the user rated highly. Stores how much weight (based on
    rating) each author and genre received, so we can score new candidates
    by how well they match this profile.
    """
    author_weights: dict[str, float]
    genre_weights: dict[str, float]
    total_author_weight: float
    total_genre_weight: float


def build_similarity_profile(train_books: list[dict[str, Any]], positive_threshold: int = 4) -> SimilarityProfile:
    """Build a user taste profile from positively-rated training books.

    Only books rated >= positive_threshold contribute. Higher ratings contribute
    more weight: a 5-star book (with threshold 4) gets weight 2, a 4-star book
    gets weight 1. This means the profile is shaped more by the user's
    favourites than by books they merely liked.
    """
    author_counter: Counter[str] = Counter()
    genre_counter: Counter[str] = Counter()

    for book in train_books:
        rating = book.get("user_rating")
        if rating is None or rating < positive_threshold:
            continue
        # Higher ratings contribute more: rating 5 -> weight 2, rating 4 -> weight 1.
        weight = float(rating - (positive_threshold - 1))
        author = normalize_text(normalize_author(book.get("author", "")))
        if author:
            author_counter[author] += weight
        for genre in genres_for(book):
            genre_counter[genre] += weight

    total_author_weight = float(sum(author_counter.values()))
    total_genre_weight = float(sum(genre_counter.values()))
    return SimilarityProfile(
        author_weights=dict(author_counter),
        genre_weights=dict(genre_counter),
        total_author_weight=total_author_weight,
        total_genre_weight=total_genre_weight,
    )


def similarity_score(book: dict[str, Any], profile: SimilarityProfile) -> float:
    """Score a candidate book against the user's taste profile.

    Combines three signals with hand-tuned weights:
        50%  author overlap  - is this by an author the user has loved?
        40%  genre overlap   - does it match genres the user gravitates to?
        10%  popularity      - small tiebreaker toward globally well-rated books.

    Each component is normalised by the total weight in the profile so that
    the score reflects the *proportion* of the user's taste that this book
    matches, rather than raw counts.
    """
    # Author component: what fraction of the user's total author affinity
    # does this book's author account for?
    author = normalize_text(normalize_author(book.get("author", "")))
    author_w = profile.author_weights.get(author, 0.0)
    author_score = author_w / profile.total_author_weight if profile.total_author_weight > 0 else 0.0

    # Genre component: sum up the user's affinity for each of this book's
    # genres, as a fraction of total genre weight.
    genre_weights = [profile.genre_weights.get(g, 0.0) for g in genres_for(book)]
    genre_w = sum(genre_weights)
    genre_score = genre_w / profile.total_genre_weight if profile.total_genre_weight > 0 else 0.0

    # Popularity component: average_rating scaled to 0-1 range.
    pop = popularity_score(book) / 5.0
    return 0.5 * author_score + 0.4 * genre_score + 0.1 * pop


def rank_books(
    books: list[dict[str, Any]],
    scorer,
    top_k: int,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for book in books:
        score = float(scorer(book))
        scored.append(
            {
                "book_id": book_id(book),
                "title": book.get("title"),
                "author": book.get("author"),
                "score": score,
                "average_rating": book.get("average_rating"),
                "date_added": book.get("date_added"),
            }
        )
    scored.sort(key=lambda x: (x["score"], x.get("average_rating") or 0.0), reverse=True)
    return scored[:top_k]


def temporal_split(
    books: list[dict[str, Any]],
    test_fraction: float = 0.2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], datetime]:
    """Split books into train/test sets by date.

    Sorts all books chronologically, then puts the oldest (1 - test_fraction)
    into training and the newest test_fraction into test. This simulates the
    real-world scenario where a recommender can only use past behaviour to
    predict future reads, preventing data leakage.

    Returns (train_books, test_books, cutoff_date).
    """
    dated = [b for b in books if effective_date(b) is not None]
    dated.sort(key=effective_date)
    cutoff_index = max(1, int(len(dated) * (1.0 - test_fraction)))
    cutoff_index = min(cutoff_index, len(dated) - 1)
    train = dated[:cutoff_index]
    test = dated[cutoff_index:]
    cutoff_date = effective_date(train[-1])
    if cutoff_date is None:
        raise ValueError("Unable to compute cutoff date from train set.")
    return train, test, cutoff_date


def precision_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Of the top K recommendations, what fraction are relevant?

    Answers: "When the recommender says you'll like something, is it right?"
    """
    topk = ranked_ids[:k]
    if not topk:
        return 0.0
    hits = sum(1 for bid in topk if bid in relevant_ids)
    return hits / len(topk)


def recall_at_k(ranked_ids: list[str], relevant_ids: set[str], k: int) -> float:
    """Of all relevant items, what fraction appear in the top K?

    Answers: "Of everything the user would like, how much did we find?"
    """
    if not relevant_ids:
        return 0.0
    topk = ranked_ids[:k]
    hits = sum(1 for bid in topk if bid in relevant_ids)
    return hits / len(relevant_ids)


def ndcg_at_k(ranked_ids: list[str], relevance_by_id: dict[str, float], k: int) -> float:
    """Normalized Discounted Cumulative Gain at K.

    Unlike precision/recall (which treat relevance as binary -- liked or not),
    NDCG uses graded relevance (the actual user rating) and cares about
    *ordering*. A 5-star book ranked #1 contributes more than a 5-star book
    ranked #20. The score is normalised against the ideal ordering so that
    1.0 = perfect ranking, 0.0 = no relevant items surfaced.

    Answers: "Did we put the user's absolute favourites at the very top?"

    This is the most informative single metric for ranking quality, which is
    why we treat it as the primary number to beat across recommenders.
    """
    def dcg(ids: list[str]) -> float:
        score = 0.0
        for idx, bid in enumerate(ids[:k], start=1):
            rel = float(relevance_by_id.get(bid, 0.0))
            if rel <= 0:
                continue
            score += (2.0**rel - 1.0) / math.log2(idx + 1.0)
        return score

    actual = dcg(ranked_ids)
    ideal_ids = sorted(relevance_by_id, key=lambda bid: relevance_by_id[bid], reverse=True)
    ideal = dcg(ideal_ids)
    if ideal == 0.0:
        return 0.0
    return actual / ideal
