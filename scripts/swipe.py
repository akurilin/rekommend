#!/usr/bin/env python3
"""Interactive CLI swipe tool for book recommendations.

Presents one to-read book at a time, sorted by the hybrid model's predicted
score. The user swipes right (interested) or left (not interested) using
arrow keys. Swipe data is saved immediately to books.enriched.json and can
be fed back into the hybrid model via `make retrain`.

Controls:
    [1]   Interested
    [2]   Not interested
    [Esc] Quit
"""
import json
import sys
import termios
import tty
from datetime import date
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from recommenders.common import (
    book_id,
    build_similarity_profile,
    load_json,
    read_books,
    swiped_books,
    temporal_split,
    to_read_books,
    training_label,
)
from recommenders.hybrid.evaluate import (
    FEATURE_NAMES,
    compute_normalization_stats,
    extract_features,
)

LIBRARY_PATH = ROOT / "data" / "books.enriched.json"
EMBEDDINGS_PATH = ROOT / "data" / "embeddings.json"
POSITIVE_THRESHOLD = 4
TEST_FRACTION = 0.2

# Human-readable explanations for feature contributions.
FEATURE_EXPLANATIONS = {
    "embedding_cosine_sim": "Similar themes to books you loved",
    "author_score": "Author you've enjoyed before",
    "genre_score": "Matches your preferred genres",
    "popularity_score": "Highly rated on Goodreads",
    "page_count_norm": "Page count fits your preference",
    "publish_year_norm": "Publication era you tend to enjoy",
    "genre_count": "Genre breadth matches your taste",
}


def read_key() -> str:
    """Read a single keypress."""
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "1":
            return "interested"
        elif ch == "2":
            return "not_interested"
        elif ch == "\x1b" or ch == "q":
            # Drain any remaining escape sequence bytes.
            import select
            while select.select([sys.stdin], [], [], 0.05)[0]:
                sys.stdin.read(1)
            return "escape"
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    return ch


def truncate(text: str, max_len: int = 300) -> str:
    if len(text) <= max_len:
        return text
    return text[:max_len].rsplit(" ", 1)[0] + "..."


def train_model(library: list[dict], embeddings: dict) -> tuple:
    """Train the hybrid model and return (model, scaler, user_taste, profile, norm_stats)."""
    history = read_books(library)
    train, _, _ = temporal_split(history, test_fraction=TEST_FRACTION)
    swiped = swiped_books(to_read_books(library))

    # Build taste vector.
    taste_vectors = []
    taste_weights = []
    for book in train:
        rating = book.get("user_rating")
        if rating is None or rating < POSITIVE_THRESHOLD:
            continue
        bid = book_id(book)
        if bid not in embeddings:
            continue
        weight = float(rating - (POSITIVE_THRESHOLD - 1))
        taste_vectors.append(np.array(embeddings[bid]) * weight)
        taste_weights.append(weight)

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

    # Build similarity profile.
    profile_books = list(train)
    for book in swiped:
        if book.get("interested"):
            synthetic = dict(book)
            synthetic["user_rating"] = POSITIVE_THRESHOLD
            profile_books.append(synthetic)
    profile = build_similarity_profile(profile_books, positive_threshold=POSITIVE_THRESHOLD)

    candidates = [b for b in to_read_books(library) if b.get("interested") is None]
    all_books = train + swiped + candidates
    norm_stats = compute_normalization_stats(all_books)
    page_min, page_max, year_min, year_max, genre_max = norm_stats

    # Build training data.
    X_list = []
    y_list = []
    for book in train:
        label = training_label(book, positive_threshold=POSITIVE_THRESHOLD)
        if label is None:
            continue
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        X_list.append(features)
        y_list.append(label)

    for book in swiped:
        label = training_label(book, positive_threshold=POSITIVE_THRESHOLD)
        if label is None:
            continue
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        X_list.append(features)
        y_list.append(label)

    X_train = np.array(X_list)
    y_train = np.array(y_list)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    model.fit(X_scaled, y_train)

    return model, scaler, user_taste, profile, norm_stats


def get_top_explanations(
    features: np.ndarray,
    model: LogisticRegression,
    scaler: StandardScaler,
    n: int = 3,
) -> list[str]:
    """Return human-readable explanations for the top contributing features."""
    scaled = scaler.transform(features.reshape(1, -1))[0]
    contributions = model.coef_[0] * scaled
    # Only show positive contributions (things that make the book rank higher).
    indexed = [(abs(c), i, c > 0) for i, c in enumerate(contributions)]
    indexed.sort(reverse=True)

    explanations = []
    for _, idx, is_positive in indexed[:n]:
        name = FEATURE_NAMES[idx]
        explanation = FEATURE_EXPLANATIONS.get(name, name)
        if is_positive:
            explanations.append(explanation)
    return explanations


def display_book(
    book: dict,
    score: float,
    explanations: list[str],
    position: int,
    total: int,
) -> None:
    """Display a book card in the terminal."""
    meta = book.get("metadata") or {}
    title = book.get("title", "Unknown")
    author = book.get("author", "Unknown")
    description = meta.get("description") or ""
    genres = meta.get("genres") or []
    page_count = meta.get("page_count")
    year = meta.get("publish_year")
    avg_rating = book.get("average_rating")

    print("\033[2J\033[H", end="")  # Clear screen.
    print(f"  [{position}/{total}]")
    print()
    print(f"  \033[1m{title}\033[0m")
    print(f"  by {author}")
    print()

    if description:
        print(f"  {truncate(description)}")
        print()

    details = []
    if genres:
        details.append(f"Genres: {', '.join(genres[:5])}")
    if page_count:
        details.append(f"{page_count} pages")
    if year:
        details.append(f"Published {year}")
    if avg_rating:
        details.append(f"Avg rating: {avg_rating:.2f}")
    if details:
        print(f"  {' | '.join(details)}")
        print()

    print(f"  Model score: {score:.3f}")
    if explanations:
        print(f"  Why: {' / '.join(explanations)}")
    print()
    print("  \033[32m[1] Interested\033[0m    \033[31m[2] Not interested\033[0m    [Esc] Quit")
    print()


def save_library(library: list[dict]) -> None:
    """Write library to disk (crash-safe via write-to-temp-then-rename)."""
    tmp = LIBRARY_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(library, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.rename(LIBRARY_PATH)


def main() -> None:
    if not LIBRARY_PATH.exists():
        print(f"Library not found: {LIBRARY_PATH}")
        sys.exit(1)
    if not EMBEDDINGS_PATH.exists():
        print(f"Embeddings not found: {EMBEDDINGS_PATH}")
        sys.exit(1)

    library = load_json(LIBRARY_PATH)
    embeddings = load_json(EMBEDDINGS_PATH)

    already_swiped = len(swiped_books(to_read_books(library)))
    unswiped = [b for b in to_read_books(library) if b.get("interested") is None]

    if not unswiped:
        print("All books reviewed!")
        return

    print(f"Training model on current data...")
    model, scaler, user_taste, profile, norm_stats = train_model(library, embeddings)
    page_min, page_max, year_min, year_max, genre_max = norm_stats

    # Score and sort unswiped candidates.
    scored_books = []
    for book in unswiped:
        features = extract_features(
            book, user_taste, embeddings, profile,
            page_min, page_max, year_min, year_max, genre_max,
        )
        features_scaled = scaler.transform(features.reshape(1, -1))
        score = float(model.predict_proba(features_scaled)[0, 1])
        explanations = get_top_explanations(features, model, scaler)
        scored_books.append((book, score, features, explanations))

    scored_books.sort(key=lambda x: x[1], reverse=True)

    total = len(scored_books)
    print(f"{total} books to review ({already_swiped} already swiped)")
    print()

    # Build a lookup from book_id to library index for fast updates.
    id_to_index = {}
    for i, book in enumerate(library):
        id_to_index[book_id(book)] = i

    n_interested = 0
    n_not_interested = 0
    today = date.today().isoformat()

    for position, (book, score, features, explanations) in enumerate(scored_books, 1):
        display_book(book, score, explanations, position, total)

        while True:
            key = read_key()
            if key == "interested":
                bid = book_id(book)
                idx = id_to_index[bid]
                library[idx]["interested"] = True
                library[idx]["swiped_at"] = today
                save_library(library)
                n_interested += 1
                break
            elif key == "not_interested":
                bid = book_id(book)
                idx = id_to_index[bid]
                library[idx]["interested"] = False
                library[idx]["swiped_at"] = today
                save_library(library)
                n_not_interested += 1
                break
            elif key == "escape":
                print(f"\033[2J\033[H", end="")
                n_swiped = n_interested + n_not_interested
                print(f"Swiped {n_swiped} books: {n_interested} interested, {n_not_interested} not interested")
                return

    print(f"\033[2J\033[H", end="")
    print("All books reviewed!")
    n_swiped = n_interested + n_not_interested
    print(f"Swiped {n_swiped} books: {n_interested} interested, {n_not_interested} not interested")


if __name__ == "__main__":
    main()
