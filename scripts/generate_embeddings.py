#!/usr/bin/env python3
"""Generate OpenAI embeddings for all books and cache them locally.

For each book that has a description, constructs a text representation:

    "{title} by {author}. Genres: {genres}. {description}"

and sends it to OpenAI's text-embedding-3-small model. The resulting 1536-dim
vector is stored in a JSON cache file (data/embeddings.json), keyed by book_id
(the same normalized "title|author" key used across all recommenders).

The cache is additive: re-running this script only calls the API for books not
already in the cache, so it's safe (and cheap) to re-run after adding new books.

Books without descriptions are skipped -- we can't generate a meaningful
embedding from just a title.

Usage:
    .venv/bin/python scripts/generate_embeddings.py

    # Override inputs or cache location:
    .venv/bin/python scripts/generate_embeddings.py \
        --inputs data/books.enriched.json data/to_read.enriched.json \
        --cache data/embeddings.json \
        --model text-embedding-3-small
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from openai import OpenAI

from recommenders.common import book_id, genres_for, load_json, normalize_author


def build_embedding_text(book: dict) -> str | None:
    """Construct the text string that will be embedded for a book.

    Returns None if the book has no description (nothing meaningful to embed).
    """
    meta = book.get("metadata") or {}
    description = (meta.get("description") or "").strip()
    if not description:
        return None

    title = book.get("title", "").strip()
    author = normalize_author(book.get("author", "")).strip()
    genres = genres_for(book)
    genre_str = ", ".join(genres) if genres else "Unknown"

    return f"{title} by {author}. Genres: {genre_str}. {description}"


def load_cache(path: Path) -> dict[str, list[float]]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def save_cache(path: Path, cache: dict[str, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cache, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate OpenAI embeddings for books")
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=["data/books.enriched.json", "data/to_read.enriched.json"],
        help="Enriched book JSON files to process",
    )
    parser.add_argument("--cache", default="data/embeddings.json", help="Embedding cache file path")
    parser.add_argument("--model", default="text-embedding-3-small", help="OpenAI embedding model")
    parser.add_argument("--batch-size", type=int, default=100, help="Books per API call (max 2048)")
    args = parser.parse_args()

    # Load .env file for API key.
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, val = line.split("=", 1)
                os.environ.setdefault(key.strip(), val.strip())

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found in environment or .env file", file=sys.stderr)
        sys.exit(1)

    client = OpenAI(api_key=api_key)
    cache_path = Path(args.cache)
    cache = load_cache(cache_path)
    print(f"Loaded {len(cache)} cached embeddings from {cache_path}")

    # Collect all books that need embeddings.
    to_embed: list[tuple[str, str]] = []  # (book_id, text)
    skipped_no_desc = 0
    skipped_cached = 0

    for input_path in args.inputs:
        books = load_json(input_path)
        for book in books:
            bid = book_id(book)
            if bid in cache:
                skipped_cached += 1
                continue
            text = build_embedding_text(book)
            if text is None:
                skipped_no_desc += 1
                continue
            to_embed.append((bid, text))

    # Deduplicate (a book could appear in multiple input files).
    seen = set()
    unique: list[tuple[str, str]] = []
    for bid, text in to_embed:
        if bid not in seen:
            seen.add(bid)
            unique.append((bid, text))
    to_embed = unique

    print(f"Already cached: {skipped_cached}")
    print(f"Skipped (no description): {skipped_no_desc}")
    print(f"To embed: {len(to_embed)}")

    if not to_embed:
        print("Nothing to do.")
        return

    # Call the API in batches.
    embedded = 0
    for i in range(0, len(to_embed), args.batch_size):
        batch = to_embed[i : i + args.batch_size]
        texts = [text for _, text in batch]
        bids = [bid for bid, _ in batch]

        print(f"  Embedding batch {i // args.batch_size + 1} ({len(batch)} books)...", end=" ", flush=True)
        try:
            response = client.embeddings.create(model=args.model, input=texts)
        except Exception as e:
            print(f"\nAPI error: {e}", file=sys.stderr)
            # Save what we have so far.
            save_cache(cache_path, cache)
            print(f"Saved {len(cache)} embeddings to {cache_path} before exit.")
            sys.exit(1)

        for j, embedding_obj in enumerate(response.data):
            cache[bids[j]] = embedding_obj.embedding
        embedded += len(batch)
        print(f"done. (total: {embedded}/{len(to_embed)})")

        # Small delay between batches to be polite to the API.
        if i + args.batch_size < len(to_embed):
            time.sleep(0.5)

    save_cache(cache_path, cache)
    print(f"\nSaved {len(cache)} total embeddings to {cache_path}")
    print(f"  New embeddings generated: {embedded}")
    print(f"  Embedding dimensions: {len(next(iter(cache.values())))}")


if __name__ == "__main__":
    main()
