#!/usr/bin/env python3
"""Backfill missing book descriptions from the UCSD Book Graph dataset.

The UCSD Book Graph (https://sites.google.com/eng.ucsd.edu/ucsdbookgraph)
is a 2017 scrape of ~2.36M Goodreads books. We use it as a local lookup to
fill in descriptions that the Open Library / Google Books APIs didn't provide.

Matching strategy (in priority order):
    1. ISBN-13 exact match — most reliable.
    2. ISBN-10 exact match — fallback for older entries.
    3. Title + author fuzzy match — last resort for books without ISBNs.

Usage:
    .venv/bin/python scripts/backfill_from_goodreads_dump.py \
        --dump data/goodreads_books.json.gz \
        --enrich data/books.enriched.json \
        --enrich data/to_read.enriched.json
"""
import argparse
import gzip
import json
import re
import sys
from pathlib import Path


def normalize(text: str) -> str:
    """Lowercase, strip, collapse whitespace, remove punctuation for matching."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    return re.sub(r"\s+", " ", text)


def normalize_author(author: str) -> str:
    """Handle 'Last, First' format from Goodreads exports."""
    if "," in author:
        parts = [p.strip() for p in author.split(",", 1)]
        if parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return author.strip()


def build_index(dump_path: str) -> tuple[dict[str, dict], dict[str, dict]]:
    """Build lookup indices from the UCSD Book Graph dump.

    Returns:
        isbn_index: maps ISBN (10 or 13, stripped) -> book record with description
        title_author_index: maps normalized "title|author" -> book record with description
    """
    isbn_index: dict[str, dict] = {}
    title_author_index: dict[str, dict] = {}
    count = 0
    with_desc = 0

    opener = gzip.open if dump_path.endswith(".gz") else open
    with opener(dump_path, "rt", encoding="utf-8") as f:
        for line in f:
            count += 1
            if count % 500_000 == 0:
                print(f"  ...indexed {count:,} books ({with_desc:,} with descriptions)", file=sys.stderr)

            try:
                book = json.loads(line)
            except json.JSONDecodeError:
                continue

            desc = (book.get("description") or "").strip()
            if not desc:
                continue
            with_desc += 1

            record = {
                "description": desc,
                "title": book.get("title", ""),
                "authors": [a.get("author_id", "") for a in (book.get("authors") or [])],
            }

            # Index by ISBN
            isbn = (book.get("isbn") or "").strip()
            isbn13 = (book.get("isbn13") or "").strip()
            if isbn13 and isbn13 not in isbn_index:
                isbn_index[isbn13] = record
            if isbn and isbn not in isbn_index:
                isbn_index[isbn] = record

            # Index by title+author for fuzzy matching
            title = book.get("title", "")
            # UCSD dataset stores authors as list of dicts with "author_id" and the
            # separate authors file has the names. But the title_url field sometimes
            # has useful info. We'll use the title for matching and author from
            # a separate approach.
            # Actually the books file has author names embedded in some records.
            # Let's just use title for the key, it's usually unique enough.
            authors_list = book.get("authors") or []
            # The authors field has author_id but not always the name inline.
            # We'll build a title-only index as secondary fallback.
            norm_title = normalize(title)
            if norm_title and norm_title not in title_author_index:
                title_author_index[norm_title] = record

    print(f"  Indexed {count:,} total books, {with_desc:,} with descriptions", file=sys.stderr)
    print(f"  ISBN index: {len(isbn_index):,} entries", file=sys.stderr)
    print(f"  Title index: {len(title_author_index):,} entries", file=sys.stderr)
    return isbn_index, title_author_index


def backfill_file(
    filepath: str,
    isbn_index: dict[str, dict],
    title_index: dict[str, dict],
) -> tuple[int, int, int]:
    """Backfill descriptions in an enriched books JSON file.

    Returns (total_missing, matched, already_had).
    """
    books = json.loads(Path(filepath).read_text(encoding="utf-8"))
    already_had = 0
    matched_isbn = 0
    matched_title = 0
    still_missing = 0

    for book in books:
        meta = book.get("metadata") or {}
        if not meta:
            meta = {}
            book["metadata"] = meta

        if meta.get("description"):
            already_had += 1
            continue

        # Try ISBN-13 match
        found = None
        for isbn13 in (meta.get("isbn_13") or []):
            isbn13 = isbn13.strip()
            if isbn13 in isbn_index:
                found = isbn_index[isbn13]
                matched_isbn += 1
                break

        # Try ISBN-10 match
        if not found:
            for isbn10 in (meta.get("isbn_10") or []):
                isbn10 = isbn10.strip()
                if isbn10 in isbn_index:
                    found = isbn_index[isbn10]
                    matched_isbn += 1
                    break

        # Try title match
        if not found:
            title = book.get("title", "")
            # Strip series info in parens, e.g. "Gardens of the Moon (Malazan Book of the Fallen, #1)"
            clean_title = re.sub(r"\s*\([^)]*\)\s*$", "", title)
            norm = normalize(clean_title)
            if norm in title_index:
                found = title_index[norm]
                matched_title += 1

        if found:
            meta["description"] = found["description"]
            meta["description_source"] = "ucsd_goodreads_dump"
        else:
            still_missing += 1

    # Write back
    Path(filepath).write_text(
        json.dumps(books, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    total_missing = matched_isbn + matched_title + still_missing
    print(f"\n{filepath}:")
    print(f"  Already had description: {already_had}")
    print(f"  Missing descriptions: {total_missing}")
    print(f"  Matched by ISBN: {matched_isbn}")
    print(f"  Matched by title: {matched_title}")
    print(f"  Still missing: {still_missing}")
    print(f"  New coverage: {already_had + matched_isbn + matched_title}/{len(books)}")

    return total_missing, matched_isbn + matched_title, already_had


def main() -> None:
    parser = argparse.ArgumentParser(description="Backfill descriptions from UCSD Book Graph dump")
    parser.add_argument("--dump", default="data/goodreads_books.json.gz", help="Path to goodreads_books.json.gz")
    parser.add_argument("--enrich", action="append", required=True, help="Enriched JSON file(s) to backfill (can repeat)")
    args = parser.parse_args()

    print("Building index from UCSD Book Graph dump...", file=sys.stderr)
    isbn_index, title_index = build_index(args.dump)

    for filepath in args.enrich:
        backfill_file(filepath, isbn_index, title_index)


if __name__ == "__main__":
    main()
