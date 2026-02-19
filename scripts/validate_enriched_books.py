#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError
from schemas.enriched_books_schema import EnrichedBooksFile


def main():
    parser = argparse.ArgumentParser(description="Validate data/books.enriched.json with Pydantic v2 schema")
    parser.add_argument("--input", default="data/books.enriched.json", help="Path to enriched books JSON file")
    parser.add_argument(
        "--schema-out",
        default="schemas/books_enriched.schema.json",
        help="Path to write generated JSON Schema",
    )
    parser.add_argument("--no-schema-out", action="store_true", help="Skip writing schema file")
    args = parser.parse_args()

    input_path = Path(args.input)
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    try:
        validated = EnrichedBooksFile.model_validate(data)
    except ValidationError as e:
        print("Validation failed.")
        print(f"Total errors: {len(e.errors())}")
        for err in e.errors()[:25]:
            print(f"- loc={err.get('loc')} | type={err.get('type')} | msg={err.get('msg')}")
        sys.exit(1)

    if not args.no_schema_out:
        schema_path = Path(args.schema_out)
        schema_path.parent.mkdir(parents=True, exist_ok=True)
        with schema_path.open("w", encoding="utf-8") as f:
            json.dump(EnrichedBooksFile.model_json_schema(), f, ensure_ascii=False, indent=2)
            f.write("\n")

    books = validated.root
    with_description = sum(1 for b in books if b.metadata.description)
    with_isbn = sum(1 for b in books if b.metadata.isbn_10 or b.metadata.isbn_13)
    print(f"Validation passed for {len(books)} books.")
    print(f"Books with description: {with_description}")
    print(f"Books with ISBN: {with_isbn}")


if __name__ == "__main__":
    main()
