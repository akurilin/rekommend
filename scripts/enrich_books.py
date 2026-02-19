#!/usr/bin/env python3
import argparse
import json
import re
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pydantic import ValidationError
from schemas.enriched_books_schema import EnrichedBook, EnrichedBooksFile

OPENLIB_SEARCH = "https://openlibrary.org/search.json"
OPENLIB_WORK = "https://openlibrary.org{work_key}.json"
OPENLIB_WORK_EDITIONS = "https://openlibrary.org{work_key}/editions.json?limit=20"
GOOGLE_BOOKS = "https://www.googleapis.com/books/v1/volumes"


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def book_key(title: str, author: str) -> str:
    return f"{normalize_text(title)}|{normalize_text(author)}"


def fetch_json(url: str, timeout: int = 20):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "rekommend-enricher/0.1 (+local project script)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, normalize_text(a), normalize_text(b)).ratio()


def normalize_author(author: str) -> str:
    # Goodreads exports often use "Last, First" format.
    if "," in author:
        parts = [p.strip() for p in author.split(",", 1)]
        if len(parts) == 2 and parts[0] and parts[1]:
            return f"{parts[1]} {parts[0]}"
    return author


def simplify_title(title: str) -> str:
    # Remove parenthetical series info and keep main title before subtitle.
    t = re.sub(r"\s*\([^)]*\)", "", title).strip()
    if ":" in t:
        t = t.split(":", 1)[0].strip()
    return t


def token_overlap(a: str, b: str) -> float:
    ta = {tok for tok in re.findall(r"[a-z0-9]+", normalize_text(a)) if len(tok) > 2}
    tb = {tok for tok in re.findall(r"[a-z0-9]+", normalize_text(b)) if len(tok) > 2}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta)


def extract_ol_description(desc):
    if isinstance(desc, str):
        return desc.strip()
    if isinstance(desc, dict):
        v = desc.get("value")
        return v.strip() if isinstance(v, str) else None
    return None


def split_isbns(values):
    isbn10 = []
    isbn13 = []
    for v in values or []:
        if not isinstance(v, str):
            continue
        raw = re.sub(r"[^0-9Xx]", "", v).upper()
        if len(raw) == 10 and raw not in isbn10:
            isbn10.append(raw)
        elif len(raw) == 13 and raw not in isbn13:
            isbn13.append(raw)
    return isbn10, isbn13


def pick_best_edition(editions):
    best = None
    best_score = -1
    for e in editions or []:
        score = 0
        score += len(e.get("isbn_13") or []) * 3
        score += len(e.get("isbn_10") or []) * 2
        score += 1 if e.get("publishers") else 0
        score += 1 if e.get("number_of_pages") else 0
        if score > best_score:
            best_score = score
            best = e
    return best


def search_openlibrary(title: str, author: str, sleep_s: float):
    author_norm = normalize_author(author)
    title_simple = simplify_title(title)

    query_variants = [
        {"title": title, "author": author, "limit": 8},
        {"title": title_simple, "author": author_norm, "limit": 8},
        {"q": f"{title} {author_norm}", "limit": 8},
        {"q": f"{title_simple} {author_norm}", "limit": 8},
    ]

    docs = []
    seen_keys = set()
    for params in query_variants:
        data = fetch_json(f"{OPENLIB_SEARCH}?{urllib.parse.urlencode(params)}")
        time.sleep(sleep_s)
        for d in data.get("docs", []):
            dk = d.get("key") or f"{d.get('title','')}|{';'.join(d.get('author_name') or [])}"
            if dk in seen_keys:
                continue
            seen_keys.add(dk)
            docs.append(d)

    if not docs:
        return None

    best = None
    best_score = -1.0
    for d in docs:
        d_title = d.get("title") or ""
        d_authors = d.get("author_name") or []
        author_blob = " ".join(d_authors)
        score = (
            0.45 * similarity(title_simple, d_title)
            + 0.25 * similarity(author_norm, author_blob)
            + 0.30 * token_overlap(title_simple, d_title)
        )
        if score > best_score:
            best_score = score
            best = d

    if not best:
        return None

    description = None
    subjects = []
    work_key = None
    edition_keys = []
    author_key = best.get("author_key") or []
    id_google = best.get("id_google") or []
    id_goodreads = best.get("id_goodreads") or []
    publisher = None
    page_count = best.get("number_of_pages_median")
    isbn10, isbn13 = split_isbns(best.get("isbn") or [])
    wk = best.get("key")
    if isinstance(wk, str) and wk.startswith("/works/"):
        work_key = wk
    elif best.get("cover_edition_key"):
        # no work key available in some docs
        work_key = None

    if work_key:
        try:
            work_data = fetch_json(OPENLIB_WORK.format(work_key=work_key))
            time.sleep(sleep_s)
            description = extract_ol_description(work_data.get("description"))
            subjects = work_data.get("subjects") or []

            editions_data = fetch_json(OPENLIB_WORK_EDITIONS.format(work_key=work_key))
            time.sleep(sleep_s)
            entries = editions_data.get("entries") or []
            edition_keys = [e.get("key") for e in entries if isinstance(e.get("key"), str)]
            best_edition = pick_best_edition(entries)
            if best_edition:
                e10, e13 = split_isbns((best_edition.get("isbn_10") or []) + (best_edition.get("isbn_13") or []))
                for x in e10:
                    if x not in isbn10:
                        isbn10.append(x)
                for x in e13:
                    if x not in isbn13:
                        isbn13.append(x)
                pubs = best_edition.get("publishers") or []
                if not publisher and pubs and isinstance(pubs[0], str):
                    publisher = pubs[0]
                if not page_count:
                    page_count = best_edition.get("number_of_pages")
        except Exception:
            pass

    if not subjects:
        subjects = best.get("subject") or []
    if not publisher:
        pubs = best.get("publisher") or []
        if pubs and isinstance(pubs[0], str):
            publisher = pubs[0]

    out = {
        "matched": True,
        "confidence": round(best_score, 4),
        "source": "openlibrary",
        "work_key": work_key,
        "edition_keys": edition_keys or (best.get("edition_key") or []),
        "author_key": author_key,
        "id_google": id_google,
        "id_goodreads": id_goodreads,
        "title_match": best.get("title"),
        "author_match": best.get("author_name") or [],
        "isbn_10": isbn10,
        "isbn_13": isbn13,
        "publisher": publisher,
        "description": description,
        "subjects": subjects[:30],
        "publish_year": best.get("first_publish_year"),
        "page_count": page_count,
    }
    return out


def search_google_books(title: str, author: str, sleep_s: float):
    q = f"intitle:{title} inauthor:{author}"
    query = urllib.parse.urlencode({"q": q, "maxResults": 5, "printType": "books"})
    data = fetch_json(f"{GOOGLE_BOOKS}?{query}")
    time.sleep(sleep_s)

    items = data.get("items", [])
    if not items:
        return None

    best = None
    best_score = -1.0
    for item in items:
        info = item.get("volumeInfo", {})
        d_title = info.get("title") or ""
        d_authors = info.get("authors") or []
        author_blob = " ".join(d_authors)
        score = 0.7 * similarity(title, d_title) + 0.3 * similarity(author, author_blob)
        if score > best_score:
            best_score = score
            best = {"volume_id": item.get("id"), "info": info}

    if not best:
        return None

    info = best.get("info", {})
    published = info.get("publishedDate")
    pub_year = None
    if isinstance(published, str):
        m = re.match(r"^(\d{4})", published)
        if m:
            pub_year = int(m.group(1))

    ids = info.get("industryIdentifiers") or []
    isbn10 = []
    isbn13 = []
    for ident in ids:
        if not isinstance(ident, dict):
            continue
        ident_type = ident.get("type")
        ident_val = ident.get("identifier")
        if ident_type == "ISBN_10" and isinstance(ident_val, str):
            if ident_val not in isbn10:
                isbn10.append(ident_val)
        if ident_type == "ISBN_13" and isinstance(ident_val, str):
            if ident_val not in isbn13:
                isbn13.append(ident_val)

    return {
        "matched": True,
        "confidence": round(best_score, 4),
        "source": "google_books",
        "google_books_id": best.get("volume_id"),
        "title_match": info.get("title"),
        "author_match": info.get("authors") or [],
        "isbn_10": isbn10,
        "isbn_13": isbn13,
        "publisher": info.get("publisher"),
        "description": info.get("description"),
        "categories": info.get("categories") or [],
        "publish_year": pub_year,
        "page_count": info.get("pageCount"),
    }


def merge_metadata(ol, gb):
    description = None
    if ol and ol.get("description"):
        description = ol["description"]
    if gb and gb.get("description") and (not description or len(gb["description"]) > len(description)):
        description = gb["description"]

    genres = []
    for src_list in [
        (ol or {}).get("subjects") or [],
        (gb or {}).get("categories") or [],
    ]:
        for g in src_list:
            if isinstance(g, str) and g not in genres:
                genres.append(g)

    publish_year = (ol or {}).get("publish_year") or (gb or {}).get("publish_year")
    page_count = (ol or {}).get("page_count") or (gb or {}).get("page_count")
    publisher = (ol or {}).get("publisher") or (gb or {}).get("publisher")

    isbn10 = []
    isbn13 = []
    for v in (ol or {}).get("isbn_10") or []:
        if v not in isbn10:
            isbn10.append(v)
    for v in (gb or {}).get("isbn_10") or []:
        if v not in isbn10:
            isbn10.append(v)
    for v in (ol or {}).get("isbn_13") or []:
        if v not in isbn13:
            isbn13.append(v)
    for v in (gb or {}).get("isbn_13") or []:
        if v not in isbn13:
            isbn13.append(v)

    conf = max((ol or {}).get("confidence", 0.0), (gb or {}).get("confidence", 0.0))

    sources = []
    if ol and ol.get("matched"):
        sources.append("openlibrary")
    if gb and gb.get("matched"):
        sources.append("google_books")

    return {
        "description": description,
        "genres": genres,
        "publish_year": publish_year,
        "page_count": page_count,
        "publisher": publisher,
        "isbn_10": isbn10,
        "isbn_13": isbn13,
        "openlibrary_work_key": (ol or {}).get("work_key"),
        "openlibrary_edition_keys": (ol or {}).get("edition_keys") or [],
        "google_books_id": (gb or {}).get("google_books_id"),
        "openlibrary_author_key": (ol or {}).get("author_key") or [],
        "openlibrary_id_google": (ol or {}).get("id_google") or [],
        "openlibrary_id_goodreads": (ol or {}).get("id_goodreads") or [],
        "source": sources,
        "match_confidence": round(conf, 4),
        "openlibrary": ol,
        "google_books": gb,
    }


def normalize_openlibrary_payload(ol):
    if not isinstance(ol, dict):
        return None
    out = dict(ol)
    out.setdefault("matched", True)
    out.setdefault("confidence", 0.0)
    out.setdefault("source", "openlibrary")
    out.setdefault("work_key", None)
    out.setdefault("edition_keys", [])
    out.setdefault("author_key", [])
    out.setdefault("id_google", [])
    out.setdefault("id_goodreads", [])
    out.setdefault("title_match", None)
    out.setdefault("author_match", [])
    out.setdefault("isbn_10", [])
    out.setdefault("isbn_13", [])
    out.setdefault("publisher", None)
    out.setdefault("description", None)
    out.setdefault("subjects", [])
    out.setdefault("publish_year", None)
    out.setdefault("page_count", None)
    return out


def normalize_google_books_payload(gb):
    if not isinstance(gb, dict):
        return None
    out = dict(gb)
    out.setdefault("matched", True)
    out.setdefault("confidence", 0.0)
    out.setdefault("source", "google_books")
    out.setdefault("google_books_id", None)
    out.setdefault("title_match", None)
    out.setdefault("author_match", [])
    out.setdefault("isbn_10", [])
    out.setdefault("isbn_13", [])
    out.setdefault("publisher", None)
    out.setdefault("description", None)
    out.setdefault("categories", [])
    out.setdefault("publish_year", None)
    out.setdefault("page_count", None)
    return out


def normalize_metadata_shape(meta):
    if not isinstance(meta, dict):
        meta = {}
    out = dict(meta)
    ol = normalize_openlibrary_payload(out.get("openlibrary"))
    gb = normalize_google_books_payload(out.get("google_books"))
    out["openlibrary"] = ol
    out["google_books"] = gb

    out.setdefault("description", None)
    out.setdefault("genres", [])
    out.setdefault("publish_year", None)
    out.setdefault("page_count", None)
    out.setdefault("publisher", None)
    out.setdefault("isbn_10", [])
    out.setdefault("isbn_13", [])
    out.setdefault("openlibrary_work_key", ol.get("work_key") if ol else None)
    out.setdefault("openlibrary_edition_keys", ol.get("edition_keys", []) if ol else [])
    out.setdefault("google_books_id", gb.get("google_books_id") if gb else None)
    out.setdefault("openlibrary_author_key", ol.get("author_key", []) if ol else [])
    out.setdefault("openlibrary_id_google", ol.get("id_google", []) if ol else [])
    out.setdefault("openlibrary_id_goodreads", ol.get("id_goodreads", []) if ol else [])
    out.setdefault("source", [])
    out.setdefault("match_confidence", 0.0)
    out.setdefault("fetched_at", int(time.time()))
    return out


def load_json(path: Path, default):
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description="Enrich books with Open Library + Google Books metadata")
    parser.add_argument("--input", default="data/books.json")
    parser.add_argument("--output", default="data/books.enriched.json")
    parser.add_argument("--cache", default="data/metadata_cache.json")
    parser.add_argument("--limit", type=int, default=0, help="Process only first N books, 0 means all")
    parser.add_argument("--sleep", type=float, default=0.35, help="Delay between API calls in seconds")
    parser.add_argument("--refresh", action="store_true", help="Ignore cache and refetch")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    cache_path = Path(args.cache)

    books = load_json(in_path, [])
    cache = load_json(cache_path, {})

    total = len(books) if args.limit <= 0 else min(args.limit, len(books))
    enriched = []

    for idx, b in enumerate(books[:total], start=1):
        title = b.get("title", "")
        author = b.get("author", "")
        k = book_key(title, author)

        if (not args.refresh) and k in cache:
            meta = normalize_metadata_shape(cache[k])
            cache[k] = meta
        else:
            ol = None
            gb = None
            try:
                ol = search_openlibrary(title, author, args.sleep)
            except Exception:
                ol = None

            need_fallback = not ol or not ol.get("description") or (ol.get("confidence", 0) < 0.65)
            if need_fallback:
                try:
                    gb = search_google_books(title, author, args.sleep)
                except Exception:
                    gb = None

            meta = merge_metadata(ol, gb)
            meta["fetched_at"] = int(time.time())
            meta = normalize_metadata_shape(meta)
            cache[k] = meta

        row = dict(b)
        row["metadata"] = meta
        try:
            validated_row = EnrichedBook.model_validate(row).model_dump(mode="json")
        except ValidationError as e:
            print(f"schema validation failed for row {idx} ({title} | {author})")
            for err in e.errors()[:10]:
                print(f"- loc={err.get('loc')} | type={err.get('type')} | msg={err.get('msg')}")
            raise

        enriched.append(validated_row)

        if idx % 20 == 0 or idx == total:
            try:
                validated_snapshot = EnrichedBooksFile.model_validate(enriched).model_dump(mode="json")
            except ValidationError as e:
                print(f"snapshot schema validation failed at {idx}/{total}")
                for err in e.errors()[:10]:
                    print(f"- loc={err.get('loc')} | type={err.get('type')} | msg={err.get('msg')}")
                raise
            write_json(cache_path, cache)
            write_json(out_path, validated_snapshot)
            print(f"processed {idx}/{total}")

    if total < len(books):
        print(f"partial run complete: {total}/{len(books)}")
    else:
        print(f"complete: {total}/{len(books)}")


if __name__ == "__main__":
    main()
