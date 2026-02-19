# Project Status — February 2026

This document captures the current state of the project so that work can be resumed in a future session with full context.

## What's Been Built

### Phase 1: Data Foundation (complete)
- Goodreads CSV export parsed into `data/books.json` (392 books with ratings, dates, shelves).
- "Want to Read" shelf parsed from raw paste into `data/to_read.json` (110 candidate books).

### Phase 2: Metadata Enrichment (complete)
- `scripts/enrich_books.py` fetches metadata from Open Library and Google Books APIs, caches to `data/metadata_cache.json`.
- `scripts/backfill_from_goodreads_dump.py` fills remaining gaps using the UCSD Book Graph dataset (`data/goodreads_books.json.gz`, 1.9GB, 2.36M books from a 2017 Goodreads scrape). Matches by ISBN-13, ISBN-10, then normalized title.
- `scripts/validate_enriched_books.py` validates enriched files against a Pydantic schema.
- Enriched outputs: `data/books.enriched.json`, `data/to_read.enriched.json`.

**Description coverage after all enrichment:**
- Read history: 307/392 (78%) — 212 from APIs, 95 from UCSD backfill, 85 still missing
- To-read: 100/110 (91%) — similar sources

The 85 missing descriptions in read history are mostly post-2017 books not in the UCSD dump and missed by the APIs (Google Books rate-limits aggressively). These missing books are disproportionately in the newest portion of the reading history, which matters for evaluation (see below).

### Phase 3: Baseline Recommenders (complete)
All recommenders live under `recommenders/` with shared utilities in `recommenders/common.py`.

**Popularity baseline** (`recommenders/popularity/`): Ranks by Goodreads `average_rating`. Ignores the user entirely. Exists as a "does personalisation help at all?" check.

**Author/genre similarity** (`recommenders/similarity/`): Builds a user taste profile from books rated 4+ stars. Scores candidates by author overlap (50%), genre overlap (40%), popularity tiebreaker (10%). Can score every book since author/genre metadata is always present.

### Phase 4: Embedding Recommender (complete)
- `scripts/generate_embeddings.py` constructs text from each book (`"{title} by {author}. Genres: {genres}. {description}"`) and sends it to OpenAI `text-embedding-3-small` (1536 dimensions). Requires `OPENAI_API_KEY` in `.env`.
- Embeddings cached in `data/embeddings.json` (407 entries, ~13MB). Keyed by `book_id` (defined in `common.py` as `"{normalized_title}|{normalized_author}"`).
- `recommenders/embedding/recommend.py` builds a user taste vector (weighted average of positively-rated book embeddings), scores candidates by cosine similarity.
- `recommenders/embedding/evaluate.py` runs the same temporal holdout evaluation as the baselines.

## Evaluation Results

All models use the same evaluation methodology: temporal split (oldest 80% train, newest 20% test), relevance = `user_rating >= 4`, top-K = 25.

| Metric | Popularity | Similarity | Embedding |
|---|---|---|---|
| NDCG@25 | 0.6817 | **0.7686** | 0.7213 |
| Precision@25 | **0.88** | 0.84 | 0.80 |
| Recall@25 | **0.3607** | 0.3443 | 0.3279 |
| Hits@25 | **22** | 21 | 20 |

Split details: cutoff 2021-08-02, 313 train / 79 test, 61 relevant test books.

### Why embeddings didn't beat similarity

The embedding model scored 0.72 NDCG — better than popularity (0.68) but below similarity (0.77). The root cause is **uneven description coverage in the temporal split**:

- Train: 261/313 (83%) have descriptions/embeddings
- Test: 46/79 (58%) have descriptions/embeddings
- Of the 61 relevant test books (rated 4+), only 36 have embeddings

The 33 test books without descriptions all score 0 in the embedding model, dragging down NDCG. These are mostly post-2017 titles too new for the UCSD dump. The similarity baseline can score every book (author/genre metadata is always present), so it doesn't have this blind spot.

The taste vector itself is well-formed (built from 157 positively-rated training books with embeddings, 82% coverage), so the quality of scoring *when embeddings exist* is good. The problem is purely missing coverage on the test side.

## Key Architecture Decisions

- **Separate embedding storage**: Embeddings live in `data/embeddings.json`, not inside the enriched book files. Joined at query time by `book_id`. This avoids bloating the enriched files and keeps concerns separated.
- **book_id as join key**: `"{normalized_title}|{normalized_author}"` from `recommenders/common.py`. Used consistently across all recommenders and the embedding cache.
- **numpy over pgvector**: At ~500 books, numpy cosine similarity is instant. No need for Postgres infrastructure. Can revisit if the candidate pool grows significantly.
- **Weighted taste vector**: Higher ratings contribute more weight to the user's taste vector. A 5-star book (with threshold 4) gets weight 2, a 4-star book gets weight 1. Same weighting scheme used by the similarity baseline for consistency.

## File Inventory

### Code
- `recommenders/common.py` — shared utilities (splitting, metrics, scoring, I/O)
- `recommenders/popularity/{recommend,evaluate}.py`
- `recommenders/similarity/{recommend,evaluate}.py`
- `recommenders/embedding/{recommend,evaluate}.py`
- `scripts/enrich_books.py` — metadata enrichment from APIs
- `scripts/backfill_from_goodreads_dump.py` — description backfill from UCSD dump
- `scripts/generate_embeddings.py` — OpenAI embedding generation
- `scripts/validate_enriched_books.py` — schema validation
- `schemas/enriched_books_schema.py` — Pydantic schema

### Data (all in `data/`, gitignored)
- `books.json`, `books.enriched.json` — read history (392 books)
- `to_read.json`, `to_read.enriched.json` — candidates (110 books)
- `metadata_cache.json` — API response cache
- `embeddings.json` — OpenAI embedding vectors (407 entries, 1536 dims each)
- `goodreads_books.json.gz` — UCSD Book Graph dump (1.9GB)
- `recommenders/{popularity,similarity,embedding}/{recs,metrics}.json` — outputs

### Config
- `.env` — contains `OPENAI_API_KEY`
- `.gitignore` — excludes `data/` directory
- `.venv/` — Python virtual environment (numpy, openai, pydantic, requests)

## What To Work On Next

These are the most promising directions, roughly in order of expected impact:

1. **Hybrid recommender** — Combine embedding cosine similarity with author/genre signals from the similarity baseline. This would get the semantic understanding of embeddings *plus* full coverage from author/genre matching. Even a simple weighted blend (e.g., 60% embedding + 40% similarity, falling back to 100% similarity when no embedding exists) should beat both individual models.

2. **Improve test set coverage** — The 33 test books without descriptions are the specific bottleneck. Options:
   - Embed just `"{title} by {author}. Genres: {genres}"` for books without descriptions (weaker signal but better than scoring 0)
   - Try a different description source (Wikipedia API, Amazon product pages)
   - Manually add descriptions for the most impactful missing books

3. **Ranking/reranking model** (Phase 5 in the plan) — Build a feature table combining embedding similarity, author/genre overlap, popularity, and other signals. Train a lightweight ranker (logistic regression or similar) to learn optimal weights instead of hand-tuning them.

4. **Evaluation refinements** — Currently using a single train/test split. Could add:
   - Cross-validation across multiple temporal splits
   - Per-genre or per-rating-tier analysis to understand where each model excels
   - Diversity/novelty metrics alongside accuracy

5. **Presentation layer** (Phase 8 in the plan) — Simple CLI or web UI that shows recommendations with explanations.
