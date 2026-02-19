# Rekommend (Goodreads Personal Recommender)

This repository is a personal recommender-system prototype built from Goodreads exports.

It currently covers:
- Data foundation from your read history
- Metadata enrichment (Open Library + Google Books + UCSD Book Graph backfill)
- Baseline recommenders (popularity, author/genre similarity)
- Embedding-based recommender (OpenAI text-embedding-3-small)
- Temporal holdout evaluation with ranking metrics

## Current Project Status

Based on `docs/goodreads-recommender-plan.md`, the codebase is currently at:
- Phase 1: complete enough for prototype use (read-history dataset exists)
- Phase 2: implemented (enrichment + cache + schema validation)
- Phase 3: implemented (popularity and author/genre similarity baselines + metrics)
- Phase 4: implemented (embedding-based recommender using OpenAI text-embedding-3-small)

## Repository Layout

### Data

- `data/books.json`
  - Parsed Goodreads read-history dataset.
- `data/books.enriched.json`
  - Read-history with metadata fields attached.
- `data/metadata_cache.json`
  - Metadata API cache to avoid repeated fetches.
- `data/to_read_raw.txt`
  - Raw pasted Goodreads "Want to Read" page text.
- `data/to_read.json`
  - Parsed candidate pool for recommendation (110 books).
- `data/recommenders/popularity/`
  - Outputs from the popularity recommender (recs, metrics).
- `data/recommenders/similarity/`
  - Outputs from the author/genre similarity recommender (recs, metrics).
- `data/recommenders/embedding/`
  - Outputs from the embedding recommender (recs, metrics).
- `data/embeddings.json`
  - Cached OpenAI embedding vectors keyed by book_id (1536 dimensions each).

### Schemas

- `schemas/enriched_books_schema.py`
  - Pydantic schema for enriched book records.
- `schemas/books_enriched.schema.json`
  - Generated JSON schema artifact.

### Scripts

- `scripts/enrich_books.py`
  - Enriches books with Open Library / Google Books metadata.
- `scripts/validate_enriched_books.py`
  - Validates enriched dataset against schema and prints quality stats.
- `scripts/generate_embeddings.py`
  - Generates OpenAI embeddings for all books with descriptions, caches to `data/embeddings.json`.
- `scripts/backfill_from_goodreads_dump.py`
  - Backfills missing descriptions from the UCSD Book Graph dataset.

### Recommenders

Each recommender lives in its own subfolder with its own recommend and evaluate scripts.

- `recommenders/common.py`
  - Shared helpers for splitting, scoring, ranking, and metrics.
- `recommenders/popularity/recommend.py`
  - Popularity-only recommender. Ranks candidates by Goodreads `average_rating`.
- `recommenders/popularity/evaluate.py`
  - Temporal holdout evaluation for the popularity recommender.
- `recommenders/similarity/recommend.py`
  - Author/genre similarity recommender built from positively rated training books.
- `recommenders/similarity/evaluate.py`
  - Temporal holdout evaluation for the similarity recommender.
- `recommenders/embedding/recommend.py`
  - Embedding-based recommender. Scores candidates by cosine similarity to a user taste vector built from positively-rated book embeddings.
- `recommenders/embedding/evaluate.py`
  - Temporal holdout evaluation for the embedding recommender.

### Docs

- `docs/goodreads-recommender-plan.md`
  - Project roadmap and phase checklist.

## Recommenders

Each recommender is self-contained with its own evaluation. Shared utilities (temporal splitting, metrics, scoring) live in `recommenders/common.py`.

**Popularity:** Ranks candidates by global Goodreads `average_rating`. Knows nothing about the user.

**Author/genre similarity:** Builds a user profile from books rated 4+ stars, weighting by author overlap (50%), genre overlap (40%), and popularity (10%).

**Embedding:** Builds a user taste vector by averaging OpenAI text-embedding-3-small embeddings of positively-rated books (weighted by rating strength). Scores candidates by cosine similarity to this taste vector. Understands semantic content from book descriptions, so it can surface books by unfamiliar authors if the content is similar.

**Evaluation method:** Strict temporal split — oldest 80% of read history for training, newest 20% as held-out test candidates. Relevance defined as `user_rating >= 4`. Metrics: `Precision@K`, `Recall@K`, `NDCG@K`, coverage.

### Results

| Metric | Popularity | Similarity | Embedding |
|---|---|---|---|
| NDCG@25 | 0.6817 | **0.7686** | 0.7213 |
| Precision@25 | **0.88** | 0.84 | 0.80 |
| Recall@25 | **0.3607** | 0.3443 | 0.3279 |
| Hits@25 | **22** | 21 | 20 |

The embedding model beats the popularity baseline but falls short of the similarity baseline. The main bottleneck is description coverage: only 58% of test candidates have embeddings (books without descriptions score 0). The similarity baseline can score 100% of candidates using author/genre metadata.

## Environment and Execution

This repo uses a local virtual environment.

Use only:
- `.venv/bin/python`
- `.venv/bin/pip`
- `.venv/bin/pytest`

If `.venv` is missing:

```bash
python3 -m venv .venv
```

## How To Run

Validate enriched data:

```bash
.venv/bin/python scripts/validate_enriched_books.py --input data/books.enriched.json
```

Generate embeddings (requires `OPENAI_API_KEY` in `.env`):

```bash
.venv/bin/python scripts/generate_embeddings.py
```

Run evaluations:

```bash
.venv/bin/python recommenders/popularity/evaluate.py
.venv/bin/python recommenders/similarity/evaluate.py
.venv/bin/python recommenders/embedding/evaluate.py
```

Generate top-K recommendations over `to_read` candidates:

```bash
.venv/bin/python recommenders/popularity/recommend.py
.venv/bin/python recommenders/similarity/recommend.py
.venv/bin/python recommenders/embedding/recommend.py
```

## Known Limitations

- `to_read` is an intent/bookmark signal, not final satisfaction.
- Metrics are computed on held-out historical reads, not on future outcomes from current recommendations.
- Coverage is currently reported per run as top-K size over evaluation candidate count.

## Next Steps

- Improve embedding coverage (backfill remaining missing descriptions, or embed title+author+genres for books without descriptions)
- Hybrid recommender combining embedding similarity with author/genre signals
- Explore reranking or blending strategies across models
