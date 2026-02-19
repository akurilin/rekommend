# Goodreads Recommender Project Plan (Prototype)

This document combines:
- The original plan from the earlier conversation
- Practical refinements to keep the project realistic and defensible
- A checklist/template we can execute against

## 1) Project Goal
Build a personal recommendation system for a Goodreads account that recommends unread books based on reading history and ratings.

## 2) Why This Project Is Good Practice
- Covers core recommender fundamentals used in production systems
- Uses real user data (your own) with explicit feedback (ratings)
- Can be completed at prototype scale without heavy infrastructure
- Gives credible talking points for interviews or startup hiring

## 3) Core Components (Original Plan)
- Data export (Goodreads CSV)
- Metadata enrichment (Open Library / Google Books)
- Text embeddings (book descriptions -> vectors)
- Vector storage (pgvector or similar)
- Candidate retrieval (ANN search)
- Ranking model (score candidates)
- Cold start handling (new books / sparse data)
- Feedback loop (track recommendations vs. later reads)
- Evaluation metrics (precision@k, temporal holdout)

## 4) Architecture (Retrieve -> Rank)
1. Candidate Retrieval
- Use embedding similarity + lightweight heuristics to fetch top-N candidate books.

2. Ranking
- Re-rank candidates with features like:
  - similarity to liked books
  - author overlap patterns
  - category/genre match
  - popularity prior

3. Output
- Return top-K unread recommendations with a short explanation per item.

## 5) Practical Refinements (Important)
- Time-aware split is mandatory:
  - Train on earlier reads, validate/test on later reads.
  - Avoid leakage from future behavior.
- Start with simple baselines first:
  - popularity baseline
  - author/genre similarity baseline
  - then add embeddings/ranker and show lift.
- Treat ratings as biased explicit feedback:
  - Account for personal score inflation and missing-not-at-random effects.
  - Include shelves/read-date signals as implicit behavior.
- Prefer stable legal data sources:
  - Goodreads CSV export + Open Library / Google Books enrichment.
  - Avoid relying on brittle scraping.
- Keep collaborative filtering optional at first:
  - Prioritize strong content-based recommendations before adding heavier CF.

## 6) Data Sources
- Goodreads library export CSV (primary user interactions)
- Open Library API (book metadata)
- Google Books API (descriptions/categories fallback)

## 7) Suggested MVP Scope
- One-user personalized recommender (you)
- Content-based retrieval from embeddings
- Simple ranker (or weighted scoring formula)
- Offline evaluation with temporal holdout
- CLI or lightweight web page output

## 8) Metrics (MVP)
- Precision@K
- Recall@K
- NDCG@K
- Coverage (how diverse the recommendation list is)
- Optional: novelty/diversity score

## 9) Project To-Do Checklist

### Phase 0: Setup
- [ ] Create project structure (`data/`, `src/`, `notebooks/`, `docs/`)
- [ ] Choose stack (Python + Postgres/pgvector or local vector DB)
- [ ] Add env/config management

### Phase 1: Data Foundation
- [ ] Export Goodreads CSV
- [ ] Build parser for books, ratings, shelves, dates
- [ ] Normalize titles/authors/ISBN fields
- [ ] Define read/unread candidate universe

### Phase 2: Metadata Enrichment
- [ ] Add Open Library fetch by ISBN/title-author
- [ ] Add Google Books fallback fetch
- [ ] Store metadata cache locally (avoid repeated API calls)
- [ ] Track metadata quality/completeness

### Phase 3: Baselines First
- [ ] Implement popularity baseline
- [ ] Implement author/genre similarity baseline
- [ ] Record baseline metrics on temporal holdout

### Phase 4: Embedding Retrieval
- [ ] Generate text embeddings for book descriptions
- [ ] Persist vectors in pgvector (or equivalent)
- [ ] Implement ANN retrieval for top-N candidates
- [ ] Exclude already-read books from candidate set

### Phase 5: Ranking
- [ ] Build feature table for candidate-user pairs
- [ ] Start with simple weighted score or logistic regression
- [ ] Compare ranking metrics vs. baseline/retrieval-only

### Phase 6: Evaluation + Error Analysis
- [ ] Use strict train/validation/test time split
- [ ] Evaluate Precision@K / NDCG@K
- [ ] Review false positives/false negatives
- [ ] Tune features and thresholds

### Phase 7: Feedback Loop
- [ ] Save recommendation snapshots
- [ ] Track what was later read/rated
- [ ] Recompute metrics over time

### Phase 8: Presentation Layer
- [ ] Build simple CLI or minimal web UI
- [ ] Show recommendation reason snippets
- [ ] Add runbook: data refresh -> train -> evaluate -> recommend

## 10) Stretch Goals
- Bandit exploration vs. exploitation
- LLM-assisted explanation layer for recommendations
- Multi-objective ranking (relevance + diversity + novelty)
- Lightweight A/B harness for strategy comparison

## 11) Risks / Constraints
- Goodreads API access for new developers is effectively unavailable; plan around CSV export.
- Metadata quality varies by source and may require aggressive normalization.
- Single-user system limits collaborative signal; compensate with rich content features.

## 12) Definition of Done (MVP)
- Reproducible pipeline from CSV -> enriched dataset -> model -> top-K list
- Temporal offline evaluation proving lift over simple baseline
- Clear documentation explaining architecture decisions and tradeoffs
- Demo output that is explainable and actually useful
