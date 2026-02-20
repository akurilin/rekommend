# Rekommend (Goodreads Personal Recommender)

This repository is a personal recommender-system prototype built from Goodreads exports.

It currently covers:
- Data foundation from your read history
- Metadata enrichment (Open Library + Google Books + UCSD Book Graph backfill)
- Baseline recommenders (popularity, author/genre similarity)
- Embedding-based recommender (OpenAI text-embedding-3-small)
- Hybrid ranking recommender (logistic regression over all signals)
- Temporal holdout evaluation with ranking metrics
- CLI swipe tool with feedback loop and training log

## Current Project Status

Based on `docs/goodreads-recommender-plan.md`, the codebase is currently at:
- Phase 1: complete (read-history dataset exists)
- Phase 2: complete (enrichment + cache + schema validation)
- Phase 3: complete (popularity and author/genre similarity baselines + metrics)
- Phase 4: complete (embedding-based recommender using OpenAI text-embedding-3-small)
- Phase 5: complete (hybrid ranking recommender combining all signals via learned logistic regression)
- Phase 6: complete (temporal holdout evaluation, ranking metrics, comparison dashboard; deeper analysis deferred — see Future Exploration below)
- Phase 7: skipped for now (feedback loop — requires longitudinal data from future reading)
- Phase 8: complete (CLI swipe tool, feedback loop into hybrid model, training log)

## Repository Layout

### Data

- `data/books.json`
  - Parsed Goodreads book dataset (read + to-read). The `shelves` field (`["read"]` or `["to-read"]`) distinguishes read history from recommendation candidates.
- `data/books.enriched.json`
  - Books with metadata fields attached (read + to-read, 502 books). Same `shelves` field for filtering.
- `data/metadata_cache.json`
  - Metadata API cache to avoid repeated fetches.
- `data/to_read_raw.txt`
  - Raw pasted Goodreads "Want to Read" page text (original source).
- `data/recommenders/popularity/`
  - Outputs from the popularity recommender (recs, metrics).
- `data/recommenders/similarity/`
  - Outputs from the author/genre similarity recommender (recs, metrics).
- `data/recommenders/embedding/`
  - Outputs from the embedding recommender (recs, metrics).
- `data/recommenders/hybrid/`
  - Outputs from the hybrid ranking recommender (recs, metrics).
- `data/embeddings.json`
  - Cached OpenAI embedding vectors keyed by book_id (1536 dimensions each).
- `data/recommenders/training_log.json`
  - Training log tracking model evolution across retrains (feature weights, AUC, top recommendations per snapshot).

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
- `scripts/evaluate_all.py`
  - Runs all recommender evaluations and generates a self-contained HTML comparison dashboard.
- `scripts/swipe.py`
  - Interactive CLI swipe tool. Presents to-read books sorted by hybrid model score; arrow keys to swipe interested/not interested.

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
- `recommenders/hybrid/recommend.py`
  - Hybrid ranking recommender. Trains a logistic regression on 7 features from all base recommenders, scores candidates with predict_proba.
- `recommenders/hybrid/evaluate.py`
  - Temporal holdout evaluation for the hybrid recommender.

### Docs

- `docs/goodreads-recommender-plan.md`
  - Project roadmap and phase checklist.

## Recommenders

Each recommender is self-contained with its own evaluation. Shared utilities (temporal splitting, metrics, scoring) live in `recommenders/common.py`.

**Popularity:** Ranks candidates by global Goodreads `average_rating`. Knows nothing about the user.

**Author/genre similarity:** Builds a user profile from books rated 4+ stars, weighting by author overlap (50%), genre overlap (40%), and popularity (10%).

**Embedding:** Builds a user taste vector by averaging OpenAI text-embedding-3-small embeddings of positively-rated books (weighted by rating strength). Scores candidates by cosine similarity to this taste vector. Understands semantic content from book descriptions, so it can surface books by unfamiliar authors if the content is similar.

**Hybrid:** Trains a logistic regression on 7 features extracted from all three base recommenders: embedding cosine similarity, decomposed author/genre scores, popularity, page count, publish year, and genre count. Uses `StandardScaler` + `class_weight='balanced'` to handle feature scale differences and the ~5.6:1 positive/negative class imbalance. Learns optimal signal weights from the user's actual reading behaviour instead of relying on hand-tuned blends.

**Evaluation method:** Strict temporal split — oldest 80% of read history for training, newest 20% as held-out test candidates. Relevance defined as `user_rating >= 4`. Metrics: `Precision@K`, `Recall@K`, `NDCG@K`, coverage.

### Results

| Metric | Popularity | Similarity | Embedding | Hybrid |
|---|---|---|---|---|
| NDCG@25 | 0.6817 | 0.7686 | 0.7856 | **0.8251** |
| Precision@25 | **0.88** | 0.84 | 0.84 | **0.88** |
| Recall@25 | **0.3607** | 0.3443 | 0.3443 | **0.3607** |
| Hits@25 | **22** | 21 | 21 | **22** |

The hybrid model is the top performer on NDCG@25 (0.8251), a +5.0% improvement over the embedding baseline (0.7856). It also matches the best precision and recall scores. The learned feature weights reveal that `author_score` (+3.12) is the strongest signal, followed by `embedding_cosine_sim` (+0.62) and `popularity_score` (+0.46). The 5-fold CV AUC of 0.85 confirms the model generalises well despite the small training set.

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
.venv/bin/python recommenders/hybrid/evaluate.py
```

Generate top-K recommendations over to-read candidates:

```bash
.venv/bin/python recommenders/popularity/recommend.py
.venv/bin/python recommenders/similarity/recommend.py
.venv/bin/python recommenders/embedding/recommend.py
.venv/bin/python recommenders/hybrid/recommend.py
```

Run all evaluations and open the comparison dashboard:

```bash
.venv/bin/python scripts/evaluate_all.py
```

This runs all 8 scripts (4 evaluators + 4 recommenders), generates a self-contained HTML dashboard at `data/recommenders/dashboard.html`, and opens it in the browser.

Swipe through recommendations and retrain:

```bash
make swipe     # Interactive swipe session — arrow keys to rate books
make retrain   # Retrain hybrid model incorporating swipe feedback
```

The swipe-retrain loop: `make swipe` presents unswiped to-read books sorted by the hybrid model's predicted score. Each swipe (interested/not interested) is saved immediately to `books.enriched.json`. Running `make retrain` afterwards retrains the hybrid model with swipe data included as additional training examples and appends a snapshot to `data/recommenders/training_log.json`.

**Design decision:** "Interested" swipes are treated as equivalent to a 4+ rating for training purposes. This is a simplification — appeal (wanting to read a book) and satisfaction (enjoying it after reading) are different signals — but it keeps the implementation simple by reusing the existing label pipeline. The `training_label()` function in `recommenders/common.py` encodes this priority: `user_rating > interested swipe > unlabeled`.

### Feedback Loop in Practice (from training log data)

After an initial swipe session (33 swipes: 20 interested, 13 not interested) and two retrain cycles, the training log (`data/recommenders/training_log.json`) reveals how the model adapts:

**Feature weight shifts.** The `author_score` weight dropped from 3.11 to 2.72, and `embedding_cosine_sim` from 0.65 to 0.35. The baseline model — trained only on Goodreads ratings — leaned heavily on author familiarity. Swipe data tempered this, teaching the model that knowing the author isn't as strong a predictor of interest as ratings alone suggested. Meanwhile, `publish_year_norm` became more negative (-0.24 to -0.35), indicating a clearer publication-era preference emerged from the swipe signal.

**CV AUC improved** from 0.855 to 0.880. The additional 33 training examples improved the model's ability to generalise, even though swipes are a noisier signal than star ratings.

**Top recommendations reshuffled completely.** The baseline top-5 was dominated by psychology and persuasion books (Haidt, Cialdini, Christensen). After swiping, these moved into the "already swiped" pool and the model surfaced a different part of the user's taste — open source architecture, economics, and sales. This is the feedback loop working as intended: each session peels away the most obvious recommendations and forces the model to reason about what remains.

**Confidence dropped on remaining candidates.** The top score fell from 0.99 to 0.39. With 77 of the original 110 candidates remaining, the model is less certain — the easy calls have been made. This is expected behaviour, not a problem: the user has already expressed preferences on the books the model was most confident about.

## Known Limitations

- The to-read shelf is an intent/bookmark signal, not final satisfaction.
- Metrics are computed on held-out historical reads, not on future outcomes from current recommendations.
- Coverage is currently reported per run as top-K size over evaluation candidate count.

## Next Steps

- Explore non-linear models (gradient boosting) if more training data becomes available
- Add content-based features (description TF-IDF, series detection)
- A/B test recommendations against actual reading outcomes

## Future Exploration (Phase 6 Deep Dives)

The evaluation infrastructure covers standard ranking metrics and a comparison dashboard. The following are directions for deeper analysis that would require iterative, notebook-driven research rather than mechanical implementation. Each may or may not yield actionable improvements, but they represent the kinds of investigation a data scientist would pursue to understand model behaviour more deeply.

**False positive / false negative analysis.** Review which specific books each model gets wrong — highly-ranked books the user disliked, or loved books ranked poorly. This is the most direct path to understanding *why* a model fails, not just how much. Could reveal systematic blind spots (e.g. the model always recommends a certain author you're tired of).

**Per-segment performance breakdown.** Stratify metrics by genre, author, publication year, page count, etc. The aggregate NDCG may hide that the model is excellent at recommending fantasy but poor at nonfiction, or vice versa. Understanding where performance varies helps decide whether to invest in better features or more data for specific segments.

**Ablation study.** The hybrid model uses 7 features. Systematically dropping one feature at a time and measuring the NDCG change would reveal whether any features are dead weight or even harmful. The large `author_score` weight (+3.12) raises a question worth investigating: is the model learning genuine taste signal, or is it memorizing a few prolific authors?

**Hyperparameter and threshold sensitivity.** The positive rating threshold (4), train/test split ratio (80/20), and logistic regression regularisation (C=1.0) were all chosen by hand. Varying these and measuring metric stability would show whether the current results are robust or fragile. If NDCG swings wildly with small threshold changes, the model may be less reliable than aggregate numbers suggest.

**Train/validation/test split.** Currently the test set serves double duty as both validation (for design decisions) and final evaluation (for reported metrics). Introducing a proper three-way temporal split, or forward-chaining temporal cross-validation, would give more honest performance estimates — especially relevant if presenting this work formally.

**Per-prediction feature attribution.** The hybrid model extracts 7 features per book but doesn't trace back which features drove each individual recommendation. Building this out (e.g. showing "recommended because: high author overlap + strong embedding match, despite low popularity") connects to both error analysis and the future presentation layer.
