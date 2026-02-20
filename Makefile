PYTHON = .venv/bin/python

.PHONY: evaluate validate embeddings setup swipe retrain demo

## End-to-end demo: set up env, run all evaluations (sample data is checked in)
demo: setup evaluate

## Run all evaluations and generate the comparison dashboard
evaluate:
	$(PYTHON) scripts/evaluate_all.py

## Validate the enriched book dataset against schema
validate:
	$(PYTHON) scripts/validate_enriched_books.py --input data/books.enriched.json

## Generate OpenAI embeddings (requires OPENAI_API_KEY in .env)
embeddings:
	$(PYTHON) scripts/generate_embeddings.py

## Swipe through book recommendations interactively
swipe:
	$(PYTHON) scripts/swipe.py

## Retrain the hybrid model (incorporates swipe data) and log snapshot
retrain:
	$(PYTHON) recommenders/hybrid/recommend.py

## Create the virtual environment and install dependencies
setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
