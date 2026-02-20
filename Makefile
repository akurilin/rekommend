PYTHON = .venv/bin/python

.PHONY: evaluate validate embeddings setup

## Run all evaluations and generate the comparison dashboard
evaluate:
	$(PYTHON) scripts/evaluate_all.py

## Validate the enriched book dataset against schema
validate:
	$(PYTHON) scripts/validate_enriched_books.py --input data/books.enriched.json

## Generate OpenAI embeddings (requires OPENAI_API_KEY in .env)
embeddings:
	$(PYTHON) scripts/generate_embeddings.py

## Create the virtual environment and install dependencies
setup:
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt
