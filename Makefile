PY := .venv/bin/python
CONFIG ?= configs/base.yaml

.PHONY: setup db ingest ask dataset eval down

setup:            ## create the virtualenv and install packages
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

db:               ## start Postgres + pgvector in Docker
	docker compose up -d --wait

ingest: db        ## chunk, embed and store the documents
	$(PY) -m app.ingest --config $(CONFIG)

ask:              ## make ask Q="your question"
	$(PY) -m app.ask "$(Q)" --config $(CONFIG)

dataset:          ## check the eval dataset against the docs (no database or API key needed)
	$(PY) -m harness.dataset --config $(CONFIG)

eval: db          ## run the whole evaluation; make eval ARGS="--ids q001,q030" for a subset
	$(PY) -m harness.run --config $(CONFIG) $(ARGS)

down:             ## stop the database (data is kept)
	docker compose down
