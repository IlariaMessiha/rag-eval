PY := .venv/bin/python
CONFIG ?= configs/base.yaml

.PHONY: setup db ingest ask down

setup:            ## create the virtualenv and install packages
	python3 -m venv .venv
	.venv/bin/pip install -r requirements.txt

db:               ## start Postgres + pgvector in Docker
	docker compose up -d --wait

ingest: db        ## chunk, embed and store the documents
	$(PY) -m app.ingest --config $(CONFIG)

ask:              ## make ask Q="your question"
	$(PY) -m app.ask "$(Q)" --config $(CONFIG)

down:             ## stop the database (data is kept)
	docker compose down
