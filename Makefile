.PHONY: install install-prod seed test eval api ui clean

PYTHONPATH := src:.
export PYTHONPATH

install:        ## Install core + serving deps
	pip install -r requirements.txt

install-prod:   ## Add real embeddings / vector store / LLM providers
	pip install -r requirements-prod.txt

seed:           ## Build the demo SQLite databases
	python scripts/seed.py

test:           ## Run the test suite
	pytest -q

eval:           ## Run the accuracy benchmark
	python eval/benchmark.py

api: seed       ## Serve the REST API on :8000
	uvicorn queryforge.api:app --reload --app-dir src

ui: seed        ## Launch the Streamlit demo
	streamlit run app/streamlit_app.py

clean:          ## Remove caches and generated DBs
	rm -rf data/db/*.db .pytest_cache **/__pycache__
