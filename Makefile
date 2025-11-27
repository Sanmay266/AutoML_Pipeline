.PHONY: install train flow serve register monitor test clean lint

install:
	pip install -r requirements.txt

train:
	python -m src.train

flow:
	python src/flow.py

serve:
	uvicorn src.server:app --host 0.0.0.0 --port 8000 --reload

register:
	python scripts/register_model.py

monitor:
	tail -f monitoring_logs.jsonl

test:
	pytest

lint:
	# Placeholder for linting
	echo "Linting..."

clean:
	rm -rf __pycache__
	rm -rf .pytest_cache
	rm -rf mlruns
	rm -f monitoring_logs.jsonl
	rm -f mlflow.db
