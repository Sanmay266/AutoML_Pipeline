.PHONY: install train train-smoke flow serve register drift test lint format clean docker-build

install:
	pip install -r requirements.txt

train:
	python -m src.train

train-smoke:
	python -m src.train --smoke

train-model:
	python -m src.train --model $(MODEL)

flow:
	python src/flow.py

serve:
	uvicorn src.server:app --host 0.0.0.0 --port 8000 --reload

serve-prod:
	gunicorn src.server:app -w 4 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000

register:
	python scripts/register_model.py

register-force:
	python scripts/register_model.py --force

drift:
	python scripts/analyze_drift.py

test:
	pytest tests/ -v

lint:
	ruff check src/ scripts/

format:
	ruff format src/ scripts/

clean:
	rm -rf __pycache__ .pytest_cache mlruns mlflow.db monitoring_logs.jsonl
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true

docker-build:
	docker build -t ml-model-server .

docker-run:
	docker run -p 8000:8000 ml-model-server
