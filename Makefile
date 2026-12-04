.PHONY: install test lint types demo eval load serve gates

install:
	cd backend && uv sync --extra dev --extra cache

test:
	cd backend && uv run pytest -q

lint:
	cd backend && uv run ruff check . ../scripts

types:
	cd backend && uv run mypy app app_eval

serve:
	cd backend && uv run uvicorn app.main:app --host 127.0.0.1 --port 8800 --reload

demo:
	cd backend && COGNYX_EXECUTION_MODE=replay uv run uvicorn app.main:app --host 127.0.0.1 --port 8800

eval:
	cd backend && uv run python ../scripts/self_evaluation.py

load:
	cd backend && uv run python ../scripts/load_test.py

gates: lint types test eval
