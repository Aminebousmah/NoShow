.PHONY: data train decide report check

data:
	uv run python -m noshow.fetch

train:
	uv run python -m noshow.train --dataset group --trials 25 --sample 400000
	uv run python -m noshow.train --dataset hbd --trials 15

decide:
	uv run python -m noshow.decide --period valid --tune
	uv run python -m noshow.decide --period valid
	uv run python -m noshow.decide --period test

report:
	uv run python -m noshow.report

check:
	uv run pytest -q && uv run ruff check . && uv run mypy src
