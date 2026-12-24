.PHONY: data train decide report monitor features score check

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

monitor:
	uv run python -m noshow.monitor --dataset group
	uv run python -m noshow.monitor --dataset hbd

features:
	cd dbt && uv run --group dbt dbt build --profiles-dir .

score:
	uv run --extra spark python -m noshow.spark_score --bookings data/raw/bookings.parquet --hotels data/raw/hotels.parquet --out data/scores

check:
	uv run pytest -q && uv run ruff check . && uv run mypy src
