"""The SQL feature table and the pandas one must be the same table. Needs `make data features`."""

from pathlib import Path

import duckdb
import pandas as pd
import pytest

from noshow.data import SPLITS, load_dataset, temporal_split
from noshow.features import FEATURES, build_features

WAREHOUSE = Path("dbt/noshow.duckdb")
pytestmark = pytest.mark.skipif(not WAREHOUSE.exists(), reason="run `make data features` first")


@pytest.mark.parametrize("dataset", ["group", "hbd"])
def test_same_rows_same_values(dataset):
    columns = ", ".join([*FEATURES, "not_present", "split"])
    with duckdb.connect(str(WAREHOUSE), read_only=True) as connection:
        sql = connection.execute(
            f"select {columns} from ml_booking_features where dataset = ?", [dataset]
        ).df()
    frame = load_dataset(dataset)
    parts = temporal_split(frame, SPLITS[dataset])
    for name, part in zip(("train", "valid", "test"), parts, strict=True):
        assert (sql["split"] == name).sum() == len(part), name

    expected = build_features(frame).assign(not_present=frame["not_present"])
    order = [*FEATURES, "not_present"]
    left, right = (
        t[order].astype({c: float for c in order if t[c].dtype.kind in "biufO" and c != "adr"},
                        errors="ignore")
        for t in (sql, expected)
    )
    left, right = (
        t.astype({c: str for c in t if not pd.api.types.is_numeric_dtype(t[c])})
        .sort_values(order, ignore_index=True)
        for t in (left, right)
    )
    pd.testing.assert_frame_equal(left, right, check_dtype=False, check_categorical=False)
