"""Tests for openpois.conflation.big_box: stores listed once from each source."""
from __future__ import annotations

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import shapely

from openpois.conflation.big_box import find_duplicates, load_big_stores

M = 1 / 111_195


def test_counts_same_store_from_both_sources(tmp_path):
    rows = [  # id, source, name, label, metres north
        ("a", "osm", "Target", "Department Store", 0),
        ("b", "overture", "TARGET", "Department Store", 90),    # duplicate of a
        ("c", "overture", "Target", "Department Store", 140),   # too far
        ("d", "overture", "Costco", "Wholesale Store", 10),     # other store
        ("e", "overture", "Target", "Pharmacy", 5),             # a counter
        ("f", "matched", "Target", "Department Store", 20),     # not a duplicate
        ("g", "overture", None, "Department Store", 0),
    ]
    frame = pd.DataFrame(rows, columns = ["unified_id", "source", "name",
                                          "shared_label", "north"])
    points = [shapely.Point(-100, 40 + n * M) for n in frame.pop("north")]
    table = pa.Table.from_pandas(frame).append_column(
        "geometry", pa.array(shapely.to_wkb(points).tolist(), pa.binary()))
    pq.write_table(table, tmp_path / "c.parquet", row_group_size = 3)
    stores = load_big_stores(
        tmp_path / "c.parquet", ["target", "costco"],
        ["Department Store", "Wholesale Store"])
    assert sorted(stores["unified_id"]) == ["a", "b", "c", "d", "f"]
    pairs = find_duplicates(stores)
    assert pairs[["osm_unified_id", "overture_unified_id"]].values.tolist() == [
        ["a", "b"]]
    assert pairs["distance_m"][0] == 90
    assert find_duplicates(stores.iloc[0:0]).empty
