#!/usr/bin/env python
"""
Compare the OSM crosswalk with the tags mappers use now (issue #73).

Prints two lists:

1. **Rows that match nothing**: crosswalk values with no place in the snapshot. The
   tag may have been renamed or given up.
2. **Common values without a row** under ``craft``, ``historic`` and ``landuse``. The
   ingest filter removes these before the snapshot is built, so they come from
   ``tag_counts.csv``, which ``download.py`` writes from the raw file.

Values that were looked at and left out on purpose are listed under
``download.osm.crosswalk_check.reviewed`` in config.yaml. An ``EXCLUDE`` row in the
crosswalk counts as a row. Never fails a run.

Usage:
    python scripts/osm_snapshot/compare_crosswalk.py [--snapshot <parquet>]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from config_versioned import Config

from openpois.conflation.taxonomy import EXCLUDE_LABEL, WILDCARD, load_osm_crosswalk

TAG_COUNTS_FILE = "tag_counts.csv"


def snapshot_counts(path: Path, keys: list[str]) -> pd.DataFrame:
    """Places per (key, value) in the snapshot."""
    have = [k for k in keys if k in pq.read_schema(path).names]
    parts = []
    for key in have:
        counts = pq.read_table(path, columns = [key])[key].to_pandas().value_counts()
        parts.append(pd.DataFrame(
            {"osm_key": key, "osm_value": counts.index.astype(str), "n": counts.values}))
    return pd.concat(parts, ignore_index = True)


def rows_without_places(crosswalk: pd.DataFrame, counts: pd.DataFrame) -> pd.DataFrame:
    """Crosswalk rows, other than wildcards and exclusions, that match no place."""
    rows = crosswalk[
        (crosswalk["osm_value"] != WILDCARD)
        & (crosswalk["shared_label"] != EXCLUDE_LABEL)
    ]
    merged = rows.merge(counts, on = ["osm_key", "osm_value"], how = "left")
    return merged[merged["n"].isna()].drop(columns = "n").reset_index(drop = True)


def values_without_rows(
    crosswalk: pd.DataFrame, raw_counts: pd.DataFrame, keys: list[str],
    min_count: int, reviewed: dict[str, list[str]] | None = None,
) -> pd.DataFrame:
    """Values under ``keys`` used at least ``min_count`` times and not in the
    crosswalk or ``reviewed``, most common first."""
    known = set(zip(crosswalk["osm_key"], crosswalk["osm_value"]))
    known |= {(k, v) for k, values in (reviewed or {}).items() for v in values}
    rows = raw_counts[
        raw_counts["osm_key"].isin(keys) & (raw_counts["n"] >= min_count)]
    new = [pair not in known for pair in zip(rows["osm_key"], rows["osm_value"])]
    return rows[new].sort_values("n", ascending = False).reset_index(drop = True)


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split("\n\n")[0])
    parser.add_argument("--snapshot", type = Path, default = None)
    args = parser.parse_args()
    config = Config("~/repos/openpois/config.yaml")
    snapshot = args.snapshot or config.get_file_path("snapshot_osm", "snapshot")
    snapshot = Path(snapshot).expanduser()
    crosswalk = load_osm_crosswalk()

    filter_keys = config.get("download", "osm", "filter_keys")
    dead = rows_without_places(crosswalk, snapshot_counts(snapshot, filter_keys))
    print(f"Crosswalk rows that match no place in {snapshot}: {len(dead)}")
    if len(dead):
        print(dead.to_string(index = False))

    raw = snapshot.with_name(TAG_COUNTS_FILE)
    check = config.get("download", "osm", "crosswalk_check")
    keys = check["keys"]
    print(f"\nValues of {', '.join(keys)} used at least {check['min_count']} times, "
          "without a row:")
    if not raw.exists():
        print(f"  not available: no {raw} (written by download.py)")
        return
    found = values_without_rows(
        crosswalk, pd.read_csv(raw, dtype = {"osm_value": str}, keep_default_na = False),
        keys, check["min_count"], check.get("reviewed"))
    print(found.to_string(index = False) if len(found) else "  none")


if __name__ == "__main__":
    main()
