"""Tests for the monthly checks in scripts/: vetting merge and crosswalk report."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(relative):
    spec = importlib.util.spec_from_file_location(
        Path(relative).stem, SCRIPTS / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


crosswalk = _load("osm_snapshot/compare_crosswalk.py")

# --- crosswalk report (#73) -------------------------------------------------

CROSSWALK = pd.DataFrame(
    [("shop", "bakery", "Bakery"), ("shop", "tires", "Tire Store"),
     ("shop", "*", "Other Shop"), ("shop", "vacant", "EXCLUDE"),
     ("craft", "brewery", "Bar")],
    columns = ["osm_key", "osm_value", "shared_label"],
)


def test_rows_without_places_skip_wildcards_and_exclusions():
    counts = pd.DataFrame({"osm_key": ["shop", "craft"],
                           "osm_value": ["bakery", "brewery"], "n": [5, 1]})
    dead = crosswalk.rows_without_places(CROSSWALK, counts)
    assert dead["osm_value"].tolist() == ["tires"]


def test_values_without_rows_are_common_and_not_reviewed():
    raw = pd.DataFrame(
        [("craft", "brewery", 900), ("craft", "distillery", 600), ("craft", "x", 3),
         ("landuse", "grass", 9_000), ("shop", "new", 999)],
        columns = ["osm_key", "osm_value", "n"])
    found = crosswalk.values_without_rows(
        CROSSWALK, raw, ["craft", "landuse"], 150, {"landuse": ["grass"]})
    assert found["osm_value"].tolist() == ["distillery"]
