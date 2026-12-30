"""Tests for the monthly checks in scripts/: vetting merge and crosswalk report."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _load(relative):
    spec = importlib.util.spec_from_file_location(
        Path(relative).stem, SCRIPTS / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


merge = _load("conflation/merge_cd_vetting.py")
crosswalk = _load("osm_snapshot/compare_crosswalk.py")

# --- vetting merge (#53) ----------------------------------------------------

SAMPLE = pd.DataFrame({
    "row": [1, 2], "overture_id": ["x", "y"], "name": ["Ann's", "Bob's"],
    "shadow_event_type": ["hard_delete", "substantial_rename"],
})


def _answer(**change):
    return {"overture_id": "x", "name": "Ann's", "verdict": "CLOSED",
            "n_searches": 2, **change}


GOOD = [_answer(), _answer(overture_id = "y", name = "Bob's", verdict = "OPEN_HERE")]


def test_complete_results_pass():
    assert merge.check_results(SAMPLE, GOOD) == []
    merged = pd.DataFrame(GOOD).merge(SAMPLE.drop(columns = "name"), on = "overture_id")
    first = merge.summarise(merged).splitlines()[0]
    assert first == "1 of 2 really gone (50.0%); gate 70%: FAIL"


@pytest.mark.parametrize("bad, message", [
    ([_answer(name = "Bob's"), GOOD[1]], "the sample calls this id"),  # rows shifted
    ([_answer(overture_id = "1"), GOOD[1]], "was not sent"),   # numbered by position
    ([GOOD[0]], "no answer"),
    ([*GOOD, GOOD[0]], "answered twice"),
    ([_answer(n_searches = 0), GOOD[1]], "no search reported"),
    ([_answer(n_searches = None), GOOD[1]], "no search reported"),
    ([_answer(verdict = "maybe"), GOOD[1]], "unknown verdict"),
])
def test_doubtful_results_are_refused(bad, message):
    assert any(message in p for p in merge.check_results(SAMPLE, bad))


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
