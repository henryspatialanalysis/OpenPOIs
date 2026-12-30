"""Tests for the optional matching rules (MatchOptions) and OSM outlines."""
from __future__ import annotations

import numpy as np
import pytest
from config_versioned import Config
from pathlib import Path
from shapely.geometry import MultiPolygon, Point, Polygon, box

from openpois.conflation import match as m
from openpois.conflation.outlines import METRES_PER_DEGREE, build_osm_outlines

LON, LAT = -100.0, 40.0
X = 1.0 / (METRES_PER_DEGREE * np.cos(np.deg2rad(LAT)))  # degrees per metre
Y = 1.0 / METRES_PER_DEGREE


def at(x_m, y_m):
    """A point x/y metres from the origin."""
    return Point(LON + x_m * X, LAT + y_m * Y)


def rect(x0, y0, x1, y1):
    return box(LON + x0 * X, LAT + y0 * Y, LON + x1 * X, LAT + y1 * Y)


def run(osm, overture, radius = 100.0, **options):
    """Match lists of (geometry, name, label[, website]); returns named pairs."""
    osm, overture = ([tuple(r) + ("",) * (4 - len(r)) for r in side]
                     for side in (osm, overture))

    def col(rows, i):
        return np.array([r[i] for r in rows], dtype = object)

    labels = sorted({r[2] for r in osm + overture})
    opts = m.MatchOptions(**options)
    geoms = np.empty(len(osm), dtype = object)
    geoms[:] = [r[0] for r in osm]
    pairs, _ = m.find_and_score_matches_chunked(
        osm_geom = geoms, overture_geom = np.array([r[0] for r in overture]),
        osm_radii_m = np.full(len(osm), radius),
        osm_shared_labels = col(osm, 2), overture_shared_labels = col(overture, 2),
        osm_l0_bits = np.zeros(len(osm), np.uint16),
        overture_l0_bits = np.zeros(len(overture), np.uint16),
        osm_names = col(osm, 1), osm_brands = np.full(len(osm), None, object),
        overture_names = col(overture, 1),
        overture_brands = np.full(len(overture), None, object),
        osm_websites = col(osm, 3), overture_websites = col(overture, 3),
        distance_weight = 0.2, name_weight = 0.4, type_weight = 0.4,
        identifier_weight = 0.0, no_id_weights = (0.2, 0.4, 0.4, 0.0),
        id_weights = (0.1667, 0.3333, 0.3333, 0.1667),
        affinity_index = {lb: i for i, lb in enumerate(labels)},
        affinity_matrix = np.where(np.eye(len(labels)) > 0, 1.0, 0.9),
        min_match_score = 0.70, max_radius_m = 200.0, chunk_target_pois = 1000,
        options = opts,
        outlines = build_osm_outlines(geoms) if opts.needs_outlines else None,
    )
    return {
        (osm[o][1], overture[v][1]): (round(float(s), 3), round(float(d), 1))
        for o, v, s, d in zip(pairs["osm_idx"], pairs["overture_idx"],
                              pairs["composite_score"], pairs["distance_m"])
    }


# --- outlines ---------------------------------------------------------------


def test_outline_distance_is_zero_inside_and_metres_outside():
    shapes = np.array([
        Point(LON, LAT), rect(-5, -5, 5, 5), rect(-100, -50, 100, 50),
        MultiPolygon([rect(0, 0, 60, 60), rect(500, 0, 560, 60)]), Polygon(),
    ], dtype = object)
    out = build_osm_outlines(shapes)
    # The point, the small shed and the empty polygon have no outline.
    assert out.position.tolist() == [-1, -1, 0, 1, -1]
    points = np.array([at(20, 10).coords[0], at(150, 0).coords[0], at(100, 90).coords[0]])
    got = out.distance_m(np.zeros(3, int), points)
    assert got == pytest.approx([0, 50, 40], abs = 0.5)
    assert out.area_m2[0] == pytest.approx(20_000, rel = 0.01)
    assert out.extent_m[0] == pytest.approx(np.hypot(100, 50), rel = 0.01)


# --- defaults ---------------------------------------------------------------


def test_config_switches_are_all_off():
    """Turning one on is a decision for a run, after its precision sample."""
    path = Path(__file__).resolve().parents[1] / "config.yaml"
    block = Config(str(path)).get("conflation", "match_options")
    options = m.MatchOptions.from_config(block)
    assert not options.redistribute_missing_name
    assert not options.weigh_identifiers_by_rarity
    assert not options.needs_outlines


def test_unknown_option_is_refused():
    with pytest.raises(TypeError):
        m.MatchOptions.from_config({"refuse_site_part": True})


# --- #68 unnamed ------------------------------------------------------------


def test_missing_name_no_longer_lowers_the_score():
    osm = [(at(0, 0), None, "Park")]
    ov = [(at(0, 0), "Elm Park", "Park")]
    assert run(osm, ov) == {(None, "Elm Park"): (0.8, 0.0)}
    assert run(osm, ov, redistribute_missing_name = True) == {
        (None, "Elm Park"): (1.0, 0.0)}


@pytest.mark.parametrize("metres", [40, 49, 51, 60])
def test_unnamed_limit_keeps_the_same_pairs(metres):
    """0.8333 on the new scale is 0.70 on the old one (here: 50 m)."""
    osm = [(at(0, 0), None, "Park")]
    ov = [(at(metres, 0), "Elm Park", "Park")]
    before, after = (set(run(osm, ov, redistribute_missing_name = on))
                     for on in (False, True))
    assert before == after == ({(None, "Elm Park")} if metres < 50 else set())


def test_unnamed_place_does_not_take_a_record_from_a_named_one():
    osm = [(at(0, 0), None, "Cafe"), (at(30, 0), "Blue Cup", "Cafe")]
    ov = [(at(0, 0), "Blue Cup", "Cafe")]
    got = run(osm, ov, redistribute_missing_name = True)
    assert set(got) == {("Blue Cup", "Blue Cup")}


# --- #69 rarity -------------------------------------------------------------


def test_shared_website_adds_less_than_a_unique_one():
    far = 3_000  # out of reach of the pair under test
    chain = [(at(far + 300 * i, 0), f"Shop {i}", "Bank", "chain.com")
             for i in range(20)]
    osm = [(at(0, 0), "Alpha", "Bank", "chain.com"),
           (at(0, 900), "Beta", "Bank", "beta.com")]
    ov = [(at(20, 0), "Alpha West", "Cafe", "chain.com"),
          (at(20, 900), "Beta West", "Cafe", "beta.com")]
    plain = run(osm, ov + chain)
    rare = run(osm, ov + chain, weigh_identifiers_by_rarity = True)
    shared, unique = ("Alpha", "Alpha West"), ("Beta", "Beta West")
    assert plain[shared] == plain[unique]
    assert rare[unique] == plain[unique]
    assert rare[shared][0] < plain[shared][0]


def test_disagreeing_identifiers_keep_their_full_weight():
    osm = [(at(0, 0), "Fuel Stop", "Gas", "exxon.com")]
    ov = [(at(0, 0), "Fuel Stop", "Gas", "gulf.com")] + [
        (at(5_000 + 300 * i, 0), f"G{i}", "Gas", "gulf.com") for i in range(20)]
    assert run(osm, ov) == run(osm, ov, weigh_identifiers_by_rarity = True)


# --- #57 outline ------------------------------------------------------------

BIG = {"outline_labels": ("Supermarket", "Department Store")}
STORE = (rect(-120, -80, 120, 80), "Walmart Supercenter", "Supermarket")


def test_big_store_is_measured_to_its_outline():
    ov = [(at(130, 0), "Walmart Supercenter", "Department Store")]
    assert run([STORE], ov) == {}
    got = run([STORE], ov, **BIG)
    assert got[("Walmart Supercenter",) * 2][1] == pytest.approx(10, abs = 0.5)


def test_counters_in_the_store_stay_separate():
    ov = [(at(110, 0), "Walmart Pharmacy", "Pharmacy"),
          (at(110, 5), "Walmart Vision Center", "Supermarket"),
          (at(110, 9), "Walmart Supercenter", "Pharmacy")]
    assert run([STORE], ov, **BIG) == run([STORE], ov) == {}


def test_wider_search_does_not_add_other_places():
    """A second OSM place keeps its own radius and centroid distance."""
    osm = [STORE, (at(0, 300), "Deli", "Supermarket")]
    ov = [(at(0, 420), "Deli", "Supermarket"),
          (at(0, 190), "Walmart Supercenter", "Supermarket")]
    assert run(osm, ov, **BIG) == {}


# --- #56 site parts ---------------------------------------------------------

CAMPUS = (rect(-150, -150, 150, 150), "Mercy Hospital", "Hospital")


@pytest.mark.parametrize("name, label, spot, kept", [
    ("Mercy Hospital Kidney Institute of Ohio", "Clinic", (20, 0), False),
    ("Mercy Hospital", "Clinic", (20, 0), True),                 # same name
    ("Mercy Hospital Kidney Institute of Ohio", "Hospital", (20, 0), True),  # type
    ("Mercy Hospital Kidney Institute of Ohio", "Clinic", (155, 0), True),   # outside
])
def test_site_does_not_match_a_differently_named_part(name, label, spot, kept):
    ov = [(at(*spot), name, label)]
    before = run([CAMPUS], ov, radius = 200.0)
    after = run([CAMPUS], ov, radius = 200.0, refuse_site_parts = True)
    assert len(before) == 1
    assert after == (before if kept else {})


def test_site_rule_frees_the_site_for_its_own_record():
    ov = [(at(0, 0), "Mercy Hospital Kidney Institute of Ohio", "Clinic"),
          (at(180, 0), "Mercy Hospital", "Hospital")]
    got = run([CAMPUS], ov, radius = 200.0, refuse_site_parts = True)
    assert set(got) == {("Mercy Hospital", "Mercy Hospital")}


# --- resuming ---------------------------------------------------------------


def test_resume_refuses_chunks_made_with_other_settings(tmp_path):
    m._check_checkpoint_settings(tmp_path, {"options": "a", "w": (0.2, 0.4)})
    (tmp_path / "chunk_0000.parquet").touch()
    m._check_checkpoint_settings(tmp_path, {"options": "a", "w": (0.2, 0.4)})
    with pytest.raises(ValueError, match = "other settings"):
        m._check_checkpoint_settings(tmp_path, {"options": "b", "w": (0.2, 0.4)})
    (tmp_path / "settings.json").unlink()  # chunks from before the settings file
    with pytest.raises(ValueError, match = "not recorded"):
        m._check_checkpoint_settings(tmp_path, {"options": "a", "w": (0.2, 0.4)})
