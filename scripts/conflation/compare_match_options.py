#!/usr/bin/env python
"""
Compare the optional matching rules with today's rules on a few metro areas.

Runs the matcher on the same input once per rule set and lists the pairs each rule
adds and removes. Use it before turning on a switch under
``conflation.match_options`` in config.yaml, and to draw the sample whose precision
decides whether the switch stays on (docs/match-scoring.md).

Steps: cut the areas out of the rated OSM snapshot and the Overture snapshot (kept in
the output folder, so a second run starts at once), label both, remove Overture's own
duplicates, then match with each rule set.

Outputs, in ``--out-dir``:
    summary.csv        matches, added and removed pairs per rule set
    changed_pairs.csv  every changed pair with names, labels, distance and scores
    area_*             the cut-out inputs, reused by the next run

Usage:
    python scripts/conflation/compare_match_options.py --out-dir <dir> \
        [--osm <rated snapshot>] [--overture <snapshot>] [--rules site outline ...]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from config_versioned import Config

from openpois.conflation import match as m
from openpois.conflation import taxonomy as tx
from openpois.conflation.dedup_overture import mark_no_conflate
from openpois.conflation.outlines import build_osm_outlines

# (xmin, ymin, xmax, ymax). Dense and sparse, old and new street plans.
AREAS = {
    "Seattle": (-122.45, 47.45, -122.10, 47.75),
    "Phoenix": (-112.15, 33.30, -111.75, 33.65),
    "Nashville": (-86.95, 35.95, -86.55, 36.30),
    "Boston": (-71.25, 42.25, -70.98, 42.45),
    "Central Iowa": (-94.20, 41.20, -92.80, 42.20),
}
OVERTURE_COLS = [
    "overture_id", "taxonomy_l0", "taxonomy_l1", "taxonomy_l2", "taxonomy_l3",
    "overture_name", "brand_name", "brand_wikidata", "confidence",
    "overture_websites", "overture_phones", "geometry",
]


def cut_areas(source: Path, columns: list[str], target: Path) -> gpd.GeoDataFrame:
    """The rows of ``source`` whose centroid lies in one of the areas."""
    if not target.exists():
        have = set(pq.read_schema(source).names)
        cols = ", ".join(f'"{c}"' for c in columns if c in have and c != "geometry")
        inside = " OR ".join(
            f"(x BETWEEN {a} AND {c} AND y BETWEEN {b} AND {d})"
            for a, b, c, d in AREAS.values()
        )
        con = duckdb.connect()
        con.execute("LOAD spatial; SET memory_limit = '4GB'; SET threads = 6;")
        con.execute(f"""
            COPY (SELECT * EXCLUDE (x, y) FROM (
                SELECT {cols}, geometry,
                       (ST_XMin(geometry) + ST_XMax(geometry)) / 2 AS x,
                       (ST_YMin(geometry) + ST_YMax(geometry)) / 2 AS y
                FROM read_parquet('{source}')) WHERE {inside})
            TO '{target}' (FORMAT parquet)
        """)
        con.close()
    return gpd.read_parquet(target)


def first_item(values) -> np.ndarray:
    """First entry of each list cell, None when there is none."""
    return np.array(
        [v[0] if v is not None and np.ndim(v) and len(v) else None for v in values],
        dtype = object,
    )


def prepare(config, osm: gpd.GeoDataFrame, ov: gpd.GeoDataFrame,
            kept_file: Path) -> tuple:
    """Everything the matcher needs, as ``conflate.py`` builds it. Which Overture
    rows survive deduplication is kept in ``kept_file``."""
    radii = tx.load_match_radii()
    filter_keys = config.get("download", "osm", "filter_keys")
    default_radius = config.get("conflation", "default_radius_m")
    ov_labels, _ = tx.assign_overture_shared_label(
        ov, tx.load_overture_crosswalk(), radii, default_radius_m = default_radius)
    ov_bits = tx.compute_overture_l0_bits(ov["taxonomy_l0"].fillna("").to_numpy())
    if kept_file.exists():
        drop = ~np.load(kept_file)
    else:
        dedup = config.get("conflation", "overture_internal_dedup")
        drop, *_ = mark_no_conflate(
            ov, ov_labels, ov_bits, min_match_score = dedup["min_match_score"],
            max_radius_m = dedup["max_radius_m"],
            chunk_target_pois = dedup["chunk_target_pois"],
        )
        np.save(kept_file, ~drop)
    ov = ov[~drop].reset_index(drop = True)
    ov_labels, ov_bits = ov_labels[~drop], ov_bits[~drop]
    osm_labels, osm_radii = tx.assign_osm_shared_label(
        osm, tx.load_osm_crosswalk(), radii, filter_keys,
        default_radius_m = default_radius)

    def ids(values, kind):
        return m.normalize_identifier_array(np.asarray(values, dtype = object), kind)

    index, matrix = tx.build_affinity_matrix(tx.load_type_affinity())
    with_id = config.get("conflation", "weights_with_identifier")
    kwargs = dict(
        osm_geom = osm.geometry.values, overture_geom = ov.geometry.values,
        osm_radii_m = osm_radii,
        osm_shared_labels = osm_labels, overture_shared_labels = ov_labels,
        osm_l0_bits = tx.compute_osm_l0_bits(osm, tx.load_top_level_matches()),
        overture_l0_bits = ov_bits,
        osm_names = osm["name"].to_numpy(), osm_brands = osm["brand"].to_numpy(),
        overture_names = ov["overture_name"].to_numpy(),
        overture_brands = ov["brand_name"].to_numpy(),
        affinity_index = index, affinity_matrix = matrix,
        osm_websites = ids(osm["website"], "website"),
        osm_phones = ids(osm["phone"], "phone"),
        osm_wikidata = ids(osm["brand:wikidata"], "wikidata"),
        overture_websites = ids(first_item(ov["overture_websites"]), "website"),
        overture_phones = ids(first_item(ov["overture_phones"]), "phone"),
        overture_wikidata = ids(ov["brand_wikidata"], "wikidata"),
        id_weights = tuple(
            with_id[k] for k in ("distance", "name", "type", "identifier")),
        no_id_weights = tuple(
            config.get("conflation", f"{k}_weight")
            for k in ("distance", "name", "type", "identifier")),
        **{f"{k}_weight": config.get("conflation", f"{k}_weight")
           for k in ("distance", "name", "type", "identifier")},
        min_match_score = config.get("conflation", "min_match_score"),
        max_radius_m = config.get("conflation", "max_radius_m"),
        chunk_target_pois = config.get("conflation", "chunk_target_pois"),
        same_domain_websites_comparable = config.get(
            "conflation", "same_domain_websites_comparable"),
        osm_order = m.source_id_order(
            osm["osm_type"].astype(str) + "/" + osm["osm_id"].astype(str)),
        overture_order = m.source_id_order(ov["overture_id"]),
    )
    return osm, ov, kwargs


def rule_sets(config) -> dict[str, dict]:
    """Each switch alone with its configured settings, then all of them."""
    block = dict(config.get("conflation", "match_options", fail_if_none = False) or {})
    labels = list(block.get("outline_labels") or [])
    labels = labels or list(
        config.get("conflation", "big_box", "labels", fail_if_none = False) or [])
    off = {**block, "redistribute_missing_name": False,
           "weigh_identifiers_by_rarity": False, "outline_labels": [],
           "refuse_site_parts": False}
    on = {
        "unnamed": {"redistribute_missing_name": True},
        "rarity": {"weigh_identifiers_by_rarity": True},
        "outline": {"outline_labels": labels},
        "site": {"refuse_site_parts": True},
    }
    everything = {k: v for one in on.values() for k, v in one.items()}
    return {"off": off, **{k: {**off, **v} for k, v in on.items()},
            "all": {**off, **everything}}


def run(kwargs: dict, options: dict, max_phone_holders, outlines) -> pd.DataFrame:
    """Match once and return the pairs."""
    kwargs = dict(kwargs)
    chosen = m.MatchOptions.from_config(options)
    for side in ("osm_phones", "overture_phones"):
        kwargs[side] = m.mask_widely_shared(kwargs[side], max_phone_holders)
    pairs, _ = m.find_and_score_matches_chunked(
        **kwargs, options = chosen, outlines = outlines)
    return pairs


def describe(pairs: pd.DataFrame, osm, ov, kwargs) -> pd.DataFrame:
    """Readable columns for a set of pairs."""
    o, v = pairs["osm_idx"].to_numpy(), pairs["overture_idx"].to_numpy()
    spots = ov.geometry.iloc[v]
    return pd.DataFrame({
        "osm": (osm["osm_type"].astype(str) + "/" + osm["osm_id"].astype(str))
        .to_numpy()[o],
        "overture_id": ov["overture_id"].to_numpy()[v],
        "osm_name": osm["name"].to_numpy()[o],
        "overture_name": ov["overture_name"].to_numpy()[v],
        "osm_label": kwargs["osm_shared_labels"][o],
        "overture_label": kwargs["overture_shared_labels"][v],
        "distance_m": pairs["distance_m"].round(1).to_numpy(),
        **{c: pairs[c].round(3).to_numpy() for c in (
            "name_score", "type_score", "identifier_score", "composite_score")},
        "osm_website": kwargs["osm_websites"][o],
        "overture_website": kwargs["overture_websites"][v],
        "osm_phone": kwargs["osm_phones"][o],
        "overture_phone": kwargs["overture_phones"][v],
        "lon": spots.x.round(5).to_numpy(), "lat": spots.y.round(5).to_numpy(),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required = True, type = Path)
    parser.add_argument("--osm", type = Path, default = None)
    parser.add_argument("--overture", type = Path, default = None)
    parser.add_argument("--rules", nargs = "*", default = None)
    args = parser.parse_args()
    config = Config("~/repos/openpois/config.yaml")
    out = args.out_dir.expanduser()
    out.mkdir(parents = True, exist_ok = True)
    osm_path = args.osm or config.get_file_path("snapshot_osm", "rated_snapshot")
    ov_path = args.overture or config.get_file_path("snapshot_overture", "snapshot")
    osm_cols = [
        "osm_id", "osm_type", "name", "brand", "brand:wikidata", "website", "phone",
        *config.get("download", "osm", "filter_keys"), "geometry",
    ]
    start = time.time()
    osm = cut_areas(Path(osm_path).expanduser(), osm_cols, out / "area_osm.parquet")
    ov = cut_areas(
        Path(ov_path).expanduser(), OVERTURE_COLS, out / "area_overture.parquet")
    print(f"{len(osm):,} OSM and {len(ov):,} Overture places "
          f"({time.time() - start:.0f} s)")
    osm, ov, kwargs = prepare(config, osm, ov, out / "area_overture_kept.npy")
    outlines = build_osm_outlines(osm.geometry.values)
    print(f"{len(ov):,} Overture places after deduplication; {len(outlines):,} "
          f"large outlines ({time.time() - start:.0f} s)")

    holders = config.get("conflation", "identifier_max_phone_holders",
                         fail_if_none = False)
    rules = rule_sets(config)
    chosen = args.rules or [r for r in rules if r != "off"]
    key = ["osm_idx", "overture_idx"]
    base = run(kwargs, rules["off"], holders, outlines)
    summary = [{"rule": "off", "matches": len(base), "added": 0, "removed": 0}]
    changed = []
    for rule in chosen:
        pairs = run(kwargs, rules[rule], holders, outlines)
        merged = pairs[key].merge(base[key], how = "outer", indicator = True)
        for side, source, label in (
            ("left_only", pairs, "added"), ("right_only", base, "removed"),
        ):
            hit = merged.loc[merged["_merge"] == side, key]
            frame = describe(source.merge(hit, on = key), osm, ov, kwargs)
            frame.insert(0, "change", label)
            frame.insert(0, "rule", rule)
            changed.append(frame)
        summary.append({
            "rule": rule, "matches": len(pairs),
            "added": len(changed[-2]), "removed": len(changed[-1]),
        })
    table = pd.DataFrame(summary)
    table.to_csv(out / "summary.csv", index = False)
    pd.concat(changed).to_csv(out / "changed_pairs.csv", index = False)
    print("\n" + table.to_string(index = False))
    print(f"\nWrote {out}/summary.csv and changed_pairs.csv "
          f"({time.time() - start:.0f} s)")


if __name__ == "__main__":
    main()
