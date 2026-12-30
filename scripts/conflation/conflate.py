#!/usr/bin/env python
"""
Conflate rated OSM POIs with Overture Maps POIs into a unified dataset.

Reads both snapshots, assigns each POI a shared taxonomy label via CSV
crosswalk files, finds spatial candidates within per-category radii using a
BallTree, scores candidate pairs on distance, name similarity, type agreement,
and shared identifiers, performs greedy one-to-one matching, and merges all
POIs (matched and unmatched) into a single GeoParquet output.

Config keys used (config.yaml):
    snapshot_osm.rated_snapshot            — rated OSM GeoParquet input path
    snapshot_overture.snapshot             — Overture GeoParquet input path
    conflation.conflated                   — output GeoParquet path
    download.osm.filter_keys               — tag keys used for taxonomy assignment
    conflation.overture_confidence_weight  — weight on Overture confidence in scoring
    conflation.min_match_score             — minimum composite score to accept a match
    conflation.max_radius_m                — maximum candidate search radius in meters
    conflation.default_radius_m            — fallback radius for unclassified POIs
    conflation.distance_weight             — scoring weight for spatial distance
    conflation.name_weight                 — scoring weight for name similarity
    conflation.type_weight                 — scoring weight for taxonomy agreement
    conflation.identifier_weight           — scoring weight for shared identifiers
    conflation.chunk_size                  — BallTree chunk size for memory management
    conflation.test_bbox                   — small bbox used with --test flag

Usage:
    python scripts/conflation/conflate.py           # full CONUS run
    python scripts/conflation/conflate.py --test    # Seattle test bbox

Output file:
    conflated.parquet — GeoParquet with all OSM + Overture POIs, columns:
        shared_label, source (matched/osm/overture), match_score,
        osm_id, overture_id, name, conf_mean/lower/upper, geometry, ...
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
from config_versioned import Config
from shapely.geometry import box

from openpois.conflation.chunking import extract_centroids_lonlat
from openpois.conflation.dedup_osm_brand import dedup_osm_brand
from openpois.conflation.dedup_overture import mark_no_conflate
from openpois.conflation.match import (
    MatchOptions,
    compute_match_scores,
    mask_widely_shared,
    normalize_identifier_array,
    find_and_score_matches_chunked,
    find_spatial_candidates,
    select_best_matches,
    source_id_order,
)
from openpois.conflation.merge import (
    build_merge_parts,
    build_merge_parts_chunked,
    save_conflated_from_parts,
)
from openpois.conflation.outlines import build_osm_outlines
from openpois.conflation.spill import spill_rows
from openpois.conflation.taxonomy import (
    EXCLUDE_LABEL,
    build_affinity_matrix,
    assign_osm_shared_label,
    assign_overture_shared_label,
    compute_osm_l0_bits,
    compute_overture_l0_bits,
    load_match_radii,
    load_osm_crosswalk,
    load_type_affinity,
    load_overture_crosswalk,
    load_top_level_matches,
)
from openpois.io.overture import check_overture_confidence

CHECKPOINT_SUBDIR = "chunk_matches"
DEDUP_CHECKPOINT_SUBDIR = "chunk_selfdedup"
DEDUP_DROPPED_FILE = "overture_dedup_dropped.parquet"
DEDUP_POST_FILTER_FILE = "overture_post_dedup.parquet"
OSM_DEDUP_DROPPED_FILE = "osm_brand_dedup_dropped.parquet"


# -----------------------------------------------------------------
# Memory instrumentation
# -----------------------------------------------------------------

_RSS_T0 = time.time()


def _read_proc_status() -> dict[str, int]:
    """Return VmRSS and VmHWM in bytes from /proc/self/status (Linux)."""
    out: dict[str, int] = {}
    try:
        with open("/proc/self/status", "r") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, val, unit = line.split()
                    out[key.rstrip(":")] = int(val) * 1024
    except FileNotFoundError:
        pass
    return out


def log_rss(label: str) -> None:
    """Print current RSS and peak RSS at a phase boundary.

    Forces a gc.collect() first so the report reflects retained
    memory, not pending garbage. Cheap to call (~few ms).
    """
    gc.collect()
    info = _read_proc_status()
    rss = info.get("VmRSS", 0) / 2**30
    hwm = info.get("VmHWM", 0) / 2**30
    elapsed = time.time() - _RSS_T0
    print(
        f"  [RSS {rss:5.2f} GB | peak {hwm:5.2f} GB | "
        f"+{elapsed:6.0f}s] {label}",
        flush = True,
    )


# -----------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------

config = Config("~/repos/openpois/config.yaml")

OSM_PATH = config.get_file_path("snapshot_osm", "rated_snapshot")
OVERTURE_PATH = config.get_file_path("snapshot_overture", "snapshot")
OUTPUT_PATH = config.get_file_path("conflation", "conflated")

FILTER_KEYS = config.get("download", "osm", "filter_keys")

OVERTURE_CONF_WEIGHT = config.get(
    "conflation", "overture_confidence_weight"
)
MIN_MATCH_SCORE = config.get("conflation", "min_match_score")
MAX_RADIUS_M = config.get("conflation", "max_radius_m")
DEFAULT_RADIUS_M = config.get("conflation", "default_radius_m")
DISTANCE_WEIGHT = config.get("conflation", "distance_weight")
NAME_WEIGHT = config.get("conflation", "name_weight")
TYPE_WEIGHT = config.get("conflation", "type_weight")
IDENTIFIER_WEIGHT = config.get("conflation", "identifier_weight")
# Identifier comparability (2026-12-17): two pages of one website are not
# evidence either way, nor is a phone held by many POIs. See match-scoring.md.
SAME_DOMAIN_WEBSITES_COMPARABLE = config.get(
    "conflation", "same_domain_websites_comparable", fail_if_none = False,
)
SAME_DOMAIN_WEBSITES_COMPARABLE = (
    True if SAME_DOMAIN_WEBSITES_COMPARABLE is None
    else bool(SAME_DOMAIN_WEBSITES_COMPARABLE)
)
MAX_PHONE_HOLDERS = config.get(
    "conflation", "identifier_max_phone_holders", fail_if_none = False,
)
# (distance, name, type, identifier) applied per candidate pair depending on
# whether both sides carry a comparable identifier. See config comments.
_ID_W = config.get("conflation", "weights_with_identifier")
WEIGHTS_WITH_ID = (
    float(_ID_W["distance"]), float(_ID_W["name"]),
    float(_ID_W["type"]), float(_ID_W["identifier"]),
)
WEIGHTS_NO_ID = (
    float(DISTANCE_WEIGHT), float(NAME_WEIGHT),
    float(TYPE_WEIGHT), float(IDENTIFIER_WEIGHT),
)
# Optional matching rules, all off unless config.yaml turns them on.
MATCH_OPTIONS = MatchOptions.from_config(
    config.get("conflation", "match_options", fail_if_none = False)
)
CHUNK_SIZE = config.get("conflation", "chunk_size")
CHUNK_TARGET_POIS = config.get(
    "conflation", "chunk_target_pois",
)
TEST_BBOX = config.get("conflation", "test_bbox")

DEDUP_CFG = config.get(
    "conflation", "overture_internal_dedup",
)
DEDUP_ENABLED = bool(DEDUP_CFG.get("enabled", True))
DEDUP_MIN_SCORE = float(DEDUP_CFG.get("min_match_score", 0.75))
DEDUP_MAX_RADIUS_M = float(DEDUP_CFG.get("max_radius_m", 100))
DEDUP_CHUNK_TARGET = int(
    DEDUP_CFG.get("chunk_target_pois", CHUNK_TARGET_POIS)
)
DEDUP_DUCKDB_MEM = str(
    DEDUP_CFG.get("duckdb_memory_limit", "4GB")
)

# Favour the record the last release published (#62). The count of switched
# records needs the prior release's file and is reported either way.
DEDUP_KEEP = DEDUP_CFG.get("keep_published_record") or {}
DEDUP_INCUMBENT_MARGIN = (
    float(DEDUP_KEEP.get("margin", 0.05)) if DEDUP_KEEP.get("enabled") else 0.0
)
PRIOR_CONFLATED_PATH = (
    config.get_dir_path("id_registry")
    / config.get("directories", "conflation", "files", "conflated")
)

OSM_DEDUP_CFG = config.get(
    "conflation", "osm_brand_dedup", fail_if_none = False,
) or {}
OSM_DEDUP_ENABLED = bool(OSM_DEDUP_CFG.get("enabled", True))
OSM_DEDUP_RADIUS_M = float(OSM_DEDUP_CFG.get("radius_m", 50))
OSM_DEDUP_MIN_NAME = float(OSM_DEDUP_CFG.get("min_name_score", 90))
OSM_DEDUP_LABELS = OSM_DEDUP_CFG.get("labels") or None

# Columns needed for matching (memory optimization). Every key in
# ``FILTER_KEYS`` must be loaded: ``assign_osm_shared_label`` skips tag
# columns that are absent, so omitting one silently strips the label
# from every POI whose primary tag lives under that key.
OSM_MATCH_COLS = [
    "osm_id", "osm_type", "name", "brand", "brand:wikidata",
    "website", "phone", *FILTER_KEYS,
    "conf_mean", "conf_lower", "conf_upper", "geometry",
]
OVERTURE_MATCH_COLS = [
    "overture_id", "taxonomy_l0", "taxonomy_l1", "taxonomy_l2", "taxonomy_l3",
    "overture_name", "brand_name", "confidence", "geometry",
    # Identifier evidence for the match score. ``overture_websites`` and
    # ``overture_phones`` are LIST columns, collapsed to their first element
    # immediately (see below) so the matching phase carries scalar string
    # arrays, not list columns over ~12M rows.
    "overture_websites", "overture_phones",
]
# Present only in snapshots built on/after 2026-07-26, when
# ``brand.wikidata`` was added to the Overture extraction. Appended only if
# the file actually has it, so older snapshots still load (identifier
# comparability then falls back to websites alone).
if "brand_wikidata" in pq.read_schema(OVERTURE_PATH).names:
    OVERTURE_MATCH_COLS.append("brand_wikidata")
# Columns needed downstream by ``build_merge_parts*``. Always
# reloaded from disk after matching completes so the matching phase
# can run without the full source GeoDataFrames resident.
OSM_MERGE_COLS = [
    "osm_id", "osm_type", "name", "brand",
    "conf_mean", "conf_lower", "conf_upper", "geometry",
    # Address subfields
    "addr:housenumber", "addr:street", "addr:unit",
    "addr:city", "addr:state", "addr:postcode", "addr:country",
    # Contact + hours + access
    "phone", "website", "opening_hours", "access",
]
# ``airside`` (post-security airport POIs) entered the OSM extract on
# 2026-11-23. Snapshots built before then lack it; the merge writes NULL for
# them (``_col_or_null``), so the column is loaded only when present.
if "airside" in pq.read_schema(OSM_PATH).names:
    OSM_MERGE_COLS.append("airside")
OVERTURE_MERGE_COLS = [
    "overture_id", "overture_name", "brand_name",
    "confidence", "geometry",
    # Address subfields (no housenumber / unit on the Overture side)
    "overture_addr_street", "overture_addr_city",
    "overture_addr_state", "overture_addr_postcode",
    "overture_addr_country",
    # Contact arrays + alternates
    "overture_websites", "overture_phones", "overture_socials",
    "overture_categories_alternate",
]
# Column set for the post-dedup Overture spill: the union of the
# match and merge schemas. The spill backs BOTH the resume path
# (match columns, incl. taxonomy_l*) and the merge-phase reload
# (contact + address columns), so it must carry the full union.
# Writing it from the narrow in-memory match frame is the bug that
# silently nulled every Overture contact/address field in the
# conflated output.
OVERTURE_SPILL_COLS = OVERTURE_MATCH_COLS + [
    c for c in OVERTURE_MERGE_COLS if c not in OVERTURE_MATCH_COLS
]


# -----------------------------------------------------------------
# Main
# -----------------------------------------------------------------


def _write_dedup_audit(
    overture_gdf,
    no_conflate: np.ndarray,
    components: np.ndarray,
    audit_path: Path,
) -> None:
    """Write one row per dropped Overture POI with its cluster winner.

    Columns: overture_id, cluster_id, winner_overture_id,
    confidence, geometry. Small file (~1 row per dropped POI); lets
    us spot-check dedup decisions in a GIS or with DuckDB.
    """
    losers_idx = np.where(no_conflate)[0]
    if len(losers_idx) == 0:
        return

    n_comps = int(components.max()) + 1
    winner_of = np.full(n_comps, -1, dtype = np.int64)
    not_loser_idx = np.where(~no_conflate)[0]
    winner_of[components[not_loser_idx]] = not_loser_idx
    winner_idx = winner_of[components[losers_idx]]

    ids = overture_gdf["overture_id"].to_numpy()
    confidence = (
        overture_gdf["confidence"].to_numpy()
        if "confidence" in overture_gdf.columns
        else np.full(len(overture_gdf), None, dtype = object)
    )
    audit = gpd.GeoDataFrame(
        {
            "overture_id": ids[losers_idx],
            "cluster_id": components[losers_idx],
            "winner_overture_id": ids[winner_idx],
            "confidence": confidence[losers_idx],
            "geometry": overture_gdf.geometry.values[losers_idx],
        },
        crs = overture_gdf.crs,
    )
    audit_path.parent.mkdir(parents = True, exist_ok = True)
    audit.to_parquet(audit_path, compression = "zstd")


def _load_gdf(
    path, columns, test_bbox = None, label = "dataset",
    require_all = False, return_source_rows = False,
):
    """Load a GeoParquet, optionally filtering to a test bbox.

    Args:
        require_all: If True, raise when any requested column is
            missing from the file instead of silently loading the
            intersection. Used for merge-phase reloads, where a
            missing column would otherwise surface as silent nulls
            in the conflated output.
        return_source_rows: If True, also return the positional
            indices of the loaded rows within the on-disk file
            (identity unless ``test_bbox`` filters rows).
    """
    print(f"Loading {label} from {path} ...")
    # Read only needed columns
    avail_cols = pq.read_schema(path).names
    missing = [c for c in columns if c not in avail_cols]
    if missing and require_all:
        raise ValueError(
            f"{label} at {path} is missing required columns: "
            f"{missing}"
        )
    if missing:
        print(
            f"  WARNING: columns not in file, skipped: {missing}"
        )
    cols = [c for c in columns if c in avail_cols]
    gdf = gpd.read_parquet(path, columns = cols)
    print(f"  Loaded {len(gdf):,} rows ({len(cols)} columns)")

    source_rows = np.arange(len(gdf), dtype = np.int64)
    if test_bbox is not None:
        bbox_geom = box(
            test_bbox["xmin"], test_bbox["ymin"],
            test_bbox["xmax"], test_bbox["ymax"],
        )
        within = gdf.geometry.within(bbox_geom).to_numpy()
        source_rows = source_rows[within]
        gdf = gdf[within].reset_index(drop = True)
        print(
            f"  Filtered to test bbox: {len(gdf):,} rows"
        )

    if return_source_rows:
        return gdf, source_rows
    return gdf


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Conflate OSM and Overture Maps POIs."
    )
    parser.add_argument(
        "--test",
        action = "store_true",
        help = (
            "Filter both datasets to a small bbox "
            "(Seattle area) for testing."
        ),
    )
    parser.add_argument(
        "--no-chunk",
        action = "store_true",
        help = (
            "Disable spatial chunking and run matching over the "
            "full dataset in one pass. Uses more memory; kept as "
            "a debug/baseline option."
        ),
    )
    parser.add_argument(
        "--output-suffix",
        default = "",
        help = (
            "If set, inserts ``_<suffix>`` before .parquet in the "
            "output filename (e.g. --output-suffix=baseline writes "
            "conflated_baseline.parquet). Used by the change-detection "
            "A/B testing workflow."
        ),
    )
    args = parser.parse_args()

    # A --test run covers one small bbox. Without its own filename it
    # overwrites the production conflated.parquet with a few thousand rows,
    # which looks like a successful run until someone checks the row count.
    # The dedup spill is already test-separated for the same reason.
    suffixes = [s for s in (args.output_suffix, "test" if args.test else "")
                if s]
    if suffixes:
        OUTPUT_PATH = OUTPUT_PATH.with_name(
            f"{OUTPUT_PATH.stem}_{'_'.join(suffixes)}"
            f"{OUTPUT_PATH.suffix}"
        )
    t0 = time.time()

    test_bbox = TEST_BBOX if args.test else None

    log_rss("startup")

    # -- Load data -------------------------------------------------
    osm_gdf = _load_gdf(
        OSM_PATH, OSM_MATCH_COLS,
        test_bbox = test_bbox, label = "OSM rated",
    )
    log_rss("after OSM load")
    overture_gdf, overture_source_rows = _load_gdf(
        OVERTURE_PATH, OVERTURE_MATCH_COLS,
        test_bbox = test_bbox, label = "Overture",
        return_source_rows = True,
    )
    check_overture_confidence(overture_gdf["confidence"], label = "Overture")
    log_rss("after Overture load")

    # -- Taxonomy assignment ---------------------------------------
    # Overture taxonomy is assigned first so the internal-dedup pass
    # (below) can reuse shared_label + L0 bits for its type scoring.
    # OSM taxonomy follows after dedup has filtered Overture rows.
    print("\nAssigning Overture shared labels ...")
    overture_crosswalk = load_overture_crosswalk()
    match_radii = load_match_radii()
    top_level_matches = load_top_level_matches()

    overture_shared_labels, overture_radii = (
        assign_overture_shared_label(
            overture_gdf, overture_crosswalk, match_radii,
            default_radius_m = DEFAULT_RADIUS_M,
        )
    )
    ov_assigned = np.sum(overture_shared_labels != "")
    print(
        f"  Overture: {ov_assigned:,}/{len(overture_gdf):,}"
        f" assigned"
    )
    overture_l0_bits = compute_overture_l0_bits(
        overture_gdf["taxonomy_l0"].fillna("").to_numpy(),
    )
    del overture_crosswalk

    # Drop non-POI Overture categories (bridges, package lockers, …)
    # before dedup so they never enter matching or the output. The OSM
    # side handles its EXCLUDE rows inside ``assign_osm_shared_label``.
    excluded = overture_shared_labels == EXCLUDE_LABEL
    n_excluded = int(excluded.sum())
    if n_excluded:
        keep = ~excluded
        overture_gdf = overture_gdf.loc[keep].reset_index(drop = True)
        overture_shared_labels = overture_shared_labels[keep]
        overture_radii = overture_radii[keep]
        overture_l0_bits = overture_l0_bits[keep]
        overture_source_rows = overture_source_rows[keep]
        del keep
        gc.collect()
        print(
            f"  Dropped {n_excluded:,} EXCLUDE-labelled Overture rows "
            f"({len(overture_gdf):,} remain)"
        )
    del excluded
    log_rss("after Overture taxonomy assignment")

    # -- Overture internal deduplication ---------------------------
    conflation_dir = Path(OUTPUT_PATH).parent
    dedup_summary: dict | None = None
    # Path used for the Overture reload at merge time. Overridden to
    # a post-dedup temp parquet when dedup runs so the reload's row
    # indices match the match-phase output.
    overture_merge_source_path = OVERTURE_PATH
    overture_merge_needs_test_bbox = True
    # Keep test-bbox spills separate from full-run spills so a --test
    # run can never seed the full run's resume path (or vice versa)
    # with a mismatched row set.
    dedup_spill_name = (
        "overture_post_dedup_test.parquet" if args.test
        else DEDUP_POST_FILTER_FILE
    )
    post_dedup_resume_path = conflation_dir / dedup_spill_name
    # The audit feeds assign_stable_ids.py (Overture loser -> winner), so a --test run
    # must not overwrite the full run's.
    dedup_audit_path = conflation_dir / (
        "overture_dedup_dropped_test.parquet" if args.test else DEDUP_DROPPED_FILE
    )
    if DEDUP_ENABLED and post_dedup_resume_path.exists():
        print(
            f"\nReusing post-dedup Overture from "
            f"{post_dedup_resume_path} (skipping dedup pass)."
        )
        # Fail fast on a spill written by an older run that lacked
        # the merge columns — reusing one would null every Overture
        # contact/address field at merge time.
        spill_cols = pq.read_schema(post_dedup_resume_path).names
        stale = [
            c for c in OVERTURE_SPILL_COLS if c not in spill_cols
        ]
        if stale:
            raise ValueError(
                f"Post-dedup spill {post_dedup_resume_path} is "
                f"missing columns {stale} — it was written by an "
                f"older run. Delete it and re-run to regenerate."
            )
        # The spill records which duplicate won, so it only fits the same setting.
        stats_path = conflation_dir / "overture_dedup_stats.json"
        if stats_path.exists() and not args.test:
            used = json.loads(stats_path.read_text()).get("incumbent_margin")
            if used != DEDUP_INCUMBENT_MARGIN:
                raise ValueError(
                    f"{post_dedup_resume_path} was made with keep_published_record "
                    f"margin {used}, the config now gives {DEDUP_INCUMBENT_MARGIN}. "
                    "Delete it and re-run the dedup."
                )
        # The spill is what the dedup kept, so the audit must hold the rest.
        n_kept = pq.ParquetFile(post_dedup_resume_path).metadata.num_rows
        n_dropped = len(overture_gdf) - n_kept
        n_audit = (
            pq.ParquetFile(dedup_audit_path).metadata.num_rows
            if dedup_audit_path.exists() else 0
        )
        if n_audit != n_dropped:
            raise ValueError(
                f"{dedup_audit_path} has {n_audit:,} rows but the spill implies "
                f"{n_dropped:,} dropped. Delete {post_dedup_resume_path} and "
                f"re-run the dedup so the two agree."
            )
        del overture_source_rows
        overture_gdf = _load_gdf(
            post_dedup_resume_path, OVERTURE_MATCH_COLS,
            label = "Overture (post-dedup spill)",
            require_all = True,
        )
        overture_shared_labels, overture_radii = (
            assign_overture_shared_label(
                overture_gdf, load_overture_crosswalk(), match_radii,
                default_radius_m = DEFAULT_RADIUS_M,
            )
        )
        overture_l0_bits = compute_overture_l0_bits(
            overture_gdf["taxonomy_l0"].fillna("").to_numpy(),
        )
        overture_merge_source_path = post_dedup_resume_path
        overture_merge_needs_test_bbox = False
        log_rss("after Overture post-dedup reload")
    elif DEDUP_ENABLED:
        dedup_checkpoint_dir = conflation_dir / (
            f"{DEDUP_CHECKPOINT_SUBDIR}_test" if args.test
            else DEDUP_CHECKPOINT_SUBDIR
        )
        (
            no_conflate,
            dedup_components,
            dedup_pairs,
            dedup_summary,
        ) = mark_no_conflate(
            overture_gdf,
            overture_shared_labels,
            overture_l0_bits,
            min_match_score = DEDUP_MIN_SCORE,
            max_radius_m = DEDUP_MAX_RADIUS_M,
            chunk_target_pois = DEDUP_CHUNK_TARGET,
            chunk_size = CHUNK_SIZE,
            checkpoint_dir = dedup_checkpoint_dir,
            duckdb_memory_limit = DEDUP_DUCKDB_MEM,
            prior_conflated = PRIOR_CONFLATED_PATH,
            incumbent_margin = DEDUP_INCUMBENT_MARGIN,
        )
        if dedup_summary.get("n_switched") is None:
            print(
                f"  No prior release at {PRIOR_CONFLATED_PATH}: switched records "
                "not counted, and none favoured."
            )
        if not args.test:
            (conflation_dir / "overture_dedup_stats.json").write_text(
                json.dumps(dedup_summary, indent = 2)
            )
        log_rss(
            f"after Overture dedup "
            f"({dedup_summary['n_dropped']:,} marked)"
        )

        if no_conflate.any():
            _write_dedup_audit(
                overture_gdf, no_conflate,
                dedup_components, dedup_audit_path,
            )
            print(
                f"  Wrote {dedup_summary['n_dropped']:,} dropped "
                f"rows to {dedup_audit_path}"
            )

        # Filter overture rows + parallel arrays. A boolean-mask
        # copy allocates a fresh frame; ``del`` + ``gc.collect`` on
        # the old one releases the dropped-rows' memory before the
        # OSM taxonomy + matching phase begins.
        keep_mask = ~no_conflate
        n_before = len(overture_gdf)
        overture_gdf = (
            overture_gdf.loc[keep_mask].reset_index(drop = True)
        )
        overture_shared_labels = overture_shared_labels[keep_mask]
        overture_radii = overture_radii[keep_mask]
        overture_l0_bits = overture_l0_bits[keep_mask]
        kept_source_rows = overture_source_rows[keep_mask]
        del (
            no_conflate, dedup_components,
            dedup_pairs, keep_mask, overture_source_rows,
        )
        gc.collect()
        if dedup_checkpoint_dir.exists():
            shutil.rmtree(dedup_checkpoint_dir)
        print(
            f"  Overture rows after dedup: {len(overture_gdf):,} "
            f"(dropped {n_before - len(overture_gdf):,})"
        )

        # Spill post-dedup Overture to disk so the later merge-phase
        # reload sees rows whose indices match the match-phase output
        # (the pre-dedup snapshot on disk would misalign against
        # ``matches.overture_idx``). The kept rows are streamed
        # straight from the source snapshot with the full match+merge
        # column union — the in-memory frame only holds the narrow
        # match schema, and spilling it would (and previously did)
        # null every Overture contact/address column downstream.
        overture_merge_source_path = post_dedup_resume_path
        overture_merge_source_path.parent.mkdir(
            parents = True, exist_ok = True,
        )
        # ``spill_rows`` emits rows in ascending source order; the
        # in-memory frame must share that order or ``overture_idx``
        # would scramble at merge time. Load + boolean filters
        # preserve it — guard against a future upstream reorder.
        if not np.all(np.diff(kept_source_rows) > 0):
            raise RuntimeError(
                "kept_source_rows is not strictly increasing — "
                "overture_gdf was reordered before the spill."
            )
        n_spilled = spill_rows(
            OVERTURE_PATH,
            overture_merge_source_path,
            kept_source_rows,
            OVERTURE_SPILL_COLS,
        )
        if n_spilled != len(overture_gdf):
            raise RuntimeError(
                f"Post-dedup spill wrote {n_spilled:,} rows but "
                f"{len(overture_gdf):,} survived dedup in memory — "
                f"row indices would misalign at merge time."
            )
        del kept_source_rows
        overture_merge_needs_test_bbox = False
        log_rss("after Overture dedup filter")
    else:
        print("\nOverture internal deduplication disabled.")
        del overture_source_rows

    # -- OSM taxonomy assignment -----------------------------------
    print("\nAssigning OSM shared labels ...")
    osm_crosswalk = load_osm_crosswalk()
    osm_shared_labels, osm_radii = assign_osm_shared_label(
        osm_gdf, osm_crosswalk, match_radii, FILTER_KEYS,
        default_radius_m = DEFAULT_RADIUS_M,
    )
    osm_assigned = np.sum(osm_shared_labels != "")
    print(
        f"  OSM: {osm_assigned:,}/{len(osm_gdf):,} assigned"
    )
    osm_l0_bits = compute_osm_l0_bits(
        osm_gdf, top_level_matches,
    )

    # Derived (OSM label, Overture label) similarity replacing the old
    # exact/broad-L0/none tiers in the type score. See
    # docs/type-affinity-metric.md; rebuild with
    # scripts/conflation/build_type_affinity.py.
    affinity_df = load_type_affinity()
    affinity_index, affinity_matrix = build_affinity_matrix(affinity_df)
    if affinity_index:
        print(
            f"  Type affinity: {len(affinity_df):,} label pairs over "
            f"{len(affinity_index)} labels"
        )
    else:
        print("  Type affinity table absent - using legacy exact/L0 tiers")

    # -- Identifier arrays (before the tag-column drop) -------------
    # Normalized once here; compute_identifier_scores just compares them.
    osm_websites = normalize_identifier_array(
        osm_gdf["website"].to_numpy(), "website",
    ) if "website" in osm_gdf.columns else None
    osm_phones = normalize_identifier_array(
        osm_gdf["phone"].to_numpy(), "phone",
    ) if "phone" in osm_gdf.columns else None
    osm_wikidata = normalize_identifier_array(
        osm_gdf["brand:wikidata"].to_numpy(), "wikidata",
    ) if "brand:wikidata" in osm_gdf.columns else None

    def _first(seq):
        """First element of an Overture list column, or None."""
        if seq is None:
            return None
        try:
            return seq[0] if len(seq) else None
        except TypeError:
            return seq

    overture_websites = normalize_identifier_array(
        np.array(
            [_first(v) for v in overture_gdf["overture_websites"]],
            dtype = object,
        ), "website",
    ) if "overture_websites" in overture_gdf.columns else None
    overture_phones = normalize_identifier_array(
        np.array(
            [_first(v) for v in overture_gdf["overture_phones"]],
            dtype = object,
        ), "phone",
    ) if "overture_phones" in overture_gdf.columns else None
    overture_wikidata = normalize_identifier_array(
        overture_gdf["brand_wikidata"].to_numpy(), "wikidata",
    ) if "brand_wikidata" in overture_gdf.columns else None

    def _n_present(arr) -> int:
        return int((arr != "").sum()) if arr is not None else 0

    # A phone held by more than MAX_PHONE_HOLDERS POIs on one side is a chain
    # number, not a place: blank it so it is not compared at all.
    if MAX_PHONE_HOLDERS is not None:
        n_osm, n_ov = _n_present(osm_phones), _n_present(overture_phones)
        osm_phones = mask_widely_shared(osm_phones, int(MAX_PHONE_HOLDERS))
        overture_phones = mask_widely_shared(
            overture_phones, int(MAX_PHONE_HOLDERS),
        )
        print(
            f"  Phones held by > {MAX_PHONE_HOLDERS} POIs blanked (OSM / "
            f"Overture): {n_osm - _n_present(osm_phones):,} / "
            f"{n_ov - _n_present(overture_phones):,}"
        )
    print(
        "  Same-domain websites comparable: "
        f"{SAME_DOMAIN_WEBSITES_COMPARABLE}"
    )

    print(
        f"  Identifiers (OSM / Overture): websites "
        f"{_n_present(osm_websites):,} / {_n_present(overture_websites):,}; "
        f"phones {_n_present(osm_phones):,} / "
        f"{_n_present(overture_phones):,}; wikidata "
        f"{_n_present(osm_wikidata):,} / {_n_present(overture_wikidata):,}"
    )
    if overture_wikidata is None:
        print(
            "    (Overture brand_wikidata absent from this snapshot - "
            "comparability falls back to websites only; re-pull to enable)"
        )

    # Source-id order breaks exact score/distance ties, so a tie resolves
    # the same way whatever the snapshot row order. Computed before the drop
    # below, which removes osm_type.
    osm_order = source_id_order(
        osm_gdf["osm_type"].astype(str) + "/" + osm_gdf["osm_id"].astype(str)
    )
    overture_order = source_id_order(overture_gdf["overture_id"])

    # Drop columns only needed for taxonomy assignment
    for col in [
        *FILTER_KEYS,
        "osm_type", "brand:wikidata", "website", "phone",
        "overture_websites", "overture_phones", "brand_wikidata",
    ]:
        if col in osm_gdf.columns:
            osm_gdf.drop(columns = col, inplace = True)
    for col in ["taxonomy_l0", "taxonomy_l1", "taxonomy_l2", "taxonomy_l3"]:
        if col in overture_gdf.columns:
            overture_gdf.drop(columns = col, inplace = True)
    del osm_crosswalk, top_level_matches, match_radii
    log_rss("after taxonomy assignment + tag-col drop")

    # -- Matching --------------------------------------------------
    # Prepare name/brand arrays once (used by both code paths).
    osm_names = osm_gdf["name"].to_numpy()
    osm_brands = (
        osm_gdf["brand"].to_numpy()
        if "brand" in osm_gdf.columns
        else np.full(len(osm_gdf), None, dtype = object)
    )
    overture_names = overture_gdf["overture_name"].to_numpy()
    overture_brands = (
        overture_gdf["brand_name"].to_numpy()
        if "brand_name" in overture_gdf.columns
        else np.full(
            len(overture_gdf), None, dtype = object
        )
    )

    chunk_summary: dict | None = None
    checkpoint_dir: Path | None = None

    if args.no_chunk:
        if MATCH_OPTIONS != MatchOptions():
            raise SystemExit("--no-chunk does not support conflation.match_options.")
        # -- Non-chunked baseline (full-dataset pipeline) ----------
        print(
            f"\nFinding spatial candidates (max {MAX_RADIUS_M}m) ..."
        )
        candidates = find_spatial_candidates(
            osm_geom = osm_gdf.geometry.values,
            overture_geom = overture_gdf.geometry.values,
            osm_radii_m = osm_radii,
            max_radius_m = MAX_RADIUS_M,
            chunk_size = CHUNK_SIZE,
        )
        print(f"  Found {len(candidates):,} candidate pairs")
        gc.collect()

        if candidates.empty:
            print(
                "No spatial candidates found. "
                "Merging all as unmatched."
            )
            matches = candidates
        else:
            print("\nScoring candidates ...")
            scored = compute_match_scores(
                candidates = candidates,
                osm_names = osm_names,
                osm_brands = osm_brands,
                overture_names = overture_names,
                overture_brands = overture_brands,
                osm_shared_labels = osm_shared_labels,
                overture_shared_labels = overture_shared_labels,
                osm_radii_m = osm_radii,
                osm_l0_bits = osm_l0_bits,
                overture_l0_bits = overture_l0_bits,
                distance_weight = DISTANCE_WEIGHT,
                name_weight = NAME_WEIGHT,
                type_weight = TYPE_WEIGHT,
                identifier_weight = IDENTIFIER_WEIGHT,
                affinity_index = affinity_index,
                affinity_matrix = affinity_matrix,
                osm_websites = osm_websites,
                osm_phones = osm_phones,
                osm_wikidata = osm_wikidata,
                overture_websites = overture_websites,
                overture_phones = overture_phones,
                overture_wikidata = overture_wikidata,
                id_weights = WEIGHTS_WITH_ID,
                no_id_weights = WEIGHTS_NO_ID,
                same_domain_websites_comparable = SAME_DOMAIN_WEBSITES_COMPARABLE,
            )
            print(
                f"  Mean composite score: "
                f"{scored['composite_score'].mean():.3f}"
            )

            print(
                f"\nSelecting best matches "
                f"(min_score={MIN_MATCH_SCORE}) ..."
            )
            matches = select_best_matches(
                scored, min_score = MIN_MATCH_SCORE,
                osm_order = osm_order, overture_order = overture_order,
            )
            print(
                f"  Selected {len(matches):,} one-to-one matches"
            )

            del scored, candidates
            gc.collect()
    else:
        # -- Chunked driver (default) ------------------------------
        checkpoint_dir = conflation_dir / (
            f"{CHECKPOINT_SUBDIR}_test" if args.test else CHECKPOINT_SUBDIR
        )
        print(
            f"\nRunning chunked matching "
            f"(target ~{CHUNK_TARGET_POIS:,} POIs/chunk, "
            f"max {MAX_RADIUS_M}m) ..."
        )

        # Precompute centroids before freeing the source frames so
        # the matching phase never holds the full GeoDataFrames in
        # memory. Geometries are reloaded from disk for the merge.
        print("  Precomputing centroids ...")
        osm_centroids_lonlat = extract_centroids_lonlat(
            np.asarray(osm_gdf.geometry.values)
        )
        overture_centroids_lonlat = extract_centroids_lonlat(
            np.asarray(overture_gdf.geometry.values)
        )
        outlines = None
        if MATCH_OPTIONS.needs_outlines:
            outlines = build_osm_outlines(osm_gdf.geometry.values)
            print(f"  {len(outlines):,} large OSM outlines kept for matching")
        print(f"  Match options: {MATCH_OPTIONS}")
        del osm_gdf, overture_gdf
        log_rss("after dropping gdfs (centroids extracted)")

        matches, chunk_summary = find_and_score_matches_chunked(
            osm_centroids_lonlat = osm_centroids_lonlat,
            overture_centroids_lonlat = overture_centroids_lonlat,
            osm_radii_m = osm_radii,
            osm_shared_labels = osm_shared_labels,
            overture_shared_labels = overture_shared_labels,
            osm_l0_bits = osm_l0_bits,
            overture_l0_bits = overture_l0_bits,
            osm_names = osm_names,
            osm_brands = osm_brands,
            overture_names = overture_names,
            overture_brands = overture_brands,
            distance_weight = DISTANCE_WEIGHT,
            name_weight = NAME_WEIGHT,
            type_weight = TYPE_WEIGHT,
            identifier_weight = IDENTIFIER_WEIGHT,
            affinity_index = affinity_index,
            affinity_matrix = affinity_matrix,
            osm_websites = osm_websites,
            osm_phones = osm_phones,
            osm_wikidata = osm_wikidata,
            overture_websites = overture_websites,
            overture_phones = overture_phones,
            overture_wikidata = overture_wikidata,
            id_weights = WEIGHTS_WITH_ID,
            no_id_weights = WEIGHTS_NO_ID,
            same_domain_websites_comparable = SAME_DOMAIN_WEBSITES_COMPARABLE,
            min_match_score = MIN_MATCH_SCORE,
            max_radius_m = MAX_RADIUS_M,
            chunk_target_pois = CHUNK_TARGET_POIS,
            chunk_size = CHUNK_SIZE,
            checkpoint_dir = checkpoint_dir,
            osm_order = osm_order,
            overture_order = overture_order,
            options = MATCH_OPTIONS,
            outlines = outlines,
        )
        del outlines
        del osm_centroids_lonlat, overture_centroids_lonlat
        print(
            f"  Selected {len(matches):,} one-to-one matches "
            f"across {chunk_summary['n_chunks']} chunks "
            f"(Overture dedup drops: "
            f"{chunk_summary['n_overture_dedup_drops']:,})"
        )
        log_rss("after chunked matching + dedup")

    del osm_names, osm_brands
    del overture_names, overture_brands
    gc.collect()

    # Drop scoring intermediates the merge doesn't need. Keeps only
    # the four columns read by ``_build_matched_gdf``.
    keep_cols = [
        "osm_idx", "overture_idx",
        "composite_score", "distance_m",
    ]
    matches = matches[
        [c for c in keep_cols if c in matches.columns]
    ].reset_index(drop = True)
    gc.collect()

    # -- Merge (disk-backed to limit memory) -----------------------
    print("\nMerging into unified dataset ...")
    match_score_mean = (
        matches["composite_score"].mean() if len(matches) > 0
        else float("nan")
    )
    match_dist_mean = (
        matches["distance_m"].mean() if len(matches) > 0
        else float("nan")
    )
    n_matches = len(matches)

    # Reload both source frames with the merge schema. Matching runs
    # on a narrow match-only column set (and the chunked driver frees
    # the frames entirely), so the merge always re-reads from disk to
    # pick up the contact/address columns. ``require_all`` turns a
    # missing merge column into a hard error instead of silent nulls
    # in the conflated output.
    if chunk_summary is None:
        del osm_gdf, overture_gdf
        gc.collect()
    print("  Reloading source frames for merge ...")
    osm_gdf = _load_gdf(
        OSM_PATH, OSM_MERGE_COLS,
        test_bbox = test_bbox, label = "OSM (merge cols)",
        require_all = True,
    )
    overture_gdf = _load_gdf(
        overture_merge_source_path,
        OVERTURE_MERGE_COLS,
        test_bbox = (
            test_bbox if overture_merge_needs_test_bbox
            else None
        ),
        label = "Overture (merge cols)",
        require_all = True,
    )
    # The reloaded frames must line up row-for-row with the arrays
    # the match phase indexed into; anything else silently scrambles
    # matched attributes.
    if len(osm_gdf) != len(osm_shared_labels):
        raise RuntimeError(
            f"OSM merge reload returned {len(osm_gdf):,} rows but "
            f"matching ran on {len(osm_shared_labels):,} — did "
            f"{OSM_PATH} change mid-run?"
        )
    if len(overture_gdf) != len(overture_shared_labels):
        raise RuntimeError(
            f"Overture merge reload returned "
            f"{len(overture_gdf):,} rows but matching ran on "
            f"{len(overture_shared_labels):,} — did "
            f"{overture_merge_source_path} change mid-run?"
        )
    log_rss("after reload for merge")

    if chunk_summary is not None:
        part_paths = build_merge_parts_chunked(
            osm_gdf = osm_gdf,
            overture_gdf = overture_gdf,
            matches = matches,
            osm_shared_labels = osm_shared_labels,
            overture_shared_labels = overture_shared_labels,
            osm_primary = chunk_summary["osm_primary"],
            overture_primary = chunk_summary["overture_primary"],
            n_chunks = chunk_summary["n_chunks"],
            overture_confidence_weight = OVERTURE_CONF_WEIGHT,
        )
    else:
        part_paths = build_merge_parts(
            osm_gdf = osm_gdf,
            overture_gdf = overture_gdf,
            matches = matches,
            osm_shared_labels = osm_shared_labels,
            overture_shared_labels = overture_shared_labels,
            overture_confidence_weight = OVERTURE_CONF_WEIGHT,
        )

    # Free ALL source data before concat+save
    del osm_gdf, overture_gdf, matches
    del osm_shared_labels, overture_shared_labels, osm_radii
    del osm_l0_bits, overture_l0_bits
    log_rss("after merge parts written")

    # -- Save ------------------------------------------------------
    print("\nSaving conflated dataset ...")
    n_total = save_conflated_from_parts(part_paths, OUTPUT_PATH)
    log_rss("after final parquet stream")

    # -- OSM same-brand dedup (before assign_stable_ids.py) ---------
    # Needs the merged rows: it keeps the row that carries the Overture
    # match. See openpois.conflation.dedup_osm_brand.
    osm_dedup_summary: dict | None = None
    osm_dedup_audit = conflation_dir / (
        "osm_brand_dedup_dropped_test.parquet" if args.test
        else OSM_DEDUP_DROPPED_FILE
    )
    if OSM_DEDUP_ENABLED:
        print(
            f"\nOSM same-brand dedup (radius {OSM_DEDUP_RADIUS_M:g} m, "
            f"name score >= {OSM_DEDUP_MIN_NAME:g}) ..."
        )
        osm_dedup_summary = dedup_osm_brand(
            OUTPUT_PATH, osm_dedup_audit,
            radius_m = OSM_DEDUP_RADIUS_M,
            min_name_score = OSM_DEDUP_MIN_NAME,
            labels = OSM_DEDUP_LABELS,
        )
        n_total -= osm_dedup_summary["n_absorbed"]
        log_rss("after OSM same-brand dedup")
    elif osm_dedup_audit.exists():
        # A stale audit would feed id aliases for rows still present.
        osm_dedup_audit.unlink()
    config.write_self("conflation")

    # Clear chunk checkpoints after a successful save.
    if checkpoint_dir is not None and checkpoint_dir.exists():
        shutil.rmtree(checkpoint_dir)
    # Clear the post-dedup Overture temp parquet (kept only to back
    # the merge-phase reload).
    if (
        overture_merge_source_path != OVERTURE_PATH
        and overture_merge_source_path.exists()
    ):
        overture_merge_source_path.unlink()

    # -- Summary ---------------------------------------------------
    elapsed = time.time() - t0
    print(f"\n{'=' * 60}")
    print(f"Conflation complete in {elapsed:.0f}s")
    print(f"  Total POIs:     {n_total:,}")
    if n_matches > 0:
        print(f"  Matched:        {n_matches:,}")
        print(
            f"  Mean match score: {match_score_mean:.3f}"
        )
        print(
            f"  Mean match distance: {match_dist_mean:.1f}m"
        )
    if chunk_summary is not None:
        print(
            f"  Chunks:         {chunk_summary['n_chunks']} "
            f"(OSM/chunk: "
            f"{chunk_summary['min_chunk_pois']:,}"
            f"–{chunk_summary['max_chunk_pois']:,})"
        )
        print(
            f"  Overture dedup drops: "
            f"{chunk_summary['n_overture_dedup_drops']:,}"
        )
    if dedup_summary is not None:
        print(
            f"  Overture internal dedup: "
            f"{dedup_summary['n_dropped']:,} dropped across "
            f"{dedup_summary['n_multi_clusters']:,} clusters"
        )
    if osm_dedup_summary is not None:
        print(
            f"  OSM same-brand dedup: "
            f"{osm_dedup_summary['n_absorbed']:,} rows absorbed"
        )
    print(f"  Output: {OUTPUT_PATH}")
