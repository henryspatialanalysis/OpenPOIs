"""
Download the current US + inhabited-territories OpenStreetMap POI snapshot
as a GeoParquet file.

Downloads four Geofabrik PBF extracts — the US-mainland extract (~11 GB,
covers all 50 states incl. AK + HI), Puerto Rico, US Virgin Islands, and
American Oceania (Guam, NMI, American Samoa, plus uninhabited US Pacific
possessions) — uses osmium tags-filter to extract nodes and ways matching
the configured tag keys, parses each result with pyosmium, concatenates the
per-extract parquets, and saves as GeoParquet. Incremental: skips any PBF
download or filter step whose output file already exists (controlled by
overwrite_download and overwrite_filter config flags).

Note: osmium is resolved from PATH (``pixi global install osmium-tool``), falling
back to the directory of the running Python interpreter.

Config keys used (config.yaml):
    download.osm.pbf_url                      — Geofabrik US PBF URL (50 states)
    download.osm.pr_pbf_url                   — Geofabrik Puerto Rico PBF URL
    download.osm.usvi_pbf_url                 — Geofabrik US Virgin Islands PBF URL
    download.osm.american_oceania_pbf_url     — Geofabrik American Oceania PBF URL
    download.osm.filter_keys         — OSM tag keys to retain (e.g. amenity, shop)
    download.osm.extract_keys        — tag keys to include as output columns
    download.osm.overwrite_download  — re-download PBFs even if they already exist
    download.osm.overwrite_filter    — re-run osmium filter even if output exists
    download.osm.source_label        — value written to the "source" column
    download.osm.keep_all_keys       — retain all discovered tag columns in output
    download.osm.chunk_size          — number of elements per pyosmium parse chunk
    download.osm.max_area_nodes      — skip way geometries with more nodes than this
    download.osm.verbose             — print progress during PBF parsing
    directories.snapshot_osm         — output directory; also used for temp PBF files

Output file:
    osm_snapshot.parquet — GeoParquet with US + territories POIs (nodes + area centroids)
        Columns: osm_id, osm_type, name, geometry, last_edited, source,
        plus all extract_keys columns
    tag_counts.csv — uses of each craft, historic and landuse value in the US
        extract, read by compare_crosswalk.py
    download_metadata.json — date of the OSM data, read by the publishing step
"""
from config_versioned import Config
from openpois.conflation.taxonomy import (
    build_osm_tag_filter_expressions,
    get_osm_exclusions,
    load_osm_crosswalk,
)
from openpois.io.osm_snapshot import (
    SnapshotExtract,
    count_tag_values,
    download_osm_snapshot,
)
from openpois.publish.run_metadata import (
    DOWNLOAD_METADATA_FILE,
    osm_extract_date,
    write_metadata,
)
from openpois.osm.residential import (
    build_residential_layer,
    filter_parquet_by_residential,
    load_residential_areas,
    park_exemption_from_config,
)

# -----------------------------------------------------------------------------
# Configuration constants
# -----------------------------------------------------------------------------

config = Config("~/repos/openpois/config.yaml")

FILTER_KEYS = config.get("download", "osm", "filter_keys")
EXTRACT_KEYS = config.get("download", "osm", "extract_keys")
# osmium tags-filter expressions derived from the taxonomy crosswalk, so we
# value-scope keys that have no wildcard row (e.g. landuse=cemetery,religious)
# instead of dragging in every value of the key.
_OSM_CROSSWALK = load_osm_crosswalk()
TAG_FILTER_EXPRS = build_osm_tag_filter_expressions(_OSM_CROSSWALK)
# Non-POI (key, value) tags (parking, benches, …) dropped from the snapshot
# at parse time. Crosswalk rows whose shared_label is the EXCLUDE sentinel.
EXCLUSIONS = get_osm_exclusions(_OSM_CROSSWALK)
# Unnamed POIs carrying one of these access values are dropped at parse time
# (see the "Exclusion" section of docs/data-sources.md).
EXCLUDED_ACCESS = config.get(
    "download", "osm", "excluded_access", fail_if_none = False,
) or []
# Second private-property exclusion, applied to the assembled snapshot rather
# than at parse time: it needs the landuse layer, which is built from the same
# raw PBFs in a separate osmium pass. Empty landuse_values disables it.
RESIDENTIAL = config.get(
    "download", "osm", "residential_exclusion", fail_if_none = False,
) or {}
RESIDENTIAL_LANDUSE_VALUES = RESIDENTIAL.get("landuse_values") or []
RESIDENTIAL_SCOPED_TAGS = RESIDENTIAL.get("scoped_tags") or {}
RESIDENTIAL_AREAS_PATH = config.get_file_path("snapshot_osm", "residential_areas")
OVERWRITE_DOWNLOAD = config.get("download", "osm", "overwrite_download")
OVERWRITE_FILTER = config.get("download", "osm", "overwrite_filter")
SOURCE_LABEL = config.get("download", "osm", "source_label")
KEEP_ALL_KEYS = config.get("download", "osm", "keep_all_keys")
CHUNK_SIZE = config.get("download", "osm", "chunk_size")
MAX_AREA_NODES = config.get("download", "osm", "max_area_nodes", fail_if_none = False)
VERBOSE = config.get("download", "osm", "verbose")
SAVE_DIR = config.get_dir_path("snapshot_osm")
CHUNK_DIR = config.get_dir_path("snapshot_osm")

SAVE_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = config.get_file_path("snapshot_osm", "snapshot")

# One SnapshotExtract per Geofabrik PBF. Order is preserved through to the
# concat step; keep the US-mainland extract first since it dominates wall time.
EXTRACTS = [
    SnapshotExtract(
        name = "us",
        url = config.get("download", "osm", "pbf_url"),
        raw_pbf_path = config.get_file_path("snapshot_osm", "raw_pbf"),
        filtered_pbf_path = config.get_file_path("snapshot_osm", "filtered_pbf"),
    ),
    SnapshotExtract(
        name = "pr",
        url = config.get("download", "osm", "pr_pbf_url"),
        raw_pbf_path = config.get_file_path("snapshot_osm", "raw_pr_pbf"),
        filtered_pbf_path = config.get_file_path("snapshot_osm", "filtered_pr_pbf"),
    ),
    SnapshotExtract(
        name = "usvi",
        url = config.get("download", "osm", "usvi_pbf_url"),
        raw_pbf_path = config.get_file_path("snapshot_osm", "raw_usvi_pbf"),
        filtered_pbf_path = config.get_file_path("snapshot_osm", "filtered_usvi_pbf"),
    ),
    SnapshotExtract(
        name = "american_oceania",
        url = config.get("download", "osm", "american_oceania_pbf_url"),
        raw_pbf_path = config.get_file_path(
            "snapshot_osm", "raw_american_oceania_pbf"
        ),
        filtered_pbf_path = config.get_file_path(
            "snapshot_osm", "filtered_american_oceania_pbf"
        ),
    ),
]


# -----------------------------------------------------------------------------
# Main workflow
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    download_osm_snapshot(
        extracts = EXTRACTS,
        output_path = OUTPUT_PATH,
        filter_keys = FILTER_KEYS,
        extract_keys = EXTRACT_KEYS,
        tag_filter_exprs = TAG_FILTER_EXPRS,
        overwrite_download = OVERWRITE_DOWNLOAD,
        overwrite_filter = OVERWRITE_FILTER,
        source_label = SOURCE_LABEL,
        keep_all_keys = KEEP_ALL_KEYS,
        chunk_size = CHUNK_SIZE,
        max_area_nodes = MAX_AREA_NODES,
        chunk_dir = CHUNK_DIR,
        verbose = VERBOSE,
        exclusions = EXCLUSIONS,
        excluded_access = EXCLUDED_ACCESS,
    )

    # The date of the data sits in the header of the raw file, which the cleanup
    # below deletes.
    snapshot_date = osm_extract_date(EXTRACTS[0].raw_pbf_path)
    print(f"OSM data date ({EXTRACTS[0].name} extract): {snapshot_date}")
    write_metadata(
        SAVE_DIR / DOWNLOAD_METADATA_FILE,
        osm_snapshot_date = snapshot_date, url = EXTRACTS[0].url,
    )

    # The ingest filter drops values the crosswalk does not list, so count them on
    # the raw file for scripts/osm_snapshot/compare_crosswalk.py.
    check = config.get("download", "osm", "crosswalk_check")
    counts = count_tag_values(EXTRACTS[0].raw_pbf_path, check["keys"])
    counts.to_csv(SAVE_DIR / "tag_counts.csv", index = False)

    # -------------------------------------------------------------------------
    # Residential-landuse exclusion
    #
    # Must run BEFORE the cleanup below: the landuse layer needs a second
    # osmium pass over the raw PBFs, which the cleanup unlinks. The layer is
    # persisted so retuning the rule later never costs another Geofabrik pull.
    # -------------------------------------------------------------------------
    if RESIDENTIAL_LANDUSE_VALUES and RESIDENTIAL_SCOPED_TAGS:
        print("\n=== Residential-landuse exclusion ===")
        residential_extracts = [
            spec._replace(
                filtered_pbf_path = config.get_file_path(
                    "snapshot_osm",
                    "residential_filtered_pbf" if spec.name == "us"
                    else f"residential_{spec.name}_filtered_pbf",
                )
            )
            for spec in EXTRACTS
        ]
        build_residential_layer(
            extracts = residential_extracts,
            output_path = RESIDENTIAL_AREAS_PATH,
            landuse_values = RESIDENTIAL_LANDUSE_VALUES,
            chunk_dir = CHUNK_DIR,
            verbose = VERBOSE,
        )
        areas = load_residential_areas(
            RESIDENTIAL_AREAS_PATH, RESIDENTIAL_LANDUSE_VALUES,
        )
        # Filter to a sibling first, then swap: a crash leaves the unfiltered
        # snapshot intact rather than a half-written one.
        filtered_path = OUTPUT_PATH.with_suffix(".residential_filtered.parquet")
        n_kept, report = filter_parquet_by_residential(
            input_path = OUTPUT_PATH,
            output_path = filtered_path,
            residential = areas,
            scoped_tags = RESIDENTIAL_SCOPED_TAGS,
            filter_keys = FILTER_KEYS,
            verbose = VERBOSE,
            exempt = park_exemption_from_config(RESIDENTIAL, OUTPUT_PATH),
        )
        prefilter_path = OUTPUT_PATH.with_suffix(".preresidential.parquet")
        OUTPUT_PATH.rename(prefilter_path)
        filtered_path.rename(OUTPUT_PATH)
        print(f"Residential exclusion: {n_kept:,} rows kept.")
        if not report.empty:
            print(report.to_string(index = False))
        print(f"  pre-exclusion copy kept at {prefilter_path.name}")
    else:
        print("\nResidential-landuse exclusion disabled by config; skipping.")

    # -------------------------------------------------------------------------
    # Clean up intermediates
    # -------------------------------------------------------------------------
    if OUTPUT_PATH.exists() and OUTPUT_PATH.stat().st_size > 0:
        intermediates = [
            p for spec in EXTRACTS
            for p in (spec.raw_pbf_path, spec.filtered_pbf_path)
        ]
        for p in intermediates:
            if p.exists():
                print(f"Removing intermediate {p} ...")
                p.unlink()
