#   -------------------------------------------------------------
#   Copyright (c) Henry Spatial Analysis. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root.
#   -------------------------------------------------------------
"""
Penalize unmatched Overture POIs that shadow-match a "ghost" OSM POI.

A ghost is a previous state of an OSM node we believe no longer
reflects ground truth (built by ``openpois.conflation.ghost_osm``).
When an unmatched Overture POI from the baseline conflation lies near
a ghost with a compatible taxonomy and name, we treat OSM's removal /
rename edit as Bayesian evidence that the Overture record is stale,
and multiply its ``conf_mean`` by the per-``shared_label`` delta from
the fitted turnover model (``δ_group``). ``δ`` is the model's
estimate of P(user-edit is spurious) for that category, so the new
confidence is ≈ ``old_conf × δ`` = P(POI still exists | OSM edit).

Operates as a post-processing pass on the baseline ``conflated.parquet``
so the no-change-detection output is bit-identical and only the
penalized output picks up the new audit columns.
"""
from __future__ import annotations

import gc
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from rapidfuzz import fuzz
from sklearn.neighbors import BallTree

from openpois.conflation.ghost_osm import names_match, normalise_name
from openpois.conflation.match import (
    compute_match_scores,
    find_spatial_candidates,
    select_best_matches,
)


SHADOW_AUDIT_COLUMNS = [
    "shadow_matched",
    "shadow_ghost_id",
    "shadow_event_type",
    "shadow_event_timestamp",
    "shadow_score",
    "shadow_distance_m",
    "original_conf_mean",
]


def load_delta_lookup(
    fitted_params_path: Path,
    default_delta: float,
) -> tuple[dict[str, float], float]:
    """Load per-shared_label delta from fitted_params.csv.

    Handles both fit formats:

    * Legacy ``random_by_type`` — one ``delta`` row per group, keyed by
      ``group_name``.
    * Multi-factor ``random_effects`` — per-shared_label delta is
      ``sigmoid(logit_delta_0 + eta_amenity[label])``, where the ``eta_amenity``
      rows (``factor == "delta_amenity"``) carry the shared_label in
      ``level_name``.

    Returns:
        (lookup, default) where ``lookup[shared_label]`` is the fitted delta
        posterior mean for that group, and ``default`` is the configured
        fallback for groups absent from the fit.
    """
    df = pd.read_csv(fitted_params_path)
    if "group_name" in df.columns:
        delta_rows = df[df["param_name"] == "delta"]
        lookup = {
            str(row["group_name"]): float(row["mean"])
            for _, row in delta_rows.iterrows()
            if pd.notna(row["group_name"])
        }
        if lookup:
            return lookup, float(default_delta)
    eta = df[df["param_name"] == "eta_amenity"]
    if len(eta) and "logit_delta_0" in set(df["param_name"]):
        logit_delta_0 = float(
            df.loc[df["param_name"] == "logit_delta_0", "mean"].iloc[0]
        )
        lookup = {
            str(row["level_name"]): float(
                1.0 / (1.0 + np.exp(-(logit_delta_0 + float(row["mean"]))))
            )
            for _, row in eta.iterrows()
            if pd.notna(row["level_name"])
        }
        return lookup, float(default_delta)
    return {}, float(default_delta)


def _to_str_array(s: pd.Series) -> np.ndarray:
    """Object array of strings, NaN/None as empty string."""
    return s.fillna("").astype(str).to_numpy()


def filter_ghosts_by_age(
    ghosts: gpd.GeoDataFrame,
    max_age_years: float | None,
    now: pd.Timestamp | None = None,
) -> gpd.GeoDataFrame:
    """Drop ghosts whose ``event_timestamp`` is older than ``max_age_years``.

    Applied at run time (not in ``build_ghosts``) so ``ghosts.parquet``
    stays a pure history product. The September-2026 sample found
    pre-2021 deletions 90% spurious as closure evidence — after three
    years the Overture listing has had every chance to be re-surveyed.
    Ghosts with a missing timestamp are kept (no evidence of age).
    ``None`` / ``<= 0`` disables the filter.
    """
    if max_age_years is None or max_age_years <= 0 or len(ghosts) == 0:
        return ghosts
    if "event_timestamp" not in ghosts.columns:
        return ghosts
    now = pd.Timestamp.now(tz = "UTC") if now is None else now
    if now.tzinfo is None:
        now = now.tz_localize("UTC")
    cutoff = now - pd.Timedelta(days = float(max_age_years) * 365.25)
    ts = pd.to_datetime(ghosts["event_timestamp"], utc = True, errors = "coerce")
    keep = ts.isna() | (ts >= cutoff)
    return ghosts.loc[keep.to_numpy()].reset_index(drop = True)


def find_shadow_matches(
    unmatched_overture: gpd.GeoDataFrame,
    ghosts: gpd.GeoDataFrame,
    *,
    min_match_score: float,
    max_radius_m: float,
    default_radius_m: float,
    distance_weight: float,
    name_weight: float,
    type_weight: float,
    identifier_weight: float,
    min_prior_name_match_score: float = 0.0,
    verbose: bool = False,
    review_path: Path | None = None,
    review_from: float = 0.55,
) -> pd.DataFrame:
    """Run a single-pass match between Overture rows and ghost rows.

    Reuses the BallTree spatial candidate search + composite-score
    selection from ``match.py``. Returned columns:
    ``osm_idx`` (== ghost row index), ``overture_idx`` (== Overture
    row index), ``composite_score``, ``distance_m``.

    L0 bitmask scoring is intentionally skipped (passing all-zero
    bit arrays) so type_score is binary on exact ``shared_label``
    equality — the change-detection penalty is conservative and
    should only fire when taxonomy genuinely matches.

    **Same-entity name gate (mandatory).** A candidate pair survives
    only when the ghost and the Overture row are the same business:
    ``names_match`` (max over name×name, brand×brand, name×brand,
    brand×name on ``normalise_name``-d strings — token_set_ratio ≥
    ``min_prior_name_match_score`` or token subset/superset, with the
    trailing-category-token fallback) must hold for at least one of
    the four pairs. Unnamed ghosts and unnamed Overture rows never
    match: the brand pairs are only consulted once both names exist.
    ``min_prior_name_match_score`` is the ratio threshold (config
    → 70; 0 still requires both names but accepts any ratio).

    **Rename direction.** A ``substantial_rename`` ghost is skipped when
    its ``new_name`` already matches the Overture name (Overture
    carries the rename: Plaza Pharmacy → CVS Pharmacy), so a rename
    demotes only when the *prior* name matches and the new one does
    not.

    Rationale: the 57-POI September-2026 sample found the loose matcher
    (any nearby ghost of the same type) 31% precise; demoting only the
    same-entity case is the release rule from 2026-09-24.

    ``review_path`` writes the best pair of each Overture row that scores at least
    ``review_from`` to a CSV, with ``above_limit``, to check the limit by hand (#59).
    It does not change the result.
    """
    if len(unmatched_overture) == 0 or len(ghosts) == 0:
        return pd.DataFrame(
            columns = [
                "osm_idx", "overture_idx",
                "composite_score", "distance_m",
            ]
        )

    # Per-ghost match radius via shared_label; falls back to the
    # default for ghosts with no recognized label.
    from openpois.conflation.taxonomy import load_match_radii

    radii_df = load_match_radii()
    radii_dict = {
        row["shared_label"]: float(row["match_radius_m"])
        for _, row in radii_df.iterrows()
    }
    ghost_labels = _to_str_array(ghosts["shared_label"])
    ghost_radii = np.array(
        [radii_dict.get(lb, default_radius_m) for lb in ghost_labels],
        dtype = np.float64,
    )

    candidates = find_spatial_candidates(
        osm_geom = ghosts.geometry.values,
        overture_geom = unmatched_overture.geometry.values,
        osm_radii_m = ghost_radii,
        max_radius_m = max_radius_m,
    )
    if candidates.empty:
        return pd.DataFrame(
            columns = [
                "osm_idx", "overture_idx",
                "composite_score", "distance_m",
            ]
        )

    ov_names = _to_str_array(unmatched_overture["name"])
    ov_brands = _to_str_array(unmatched_overture["brand"])
    ghost_names = _to_str_array(ghosts["prior_name"])
    ghost_brands = _to_str_array(ghosts["prior_brand"])
    ghost_events = _to_str_array(ghosts["event_type"])
    if "new_name" in ghosts.columns:
        ghost_new_names = _to_str_array(ghosts["new_name"])
    else:
        # Ghost builds predating 2026-09-24 carry no new_name; the
        # rename-direction guard is then a no-op.
        ghost_new_names = np.full(len(ghosts), "", dtype = object)

    ov_labels = _to_str_array(unmatched_overture["shared_label"])

    # Mandatory same-entity gate, applied before composite scoring.
    cand_osm_idx = candidates["osm_idx"].to_numpy()
    cand_ov_idx = candidates["overture_idx"].to_numpy()
    keep = np.zeros(len(candidates), dtype = bool)
    n_unnamed = 0
    n_name_fail = 0
    n_rename_carried = 0
    for i in range(len(candidates)):
        gi = cand_osm_idx[i]
        oi = cand_ov_idx[i]
        gname = ghost_names[gi]
        oname = ov_names[oi]
        # Unnamed never matches (either side).
        if not normalise_name(gname) or not normalise_name(oname):
            n_unnamed += 1
            continue
        gbrand = ghost_brands[gi]
        obrand = ov_brands[oi]
        if not (
            names_match(gname, oname, min_prior_name_match_score)
            or names_match(gbrand, obrand, min_prior_name_match_score)
            or names_match(gname, obrand, min_prior_name_match_score)
            or names_match(gbrand, oname, min_prior_name_match_score)
        ):
            n_name_fail += 1
            continue
        # Rename direction: Overture already carries the new name.
        if ghost_events[gi] == "substantial_rename":
            new_name = ghost_new_names[gi]
            if new_name and names_match(
                new_name, oname, min_prior_name_match_score,
            ):
                n_rename_carried += 1
                continue
        keep[i] = True
    if verbose:
        print(
            f"  Name gate: {len(candidates):,} candidate pairs -> "
            f"{int(keep.sum()):,} kept "
            f"(unnamed {n_unnamed:,}, name mismatch {n_name_fail:,}, "
            f"rename already in Overture {n_rename_carried:,})"
        )
    candidates = candidates.loc[keep].reset_index(drop = True)
    if candidates.empty:
        return pd.DataFrame(
            columns = [
                "osm_idx", "overture_idx",
                "composite_score", "distance_m",
            ]
        )

    # All-zero L0 bits → only exact shared_label match scores 1.0
    # (broad-group bitmask overlap collapses to 0 because all bits
    # are 0). Keeps the secondary pass conservative.
    n_ghost = len(ghosts)
    n_ov = len(unmatched_overture)
    zero_bits_ghost = np.zeros(n_ghost, dtype = np.uint16)
    zero_bits_ov = np.zeros(n_ov, dtype = np.uint16)

    scored = compute_match_scores(
        candidates = candidates,
        osm_names = ghost_names,
        osm_brands = ghost_brands,
        overture_names = ov_names,
        overture_brands = ov_brands,
        osm_shared_labels = ghost_labels,
        overture_shared_labels = ov_labels,
        osm_radii_m = ghost_radii,
        osm_l0_bits = zero_bits_ghost,
        overture_l0_bits = zero_bits_ov,
        distance_weight = distance_weight,
        name_weight = name_weight,
        type_weight = type_weight,
        identifier_weight = identifier_weight,
    )

    if review_path is not None:
        near = select_best_matches(scored, min_score = review_from)
        gi, oi = near["osm_idx"].to_numpy(), near["overture_idx"].to_numpy()
        spots = unmatched_overture.geometry.iloc[oi]
        pd.DataFrame({
            "above_limit": near["composite_score"] >= min_match_score,
            "score": near["composite_score"].round(4),
            "distance_m": near["distance_m"].round(1),
            "ghost_id": ghosts["ghost_id"].to_numpy()[gi],
            "event_type": ghost_events[gi],
            "ghost_name": ghost_names[gi], "overture_name": ov_names[oi],
            "ghost_label": ghost_labels[gi], "overture_label": ov_labels[oi],
            "overture_id": unmatched_overture["overture_id"].to_numpy()[oi]
            if "overture_id" in unmatched_overture.columns else None,
            "lon": spots.x.to_numpy(), "lat": spots.y.to_numpy(),
        }).sort_values("score").to_csv(review_path, index = False)
        print(f"  Wrote {len(near):,} pairs scoring >= {review_from} to {review_path}")

    matches = select_best_matches(scored, min_score = min_match_score)
    return matches[
        ["osm_idx", "overture_idx", "composite_score", "distance_m"]
    ].reset_index(drop = True)


_EARTH_RADIUS_M = 6_371_000.0


def apply_current_survivor_filter(
    matches: pd.DataFrame,
    unmatched_overture: gpd.GeoDataFrame,
    *,
    snapshot_path: Path,
    radius_m: float,
    name_similarity_threshold: float,
    test_bbox: dict | None = None,
    query_chunk_size: int = 50_000,
    measure_to_outline: bool = False,
    verbose: bool = True,
) -> tuple[pd.DataFrame, int]:
    """Drop shadow matches where the POI is still present in the live
    OSM snapshot under a different geometry / spelling.

    With ``measure_to_outline``, a named polygon (a way or relation area)
    also counts as a survivor when its *outline* is within ``radius_m``
    (0 when the Overture point is inside it), not only its centroid. A
    school or campus redrawn as an area can have its centroid well over
    150 m from the old node while the grounds reach the Overture point:
    6 of 11 School/University demotions in the 2026-11-24 precision sample
    were such campuses, still open. See ``_outline_survivors``.

    For each Overture row in ``matches``, find the live-snapshot
    elements within ``radius_m`` and check whether any name token-set-
    matches the Overture name at ≥ ``name_similarity_threshold``
    (both sides passed through ``normalise_name``). If so, drop the
    match — the POI survives in OSM and the primary matcher just
    missed it (a node→way merge, a duplicate cleanup, a respelling).

    ``snapshot_path`` should be the **full** filtered
    ``osm_snapshot.parquet`` (nodes, ways and relations, by centroid),
    not only the rated POIs: the September-2026 sample's misses were
    mostly named building ways 50–150 m from the Overture point (Blue
    Harbor Bank, Clark University Campus Store, Girl Scouts of Nassau
    County, Mendocino Masonic Hall), which is why the radius is 150 m.
    Any GeoParquet with ``geometry`` + ``name`` works, so the rated
    snapshot remains a valid (narrower) input.

    Scales to nationwide via:

    - A single BallTree over snapshot centroids (haversine
      metric) instead of a DuckDB cross-join. Build is O(M log M),
      query is O(log M) per match. The earlier DuckDB
      ``ST_Distance_Sphere`` implementation also returned distances
      that were ~50% off in the v1.4.1 pin we use today (the
      bundled formula is buggy — NYC → LA registers as ~4,900 km
      versus the correct ~3,940 km), which silently broke the 50 m
      gate. BallTree haversine here is the reference implementation.
    - DuckDB is still used for the *load*: it computes centroids in
      SQL and emits just ``(lon, lat, name)``, avoiding the ~8 GB
      peak from materializing 8.7 M shapely Points via GeoPandas.
      The optional ``test_bbox`` pushes down into that SQL for the
      Seattle path.
    - Snapshot rows with empty names are dropped before the tree
      build — they can't satisfy the name gate anyway, and this
      typically halves the tree size on real OSM data.
    - The match side is queried in chunks of ``query_chunk_size`` so
      peak memory stays bounded regardless of match count.

    Returns ``(kept_matches, n_dropped)``.
    """
    if matches.empty:
        return matches.copy(), 0

    ov_idx_arr = matches["overture_idx"].to_numpy().astype(int)

    if verbose:
        print(
            f"  R1 (current-OSM-survivor): radius="
            f"{radius_m}m, name>={name_similarity_threshold}"
        )

    # ---------------- snapshot load + centroid extraction ----------
    # DuckDB extracts (lon, lat, name) directly from the parquet,
    # computing centroids server-side in C and emitting three thin
    # columns. This avoids materializing 8.7M shapely Point objects
    # (which costs ~8 GB peak when going through GeoPandas) and lets
    # us push the bbox filter into the SQL for the Seattle path.
    # Filters out unnamed rows up front — they can't satisfy the
    # name gate anyway, typically halves the tree size.
    if verbose:
        print(
            f"    Loading snapshot centroids from "
            f"{snapshot_path} ..."
        )
    bbox_clause = ""
    if test_bbox is not None:
        bbox_clause = (
            "AND lon BETWEEN "
            f"{test_bbox['xmin']} AND {test_bbox['xmax']} "
            "AND lat BETWEEN "
            f"{test_bbox['ymin']} AND {test_bbox['ymax']}"
        )
    con = duckdb.connect()
    try:
        con.execute("INSTALL spatial; LOAD spatial;")
        snap = con.execute(f"""
            WITH centroids AS (
                SELECT
                    ST_X(ST_Centroid(geometry)) AS lon,
                    ST_Y(ST_Centroid(geometry)) AS lat,
                    COALESCE(name, '') AS name
                FROM read_parquet('{snapshot_path}')
            )
            SELECT lon, lat, name
            FROM centroids
            WHERE name <> ''
              AND lon IS NOT NULL
              AND lat IS NOT NULL
              {bbox_clause}
        """).fetch_df()
    finally:
        con.close()

    snap_lons = snap["lon"].to_numpy()
    snap_lats = snap["lat"].to_numpy()
    snap_names = snap["name"].to_numpy()
    del snap
    gc.collect()

    if verbose:
        print(
            f"    Snapshot rows in scope (named, non-NaN, in bbox): "
            f"{len(snap_lons):,}"
        )

    if len(snap_lons) == 0:
        return matches.copy(), 0

    # ---------------- BallTree build ------------------------------
    if verbose:
        print(
            f"    Building BallTree on {len(snap_lons):,} points "
            f"(haversine, ~140 MB at 8.7 M points) ..."
        )
    snap_coords_rad = np.column_stack([
        np.deg2rad(snap_lats), np.deg2rad(snap_lons),
    ])
    tree = BallTree(snap_coords_rad, metric = "haversine")
    del snap_coords_rad
    gc.collect()

    # ---------------- per-match query + name check ----------------
    ov_lons = unmatched_overture.geometry.x.to_numpy()[ov_idx_arr]
    ov_lats = unmatched_overture.geometry.y.to_numpy()[ov_idx_arr]
    ov_names = np.array(
        [
            normalise_name(v)
            for v in _to_str_array(unmatched_overture["name"])[ov_idx_arr]
        ],
        dtype = object,
    )
    radius_rad = radius_m / _EARTH_RADIUS_M
    # Snapshot names are normalised lazily, once per distinct string hit,
    # rather than across the whole ~4.5 M-row snapshot up front.
    snap_norm_cache: dict[str, str] = {}

    suppress_idx_set: set[int] = set()
    n_pairs_scored = 0
    n_chunks = (len(matches) + query_chunk_size - 1) // query_chunk_size
    if verbose:
        print(
            f"    Querying for {len(matches):,} matches in "
            f"{n_chunks} chunk(s) of up to {query_chunk_size:,} ..."
        )

    for start in range(0, len(matches), query_chunk_size):
        end = min(start + query_chunk_size, len(matches))
        chunk_coords = np.column_stack([
            np.deg2rad(ov_lats[start:end]),
            np.deg2rad(ov_lons[start:end]),
        ])
        neighbor_idx_per_match = tree.query_radius(
            chunk_coords, r = radius_rad,
        )

        for local_i, idx_arr in enumerate(neighbor_idx_per_match):
            if len(idx_arr) == 0:
                continue
            ov_name = ov_names[start + local_i]
            if not ov_name:
                continue
            global_i = start + local_i
            for snap_i in idx_arr:
                raw = snap_names[snap_i]
                if not raw:
                    continue
                snap_name = snap_norm_cache.get(raw)
                if snap_name is None:
                    snap_name = normalise_name(raw)
                    snap_norm_cache[raw] = snap_name
                if not snap_name:
                    continue
                n_pairs_scored += 1
                sim = fuzz.token_set_ratio(ov_name, snap_name)
                if sim >= name_similarity_threshold:
                    suppress_idx_set.add(global_i)
                    break  # short-circuit; one hit is enough

    if verbose:
        print(
            f"    Scored {n_pairs_scored:,} name-similarity pairs; "
            f"R1 suppressed (centroid): {len(suppress_idx_set)}"
        )

    if measure_to_outline:
        remaining = np.array(
            [i for i in range(len(matches)) if i not in suppress_idx_set],
            dtype = int,
        )
        n_before = len(suppress_idx_set)
        suppress_idx_set |= _outline_survivors(
            remaining,
            ov_lons = ov_lons, ov_lats = ov_lats, ov_names = ov_names,
            snapshot_path = snapshot_path, radius_m = radius_m,
            name_similarity_threshold = name_similarity_threshold,
            test_bbox = test_bbox, name_cache = snap_norm_cache,
            verbose = verbose,
        )
        if verbose:
            print(
                f"    R1 suppressed (polygon outline, not by centroid): "
                f"{len(suppress_idx_set) - n_before}"
            )

    if not suppress_idx_set:
        return matches.copy(), 0

    suppress_idx_arr = np.fromiter(suppress_idx_set, dtype = int)
    keep_mask = np.ones(len(matches), dtype = bool)
    keep_mask[suppress_idx_arr] = False
    kept = matches.loc[keep_mask].reset_index(drop = True)
    return kept, int(len(suppress_idx_set))


def _outline_survivors(
    candidates: np.ndarray,
    *,
    ov_lons: np.ndarray,
    ov_lats: np.ndarray,
    ov_names: np.ndarray,
    snapshot_path: Path,
    radius_m: float,
    name_similarity_threshold: float,
    test_bbox: dict | None,
    name_cache: dict[str, str],
    verbose: bool,
) -> set[int]:
    """Indices in ``candidates`` with a same-name snapshot polygon whose
    outline lies within ``radius_m`` of the Overture point.

    Only named POLYGON / MULTIPOLYGON rows are loaded, restricted to the
    bounding box of the candidate points padded by the radius. A shapely
    STRtree prefilter on a latitude-aware degree box finds nearby polygons;
    the name gate runs before the exact distance, which is measured in an
    azimuthal equidistant projection centred on the Overture point (exact
    at the centre, so the 150 m gate holds anywhere in the US).
    """
    import shapely
    from pyproj import Transformer

    if len(candidates) == 0:
        return set()
    c_lons = ov_lons[candidates]
    c_lats = ov_lats[candidates]
    pad_lat = radius_m / 110_000.0
    pad_lon = radius_m / (
        110_000.0 * np.maximum(np.cos(np.deg2rad(np.abs(c_lats))), 0.05)
    )
    xmin = float(np.min(c_lons - pad_lon))
    xmax = float(np.max(c_lons + pad_lon))
    ymin = float(np.min(c_lats - pad_lat))
    ymax = float(np.max(c_lats + pad_lat))
    if test_bbox is not None:
        xmin = max(xmin, test_bbox["xmin"])
        xmax = min(xmax, test_bbox["xmax"])
        ymin = max(ymin, test_bbox["ymin"])
        ymax = min(ymax, test_bbox["ymax"])

    con = duckdb.connect()
    try:
        con.execute("INSTALL spatial; LOAD spatial;")
        polys = con.execute(f"""
            SELECT name, ST_AsWKB(geometry) AS wkb
            FROM read_parquet('{snapshot_path}')
            WHERE COALESCE(name, '') <> ''
              AND ST_GeometryType(geometry) IN ('POLYGON', 'MULTIPOLYGON')
              AND ST_XMax(geometry) >= {xmin} AND ST_XMin(geometry) <= {xmax}
              AND ST_YMax(geometry) >= {ymin} AND ST_YMin(geometry) <= {ymax}
        """).fetch_df()
    finally:
        con.close()
    if verbose:
        print(f"    Outline pass: {len(polys):,} named polygons in scope")
    if polys.empty:
        return set()

    geoms = shapely.from_wkb(
        [bytes(b) for b in polys["wkb"]]
    )
    poly_names = polys["name"].to_numpy()
    del polys
    tree = shapely.STRtree(geoms)
    boxes = shapely.box(
        c_lons - pad_lon, c_lats - pad_lat, c_lons + pad_lon, c_lats + pad_lat,
    )
    q_idx, p_idx = tree.query(boxes, predicate = "intersects")

    found: set[int] = set()
    n_measured = 0
    for qi, pi in zip(q_idx, p_idx):
        global_i = int(candidates[qi])
        if global_i in found:
            continue
        ov_name = ov_names[global_i]
        raw = poly_names[pi]
        if not ov_name or not raw:
            continue
        poly_name = name_cache.get(raw)
        if poly_name is None:
            poly_name = normalise_name(raw)
            name_cache[raw] = poly_name
        if not poly_name or (
            fuzz.token_set_ratio(ov_name, poly_name) < name_similarity_threshold
        ):
            continue
        lon, lat = float(c_lons[qi]), float(c_lats[qi])
        to_local = Transformer.from_crs(
            "EPSG:4326",
            f"+proj=aeqd +lat_0={lat} +lon_0={lon} +units=m +datum=WGS84",
            always_xy = True,
        )
        local = shapely.transform(
            geoms[pi],
            lambda xy, tr = to_local: np.column_stack(
                tr.transform(xy[:, 0], xy[:, 1])
            ),
        )
        n_measured += 1
        if shapely.distance(local, shapely.Point(0.0, 0.0)) <= radius_m:
            found.add(global_i)
    if verbose:
        print(
            f"    Outline pass: {len(q_idx):,} box hits, "
            f"{n_measured:,} same-name distances measured"
        )
    return found


# Audit column (name, pyarrow type) specs for the change-detection
# output. Types are pinned explicitly rather than inferred so that a
# streamed batch of mostly-null ghost columns can't infer an
# inconsistent (e.g. null) type across batches. ``ghost_id`` and
# ``event_type`` originate from ``large_string`` ghost columns but the
# legacy full-frame writer materialized them via object arrays, which
# pyarrow rendered as ``string``; keep that to stay byte-compatible with
# prior outputs.
_AUDIT_FIELD_SPECS = [
    ("shadow_matched", pa.bool_()),
    ("shadow_ghost_id", pa.string()),
    ("shadow_event_type", pa.string()),
    ("shadow_event_timestamp", pa.timestamp("ns", tz = "UTC")),
    ("shadow_score", pa.float64()),
    ("shadow_distance_m", pa.float64()),
    ("original_conf_mean", pa.float64()),
]


def _write_cd_output(
    *,
    baseline_path: Path,
    output_path: Path,
    keep_mask: np.ndarray,
    new_conf_mean: np.ndarray,
    new_conf_lower: np.ndarray,
    new_conf_upper: np.ndarray,
    shadow_matched: np.ndarray,
    shadow_ghost_id: np.ndarray,
    shadow_event_type: np.ndarray,
    shadow_event_timestamp: pd.Series,
    shadow_score: np.ndarray,
    shadow_distance_m: np.ndarray,
    original_conf_mean: np.ndarray,
    chunk_rows: int = 2_000_000,
    verbose: bool = True,
) -> int:
    """Stream ``baseline_path`` to ``output_path`` applying CD updates.

    The confidence columns are overwritten and the change-detection
    audit columns appended, one row-group batch at a time. Pass-through
    (Overture attribute) columns are copied straight from the on-disk
    batch, so peak memory is a single batch rather than the whole frame.
    Every update array is indexed in the original on-disk row order and
    length; ``keep_mask`` drops the unlabeled rows on the way out
    (mirroring ``drop_unlabeled``). Returns the number of rows written.
    """
    pf = pq.ParquetFile(str(baseline_path))
    base_schema = pf.schema_arrow
    # Preserve the GeoParquet ``geo`` schema metadata (geometry column +
    # CRS) so downstream gpd.read_parquet still recognizes the output.
    out_schema = pa.schema(
        list(base_schema)
        + [pa.field(name, typ) for name, typ in _AUDIT_FIELD_SPECS],
        metadata = base_schema.metadata,
    )

    ts_values = pd.Series(shadow_event_timestamp).reset_index(drop = True)
    conf_updates = (
        ("conf_mean", new_conf_mean),
        ("conf_lower", new_conf_lower),
        ("conf_upper", new_conf_upper),
    )
    written = 0
    offset = 0
    with pq.ParquetWriter(
        str(output_path), out_schema, compression = "zstd",
    ) as writer:
        for batch in pf.iter_batches(batch_size = chunk_rows):
            m = batch.num_rows
            s, e = offset, offset + m
            offset = e
            tbl = pa.Table.from_batches([batch], schema = batch.schema)
            # Overwrite the confidence columns in place (same positions).
            for col, arr in conf_updates:
                idx = tbl.schema.get_field_index(col)
                tbl = tbl.set_column(
                    idx, col, pa.array(arr[s:e], type = pa.float64())
                )
            # Append the audit columns, pinned to the fixed specs.
            tbl = tbl.append_column(
                "shadow_matched",
                pa.array(shadow_matched[s:e], type = pa.bool_()),
            )
            tbl = tbl.append_column(
                "shadow_ghost_id",
                pa.array(shadow_ghost_id[s:e], type = pa.string()),
            )
            tbl = tbl.append_column(
                "shadow_event_type",
                pa.array(shadow_event_type[s:e], type = pa.string()),
            )
            tbl = tbl.append_column(
                "shadow_event_timestamp",
                pa.array(
                    ts_values.iloc[s:e].to_numpy(dtype = "datetime64[ns]"),
                    type = pa.timestamp("ns", tz = "UTC"),
                ),
            )
            tbl = tbl.append_column(
                "shadow_score",
                pa.array(shadow_score[s:e], type = pa.float64()),
            )
            tbl = tbl.append_column(
                "shadow_distance_m",
                pa.array(shadow_distance_m[s:e], type = pa.float64()),
            )
            tbl = tbl.append_column(
                "original_conf_mean",
                pa.array(original_conf_mean[s:e], type = pa.float64()),
            )
            # Drop unlabeled rows for this batch.
            km = keep_mask[s:e]
            if not km.all():
                tbl = tbl.filter(pa.array(km))
            # Force the exact output schema (types + geo metadata) so the
            # writer accepts every batch identically.
            tbl = tbl.cast(out_schema)
            writer.write_table(tbl)
            written += tbl.num_rows
            del tbl, batch
            gc.collect()
    if verbose:
        print(f"  Wrote {written:,} rows to {output_path}")
    return written


def apply_shadow_match(
    conflated_path: Path,
    ghosts_path: Path,
    fitted_params_path: Path,
    output_path: Path,
    *,
    min_match_score: float,
    max_radius_m: float,
    default_radius_m: float,
    distance_weight: float,
    name_weight: float,
    type_weight: float,
    identifier_weight: float,
    default_delta: float,
    test_bbox: dict | None = None,
    rated_snapshot_path: Path | None = None,
    full_snapshot_path: Path | None = None,
    survivor_filter: dict | None = None,
    min_prior_name_match_score: float = 0.0,
    drop_unlabeled: bool = False,
    max_ghost_age_years: float | None = None,
    verbose: bool = True,
    review_path: Path | None = None,
) -> dict:
    """Post-process a conflated dataset with the change-detection penalty.

    Reads the baseline ``conflated.parquet``, runs a secondary match
    between its unmatched-Overture rows and the ghost dataset, applies
    ``conf_mean *= delta_group`` for each shadow match, attaches audit
    columns, and writes a new parquet at ``output_path``.

    Args:
        conflated_path: Existing baseline conflated parquet.
        ghosts_path: Output of ``scripts/conflation/build_ghosts.py``.
        fitted_params_path: ``fitted_params.csv`` from the chosen
            ``model_output`` run; supplies per-group δ.
        output_path: Where to write the change-detection conflated
            parquet.
        min_match_score, max_radius_m, default_radius_m,
        distance_weight, name_weight, type_weight, identifier_weight:
            Match-scoring controls; mirror the main conflation knobs.
        default_delta: Fallback δ for ghosts whose ``shared_label``
            isn't in ``fitted_params.csv``.
        test_bbox: If set, filter ghosts to this bbox before matching
            (useful for the Seattle A/B test so the matcher's
            candidate search isn't dominated by national-scale ghosts).
        rated_snapshot_path: Rated OSM snapshot; the survivor filter's
            candidate set when ``survivor_filter["use_full_snapshot"]``
            is false or ``full_snapshot_path`` is not given.
        full_snapshot_path: The full filtered ``osm_snapshot.parquet``
            (nodes + ways + relations); preferred survivor-filter
            candidate set when ``survivor_filter["use_full_snapshot"]``
            is true.
        survivor_filter: ``suppress_if_current_survivor`` config block
            (``enabled``, ``radius_m``, ``name_similarity_threshold``,
            ``use_full_snapshot``).
        min_prior_name_match_score: Threshold for the mandatory
            same-entity name gate (see ``find_shadow_matches``).
        max_ghost_age_years: Ghosts with an ``event_timestamp`` older
            than this are dropped before matching (``None`` keeps all).
        verbose: Print progress.

    Returns:
        Summary dict with shadow-match counts and elapsed timings.
    """
    if verbose:
        print(f"Reading conflated parquet from {conflated_path} ...")
    # Memory-bounded read: the change-detection computation only needs
    # geometry + the match/confidence columns. The other ~40 wide
    # Overture attribute columns are pass-through and get streamed
    # straight from disk to the output in ``_write_cd_output``, so the
    # full 49-column frame is never materialized at once. (A plain
    # gpd.read_parquet of the post-#787e131 baseline -- which restored
    # all Overture contact/address columns -- peaks ~22 GB and OOMs the
    # 24 GB WSL guest.)
    light_cols = [
        "geometry", "source", "shared_label", "name", "brand",
        "conf_mean", "conf_lower", "conf_upper",
    ]
    conflated = gpd.read_parquet(conflated_path, columns = light_cols)
    n0 = len(conflated)
    if verbose:
        print(f"  {n0:,} rows (light read of {len(light_cols)} cols)")

    # drop_unlabeled is applied as a boolean mask in the original on-disk
    # row order (not an index-resetting subset) so the per-row update
    # arrays stay positionally aligned with the baseline when the full
    # frame is streamed back out row-group by row-group.
    if drop_unlabeled:
        sl = conflated["shared_label"]
        keep_mask = (
            sl.notna() & (sl.astype(str).str.strip() != "")
        ).to_numpy()
    else:
        keep_mask = np.ones(n0, dtype = bool)
    n_drop = int((~keep_mask).sum())
    if drop_unlabeled and verbose:
        print(
            f"  {n_drop:,} rows without a shared_label will be dropped "
            f"-> {n0 - n_drop:,} written"
        )

    if verbose:
        print(f"Reading ghosts from {ghosts_path} ...")
    ghosts = gpd.read_parquet(ghosts_path)
    if verbose:
        print(f"  {len(ghosts):,} ghosts")

    if max_ghost_age_years is not None and max_ghost_age_years > 0:
        n_before = len(ghosts)
        ghosts = filter_ghosts_by_age(ghosts, max_ghost_age_years)
        if verbose:
            print(
                f"  Dropped {n_before - len(ghosts):,} ghosts older than "
                f"{max_ghost_age_years:g} years -> {len(ghosts):,}"
            )

    if test_bbox is not None:
        from shapely.geometry import box
        bbox_geom = box(
            test_bbox["xmin"], test_bbox["ymin"],
            test_bbox["xmax"], test_bbox["ymax"],
        )
        ghosts = ghosts[
            ghosts.geometry.within(bbox_geom)
        ].reset_index(drop = True)
        if verbose:
            print(
                f"  Filtered to test bbox: "
                f"{len(ghosts):,} ghosts"
            )

    delta_lookup, delta_default = load_delta_lookup(
        fitted_params_path, default_delta,
    )
    if verbose:
        print(
            f"Loaded delta lookup: {len(delta_lookup)} groups "
            f"(default = {delta_default:.4f})"
        )

    # Isolate the unmatched-Overture subset; this is the only segment
    # the change-detection pass touches.
    is_ov = conflated["source"].to_numpy() == "overture"
    # Only rows that survive drop_unlabeled are eligible, matching the
    # original "drop unlabeled first, then select Overture" ordering.
    ov_global_idx = np.where(is_ov & keep_mask)[0]
    if verbose:
        print(
            f"Unmatched Overture rows in baseline: "
            f"{len(ov_global_idx):,}"
        )

    if len(ov_global_idx) == 0 or len(ghosts) == 0:
        if verbose:
            print(
                "  Nothing to shadow-match; writing pass-through "
                "with audit columns."
            )
        matches = pd.DataFrame(
            columns = [
                "osm_idx", "overture_idx",
                "composite_score", "distance_m",
            ]
        )
    else:
        # ``find_shadow_matches`` expects an Overture-shaped GDF with
        # ``name``, ``brand``, ``shared_label``, geometry.
        unmatched_ov = conflated.iloc[ov_global_idx].reset_index(
            drop = True
        )
        if verbose:
            print("Running shadow match ...")
        matches = find_shadow_matches(
            unmatched_ov, ghosts,
            min_match_score = min_match_score,
            max_radius_m = max_radius_m,
            default_radius_m = default_radius_m,
            distance_weight = distance_weight,
            name_weight = name_weight,
            type_weight = type_weight,
            identifier_weight = identifier_weight,
            min_prior_name_match_score = min_prior_name_match_score,
            verbose = verbose,
            review_path = review_path,
        )
        if verbose:
            print(
                f"  Shadow matches (pre-survivor-filter): "
                f"{len(matches):,}"
            )

    # -- Current-OSM-survivor filter ----------------------------------
    n_survivor_dropped = 0
    survivor_snapshot_path: Path | None = None
    if survivor_filter and bool(survivor_filter.get("enabled", False)):
        use_full = bool(survivor_filter.get("use_full_snapshot", False))
        if use_full and full_snapshot_path is not None:
            survivor_snapshot_path = full_snapshot_path
        else:
            if use_full and verbose:
                print(
                    "  use_full_snapshot is set but no full snapshot path "
                    "was given; falling back to the rated snapshot."
                )
            survivor_snapshot_path = rated_snapshot_path
    if survivor_snapshot_path is not None and len(matches) > 0:
        if verbose:
            print("Applying current-OSM-survivor filter ...")
        matches, n_survivor_dropped = apply_current_survivor_filter(
            matches = matches,
            unmatched_overture = unmatched_ov,
            snapshot_path = survivor_snapshot_path,
            radius_m = float(survivor_filter.get("radius_m", 150)),
            name_similarity_threshold = float(
                survivor_filter.get("name_similarity_threshold", 70)
            ),
            test_bbox = test_bbox,
            measure_to_outline = bool(
                survivor_filter.get("measure_to_outline", False)
            ),
            verbose = verbose,
        )
        if verbose:
            print(
                f"  Shadow matches (post-survivor-filter): "
                f"{len(matches):,} (dropped {n_survivor_dropped})"
            )

    # -- Build audit columns -------------------------------------------
    n = len(conflated)
    shadow_matched = np.zeros(n, dtype = bool)
    shadow_ghost_id = np.full(n, None, dtype = object)
    shadow_event_type = np.full(n, None, dtype = object)
    shadow_event_timestamp = pd.Series(
        [pd.NaT] * n, dtype = "datetime64[ns, UTC]",
    )
    shadow_score = np.full(n, np.nan, dtype = np.float64)
    shadow_distance_m = np.full(n, np.nan, dtype = np.float64)
    original_conf_mean = conflated["conf_mean"].to_numpy().astype(
        np.float64
    ).copy()

    new_conf_mean = original_conf_mean.copy()
    new_conf_lower = conflated["conf_lower"].to_numpy().astype(
        np.float64
    ).copy()
    new_conf_upper = conflated["conf_upper"].to_numpy().astype(
        np.float64
    ).copy()

    if len(matches) > 0:
        # Map secondary-pass "osm_idx" (ghost row) and "overture_idx"
        # (row in the unmatched-Overture subset) back to global rows.
        ghost_row = matches["osm_idx"].to_numpy().astype(int)
        ov_sub_row = matches["overture_idx"].to_numpy().astype(int)
        target_global = ov_global_idx[ov_sub_row]

        ghost_id_arr = ghosts["ghost_id"].to_numpy()[ghost_row]
        event_type_arr = ghosts["event_type"].to_numpy()[ghost_row]
        event_ts_arr = ghosts["event_timestamp"].to_numpy()[ghost_row]
        ghost_label_arr = (
            ghosts["shared_label"].fillna("").astype(str).to_numpy()
        )[ghost_row]

        shadow_matched[target_global] = True
        shadow_ghost_id[target_global] = ghost_id_arr
        shadow_event_type[target_global] = event_type_arr
        shadow_event_timestamp.iloc[target_global] = (
            pd.to_datetime(event_ts_arr, utc = True, errors = "coerce")
        )
        shadow_score[target_global] = matches[
            "composite_score"
        ].to_numpy().astype(np.float64)
        shadow_distance_m[target_global] = matches[
            "distance_m"
        ].to_numpy().astype(np.float64)

        # Apply per-group penalty.
        deltas = np.array(
            [
                delta_lookup.get(lb, delta_default)
                if lb else delta_default
                for lb in ghost_label_arr
            ],
            dtype = np.float64,
        )
        new_conf_mean[target_global] = (
            original_conf_mean[target_global] * deltas
        )
        # Re-weighted probabilities lose their CI semantics.
        new_conf_lower[target_global] = np.nan
        new_conf_upper[target_global] = np.nan

    # -- Summary scalars are derived now, while pre- and post-penalty
    # conf_mean views are both still alive. Lengths are captured here
    # so we can free the heavy intermediates before the parquet write.
    mean_penalty_factor = (
        float(
            (new_conf_mean[shadow_matched]
             / np.where(
                 original_conf_mean[shadow_matched] == 0, 1,
                 original_conf_mean[shadow_matched],
             )
            ).mean()
        )
        if shadow_matched.any() else float("nan")
    )
    n_ghosts_in = int(len(ghosts))
    n_shadow_matches = int(len(matches))

    # Free the light computation frame and matcher scratch. The heavy
    # pass-through columns were never loaded here -- they are streamed
    # straight off disk in ``_write_cd_output`` below.
    del ghosts, matches, conflated
    if "unmatched_ov" in locals():
        del unmatched_ov  # noqa: F821 -- only bound in the else branch
    gc.collect()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    if verbose:
        print(f"Writing {output_path} ...")

    # Stream the full baseline back out row-group by row-group, applying
    # the recomputed confidence + audit columns per batch and dropping
    # the unlabeled rows. Peak memory is a single batch of pass-through
    # columns, not the full 49-column frame -- this is what keeps the
    # post-#787e131 (wide) baseline under the 24 GB WSL cap.
    _write_cd_output(
        baseline_path = conflated_path,
        output_path = output_path,
        keep_mask = keep_mask,
        new_conf_mean = new_conf_mean,
        new_conf_lower = new_conf_lower,
        new_conf_upper = new_conf_upper,
        shadow_matched = shadow_matched,
        shadow_ghost_id = shadow_ghost_id,
        shadow_event_type = shadow_event_type,
        shadow_event_timestamp = shadow_event_timestamp,
        shadow_score = shadow_score,
        shadow_distance_m = shadow_distance_m,
        original_conf_mean = original_conf_mean,
        chunk_rows = 2_000_000,
        verbose = verbose,
    )
    del (
        new_conf_mean, new_conf_lower, new_conf_upper,
        shadow_matched, shadow_ghost_id, shadow_event_type,
        shadow_event_timestamp, shadow_score, shadow_distance_m,
        original_conf_mean,
    )
    gc.collect()

    summary = {
        "n_total": int(keep_mask.sum()),
        "n_unmatched_overture": int(len(ov_global_idx)),
        "n_ghosts": n_ghosts_in,
        "n_shadow_matches": n_shadow_matches,
        "n_survivor_dropped": int(n_survivor_dropped),
        "mean_penalty_factor": mean_penalty_factor,
    }

    # Confirm read-back schema integrity.
    if verbose:
        sch = pq.read_schema(output_path)
        missing = [c for c in SHADOW_AUDIT_COLUMNS if c not in sch.names]
        if missing:
            print(
                f"  WARNING: audit columns missing from output: "
                f"{missing}"
            )

    gc.collect()
    return summary
