#   -------------------------------------------------------------
#   Copyright (c) Henry Spatial Analysis. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root.
#   -------------------------------------------------------------
"""
Spatial candidate matching and scoring for POI conflation.

1. ``find_spatial_candidates`` — BallTree-based radius search to find
   nearby (OSM, Overture) pairs within category-specific thresholds.
2. ``compute_match_scores`` — multi-component scoring (distance, name,
   type taxonomy, identifiers) for each candidate pair.
3. ``select_best_matches`` — greedy one-to-one assignment above a
   minimum composite score.
4. ``find_and_score_matches_chunked`` — KD-tree-bisection driver that
   runs the above three functions per spatial chunk with a buffer
   overlap, reconciling matches across chunks via the OSM-anchored
   emit rule and per-Overture max-score dedup.
"""
from __future__ import annotations

import gc
import json
import re
import shutil
import tempfile
import time
import warnings
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import shapely
from rapidfuzz import fuzz
from sklearn.neighbors import BallTree

from openpois.conflation.chunking import (
    ChunkSpec,
    assign_primary_chunk,
    bbox_mask,
    compute_chunks,
    extract_centroids_lonlat,
    lonlat_to_latlon_rad,
)
from openpois.conflation.ghost_osm import normalise_name
from openpois.conflation.outlines import OsmOutlines

EARTH_RADIUS_M = 6_371_000.0

_MATCH_PART_COLS = [
    "osm_idx",
    "overture_idx",
    "distance_m",
    "distance_score",
    "name_score",
    "type_score",
    "identifier_score",
    "composite_score",
]


@dataclass(frozen = True)
class MatchOptions:
    """Optional matching rules. The defaults are the rules in production.

    See ``conflation.match_options`` in config.yaml and docs/match-scoring.md.
    """

    # #68: a pair without any name to compare gives the name weight to its other
    # components, and has its own limit. Pairs are still *ranked* on the score with
    # the neutral 0.5, so an unnamed place never takes a record from a named one.
    redistribute_missing_name: bool = False
    min_match_score_unnamed: float = 0.8333
    # #69: an agreeing identifier counts less, the more places share its value.
    weigh_identifiers_by_rarity: bool = False
    # #57: big-store labels. A pair with such a label on both sides and nearly the
    # same whole name is measured to the building's outline. Empty = off.
    outline_labels: tuple = ()
    outline_min_name_ratio: float = 80.0
    # How far beyond the label's radius the outline may reach.
    outline_max_extent_m: float = 250.0
    # #56: refuse a pair of different labels when the Overture point lies inside a
    # large OSM site and the whole names differ.
    refuse_site_parts: bool = False
    site_labels: tuple = ("Hospital", "University", "School", "Hotel", "Campground")
    site_min_area_m2: float = 10_000.0
    site_min_name_ratio: float = 60.0

    @property
    def needs_outlines(self) -> bool:
        return bool(self.outline_labels) or self.refuse_site_parts

    @classmethod
    def from_config(cls, block: dict | None) -> "MatchOptions":
        """Build from the ``conflation.match_options`` block; unknown keys raise."""
        block = dict(block or {})
        for key in ("outline_labels", "site_labels"):
            if key in block:
                block[key] = tuple(block[key] or ())
        return cls(**block)


# -----------------------------------------------------------------
# Spatial candidate search
# -----------------------------------------------------------------


def _extract_centroids_rad(geom_array) -> np.ndarray:
    """
    Extract (lat_rad, lon_rad) from a geometry array.

    BallTree with ``metric='haversine'`` expects [lat, lon] in
    radians. We suppress the geographic CRS centroid warning since
    we only need approximate centroids for radius search.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", "Geometry is in a geographic CRS"
        )
        centroids = shapely.centroid(geom_array)

    x = shapely.get_x(centroids)
    y = shapely.get_y(centroids)
    return np.column_stack([np.deg2rad(y), np.deg2rad(x)])


def find_spatial_candidates(
    osm_geom,
    overture_geom,
    osm_radii_m: np.ndarray,
    max_radius_m: float = 200.0,
    chunk_size: int = 500_000,
    osm_centroids_rad: np.ndarray | None = None,
    overture_centroids_rad: np.ndarray | None = None,
    osm_extent_m: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Find spatially proximate (OSM, Overture) candidate pairs.

    Builds a single BallTree on Overture centroids and queries it
    in chunks of OSM centroids to control memory.

    Args:
        osm_geom: OSM geometry array (GeoSeries.values or similar).
        overture_geom: Overture geometry array.
        osm_radii_m: Per-OSM-POI match radius in meters.
        max_radius_m: Global upper bound on search radius.
        chunk_size: Number of OSM rows to query per batch.
        osm_centroids_rad: Precomputed OSM centroid array shaped
            ``(n_osm, 2)`` with (lat_rad, lon_rad). When provided,
            skips re-extracting from ``osm_geom``. Useful when the
            caller iterates chunks and has already computed full-
            dataset centroids; pass the subset corresponding to
            ``osm_geom`` here.
        overture_centroids_rad: Precomputed Overture centroid array
            in (lat_rad, lon_rad). Same semantics as above.
        osm_extent_m: Per-OSM-POI metres added to the (capped) search radius,
            for areas that are then measured to their outline.

    Returns:
        DataFrame with columns: osm_idx, overture_idx, distance_m.
    """
    overture_coords = (
        overture_centroids_rad
        if overture_centroids_rad is not None
        else _extract_centroids_rad(overture_geom)
    )
    tree = BallTree(overture_coords, metric = "haversine")

    osm_coords = (
        osm_centroids_rad
        if osm_centroids_rad is not None
        else _extract_centroids_rad(osm_geom)
    )
    # Clip radii to max and convert to radians once
    search_m = np.minimum(osm_radii_m, max_radius_m)
    if osm_extent_m is not None:
        search_m = search_m + osm_extent_m
    osm_radii_rad = search_m / EARTH_RADIUS_M
    n_osm = len(osm_coords)

    all_osm = []
    all_ov = []
    all_dist = []

    for start in range(0, n_osm, chunk_size):
        end = min(start + chunk_size, n_osm)
        chunk_coords = osm_coords[start:end]
        chunk_radii_rad = osm_radii_rad[start:end]

        # Pass per-POI radii so the BallTree only returns
        # neighbours within each POI's actual radius — avoids
        # the huge over-query from using max_radius for all.
        ind, dist = tree.query_radius(
            chunk_coords,
            r = chunk_radii_rad,
            return_distance = True,
        )

        for local_i in range(len(chunk_coords)):
            ov_idx = ind[local_i]
            if len(ov_idx) > 0:
                global_i = start + local_i
                d_m = dist[local_i] * EARTH_RADIUS_M
                all_osm.append(
                    np.full(
                        len(ov_idx), global_i,
                        dtype = np.int64,
                    )
                )
                all_ov.append(
                    ov_idx.astype(np.int64)
                )
                all_dist.append(d_m)

    if not all_osm:
        return pd.DataFrame(
            columns = ["osm_idx", "overture_idx", "distance_m"]
        )
    return pd.DataFrame(
        {
            "osm_idx": np.concatenate(all_osm),
            "overture_idx": np.concatenate(all_ov),
            "distance_m": np.concatenate(all_dist),
        }
    )


# -----------------------------------------------------------------
# Name scoring (vectorized)
# -----------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"\s+")


def _normalize_name(s) -> str:
    """Lowercase, strip, collapse whitespace."""
    if s is None or pd.isna(s):
        return ""
    s = str(s).lower().strip()
    return _WHITESPACE_RE.sub(" ", s)


def _normalize_name_array(arr: np.ndarray) -> np.ndarray:
    """Normalize an array of names. Vectorized via list comp."""
    return np.array(
        [_normalize_name(v) for v in arr], dtype = object,
    )


def _batch_token_set_ratio(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
) -> np.ndarray:
    """
    Compute token_set_ratio / 100 for paired arrays.

    Returns NaN where either side is empty.
    """
    n = len(a_arr)
    scores = np.full(n, np.nan, dtype = np.float64)
    for i in range(n):
        if a_arr[i] and b_arr[i]:
            scores[i] = fuzz.token_set_ratio(
                a_arr[i], b_arr[i]
            ) / 100.0
    return scores


def compute_name_scores(
    osm_names: np.ndarray,
    osm_brands: np.ndarray,
    overture_names: np.ndarray,
    overture_brands: np.ndarray,
    osm_idx: np.ndarray,
    overture_idx: np.ndarray,
    chunk_size: int = 2_000_000,
    missing_score: float = 0.5,
) -> np.ndarray:
    """
    Compute name match score for each candidate pair.

    Pre-normalizes source arrays once (~15M strings), then scores
    in chunks to limit peak memory. Takes the max of up to 4
    comparisons (name-name, brand-brand, name-brand cross).
    Returns ``missing_score`` (0.5, neutral) when all are null.
    """
    # Normalize source arrays once (15M total, not 80M indexed)
    norm_on = _normalize_name_array(osm_names)
    norm_ob = _normalize_name_array(osm_brands)
    norm_vn = _normalize_name_array(overture_names)
    norm_vb = _normalize_name_array(overture_brands)

    n = len(osm_idx)
    scores = np.empty(n, dtype = np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        oi = osm_idx[start:end]
        vi = overture_idx[start:end]

        on = norm_on[oi]
        ob = norm_ob[oi]
        vn = norm_vn[vi]
        vb = norm_vb[vi]

        s1 = _batch_token_set_ratio(on, vn)
        s2 = _batch_token_set_ratio(ob, vb)
        s3 = _batch_token_set_ratio(on, vb)
        s4 = _batch_token_set_ratio(ob, vn)

        stacked = np.column_stack([s1, s2, s3, s4])
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", "All-NaN slice", RuntimeWarning
            )
            chunk_scores = np.nanmax(stacked, axis = 1)
        scores[start:end] = np.where(
            np.isnan(chunk_scores), missing_score, chunk_scores
        )

    del norm_on, norm_ob, norm_vn, norm_vb
    return scores


# -----------------------------------------------------------------
# Type taxonomy scoring (vectorized)
# -----------------------------------------------------------------


def compute_type_scores(
    osm_shared_labels: np.ndarray,
    overture_shared_labels: np.ndarray,
    osm_l0_bits: np.ndarray,
    overture_l0_bits: np.ndarray,
    osm_idx: np.ndarray,
    overture_idx: np.ndarray,
    affinity_index: dict[str, int] | None = None,
    affinity_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """
    Score how well the POI types match between OSM and Overture.

    With an affinity table (``affinity_index`` / ``affinity_matrix`` from
    ``taxonomy.build_affinity_matrix``), the score is the derived similarity
    of the two labels: 1.0 for identical labels, a value in (0, 1) for labels
    the Overture hierarchy or the identifier-confirmed confusion data show to
    be related, 0 otherwise. See docs/type-affinity-metric.md.

    Without a table, falls back to the legacy tiers — exact match 1.0, L0
    bitmask overlap 0.5, else 0.0 — so the matcher still runs before the table
    has been built.
    """
    o_labels = osm_shared_labels[osm_idx]
    v_labels = overture_shared_labels[overture_idx]

    scores = np.zeros(len(osm_idx), dtype = np.float64)
    both_present = (o_labels != "") & (v_labels != "")

    if affinity_matrix is not None and affinity_index:
        # Map labels to matrix rows/cols; -1 marks a label the table omits.
        o_pos = np.array(
            [affinity_index.get(lb, -1) for lb in o_labels], dtype = np.int32,
        )
        v_pos = np.array(
            [affinity_index.get(lb, -1) for lb in v_labels], dtype = np.int32,
        )
        known = both_present & (o_pos >= 0) & (v_pos >= 0)
        if known.any():
            scores[known] = affinity_matrix[o_pos[known], v_pos[known]]
        # A label missing from the table still scores full marks against
        # itself (e.g. an OSM-only label such as Car Rental).
        missing_exact = both_present & ~known & (o_labels == v_labels)
        scores[missing_exact] = 1.0
        return scores

    # --- legacy fallback ------------------------------------------------
    exact = both_present & (o_labels == v_labels)
    scores[exact] = 1.0

    not_exact = ~exact
    if not_exact.any():
        o_bits = osm_l0_bits[osm_idx[not_exact]]
        v_bits = overture_l0_bits[overture_idx[not_exact]]
        broad = (o_bits & v_bits) != 0
        idx = np.where(not_exact)[0]
        scores[idx[broad]] = 0.5

    return scores


# -----------------------------------------------------------------
# Identifier scoring
# -----------------------------------------------------------------


_NON_DIGIT_RE = re.compile(r"\D+")
_URL_SCHEME_RE = re.compile(r"^\s*https?://")
_URL_WWW_RE = re.compile(r"^www\.")
_WIKIDATA_RE = re.compile(r"^Q[1-9][0-9]*$")


def normalize_website(value) -> str:
    """Reduce a URL to a comparable host+path.

    Lowercases, drops the scheme and a leading ``www.``, cuts any query
    string or fragment, and strips trailing slashes. The query string
    matters: Overture carries campaign-tagged URLs such as
    ``westernunion.com/?utm_source=bingmaps&utm_medium=pml-yex`` that
    would never equal OSM's plain ``westernunion.com``.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip().lower()
    text = _URL_SCHEME_RE.sub("", text)
    text = _URL_WWW_RE.sub("", text)
    for cut in ("?", "#"):
        pos = text.find(cut)
        if pos >= 0:
            text = text[:pos]
    return text.rstrip("/").strip()


def normalize_wikidata(value) -> str:
    """Normalize a Wikidata entity id, or '' if it is not a valid Q-id.

    OSM's ``brand:wikidata`` and Overture's ``brand.wikidata`` both hold
    Q-ids (``Q38076``). Case and stray whitespace vary; anything that is
    not a well-formed Q-id is discarded rather than compared, so a
    malformed value cannot produce a spurious agreement.
    """
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = str(value).strip().upper()
    return text if _WIKIDATA_RE.match(text) else ""


def normalize_phone(value) -> str:
    """Reduce to the last 10 digits (US NANP), or '' if too short."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    digits = _NON_DIGIT_RE.sub("", str(value))
    return digits[-10:] if len(digits) >= 10 else ""


_DOMAIN_EXTRACTOR = None


@lru_cache(maxsize = 200_000)
def registrable_domain(website: str) -> str:
    """The registrable domain of a normalized website (``stores.aldi.us/x``
    -> ``aldi.us``), from the public suffix list bundled with ``tldextract``.

    No network fetch: the bundled snapshot is used as is. Falls back to the
    host itself when the suffix list cannot place it (an IP address, say).
    """
    global _DOMAIN_EXTRACTOR
    if not website:
        return ""
    if _DOMAIN_EXTRACTOR is None:
        import tldextract
        _DOMAIN_EXTRACTOR = tldextract.TLDExtract(
            suffix_list_urls = (), cache_dir = None,
        )
    host = website.split("/", 1)[0]
    domain = _DOMAIN_EXTRACTOR(host).top_domain_under_public_suffix
    return domain or host


def mask_widely_shared(arr: np.ndarray | None, max_holders: int | None) -> np.ndarray | None:
    """Blank (``""``) every normalized identifier held by more than
    ``max_holders`` rows of ``arr``.

    A phone held by thousands of POIs (Aldi's corporate 855-955-2534 in
    Overture) identifies a chain, not a place, so it carries no evidence
    about a candidate pair either way: blanking it makes the pair not
    comparable on that kind rather than a disagreement. ``None`` disables.
    """
    if arr is None or max_holders is None:
        return arr
    present = arr[arr != ""]
    if len(present) == 0:
        return arr
    values, counts = np.unique(present.astype(str), return_counts = True)
    shared = set(values[counts > max_holders])
    if not shared:
        return arr
    out = arr.copy()
    out[np.isin(arr.astype(str), list(shared))] = ""
    return out


_IDENTIFIER_NORMALIZERS = {
    "website": normalize_website,
    "phone": normalize_phone,
    "wikidata": normalize_wikidata,
}


def normalize_identifier_array(arr: np.ndarray, kind: str) -> np.ndarray:
    """Normalize a whole array of websites, phones or Wikidata ids."""
    try:
        fn = _IDENTIFIER_NORMALIZERS[kind]
    except KeyError:
        raise ValueError(
            f"unknown identifier kind {kind!r}; expected one of "
            f"{sorted(_IDENTIFIER_NORMALIZERS)}"
        ) from None
    return np.array([fn(v) for v in arr], dtype = object)


def identifier_rarity(
    osm_arr: np.ndarray | None, overture_arr: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """How much a value says about *one place*: ``1 / (1 + log10 holders)`` per row.

    ``holders`` is the larger of the numbers of OSM and Overture rows with the same
    normalized value. A value on one place gives 1, on 10 places 0.5, on 34,000
    places 0.18. Count over the full tables, never over one chunk.
    """
    if osm_arr is None or overture_arr is None:
        return None
    sides = [pd.Series(a, dtype = object) for a in (osm_arr, overture_arr)]
    counts = [s[s != ""].value_counts() for s in sides]
    holders = pd.concat(counts, axis = 1).max(axis = 1).clip(lower = 1)
    rarity = 1.0 / (1.0 + np.log10(holders.astype(float)))
    return tuple(
        s.map(rarity).fillna(1.0).to_numpy(dtype = np.float32) for s in sides
    )


def _pair_rarity(
    kinds: list[tuple], osm_idx: np.ndarray, overture_idx: np.ndarray,
) -> np.ndarray:
    """Weight in [0, 1] of each pair's identifier evidence.

    ``kinds`` holds (rarity or None, agreement mask) per kind. A pair takes its
    strongest agreeing value. A disagreement keeps its full weight: two gas stations
    with the websites of two chains differ, however many places each chain has.
    """
    weight = np.zeros(len(osm_idx))
    for rarity, agree in kinds:
        value = 1.0 if rarity is None else np.minimum(
            rarity[0][osm_idx], rarity[1][overture_idx],
        )
        weight = np.where(agree, np.maximum(weight, value), weight)
    return np.where(weight > 0, weight, 1.0)


def compute_identifier_scores(
    osm_websites: np.ndarray,
    osm_phones: np.ndarray,
    osm_wikidata: np.ndarray,
    overture_websites: np.ndarray,
    overture_phones: np.ndarray,
    overture_wikidata: np.ndarray,
    osm_idx: np.ndarray,
    overture_idx: np.ndarray,
    same_domain_websites_comparable: bool = True,
    rarity: dict | None = None,
) -> tuple:
    """
    Score shared identifiers, and report where the comparison was possible.

    Inputs are expected pre-normalized (see ``normalize_identifier_array``),
    with ``""`` marking absent.

    A pair is *comparable* when any one identifier kind — website, phone or
    Wikidata brand id — is present on both sides. Only then does the
    subscore carry information, which is why the caller reweights per pair
    rather than folding a neutral constant into every composite.

    The subscore is binary: 1.0 if any comparable kind agrees, 0.0
    otherwise. Agreement on one kind is enough even if another disagrees,
    since a match on a strong identifier is evidence and a mismatch on a
    second (a branch phone against a head-office number, say) is not
    counter-evidence of equal weight.

    Any of the six arrays may be None — a snapshot lacking that field
    simply contributes no comparability.

    With ``same_domain_websites_comparable=False``, two different websites
    on the same registrable domain are *not* comparable: they are two pages
    of one site, and a chain that moves its store pages
    (``stores.aldi.us/...`` to ``aldi.us/store/...``, Overture 2026-11-18.0)
    would otherwise turn every pair into a disagreement. Equal websites
    still agree, and websites on different registrable domains still
    disagree.

    Returns ``(scores, comparable)``, or with ``rarity`` (kind ->
    ``identifier_rarity``) ``(scores, comparable, weight)``.
    """
    n = len(osm_idx)
    kinds = []
    scores = np.zeros(n, dtype = np.float64)
    comparable = np.zeros(n, dtype = bool)

    for kind, osm_arr, ov_arr in (
        ("website", osm_websites, overture_websites),
        ("phone", osm_phones, overture_phones),
        ("wikidata", osm_wikidata, overture_wikidata),
    ):
        if osm_arr is None or ov_arr is None:
            continue
        left = osm_arr[osm_idx]
        right = ov_arr[overture_idx]
        both = (left != "") & (right != "")
        if not both.any():
            continue
        agree = both & (left == right)
        if kind == "website" and not same_domain_websites_comparable:
            differ = np.flatnonzero(both & ~agree)
            same_site = np.array(
                [
                    registrable_domain(left[i]) == registrable_domain(right[i])
                    for i in differ
                ],
                dtype = bool,
            )
            both = both.copy()
            both[differ[same_site]] = False
        comparable |= both
        scores[agree] = 1.0
        if rarity is not None:
            kinds.append((rarity.get(kind), agree))

    if rarity is not None:
        return scores, comparable, _pair_rarity(kinds, osm_idx, overture_idx)
    return scores, comparable


# -----------------------------------------------------------------
# Composite scoring
# -----------------------------------------------------------------


def compute_match_scores(
    candidates: pd.DataFrame,
    osm_names: np.ndarray,
    osm_brands: np.ndarray,
    overture_names: np.ndarray,
    overture_brands: np.ndarray,
    osm_shared_labels: np.ndarray,
    overture_shared_labels: np.ndarray,
    osm_radii_m: np.ndarray,
    osm_l0_bits: np.ndarray,
    overture_l0_bits: np.ndarray,
    distance_weight: float = 0.25,
    name_weight: float = 0.30,
    type_weight: float = 0.25,
    identifier_weight: float = 0.20,
    score_chunk_size: int = 2_000_000,
    affinity_index: dict[str, int] | None = None,
    affinity_matrix: np.ndarray | None = None,
    osm_websites: np.ndarray | None = None,
    osm_phones: np.ndarray | None = None,
    osm_wikidata: np.ndarray | None = None,
    overture_websites: np.ndarray | None = None,
    overture_phones: np.ndarray | None = None,
    overture_wikidata: np.ndarray | None = None,
    id_weights: tuple[float, float, float, float] | None = None,
    no_id_weights: tuple[float, float, float, float] | None = None,
    same_domain_websites_comparable: bool = True,
    options: MatchOptions = MatchOptions(),
    rarity: dict | None = None,
) -> pd.DataFrame:
    """
    Compute composite match scores for all candidate pairs.

    Name and type scoring are processed in chunks of
    ``score_chunk_size`` pairs to limit peak memory.

    Returns the candidates DataFrame with added score columns:
    distance_score, name_score, type_score, identifier_score,
    composite_score. With ``options.redistribute_missing_name`` also
    ``unnamed`` (no names to compare) and ``rank_score``, the composite with a
    neutral name score, which orders the selection.
    """
    osm_idx = candidates["osm_idx"].to_numpy()
    overture_idx = candidates["overture_idx"].to_numpy()
    distance_m = candidates["distance_m"].to_numpy()
    n = len(candidates)

    # Fall back to the flat scalar weights when the caller does not supply
    # the two per-pair sets (keeps older callers and tests working).
    if no_id_weights is None:
        no_id_weights = (
            distance_weight, name_weight, type_weight, identifier_weight,
        )
    if id_weights is None:
        id_weights = no_id_weights

    # A) Distance score (cheap vectorized arithmetic)
    pair_radii = osm_radii_m[osm_idx]
    distance_score = np.clip(
        1.0 - (distance_m / pair_radii), 0.0, 1.0
    )
    del pair_radii

    # B) Name score (chunked internally)
    name_score = compute_name_scores(
        osm_names, osm_brands,
        overture_names, overture_brands,
        osm_idx, overture_idx,
        chunk_size = score_chunk_size,
        missing_score = np.nan,
    )
    unnamed = np.isnan(name_score)
    name_score[unnamed] = 0.5

    # C) Type taxonomy score (chunked to limit string arrays)
    type_score = np.empty(n, dtype = np.float64)
    for start in range(0, n, score_chunk_size):
        end = min(start + score_chunk_size, n)
        type_score[start:end] = compute_type_scores(
            osm_shared_labels, overture_shared_labels,
            osm_l0_bits, overture_l0_bits,
            osm_idx[start:end],
            overture_idx[start:end],
            affinity_index = affinity_index,
            affinity_matrix = affinity_matrix,
        )

    # D) Identifier score, plus the mask of pairs where the comparison
    #    was actually possible (both sides carry a website or a phone).
    identifier_score, identifier_comparable, *identifier_weight_share = (
        compute_identifier_scores(
            osm_websites, osm_phones, osm_wikidata,
            overture_websites, overture_phones, overture_wikidata,
            osm_idx, overture_idx,
            same_domain_websites_comparable = same_domain_websites_comparable,
            rarity = rarity,
        )
    )

    # Per-pair weights. Identifier evidence is decisive when present but
    # missing on ~5 of 6 pairs (OSM carries a website on 17% of rows), so a
    # fixed identifier weight would spend score mass on a blank for most
    # candidates. Where both sides have an identifier we redistribute toward
    # it; where they do not, its weight goes back to the other components
    # rather than being multiplied by a neutral constant.
    if identifier_comparable.any():
        composite = np.empty(n, dtype = np.float64)
        for mask, weights in (
            (identifier_comparable, id_weights),
            (~identifier_comparable, no_id_weights),
        ):
            if not mask.any():
                continue
            w_dist, w_name, w_type, w_id = weights
            composite[mask] = (
                w_dist * distance_score[mask]
                + w_name * name_score[mask]
                + w_type * type_score[mask]
                + w_id * identifier_score[mask]
            )
    else:
        w_dist, w_name, w_type, w_id = no_id_weights
        composite = (
            w_dist * distance_score
            + w_name * name_score
            + w_type * type_score
            + w_id * identifier_score
        )

    if identifier_weight_share:
        # Between the two weight sets: a unique value counts in full, a value on
        # thousands of places leaves the score almost as if there were none.
        share = identifier_weight_share[0]
        without = (
            no_id_weights[0] * distance_score + no_id_weights[1] * name_score
            + no_id_weights[2] * type_score
        ) / sum(no_id_weights[:3])
        composite = np.where(
            identifier_comparable, share * composite + (1.0 - share) * without,
            composite,
        )

    if options.redistribute_missing_name:
        candidates["rank_score"] = composite
        candidates["unnamed"] = unnamed
        w_name = np.where(identifier_comparable, id_weights[1], no_id_weights[1])
        composite = np.where(
            unnamed, (composite - w_name * 0.5) / (1.0 - w_name), composite,
        )

    # Mutate in place to avoid copying the full DataFrame
    candidates["distance_score"] = distance_score
    candidates["name_score"] = name_score
    candidates["type_score"] = type_score
    candidates["identifier_score"] = identifier_score
    candidates["composite_score"] = composite
    return candidates


# -----------------------------------------------------------------
# Best-match selection (greedy one-to-one)
# -----------------------------------------------------------------


def source_id_order(ids) -> np.ndarray:
    """Each element's position when ``ids`` are sorted (ties by position).

    Pass OSM keys as ``"<type>/<id>"`` strings or any sortable values.
    """
    ids = pd.Series(np.asarray(ids, dtype = object)).astype(str).to_numpy()
    order = np.argsort(ids, kind = "stable")
    rank = np.empty(len(ids), dtype = np.int64)
    rank[order] = np.arange(len(ids), dtype = np.int64)
    return rank


def select_best_matches(
    scored: pd.DataFrame,
    min_score: float = 0.67,
    osm_order: np.ndarray | None = None,
    overture_order: np.ndarray | None = None,
    min_score_unnamed: float | None = None,
) -> pd.DataFrame:
    """
    Greedy one-to-one matching above a minimum composite score.

    Sorts candidates by composite_score descending, then distance
    ascending, then by each POI's position in source-id order
    (``osm_order`` / ``overture_order``, indexed like ``osm_idx`` /
    ``overture_idx``; the row indices when omitted), then iterates:
    assign each pair if neither the OSM POI nor the Overture POI has
    been assigned yet. The full sort key makes ties independent of
    input row order, which changes from release to release.

    When ``scored`` has ``unnamed`` and ``rank_score`` columns
    (``MatchOptions.redistribute_missing_name``), unnamed pairs use
    ``min_score_unnamed`` and all pairs are ordered by ``rank_score``.

    Returns:
        DataFrame of selected matches with all score columns.
    """
    limit = min_score
    if min_score_unnamed is not None and "unnamed" in scored.columns:
        limit = np.where(scored["unnamed"], min_score_unnamed, min_score)
    above = scored[scored["composite_score"] >= limit].copy()
    if above.empty:
        return above

    oi_all = above["osm_idx"].to_numpy()
    vi_all = above["overture_idx"].to_numpy()
    osm_rank = oi_all if osm_order is None else np.asarray(osm_order)[oi_all]
    ov_rank = vi_all if overture_order is None else np.asarray(overture_order)[vi_all]
    order = np.lexsort((
        ov_rank,
        osm_rank,
        above["distance_m"].to_numpy(),
        -above[
            "rank_score" if "rank_score" in above.columns else "composite_score"
        ].to_numpy(),
    ))
    above = above.iloc[order].reset_index(drop = True)

    used_osm: set[int] = set()
    used_overture: set[int] = set()
    keep = []

    osm_arr = above["osm_idx"].to_numpy()
    ov_arr = above["overture_idx"].to_numpy()
    for i in range(len(above)):
        oi = int(osm_arr[i])
        vi = int(ov_arr[i])
        if oi not in used_osm and vi not in used_overture:
            keep.append(i)
            used_osm.add(oi)
            used_overture.add(vi)

    return above.iloc[keep].reset_index(drop = True)


# -----------------------------------------------------------------
# Chunked driver
# -----------------------------------------------------------------


_MATCH_PART_DTYPES = {
    "osm_idx": np.int32,
    "overture_idx": np.int32,
    "distance_m": np.float32,
    "distance_score": np.float32,
    "name_score": np.float32,
    "type_score": np.float32,
    "identifier_score": np.float32,
    "composite_score": np.float32,
    # What the selection ranked on; equals composite_score unless
    # MatchOptions.redistribute_missing_name is on. Dropped by the dedup.
    "rank_score": np.float32,
    # Position of the OSM POI in source-id order: the cross-chunk dedup's
    # final tie-break. Dropped by the dedup.
    "osm_order": np.int64,
}


def _empty_match_part() -> pd.DataFrame:
    """Empty DataFrame with the canonical match-part schema/dtypes."""
    return pd.DataFrame(
        {col: np.array([], dtype = dt)
         for col, dt in _MATCH_PART_DTYPES.items()}
    )


def whole_name_ratios(names_a, names_b) -> np.ndarray:
    """0-100 similarity of whole names (``token_sort_ratio``), NaN if one is missing.

    The matcher's own name score is 1.0 when one name contains the other. That suits
    "Safeway" / "Safeway Pharmacy" spelling variants, but a part is named after its
    site in just that way ("Target" / "Target Optical").
    """
    cache: dict = {}

    def norm(raw):
        if not isinstance(raw, str):
            return ""
        if raw not in cache:
            cache[raw] = normalise_name(raw)
        return cache[raw]

    pairs = [(norm(a), norm(b)) for a, b in zip(names_a, names_b)]
    return np.array(
        [fuzz.token_sort_ratio(a, b) if a and b else np.nan for a, b in pairs],
        dtype = float,
    )


@dataclass(frozen = True)
class _ChunkPairs:
    """One chunk's arrays, so the outline rules can look up a candidate's sides."""

    outlines: OsmOutlines
    osm_global_idx: np.ndarray
    overture_lonlat: np.ndarray
    osm_names: np.ndarray
    overture_names: np.ndarray
    osm_labels: np.ndarray
    overture_labels: np.ndarray

    def sides(self, candidates: pd.DataFrame, rows: np.ndarray) -> tuple:
        osm_idx = candidates["osm_idx"].to_numpy()[rows]
        return osm_idx, candidates["overture_idx"].to_numpy()[rows]

    def outline_of(self, candidates: pd.DataFrame) -> np.ndarray:
        """Per candidate, the index of its OSM outline, or -1."""
        return self.outlines.position[
            self.osm_global_idx[candidates["osm_idx"].to_numpy()]
        ]


def measure_to_outlines(
    candidates: pd.DataFrame, side: _ChunkPairs, options: MatchOptions,
    limit_m: np.ndarray,
) -> pd.DataFrame:
    """Measure big stores to their outline, then restore the search radius.

    Applies to pairs with an ``outline_labels`` label on both sides and nearly the
    same whole name, so the counters inside a store (pharmacy, optician, garden
    centre) stay separate places. The other pairs keep their centroid distance.
    ``limit_m`` is the search radius per OSM row: the search was widened for large
    buildings, and pairs beyond their own radius are dropped here.
    """
    if candidates.empty:
        return candidates
    outline = side.outline_of(candidates)
    osm_idx, ov_idx = side.sides(candidates, np.arange(len(candidates)))
    labels = list(options.outline_labels)
    use = np.flatnonzero(
        (outline >= 0)
        & np.isin(side.osm_labels[osm_idx].astype(str), labels)
        & np.isin(side.overture_labels[ov_idx].astype(str), labels)
    )
    ratios = whole_name_ratios(
        side.osm_names[osm_idx[use]], side.overture_names[ov_idx[use]])
    use = use[ratios >= options.outline_min_name_ratio]
    distance = candidates["distance_m"].to_numpy(copy = True)
    if len(use):
        distance[use] = side.outlines.distance_m(
            outline[use], side.overture_lonlat[ov_idx[use]])
    keep = distance <= limit_m[osm_idx]
    return candidates.assign(distance_m = distance)[keep].reset_index(drop = True)


def drop_site_parts(
    candidates: pd.DataFrame, side: _ChunkPairs, options: MatchOptions,
) -> pd.DataFrame:
    """Drop pairs of a large OSM site and a place of another type inside it whose
    whole names differ: a hospital and one of its doctors, a university and one of
    its institutes. Pairs with a missing name are left alone."""
    if candidates.empty:
        return candidates
    outline = side.outline_of(candidates)
    osm_idx, ov_idx = side.sides(candidates, np.arange(len(candidates)))
    osm_labels = side.osm_labels[osm_idx].astype(str)
    rows = np.flatnonzero(
        (outline >= 0)
        & np.isin(osm_labels, list(options.site_labels))
        & (osm_labels != side.overture_labels[ov_idx].astype(str))
    )
    rows = rows[side.outlines.area_m2[outline[rows]] >= options.site_min_area_m2]
    if not len(rows):
        return candidates
    inside = side.outlines.distance_m(
        outline[rows], side.overture_lonlat[ov_idx[rows]]) == 0.0
    rows = rows[inside]
    ratios = whole_name_ratios(
        side.osm_names[osm_idx[rows]], side.overture_names[ov_idx[rows]])
    drop = np.zeros(len(candidates), dtype = bool)
    drop[rows[ratios < options.site_min_name_ratio]] = True
    return candidates[~drop].reset_index(drop = True)


def _match_one_chunk(
    chunk: ChunkSpec,
    osm_centroids_lonlat: np.ndarray,
    overture_centroids_lonlat: np.ndarray,
    osm_centroids_rad: np.ndarray,
    overture_centroids_rad: np.ndarray,
    osm_primary: np.ndarray,
    osm_radii_m: np.ndarray,
    osm_shared_labels: np.ndarray,
    overture_shared_labels: np.ndarray,
    osm_l0_bits: np.ndarray,
    overture_l0_bits: np.ndarray,
    osm_names: np.ndarray,
    osm_brands: np.ndarray,
    overture_names: np.ndarray,
    overture_brands: np.ndarray,
    distance_weight: float,
    name_weight: float,
    type_weight: float,
    identifier_weight: float,
    min_match_score: float,
    max_radius_m: float,
    chunk_size: int,
    affinity_index: dict[str, int] | None = None,
    affinity_matrix: np.ndarray | None = None,
    osm_websites: np.ndarray | None = None,
    osm_phones: np.ndarray | None = None,
    osm_wikidata: np.ndarray | None = None,
    overture_websites: np.ndarray | None = None,
    overture_phones: np.ndarray | None = None,
    overture_wikidata: np.ndarray | None = None,
    id_weights: tuple[float, float, float, float] | None = None,
    no_id_weights: tuple[float, float, float, float] | None = None,
    osm_order: np.ndarray | None = None,
    overture_order: np.ndarray | None = None,
    same_domain_websites_comparable: bool = True,
    options: MatchOptions = MatchOptions(),
    outlines: OsmOutlines | None = None,
    outline_rows: np.ndarray | None = None,
    rarity: dict | None = None,
) -> pd.DataFrame:
    """
    Run the candidates → score → select sequence for one chunk and
    return the OSM-anchored filtered matches with global indices.

    Caller passes full-dataset arrays; this function subsets them via
    each chunk's buffered bbox and remaps the resulting local indices
    back to global. Returned DataFrame has the
    ``_MATCH_PART_DTYPES`` schema (int32 indices, float32 scores) or
    is empty. Geometries are not needed — centroids carry the spatial
    information, so the caller can free heavy GeoDataFrames before
    invoking this.
    """
    osm_mask = bbox_mask(osm_centroids_lonlat, chunk.buffered_bbox)
    ov_mask = bbox_mask(
        overture_centroids_lonlat, chunk.buffered_bbox
    )
    osm_global_idx = np.where(osm_mask)[0]
    ov_global_idx = np.where(ov_mask)[0]

    if len(osm_global_idx) == 0 or len(ov_global_idx) == 0:
        return _empty_match_part()

    osm_rad_sub = osm_centroids_rad[osm_global_idx]
    ov_rad_sub = overture_centroids_rad[ov_global_idx]
    osm_radii_sub = osm_radii_m[osm_global_idx]
    osm_labels_sub = osm_shared_labels[osm_global_idx]
    ov_labels_sub = overture_shared_labels[ov_global_idx]
    osm_l0_sub = osm_l0_bits[osm_global_idx]
    ov_l0_sub = overture_l0_bits[ov_global_idx]
    osm_names_sub = osm_names[osm_global_idx]
    osm_brands_sub = osm_brands[osm_global_idx]
    ov_names_sub = overture_names[ov_global_idx]
    ov_brands_sub = overture_brands[ov_global_idx]
    osm_web_sub = (
        osm_websites[osm_global_idx] if osm_websites is not None else None
    )
    osm_phone_sub = (
        osm_phones[osm_global_idx] if osm_phones is not None else None
    )
    osm_wd_sub = (
        osm_wikidata[osm_global_idx] if osm_wikidata is not None else None
    )
    ov_web_sub = (
        overture_websites[ov_global_idx]
        if overture_websites is not None else None
    )
    ov_phone_sub = (
        overture_phones[ov_global_idx]
        if overture_phones is not None else None
    )
    ov_wd_sub = (
        overture_wikidata[ov_global_idx]
        if overture_wikidata is not None else None
    )

    candidates = find_spatial_candidates(
        osm_geom = None,
        overture_geom = None,
        osm_radii_m = osm_radii_sub,
        max_radius_m = max_radius_m,
        chunk_size = chunk_size,
        osm_centroids_rad = osm_rad_sub,
        overture_centroids_rad = ov_rad_sub,
        osm_extent_m = (
            outlines.row_extent_m(
                outline_rows, options.outline_max_extent_m,
            )[osm_global_idx]
            if outline_rows is not None else None
        ),
    )
    if options.needs_outlines:
        side = _ChunkPairs(
            outlines, osm_global_idx, overture_centroids_lonlat[ov_global_idx],
            osm_names_sub, ov_names_sub, osm_labels_sub, ov_labels_sub,
        )
        if options.outline_labels:
            candidates = measure_to_outlines(
                candidates, side, options, np.minimum(osm_radii_sub, max_radius_m),
            )
        if options.refuse_site_parts:
            candidates = drop_site_parts(candidates, side, options)
    if candidates.empty:
        return _empty_match_part()

    scored = compute_match_scores(
        candidates = candidates,
        osm_names = osm_names_sub,
        osm_brands = osm_brands_sub,
        overture_names = ov_names_sub,
        overture_brands = ov_brands_sub,
        osm_shared_labels = osm_labels_sub,
        overture_shared_labels = ov_labels_sub,
        osm_radii_m = osm_radii_sub,
        osm_l0_bits = osm_l0_sub,
        overture_l0_bits = ov_l0_sub,
        distance_weight = distance_weight,
        name_weight = name_weight,
        type_weight = type_weight,
        affinity_index = affinity_index,
        affinity_matrix = affinity_matrix,
        osm_websites = osm_web_sub,
        osm_phones = osm_phone_sub,
        osm_wikidata = osm_wd_sub,
        overture_websites = ov_web_sub,
        overture_phones = ov_phone_sub,
        overture_wikidata = ov_wd_sub,
        id_weights = id_weights,
        no_id_weights = no_id_weights,
        identifier_weight = identifier_weight,
        same_domain_websites_comparable = same_domain_websites_comparable,
        options = options,
        rarity = {
            kind: (pair[0][osm_global_idx], pair[1][ov_global_idx])
            for kind, pair in rarity.items() if pair is not None
        } if rarity is not None else None,
    )

    local_matches = select_best_matches(
        scored, min_score = min_match_score,
        osm_order = (
            osm_order[osm_global_idx] if osm_order is not None else None
        ),
        overture_order = (
            overture_order[ov_global_idx]
            if overture_order is not None else None
        ),
        min_score_unnamed = (
            options.min_match_score_unnamed
            if options.redistribute_missing_name else None
        ),
    )
    if local_matches.empty:
        return _empty_match_part()

    # Remap local indices to global
    osm_global = osm_global_idx[
        local_matches["osm_idx"].to_numpy()
    ]
    ov_global = ov_global_idx[
        local_matches["overture_idx"].to_numpy()
    ]

    # OSM-anchored emit rule: only this chunk emits pairs for OSM
    # points whose primary chunk is this chunk.
    keep = osm_primary[osm_global] == chunk.chunk_id
    result = pd.DataFrame(
        {
            "osm_idx": osm_global[keep].astype(np.int32),
            "osm_order": (
                osm_order[osm_global[keep]] if osm_order is not None
                else osm_global[keep]
            ).astype(np.int64),
            "overture_idx": ov_global[keep].astype(np.int32),
            "distance_m": local_matches["distance_m"]
            .to_numpy()[keep]
            .astype(np.float32),
            "distance_score": local_matches["distance_score"]
            .to_numpy()[keep]
            .astype(np.float32),
            "name_score": local_matches["name_score"]
            .to_numpy()[keep]
            .astype(np.float32),
            "type_score": local_matches["type_score"]
            .to_numpy()[keep]
            .astype(np.float32),
            "identifier_score": local_matches["identifier_score"]
            .to_numpy()[keep]
            .astype(np.float32),
            "composite_score": local_matches["composite_score"]
            .to_numpy()[keep]
            .astype(np.float32),
            "rank_score": local_matches[
                "rank_score" if "rank_score" in local_matches.columns
                else "composite_score"
            ].to_numpy()[keep].astype(np.float32),
        }
    )
    return result


def _dedup_chunk_parquets(
    checkpoint_dir: Path,
    duckdb_memory_limit: str = "4GB",
) -> pd.DataFrame:
    """
    Stream-dedup chunk match parquets via DuckDB.

    Scans every ``chunk_*.parquet`` under ``checkpoint_dir``, ranks
    rows by ``(rank_score DESC, distance_m ASC, osm_order ASC)``
    within each ``overture_idx``, and returns the top row per group.
    Uses a bounded DuckDB memory limit so spilling is preferred over
    OOMing — much cheaper than pandas concat + sort + drop_duplicates
    over hundreds of part files.

    Returns an empty DataFrame with the canonical match-part schema
    if no parquet rows exist.
    """
    glob_pattern = str(checkpoint_dir / "chunk_*.parquet")
    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit = '{duckdb_memory_limit}'")
        # Probe row count first so we can short-circuit on empty input
        # (read_parquet errors on a glob that matches no files, but a
        # parquet with zero rows is fine).
        n_total = con.execute(
            f"SELECT COUNT(*) FROM read_parquet('{glob_pattern}')"
        ).fetchone()[0]
        if n_total == 0:
            return _empty_match_part()

        deduped = con.execute(
            f"""
            SELECT osm_idx, overture_idx, distance_m,
                   distance_score, name_score, type_score,
                   identifier_score, composite_score
            FROM (
                SELECT *,
                    ROW_NUMBER() OVER (
                        PARTITION BY overture_idx
                        ORDER BY rank_score DESC,
                                 distance_m ASC,
                                 osm_order ASC
                    ) AS _rn
                FROM read_parquet('{glob_pattern}')
            )
            WHERE _rn = 1
            """
        ).fetch_df()
    finally:
        con.close()

    # Restore canonical narrow dtypes (DuckDB → pandas may widen).
    for col, dt in _MATCH_PART_DTYPES.items():
        if col in deduped.columns:
            deduped[col] = deduped[col].astype(dt)
    return deduped


def _check_checkpoint_settings(checkpoint_dir: Path, settings: dict) -> None:
    """Record the matching settings beside the chunk files, and refuse to resume from
    chunks made with others: they would mix two rule sets without a sign."""
    path = checkpoint_dir / "settings.json"
    current = json.loads(json.dumps(settings))
    if any(checkpoint_dir.glob("chunk_*.parquet")):
        used = json.loads(path.read_text()) if path.exists() else None
        if used != current:
            raise ValueError(
                f"{checkpoint_dir} holds matches made with other settings "
                f"({used or 'not recorded'}). Delete the folder and run again."
            )
    path.write_text(json.dumps(current, indent = 2))


def find_and_score_matches_chunked(
    osm_geom = None,
    overture_geom = None,
    *,
    osm_radii_m: np.ndarray,
    osm_shared_labels: np.ndarray,
    overture_shared_labels: np.ndarray,
    osm_l0_bits: np.ndarray,
    overture_l0_bits: np.ndarray,
    osm_names: np.ndarray,
    osm_brands: np.ndarray,
    overture_names: np.ndarray,
    overture_brands: np.ndarray,
    distance_weight: float,
    name_weight: float,
    type_weight: float,
    identifier_weight: float,
    min_match_score: float,
    max_radius_m: float,
    chunk_target_pois: int,
    affinity_index: dict[str, int] | None = None,
    affinity_matrix: np.ndarray | None = None,
    osm_websites: np.ndarray | None = None,
    osm_phones: np.ndarray | None = None,
    osm_wikidata: np.ndarray | None = None,
    overture_websites: np.ndarray | None = None,
    overture_phones: np.ndarray | None = None,
    overture_wikidata: np.ndarray | None = None,
    id_weights: tuple[float, float, float, float] | None = None,
    no_id_weights: tuple[float, float, float, float] | None = None,
    chunk_size: int = 500_000,
    checkpoint_dir: Path | None = None,
    osm_centroids_lonlat: np.ndarray | None = None,
    overture_centroids_lonlat: np.ndarray | None = None,
    duckdb_memory_limit: str = "4GB",
    osm_order: np.ndarray | None = None,
    overture_order: np.ndarray | None = None,
    same_domain_websites_comparable: bool = True,
    options: MatchOptions = MatchOptions(),
    outlines: OsmOutlines | None = None,
) -> tuple[pd.DataFrame, dict]:
    """
    Spatially chunked matching driver.

    Splits the pooled centroid set into KD-bisected chunks of roughly
    ``chunk_target_pois`` each, runs the full matching pipeline on
    each chunk's buffered subset, and reconciles across chunks:

    - Each chunk emits only matched pairs whose OSM POI has its
      primary chunk equal to the current chunk (``osm-anchored emit``
      rule). This guarantees each matched pair is emitted at most
      once across the whole run.
    - Each chunk's matches are streamed to a parquet file under
      ``checkpoint_dir``; nothing is kept in a Python list. After all
      chunks finish, DuckDB scans the parquet glob and runs the
      per-Overture max-score dedup with a bounded memory budget so
      peak RSS stays small even for hundreds of chunks.
    - A safety assertion verifies each ``osm_idx`` appears at most
      once after dedup.

    Geometry is not needed when centroids are supplied: callers can
    free the source GeoDataFrames before invoking this function and
    pass ``osm_centroids_lonlat`` / ``overture_centroids_lonlat``
    directly. If centroids are not provided, they are computed from
    ``osm_geom`` / ``overture_geom`` (which must then be set).

    If ``checkpoint_dir`` is ``None``, a tempdir is created and
    cleaned up on exit. Pass an explicit dir to enable resume.

    ``osm_order`` / ``overture_order`` give each POI's position in
    source-id order (see ``source_id_order``). They break exact score
    and distance ties in the greedy selection and the cross-chunk dedup,
    so a tie resolves the same way whatever the input row order; row
    indices are used when they are omitted.

    ``options`` turns on the optional rules; ``outlines``
    (``build_osm_outlines`` over the OSM geometries) is needed for two of them.

    Returns:
        ``(matches, summary)`` where ``matches`` has the
        ``_MATCH_PART_DTYPES`` schema (less ``osm_order``) and ``summary`` is a dict of
        observability counters including ``n_chunks``,
        ``min_chunk_pois``, ``max_chunk_pois``, and
        ``n_overture_dedup_drops``, plus the ``osm_primary`` /
        ``overture_primary`` arrays the chunked merge needs.
    """
    if options.needs_outlines and outlines is None:
        raise ValueError("These match options need `outlines`.")
    outline_rows = (
        np.isin(osm_shared_labels.astype(str), list(options.outline_labels))
        if options.outline_labels else None
    )
    rarity = {
        kind: identifier_rarity(osm_arr, ov_arr)
        for kind, osm_arr, ov_arr in (
            ("website", osm_websites, overture_websites),
            ("phone", osm_phones, overture_phones),
            ("wikidata", osm_wikidata, overture_wikidata),
        )
    } if options.weigh_identifiers_by_rarity else None

    # Centroids computed once, reused for chunking + BallTree queries
    if osm_centroids_lonlat is None:
        if osm_geom is None:
            raise ValueError(
                "Provide either osm_geom or osm_centroids_lonlat."
            )
        print("  Precomputing OSM centroids ...")
        osm_centroids_lonlat = extract_centroids_lonlat(
            np.asarray(osm_geom)
        )
    if overture_centroids_lonlat is None:
        if overture_geom is None:
            raise ValueError(
                "Provide either overture_geom or "
                "overture_centroids_lonlat."
            )
        print("  Precomputing Overture centroids ...")
        overture_centroids_lonlat = extract_centroids_lonlat(
            np.asarray(overture_geom)
        )
    # Geometry no longer needed past this point — drop refs so the
    # caller's del + gc.collect can actually free the arrays.
    osm_geom = None
    overture_geom = None

    osm_centroids_rad = lonlat_to_latlon_rad(osm_centroids_lonlat)
    overture_centroids_rad = lonlat_to_latlon_rad(
        overture_centroids_lonlat
    )

    print(
        f"  Computing chunks (target ~{chunk_target_pois:,} "
        f"POIs/chunk, buffer {max_radius_m:.0f}m) ..."
    )
    chunks = compute_chunks(
        osm_centroids_lonlat = osm_centroids_lonlat,
        overture_centroids_lonlat = overture_centroids_lonlat,
        chunk_target_pois = chunk_target_pois,
        buffer_m = max_radius_m + (
            options.outline_max_extent_m if outline_rows is not None else 0.0
        ),
    )

    osm_primary = assign_primary_chunk(
        osm_centroids_lonlat, chunks,
    )
    # OSM primaries drive the emit rule during matching. Overture
    # primaries are not needed for matching, but are computed here so
    # the downstream per-chunk merge can slice unmatched Overture rows
    # without recomputing centroids.
    overture_primary = assign_primary_chunk(
        overture_centroids_lonlat, chunks,
    )
    osm_counts = np.bincount(
        osm_primary, minlength = len(chunks),
    )
    print(
        f"  {len(chunks)} chunks; OSM POIs per chunk: "
        f"min={int(osm_counts.min()):,}, "
        f"max={int(osm_counts.max()):,}, "
        f"mean={osm_counts.mean():.0f}"
    )

    # Always checkpoint to disk: per-chunk parquets are the input to
    # the DuckDB dedup pass and keep RSS independent of chunk count.
    cleanup_checkpoint = False
    if checkpoint_dir is None:
        checkpoint_dir = Path(
            tempfile.mkdtemp(prefix = "openpois_chunkmatch_")
        )
        cleanup_checkpoint = True
    else:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents = True, exist_ok = True)

    _check_checkpoint_settings(checkpoint_dir, {
        "options": repr(options), "id_weights": id_weights,
        "no_id_weights": no_id_weights, "min_match_score": min_match_score,
        "max_radius_m": max_radius_m, "chunk_target_pois": chunk_target_pois,
        "same_domain_websites_comparable": same_domain_websites_comparable,
    })

    try:
        cumulative_matches = 0
        t_chunk_start = time.time()
        for chunk in chunks:
            part_path = (
                checkpoint_dir
                / f"chunk_{chunk.chunk_id:04d}.parquet"
            )
            if part_path.exists():
                # Resume: count rows for the running tally without
                # loading the frame into RAM.
                cumulative_matches += pq.ParquetFile(
                    part_path
                ).metadata.num_rows
            else:
                part = _match_one_chunk(
                    chunk = chunk,
                    osm_centroids_lonlat = osm_centroids_lonlat,
                    overture_centroids_lonlat = (
                        overture_centroids_lonlat
                    ),
                    osm_centroids_rad = osm_centroids_rad,
                    overture_centroids_rad = overture_centroids_rad,
                    osm_primary = osm_primary,
                    osm_radii_m = osm_radii_m,
                    osm_shared_labels = osm_shared_labels,
                    overture_shared_labels = overture_shared_labels,
                    osm_l0_bits = osm_l0_bits,
                    overture_l0_bits = overture_l0_bits,
                    osm_names = osm_names,
                    osm_brands = osm_brands,
                    overture_names = overture_names,
                    overture_brands = overture_brands,
                    distance_weight = distance_weight,
                    name_weight = name_weight,
                    type_weight = type_weight,
                    identifier_weight = identifier_weight,
                    min_match_score = min_match_score,
                    max_radius_m = max_radius_m,
                    chunk_size = chunk_size,
                    affinity_index = affinity_index,
                    affinity_matrix = affinity_matrix,
                    osm_websites = osm_websites,
                    osm_phones = osm_phones,
                    osm_wikidata = osm_wikidata,
                    overture_websites = overture_websites,
                    overture_phones = overture_phones,
                    overture_wikidata = overture_wikidata,
                    id_weights = id_weights,
                    no_id_weights = no_id_weights,
                    osm_order = osm_order,
                    overture_order = overture_order,
                    same_domain_websites_comparable = same_domain_websites_comparable,
                    options = options,
                    outlines = outlines,
                    outline_rows = outline_rows,
                    rarity = rarity,
                )
                part.to_parquet(part_path, compression = "zstd")
                cumulative_matches += len(part)
                del part
                gc.collect()

            done = chunk.chunk_id + 1
            if done % 10 == 0 or done == len(chunks):
                elapsed = time.time() - t_chunk_start
                print(
                    f"  Chunk {done}/{len(chunks)}: "
                    f"{cumulative_matches:,} cumulative matches "
                    f"({elapsed:.0f}s)"
                )

        # Free chunk-loop transients before opening DuckDB.
        del osm_centroids_rad, overture_centroids_rad
        gc.collect()

        print("  Deduplicating chunk matches via DuckDB ...")
        global_matches = _dedup_chunk_parquets(
            checkpoint_dir,
            duckdb_memory_limit = duckdb_memory_limit,
        )
    finally:
        if cleanup_checkpoint:
            shutil.rmtree(checkpoint_dir)

    n_overture_dedup_drops = (
        cumulative_matches - len(global_matches)
    )

    if not global_matches.empty and not global_matches[
        "osm_idx"
    ].is_unique:
        dup_count = int(
            (global_matches["osm_idx"].duplicated()).sum()
        )
        raise AssertionError(
            f"{dup_count} duplicate osm_idx values in chunked "
            "matches after Overture dedup. This violates the "
            "OSM-anchored emit invariant and indicates a "
            "non-deterministic primary-chunk assignment."
        )

    summary = {
        "n_chunks": len(chunks),
        "min_chunk_pois": int(osm_counts.min()),
        "max_chunk_pois": int(osm_counts.max()),
        "n_overture_dedup_drops": int(n_overture_dedup_drops),
        # Arrays needed by the downstream chunked merge. Not included
        # in observability prints but passed straight to
        # ``build_merge_parts_chunked``.
        "osm_primary": osm_primary,
        "overture_primary": overture_primary,
    }
    return global_matches, summary
