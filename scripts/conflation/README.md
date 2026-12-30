# POI Conflation: OSM + Overture Maps

This pipeline conflates rated OpenStreetMap POIs with Overture Maps POIs into a
unified superset. The output includes matched pairs, unmatched OSM POIs, and
unmatched Overture POIs.

`conflate.py` alone writes *uncalibrated* confidence. The full national
pipeline is `make conflate`, which runs matching, change detection, confidence
calibration and manual overrides. Calibration replaces the blended/downweighted
confidence with a calibrated P(exists and open) per detection segment. See
[confidence-calibration.md](../../.claude/docs/confidence-calibration.md).

## Usage

```bash
make conflate             # the full national pipeline
make conflate_baseline    # matching and stable ids only
make conflate TEST=1      # Seattle bbox; writes *_test.parquet files
```

Output, in `directories.conflation` for the version in `config.yaml`:
`conflated_baseline.parquet` (matching only) and `conflated.parquet`, the final file after
change detection, calibration and manual overrides. Run the national pipeline on the
pipeline host: matching peaks above 20 GB of memory. The `conflate-snapshots` skill has the
full procedure.

`conflate.py` without `--output-suffix=baseline` writes straight to `conflated.parquet`,
so use the make targets.

## Algorithm Overview

### 1. Taxonomy Crosswalk

Files in `src/openpois/conflation/data/` give every POI one `shared_label` and a search
radius:

| File | Content |
|--------|-------------|
| `taxonomy_crosswalk_openstreetmap.csv` | OSM key and value to `shared_label` |
| `taxonomy_crosswalk_overture_maps.csv` | Overture taxonomy path (L0 to L3) to `shared_label` |
| `match_radii.csv` | Search radius per `shared_label` |
| `top_level_matches.csv` | OSM keys that go with each Overture L0 category |
| `type_affinity.csv` | How alike two labels are, for the type score |

An OSM POI is labelled by its first mapped key, in the order of `download.osm.filter_keys`.
Only `shop` and `healthcare` have a wildcard for values that are not listed. An Overture POI
goes through six steps, from the full L0 to L3 path down to L0 alone. See
[taxonomy-setup.md](../../.claude/docs/taxonomy-setup.md).

### 2. Spatial Candidate Search

First, `dedup_overture.py` removes places that Overture lists more than once. The POIs of
both sources are then split into spatial chunks of about 200,000
(`conflation.chunk_target_pois`). In each chunk a `BallTree` returns all Overture centroids
within the search radius of each OSM centroid: 25 to 200 m by label, and never more than
`conflation.max_radius_m`.

### 3. Match Scoring

A pair is scored from 0 to 1 on distance, name, type and shared identifiers (website, phone,
brand Wikidata id). The weights depend on the pair: identifiers count only when both sides
have one of the same kind. The weights, the reasons for them, the checks behind the limit
of 0.70 and the optional rules are in
[match-scoring.md](../../.claude/docs/match-scoring.md); the type score is in
[type-affinity-metric.md](../../.claude/docs/type-affinity-metric.md).

### 4. One-to-One Match Selection

Pairs that score at least `conflation.min_match_score` are taken in order of score. A pair is
skipped when either side is already matched. Ties go to the shorter distance, then to the
order of the source ids, so the row order of the input does not matter. A pair near the
border of a chunk is kept only by the chunk that holds its OSM POI. If an Overture POI is
still matched twice, the higher score wins.

### 5. Confidence Merging

These values are *uncalibrated*, and calibration replaces them later. `w` is
`conflation.overture_confidence_weight` (0.7).

**Matched pairs:**
```
osm_weight      = 1 / (1 + w)      # 0.59 with w = 0.7
overture_weight = w / (1 + w)      # 0.41 with w = 0.7

conf_mean  = osm_conf_mean  * osm_weight + overture_confidence * overture_weight
conf_lower = osm_conf_lower * osm_weight + overture_confidence * overture_weight
conf_upper = osm_conf_upper * osm_weight + overture_confidence * overture_weight
```

**Unmatched OSM:** Confidence scores are carried through as-is.

**Unmatched Overture:** `conf_mean = overture_confidence * w`. No confidence
interval bounds (set to null).

### 6. Geometry Selection

When a matched pair has different geometry types (e.g. OSM Polygon vs Overture
Point), the higher-level geometry is preferred:

```
MultiPolygon > Polygon > LineString > Point
```

On ties (both Points, both Polygons), the OSM geometry is used.

### 7. Tag Conflict Resolution

Name, brand, street, city, state, postcode, country, phone and website come from the source
with the higher confidence for that POI. If it has no value, the other source fills it in.
The original values are kept in columns with a source prefix (`osm_name`, `overture_name`,
`osm_brand`, `overture_brand`, and so on).

### 8. OSM Same-Brand Dedup

OSM often maps one branded business as two valid objects: a drugstore's building
(`shop=chemist`) and the pharmacy counter inside it (`amenity=pharmacy`), or two canopies
of one fuel station. Both get the same `shared_label`, and the matcher pairs at most one
with the Overture listing, so the merge emits two POIs for one place.
`dedup_osm_brand.py` runs on the merged rows, after the save and before
`assign_stable_ids.py`, and absorbs an OSM-only row into a kept row when they share a
`shared_label`, sit within `radius_m` (50 m), and their brand keys agree (brand, else
name, normalised, with generic tokens such as "pharmacy" dropped; `token_set_ratio >=
90`; at least one side carries a brand). A matched row is always kept and an
Overture-only row is never absorbed.

The kept row keeps its id, source and attributes. It lists every absorbed element in
`absorbed_osm_keys` (`node/123`, `way/456`), and when it is a node and a building way or
relation was absorbed into it, it takes that building's geometry. `match_distance_m` still
describes the OSM x Overture link as matched. `bbox` and `geohash` are computed from
`geometry` at publish, so they follow. Each absorbed element is also written to
`osm_brand_dedup_dropped.parquet`, which `assign_stable_ids.py` reads as alias edges, so
its prior id is recorded as `merged_into` the kept row's id.

It runs only for the labels in `conflation.osm_brand_dedup.labels`. Across all labels the
rule would absorb 11,336 rows on 2026-10-22. Each label's pairs were spot-checked against
live OSM tags (2026-11-23) and judged by one question: is this one place a person travels
to? A label is merged when at least 14 of 15 sampled pairs (8 of 8 for labels with fewer
than 50 pairs) were the same place. With the accepted labels the stage absorbs 8,940 rows
into 8,727 kept rows, 2,334 of which take a building's geometry.

| Label | Pairs | Sampled | Same place | Verdict | What the pairs were |
|---|---:|---:|---:|---|---|
| Pharmacy | 4,332 | 35 | 35 | **merged** | store building + in-store pharmacy node |
| Gas Station | 2,111 | 15 | 15 | **merged** | canopies / station node of one station |
| Fast Food | 560 | 15 | 15 | **merged** | building + node of one outlet |
| Hotel | 380 | 15 | 14 | **merged** | building + node; 1 pair was two towers of one hotel complex |
| Charging Station | 350 | 15 | 0 | left alone | separate charge points in one lot |
| ATM | 332 | 15 | 0 | left alone | separate machines |
| Convenience Store | 298 | 15 | 13 | left alone | two airport newsstands; a live store paired with a vacant one |
| Restaurant | 277 | 15 | 14 | **merged** | 1 pair was two restaurants of one brand next door |
| Bank | 274 | 15 | 14 | **merged** | branch + drive-through |
| Clothing Store | 250 | 15 | 7 | left alone | Gap / babyGap, men's / women's: separate stores |
| Place of Worship | 242 | 15 | 15 | **merged** | church building + grounds |
| Self-Storage | 158 | 15 | 15 | **merged** | buildings of one facility |
| Car Dealer | 154 | 15 | 14 | **merged** | lot / showroom of one dealer; 1 auto mall |
| Supermarket | 141 | 15 | 15 | **merged** | building + node |
| Other Shop | 132 | 15 | 13 | left alone | airport newsstands |
| Car Repair | 117 | 15 | 12 | left alone | parts store vs another shop |
| Cafe | 101 | 15 | 13 | left alone | several Starbucks in one airport or campus |
| Shoe Store | 84 | 15 | 5 | left alone | Foot Locker / Kids Foot Locker |
| Other Financial | 65 | 15 | 12 | left alone | separate agents' offices |
| Cell Phone Store | 63 | 15 | 9 | left alone | T-Mobile / Metro by T-Mobile |
| Discount Store | 58 | 15 | 15 | **merged** | building + node |
| Recreation | 51 | 15 | 15 | **merged** | facility + feature inside it (rink, ride) |
| School | 48 | 8 | 7 | left alone | two schools on one site |
| Clinic | 48 | 8 | 2 | left alone | separate departments |
| Public Safety | 48 | 8 | 3 | left alone | police vs fire |
| Fitness Center | 46 | 8 | 7 | left alone | one club, two addresses (unclear) |
| Specialty Store | 44 | 8 | 7 | left alone | two Coach stores (unclear) |
| Car Wash | 41 | 8 | 8 | **merged** | tunnels / vacuums of one wash |
| Real Estate | 35 | 8 | 8 | **merged** | agents in one office |
| Furniture Store | 31 | 8 | 6 | left alone | kids / sub-brand stores |
| Dessert Shop | 29 | 8 | 7 | left alone | two mall kiosks |
| Tire Store | 28 | 8 | 8 | **merged** | building + node |
| Car Rental | 27 | 8 | 8 | **merged** | counter + lot |
| Pet Store | 27 | 8 | 8 | **merged** | store + grooming inside it |
| Dog Park | 26 | 8 | 0 | left alone | unnamed enclosures; no basis to judge |
| Hair and Beauty | 24 | 8 | 5 | left alone | different salons in one suite |
| Bar | 23 | 8 | 8 | **merged** | brewery building + taproom |
| Kindergarten | 21 | 8 | 8 | **merged** | building + grounds |
| 47 labels under 20 pairs | 260 | 20 | 16 | left alone | mixed |

## Output Schema

The main columns. The file also has the address and contact columns of each source, and
the later stages add their own (`shadow_*`, `original_conf_mean`,
`conf_mean_uncalibrated`, `calibration_flag`).

| Column | Type | Description |
|--------|------|-------------|
| `unified_id` | str | Release-stable opaque id (`opoi_` + 16 base32 chars), set by `assign_stable_ids.py`; `conflate.py` writes a provisional `matched:{n123}_{overture_id}` / `osm:{w123}` / `overture:{overture_id}` that the stage replaces |
| `source` | str | `"matched"`, `"osm"`, or `"overture"` |
| `osm_type` | str, nullable | `node`, `way` or `relation` |
| `osm_id` | int64, nullable | OpenStreetMap element ID |
| `overture_id` | str, nullable | Overture place ID |
| `name` | str, nullable | Best name (section 7) |
| `brand` | str, nullable | Best brand (section 7) |
| `shared_label` | str | Unified category from the crosswalk |
| `conf_mean` | float64 | Blended confidence; the calibrated probability in the final `conflated.parquet` |
| `conf_lower` | float64, nullable | Lower confidence bound |
| `conf_upper` | float64, nullable | Upper confidence bound |
| `match_score` | float64, nullable | Composite match score (matched pairs only) |
| `match_distance_m` | float64, nullable | Distance between matched geometries |
| `osm_name` | str, nullable | Original OSM name |
| `overture_name` | str, nullable | Original Overture name |
| `osm_brand` | str, nullable | Original OSM brand |
| `overture_brand` | str, nullable | Original Overture brand name |
| `osm_conf_mean` | float64, nullable | Original OSM confidence |
| `access` | str, nullable | OSM `access` tag (NULL for Overture-only rows) |
| `airside` | str, nullable | OSM `airside` tag: `yes` for POIs past airport security (NULL for Overture-only rows and snapshots before 2026-11-23) |
| `absorbed_osm_keys` | list<str>, nullable | OSM elements folded into this row by the same-brand dedup (`node/123`, `way/456`); NULL when none |
| `overture_confidence` | float64, nullable | Original Overture confidence |
| `geometry` | Point/Polygon/MultiPolygon | EPSG:4326 |

## Configuration

All settings are in the `conflation` section of `config.yaml`, with a comment on each. The
ones that change which pairs match:

| Setting | Effect |
|---|---|
| `min_match_score` | Lowest score for a match |
| `distance_weight`, `name_weight`, `type_weight`, `identifier_weight` | Weights for pairs with no identifier to compare |
| `weights_with_identifier` | Weights for the other pairs |
| `same_domain_websites_comparable`, `identifier_max_phone_holders` | Which websites and phones are compared |
| `max_radius_m`, `default_radius_m` | Upper limit of the search radius, and the radius for labels without one |
| `overture_internal_dedup` | Removal of places Overture lists more than once |
| `osm_brand_dedup` | Section 8 |
| `match_options` | Optional rules, all off |

After changing any of these, repeat the precision check in
[match-scoring.md](../../.claude/docs/match-scoring.md).

## Memory

- Only the columns needed for matching are loaded, and the geometries are dropped before the
  chunks are matched; only centroids stay.
- The matches of each chunk go to a checkpoint parquet file. DuckDB then removes duplicates
  between chunks with a memory limit.
- The source files are read again, with the merge columns only, before the merge. The
  Overture part comes from a file that `spill.py` streams from the source snapshot with all
  matching *and* merge columns. Do not write it from the narrow frame in memory: that once
  emptied every Overture contact and address column. The reload stops on a missing column or
  a different row count.
- Memory at each step is logged by `log_rss()`.

## Code Structure

| Step | Library (`src/openpois/conflation/`) | Script (`scripts/conflation/`) |
|---|---|---|
| Labels and radii | `taxonomy.py` | |
| Overture duplicates | `dedup_overture.py` | `conflate.py` |
| Matching | `match.py`, `chunking.py`, `outlines.py` | `conflate.py`, `compare_match_options.py` |
| Merge | `merge.py`, `spill.py`, `dedup_osm_brand.py` | `conflate.py` |
| Stable ids | `stable_ids.py` | `assign_stable_ids.py` |
| Change detection | `ghost_osm.py`, `change_detection.py` | `build_ghosts.py`, `apply_change_detection.py` |
| Calibration | `calibration_bayes.py`, `calibration.py`, `calibration_ht.py` | `fit_bayes_calibration.py`, `export_bayes_curves.py`, `apply_calibration.py`, `ht_review.py` |
| Manual overrides | `manual_overrides.py` | `apply_manual_overrides.py` |
