# Data sources

Reference for every external data source openpois ingests. For the workflow that orchestrates these, see the skills under [.claude/skills/](../skills/).

## OSM history (Geofabrik full-history PBFs)

**Used by**: the historical modeling pipeline ([skills/model-history-pipeline](../skills/model-history-pipeline/SKILL.md)).

- **URLs** (passed via `HistoryExtract` specs from `scripts/osm_data/download_history.py`):
  - `download.osm.history_pbf_url` → `https://osm-internal.download.geofabrik.de/north-america/us-internal.osh.pbf`
  - `download.osm.pr_history_pbf_url` → `.../north-america/us/puerto-rico-internal.osh.pbf`
  - `download.osm.usvi_history_pbf_url` → `.../north-america/us/us-virgin-islands-internal.osh.pbf`
  - `download.osm.american_oceania_history_pbf_url` → `.../australia-oceania/american-oceania-internal.osh.pbf` (covers Guam, NMI, American Samoa, plus uninhabited US Pacific possessions)
- **Auth**: OAuth — any OSM account works. Produce a Netscape-format cookie jar (browser export or Geofabrik's `oauth_cookie_client.py`). Path: `download.osm.history_cookie_file` (default `~/data/openpois/.creds/geofabrik_cookies.txt`).
- **Cookie expiry symptom**: a stale cookie returns **HTTP 403** on every URL, including known-good ones — *not* 401, *not* a redirect to a login page. Easy to misdiagnose as a server outage. Diagnostic:
  ```bash
  curl -sI -b ~/data/openpois/.creds/geofabrik_cookies.txt \
    https://osm-internal.download.geofabrik.de/north-america/us-internal.osh.pbf | head -1
  # HTTP/1.1 200 OK    → cookie good
  # HTTP/1.1 403       → cookie expired, refresh required
  ```
  Refresh: sign in at <https://osm-internal.download.geofabrik.de/> and export cookies (browser extension or `oauth_cookie_client.py`).
- **Pipeline**: per-extract loop — `osmium tags-filter --omit-referenced` → `osmium time-filter` → pyosmium streams to intermediate `*_versions.parquet` + `*_changes.parquet`. Iterative N-way dedup (`_concat_history`) drops `(type, id)` overlap across extracts before writing the final `osm_versions.parquet` + `osm_changes.parquet`.
- **Per-extract failure tolerance**: if a territory's history PBF returns HTTP 404 (e.g. Geofabrik stops publishing it), the loader logs a warning and continues without that territory's history; the rater then falls back to the global-mean δ for that territory's `shared_label`s.
- **Entry**: [src/openpois/io/osm_history_pbf.py](../../src/openpois/io/osm_history_pbf.py) (`download_osm_history`).
- **Config**: `download.osm.start_date`, `end_date`, `filter_keys`, `extract_keys`.

## OSM history, incremental (Geofabrik daily diffs)

**Used by**: monthly ghost rebuilds when the turnover model is not refit
(`download.osm.history_mode: incremental`). Rolls the previous month's
`osm_versions` / `osm_changes` (`download.osm.incremental_history.base_version`)
forward to `end_date` instead of re-downloading the ~23 GB full history. Plan and
backtest: [plans/incremental-ghost-history.md](../plans/incremental-ghost-history.md).

- **Feeds** (public, no auth), keyed like the history extracts under
  `download.osm.incremental_history.replication_urls`:
  `download.geofabrik.de/north-america/us-updates/`,
  `.../north-america/us/puerto-rico-updates/`,
  `.../north-america/us/us-virgin-islands-updates/`,
  `.../australia-oceania/american-oceania-updates/`. Each has `state.txt` plus
  `AAA/BBB/CCC.osc.gz` + `.state.txt`, one file per day cut ~20:20 UTC; each feed
  has its own sequence numbers. US files are ~11–13 MB.
- **Retention ~131 days** (2026-09-26: oldest US file 2026-05-19). A base older
  than that fails with `DiffsUnavailableError`; switch that month to `full`.
- **Diffs are derived extract-to-extract, not planet osmChange.** An object appears
  at most once per file, so same-day edits collapse into the day's final version.
- **Deletes carry the last *live* version and timestamp** (timestamps back to 2008
  on 2026-09 deletes), plus the prior location and tags. The roll-forward writes
  the deletion as version `last + 1`, stamped with the file's state time (up to
  ~24 h after the real deletion). Never read a delete's own timestamp as the
  deletion time: the 3-year ghost age filter would drop real closures.
- **No `user` / `uid` / `changeset`** on the public server; those columns are null
  for rolled rows.
- **Ghost grade only.** Same-day collapse and missing edit metadata make rolled
  history unfit for a λ refit; `format_tabular.py` and `osm_turnover.py` refuse it
  (`--allow-incremental-history` overrides). A refit month runs `history_mode: full`.
- **Provenance**: every `osm_data/<v>/` carries `history_coverage.json`
  (`mode`, `coverage_end`, per-feed `last_sequence`, `chain_length`,
  `filter_exprs`). The next incremental run continues from `last_sequence + 1`.
  For older directories without the file, coverage is inferred from the newest
  version timestamp. **Do not trust `config.end_date` for this:** `osm_data/20260724`
  was built with `end_date: 2026-07-22` but its data ends 2026-07-12 23:59.
- **Guards**: a widened ingest filter (new crosswalk values) fails the run, since
  newly scoped elements would have no earlier history. A chain of
  `max_chain_months` (12) incremental runs logs a warning.
- **Tooling note**: `pyosmium-get-changes` / `ReplicationServer.collect_diffs`
  return partial data silently on a mid-run error, so the module downloads each
  file with `download_resilient` and checks sequence continuity.
- **Entry**: [src/openpois/io/osm_history_incremental.py](../../src/openpois/io/osm_history_incremental.py)
  (`roll_osm_history`); driver `scripts/osm_data/download_history.py`
  (`make download_history`, `PLAN=1` for a dry sequence plan).

## OSM snapshot (Geofabrik standard PBFs)

**Used by**: current-state snapshot (`osm_snapshot.parquet`).

- **URLs** (passed via `SnapshotExtract` specs from `scripts/osm_snapshot/download.py`):
  - US: `https://download.geofabrik.de/north-america/us-latest.osm.pbf` (~11 GB, 50 states incl. AK+HI)
  - PR: `https://download.geofabrik.de/north-america/us/puerto-rico-latest.osm.pbf` — **PR is not in the US extract**
  - USVI: `https://download.geofabrik.de/north-america/us/us-virgin-islands-latest.osm.pbf`
  - American Oceania: `https://download.geofabrik.de/australia-oceania/american-oceania-latest.osm.pbf` (covers Guam, NMI, American Samoa, and uninhabited US Pacific possessions; Geofabrik does not publish per-territory PBFs for the inhabited western Pacific territories)
- **Auth**: none (public).
- **Pipeline**: per-extract loop — `osmium tags-filter` → pyosmium parse → write intermediate parquets → concat all intermediates → GeoParquet.
- **Entry**: [src/openpois/io/osm_snapshot.py](../../src/openpois/io/osm_snapshot.py).
- **Quirks**:
  - **Ingest filter is crosswalk-derived & value-scoped** (both OSM snapshot and history). `taxonomy.build_osm_tag_filter_expressions` builds the `osmium tags-filter` expressions from `taxonomy_crosswalk_openstreetmap.csv`: keys with a `*` wildcard row stay key-level; keys without one are restricted to the listed values (`landuse=cemetery,religious`, `craft=<28 values>`). So broad keys like `landuse` no longer drag in every value. See [taxonomy-setup.md](taxonomy-setup.md). Passed via the `tag_filter_exprs` arg; omit it to fall back to the old key-level behavior.
  - `osmium` comes from `pixi global install osmium-tool` (`~/.pixi/bin`, on PATH). Code resolves it with `shutil.which`, then falls back to `Path(sys.executable).parent / "osmium"`.
  - Geofabrik extracts are pre-cut to admin boundaries → no polygon post-filter needed. `american-oceania-latest.osm.pbf` ships a few non-target uninhabited US Pacific possessions (Wake, Midway, Howland, Baker, Jarvis, Palmyra, Kingman); they contain near-zero POIs and pass through as bonus coverage. **Note**: these POIs are *not* in the Census boundary polygon, so they pass through OSM but get dropped by Overture's `ST_Within` and won't appear in the conflated output. Any per-state rollup of the OSM-only snapshot will show them with an unrecognized `addr:state` (or no value) — expected, not a bug.
  - **Config key naming asymmetry**: `usvi_*` (lowercase abbrev) and `american_oceania_*` (underscored words). Easy to mistype. If a future extract is added, pick the convention that matches the closest existing key.

### Exclusion: unnamed private / no-access POIs

Added 2026-07-25. OSM POIs that are **unnamed** (no `name` tag) **and** tagged
`access=private` or `access=no` are excluded from the published dataset. In the
July 2026 snapshot this drops **477,287 POIs (8.7%)** — 471,483 unnamed
`access=private` plus 5,804 unnamed `access=no` — leaving 5,015,126. The removed
set is overwhelmingly `leisure=swimming_pool` residential / HOA pools (the
`Swimming Pool` shared_label alone is ~470K of them, ~99% unnamed).

Rationale: these are anonymous, non-public features that add noise without value.
They are also irrelevant to the turnover model, which measures **name changes** —
a POI with no name contributes no name-change signal — so excluding them leaves
the fitted λ essentially unchanged and the model is **not** re-fit for this
filter. `access=restricted` is intentionally **not** excluded: those rows are
mostly named facilities (only ~10% unnamed).

**Where it is applied.** As of 2026-07-26 the predicate lives in the snapshot
build: `download.osm.excluded_access` (`['private', 'no']`) is passed to
`download_osm_snapshot` and applied per chunk by `_drop_unnamed_private_rows`
in [osm_snapshot.py](../../src/openpois/io/osm_snapshot.py), alongside the
existing EXCLUDE-tag filter. Set it to `[]` to disable.

**This takes effect from the 2026-08 OSM pull onward.** The 2026-07 snapshot
was built before the change, so that run applied the filter after rating with
[apply_access_exclusion.py](../../scripts/osm_snapshot/apply_access_exclusion.py)
— which must be re-run after *every* `make rate`, since the rater regenerates
the snapshot unfiltered. Once the snapshot arrives pre-filtered that script
becomes a no-op (it will report 0 dropped); keep it until then and use its
`--expect-kept` guard, which is what caught a pyarrow null-propagation bug that
would otherwise have over-dropped 2.44M rows.

`tests/test_access_exclusion.py` asserts the two implementations select
identical rows, so a month's snapshot cannot silently differ from the one
before it.

The history/observations path deliberately keeps these rows: a nameless POI
contributes no name-change signal, so it cannot affect the turnover fit.

### Exclusion: unnamed POIs inside `landuse=residential`

`access` only catches features whose mapper bothered to tag them. The 2026-07
validation round (155 POIs, `openpois-validator` round `20260724`) found the
OSM-only segment's unverifiable rate is still dominated by unnamed,
imagery-traced features on private land — backyard pools, HOA gardens, unnamed
pitches and playgrounds. None can be desk- or phone-verified.

`landuse=residential` polygons are a **mapper-independent** proxy for private
property. An unnamed POI whose representative point falls inside one, and whose
primary tag is in `download.osm.residential_exclusion.scoped_tags`, is dropped.

Three properties of the rule matter:

- **Tag-scoped.** In the US `landuse=residential` is routinely drawn around a
  whole subdivision or neighbourhood block, so an unscoped rule would also
  remove unnamed convenience stores (14k), places of worship (24k), fuel
  stations (23k) and schools (12k) that legitimately sit inside those blocks.
- **Named features are always kept**, wherever they sit. A name is the single
  strongest signal that somebody verified the feature on the ground.
- **Scoping uses the *primary* tag** — the first non-null key in
  `download.osm.filter_keys` order — so a POI is never scoped by an incidental
  secondary tag. This is deliberately *not* identical to
  `assign_osm_shared_label`, which skips a key whose value the crosswalk does
  not map and lets a lower-priority key label the row. The difference only
  bites when the top-priority key carries an unmapped value, and it resolves
  towards *keeping* the row — the right error direction for a rule that
  deletes data.

A contact-field guard (spare anything with a website/phone/opening_hours/
housenumber) was considered and rejected on the data: those tags are present on
only ~0.1% of the scoped values — 778 of 612,854 `leisure=pitch` — so it would
rescue almost nothing while complicating the predicate.

**Measured, 2026-07 (`landuse_residential.parquet`, 1,172,498 usable polygons):**

| target | before | after | dropped |
|---|--:|--:|--:|
| `osm_snapshot_rated.parquet` | 5,015,126 | 4,764,221 | 250,905 (5.00%) |
| `osm_snapshot.parquet` | 5,492,413 | 4,935,585 | 556,828 (10.14%) |

The base snapshot drops twice as many because it still contains the 477,287
unnamed `access=private|no` rows that `apply_access_exclusion.py` strips *after*
rating — 294,041 of the extra drops are swimming pools. The two exclusions
independently converge on the same backyard pools, which is a useful check that
the spatial rule is finding what it is meant to.

By tag on the rated snapshot, with the share of that tag's unnamed population:
`leisure=swimming_pool` 127,799 (**50.6%**), `pitch` 66,176 (10.8%),
`playground` 30,911 (20.0%), `garden` 13,792 (9.9%), `amenity=fountain` 10,414
(28.0%), `leisure=track` 1,073 (3.6%), everything else 740. Half of all unnamed
pools sitting inside residential landuse against only 11% of pitches is exactly
what the private-property hypothesis predicts.

**False-exclusion check.** Cross-referenced against the 155-POI
`openpois-validator` round `20260724` (100 have an OSM side). Of the 22 POIs
actually *eligible* — unnamed and in scope — the rule removed 6, **all of them
`unverifiable`, and neither of the 2 eligible `exists` POIs**. Directionally
right, but note the small denominator: with only 2 eligible `exists` POIs this
establishes no useful upper bound on the false-exclusion rate.

**Public-park exemption (2026-11-23).** US `landuse=residential` blocks often enclose a
city park, so the rule also dropped unnamed playgrounds and pitches inside public parks
(reported: Canyon Rim Park, Millcreek UT — three `leisure=playground` ways inside
`landuse=residential` way/941663800, which also contains the park way/419782095). A point
that also falls inside a `leisure=park` / `leisure=recreation_ground` polygon whose
`access` is not `private` / `no` is now kept
(`download.osm.residential_exclusion.park_exemption`). The park polygons are read from the
snapshot being filtered (`load_park_polygons`); parks are never in scope, so they are
always present. Measured on the 2026-11-21 Geofabrik US extract with the current rule:
264,091 unnamed POIs dropped, of which the exemption restores **31,710** (12%) —
Recreation 15,573 (pitches 15,506), Playground 12,985, Swimming Pool 1,583, Park 1,029,
Other Amenity 537, Self-Storage 3. By tag, the share restored is 41% of dropped
playgrounds and 22% of pitches against 1.2% of swimming pools, which is what the
backyard-pool hypothesis predicts: the rule keeps doing its job on private land. All three
Canyon Rim playgrounds are restored. It takes effect from the next OSM pull (or a re-run of
`apply_residential_exclusion.py` against a `*.preresidential.parquet`); re-running it on an
already-filtered snapshot cannot bring rows back.

**Do not use `conf_mean` to sanity-check this exclusion.** Dropped rows skew
*high* (93,943 in the 0.8–1.0 band against 568 below 0.2), because the turnover
model scores name-change stability and an unnamed POI has no name to change. The
two signals measure different things.

Values already carrying an `EXCLUDE` crosswalk row need no residential rule and
are deliberately absent from `scoped_tags`: `amenity=bbq`, `amenity=shelter`,
`leisure=firepit`, `leisure=hot_tub`, `leisure=slipway`,
`leisure=fitness_station`, `tourism=picnic_site`, `tourism=camp_pitch`.

**Where it is applied.** The polygon layer is built by a second osmium pass
(`wr/landuse=residential`) over the raw Geofabrik extracts — the POI ingest
filter value-scopes `landuse` to `cemetery,religious`, so residential never
reaches it. `download.py` runs this immediately after the snapshot is
assembled and **before** it unlinks the raw PBFs, then filters
`osm_snapshot.parquet` in place, keeping `osm_snapshot.preresidential.parquet`.
The layer is persisted as `landuse_residential.parquet` so retuning the rule is
a config edit plus a re-run of
[apply_residential_exclusion.py](../../scripts/osm_snapshot/apply_residential_exclusion.py),
not another ~11 GB Geofabrik pull.

**This takes effect from the 2026-08 OSM pull onward**, exactly as the access
exclusion did. The 2026-07 snapshot was built before the wiring, so that run
applied the filter retroactively to both `osm_snapshot.parquet` and
`osm_snapshot_rated.parquet` — the snapshot too, because `make rate`
regenerates the rated file from it and would otherwise resurrect the rows.

Predicate and helpers live in
[openpois/osm/residential.py](../../src/openpois/osm/residential.py); the layer
builder is
[build_residential_areas.py](../../scripts/osm_snapshot/build_residential_areas.py).
`tests/test_residential_exclusion.py` pins the predicate and asserts every
`scoped_tags` value still resolves to a published crosswalk row — without that,
a taxonomy edit could leave the spatial rule with nothing to filter.

As with `access`, the history/observations path keeps these rows: they carry no
name-change signal and cannot affect the turnover fit.

## Overture Maps

**Used by**: current-state Overture snapshot (`overture_snapshot.parquet`).

- **URL**: public S3 at `s3://overturemaps-us-west-2/`.
- **Auth**: none (DuckDB + httpfs queries directly).
- **Pipeline**: per-part resumable download → exact-polygon filter, all inside DuckDB. Each of the 16 `part-*.parquet` files streams through a fresh DuckDB connection into a local parquet intermediate under `.parts/<release>/`; coarse-bbox `WHERE` pushes down on Overture's `bbox` struct. Once every part is present, a final `COPY` applies `ST_Within` against the dissolved US + territories polygon and writes the GeoParquet. No pandas materialization; crashed runs resume by skipping existing intermediates.
- **Entry**: [src/openpois/io/overture.py](../../src/openpois/io/overture.py). Returns a `Path`, not a `GeoDataFrame`.
- **DuckDB version limit**: in `pyproject.toml`, `duckdb>=1.4.1,<1.4.3`. 1.4.4 and 1.5.0-1.5.2 crash mid-scan on WSL2 with "Information loss on integer cast" in `HTTPFileSystem::ReadInternal` — tracked as DuckDB issue #21669, fixed in 2.0.0. Before moving the limit, run a full download on WSL2 and all tests.
- **Schema quirks (as of Feb 2026 schema)**:
  - `sources` lists one entry per contributing dataset, plus an `Overture` entry for its confidence calculation. Since 2026-12-29 the snapshot keeps `overture_sources` (the provider datasets, sorted) and `overture_update_time` (the latest provider update, UTC), both without that entry. They are not carried into the conflated file; join on `overture_id`. For 2026-12-16.0 they are saved as `snapshots/overture/20261216/overture_sources.parquet`.
  - `taxonomy` is a named STRUCT `{primary, hierarchy[], alternates[]}` — use `taxonomy.hierarchy[1]` **not** `taxonomy[1]`.
  - `brand` is a singular struct, **not** a `brands[]` array.
  - L0 category names: `food_and_drink`, `shopping`, `arts_and_entertainment`, `sports_and_recreation`, `health_care`.
  - Geometry is native DuckDB GEOMETRY — must `LOAD spatial;` and use `ST_X()` / `ST_Y()`.
  - `brand` is a struct `{wikidata, names{primary, common, rules}}`. We extract both `brand.names.primary AS brand_name` and (since 2026-07-26) `brand.wikidata AS brand_wikidata`, the latter feeding identifier scoring. **Snapshots built before that date lack the column**; `conflate.py` appends it to the load list only when the file schema has it.
- **Upcoming migration**: the deprecated `categories` field is slated for removal in the **September 2026** release, leaving `taxonomy` plus the flat `basic_category` (~280 labels, which Overture recommends for cross-taxonomy mapping and which we do not currently retain). The nested hierarchy itself is not going away; it now runs up to six levels, of which we store `l0..l3`.
- **`taxonomy_allowlist` filters at L0/L1 only.** The download predicate never looks deeper, so an L1 *rename* under a partially-allowlisted L0 silently drops every row beneath it — the failure mode is invisible in the output because the rows simply never arrive. Wholesale-allowlisted L0s (`L1: null`) are immune. Widened 2026-07-27 to add `laundry_service`, `shipping_or_delivery_service`, `storage_facility`, `printing_service` and `geographic_entities/built_feature` (+395k POIs in bbox scope), which is what gives Laundromat, Dry Cleaning, Post Office, Self-Storage, Print and Copy Shop and Marina an Overture side at all.
- **August 2026 restructures** (release `2026-08-19.0`, caught by `compare_taxonomy.py --strict` before the 2026-09 pull): `lifestyle_services/beauty_service` renamed to `personal_or_beauty_service` (allowlist + crosswalk already carried both; the stale crosswalk row was dropped); `food_delivery_service` moved from `shopping/food_and_beverage_store` to `lifestyle_services/food_service` (new `(L0,L2)` crosswalk row keeps it at Fast Food); `place_of_worship` moved up a level under `cultural_and_historic` (absorbed by the existing cascade, 452k POIs). The release also grew +9.3% month-over-month, ~864k of which the conflation-time internal dedup removed again.

### Identifier field coverage (2026-07-22 release, US footprint)

Measured on `20260722_tax3` for the match scorer — see
[match-scoring.md](match-scoring.md):

| field | Overture | OSM |
|---|--:|--:|
| website | 10,476,134 (83%) | 856,040 (17%) |
| phone | 11,555,783 (92%) | 698,192 (14%) |
| brand wikidata | 159,623 (1.27%) | 661,725 (13.2%) |

Two things worth knowing. **Websites are not unique** — only 72% belong to a
single POI, and 633,941 (6.2%) share one with 100+ others (`subway.com` covers
10,834), so they identify a *brand*, not a location. And **branded chains
deduplicate far harder than average**: the 159,623 rows carrying a wikidata id
fall to 83,543 after Overture internal dedup, a ~48% reduction against ~5%
overall, which says a lot about duplication in their Meta/Microsoft/Foursquare
source merge.

### State codes changed in 2026-11-18.0

Overture's `addr_state` now comes as ISO 3166-2 (`US-CA`); earlier releases had `CA`. We publish it
as it comes, so consumers that cut it to two characters get "US".

### The Feb/Mar 2026 taxonomy restructure

Overture cut L0 from 22 to 13 and renamed 407 / reparented 482 / repathed 2,108 categories. The crosswalk was not updated at the time and rotted quietly: by July 2026, **111 of 247 rows (45%) were dead**, 26 shared_labels received zero Overture POIs, and 10.5% of rows fell through to L0-only catch-alls. The monthly `compare_taxonomy.py` check reported clean throughout, because the catch-alls label everything. §6 of that script now catches this — see [taxonomy-setup.md](taxonomy-setup.md). Authoritative taxonomy source: `OvertureMaps/docs` → `docs/guides/places/csv/2026-03-04-categories-hierarchies.csv`.

## Census boundary

**Used by**: both snapshot downloaders (spatial clipping).

- **URL**: `download.general.boundary.source_url` → `https://www2.census.gov/geo/tiger/GENZ2023/shp/cb_2023_us_state_5m.zip` (1:5M cartographic, 50 states + DC + 5 inhabited territories: PR, VI, GU, MP, AS). Note: the 1:20M variant used previously does **not** include territories.
- **Auth**: none.
- **Pipeline**: download ZIP → cache under `directories.boundary` (first-use) → dissolve → buffer outward by `coastline_buffer_m` (default 100 m) in EPSG:6933 (equal-area, so buffer accurate across CONUS / AK / HI / Caribbean territories / western Pacific territories).
- **Entry**: [src/openpois/io/boundary.py](../../src/openpois/io/boundary.py) (`get_us_pr_boundary`).
- **Function-name caveat**: `get_us_pr_boundary` / `load_us_pr_boundary` / `us_pr_unary_polygon` / `us_pr_bboxes` are now misnomers — they cover all 56 STUSPS codes, not just US + PR. Names kept for backwards-compat with existing callers (`scripts/overture/download.py`, etc.); don't rename without coordinating the call sites. Docstrings reflect the actual scope.
- **Returns**: `(boundary_gdf, coarse_bboxes)` — single-row dissolved+buffered polygon (EPSG:4326) plus a list of bboxes for predicate pushdown.
- **Antimeridian**: two bboxes returned, split via per-part centroid at lon=0. The negative-longitude bbox covers CONUS, AK mainland, HI, PR, USVI, and American Samoa (~-170°W). The positive-longitude bbox covers the Aleutian Near Islands (~+172°E), Guam (~+144°E), and the Northern Mariana Islands (~+145°E).
- **Stale cached file**: `directories.boundary` is `versioned: false`. After the 1:20M → 1:5M swap (2026-05-21) the old `cb_2023_us_state_20m.*` files linger in the cache directory. Harmless but worth deleting the next time someone tidies the cache.

