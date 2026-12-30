---
name: verify-pipeline-run
description: Use when the user wants a QA/sanity check on a recently completed pipeline run — row counts, parameter spot-checks, diffs vs. prior versions, or site-side verification. Triggers: "sanity check the run", "verify the new data looks right", "QA the model output", "diff against the last version", "did the upload work".
---

# Verify a pipeline run

Post-run QA runbook. Pick the subsection that matches what just ran.

## Snapshots (OSM / Overture)

Baseline row counts (2026-04-17):
- OSM: ~7.78M
- Overture: ~13.05M (up from ~7.23M after widening `taxonomy_allowlist`; pre-2026-04-17 runs will be lower)

Check:
```python
import pandas as pd
pd.read_parquet(path).shape[0]
```

Flag >5% drops. Known regression patterns:
- **OSM**: PR, USVI, and `american-oceania` are *separate* PBFs from the main `us-latest.osm.pbf` — confirm all 4 got downloaded, filtered, and concat'd. The orchestrator logs `"Processing <name> extract..."` for each; absence of a line in the log = silent skip.
- **Overture**: coarse-bbox pushdown + final DuckDB `ST_Within` — drop means the antimeridian split was lost (Guam/NMI/Aleutians) or the Census boundary failed to load. If the run crashed with "Information loss on integer cast", the DuckDB pin was bumped off 1.4.1 (see [docs/data-sources.md](../../docs/data-sources.md) → Overture Maps).

### Per-territory spot checks

The 2026-05-21 expansion adds GU/VI/MP/AS to the existing 50+DC+PR footprint. Fermi expectations for the *first* territory-inclusive run (no historical baseline yet):
- Combined territory POI count: ~20–50K (well under 1% of the existing total). <1K combined or >100K combined signals boundary clip or american-oceania filter regression.
- Per territory: ~5–15K each. Skew (one territory dominating) is suspicious.

Quick check on the OSM snapshot:
```python
import pandas as pd
osm = pd.read_parquet("~/data/openpois/snapshots/osm/{version}/osm_snapshot.parquet")
print(osm["addr:state"].value_counts().head(20))
# Expect a mix of "GU"/"Guam", "VI"/"USVI", "MP"/"Northern Mariana Islands",
# "AS"/"American Samoa" (OSM doesn't enforce a single value). If any
# territory is missing entirely, the corresponding PBF didn't merge.
print("Longitude extent:", osm.geometry.x.min(), "→", osm.geometry.x.max())
# Should now span ~-171 (American Samoa) to ~+146 (NMI), not just CONUS.
```

Then for the conflated output, also check `shared_label` distribution per territory — if one territory is >50% dominated by a single `shared_label`, suspect either a conflation bug or you accidentally pulled independent Samoa (the country, separate `samoa-latest.osm.pbf` extract — *not* American Samoa).

## OSM history (ghost input)

```bash
make check_history   # scripts/osm_data/check_history_vs_snapshot.py
```

For each snapshot node last edited before the history's `coverage_end`, the
history's last version must have the same timestamp and name. **PASS at ≥ 99.5%
timestamp match.** Baseline: the full `20260902` build vs its snapshot scored
99.905% (1,721,435 nodes; 1,640 missing from history; names 100%). A drop on an
incremental run means missed diffs or a bad fold, so rebuild with
`history_mode: full`. Also read `osm_data/<v>/history_coverage.json`: `mode`,
`coverage_end` and `chain_length` (warns at 12).

## Model output

```
~/data/openpois/osm_turnover_model/{version}/
  fitted_params.csv     # λ and σ per group
  param_draws.csv       # uncertainty bounds
  predictions.csv       # predictions per POI
```

Checks:
- **Was this a full-data fit?** `grep poi_sample_fraction {version}/config.yaml` must show `1.0`. A sampled fit produces a plausible-looking but much weaker model — check this *first*, because every downstream number inherits it. Corroborate in the fit log: `amenity_msa interaction: N cells >= 100 POIs` should read ~4,000, not ~18. `apply_model_random_effects.py` enforces this too, but catch it here rather than 5 h later.
- Row count in `fitted_params.csv` ≈ number of groups (after `min_value_count` filter). A full-data `random_effects` fit is ~9,000 rows; ~1,200 means it was sampled.
- λ values in a sensible range (spot-check against prior `fitted_params.csv`).
- `predictions.csv` head/tail — every POI should have a prediction; no NaNs.
- **Post-territory-expansion runs**: territories are <1% of POIs so global `logit_lambda` / `logit_delta_0` shouldn't move much. A >5% shift on the first territory-inclusive run vs the prior `fitted_params.csv` is worth investigating — could be a real mapping-behavior difference (territory POIs have fewer edits per year because smaller mapper communities) or a bug in `format_observations`.

## Rated snapshot

```
~/data/openpois/snapshots/osm/{version}/osm_snapshot_rated.parquet
```

Confirm `conf_mean`, `conf_lower`, `conf_upper` columns are populated for every row. NaNs indicate groups not covered by any `{stub}_by_*` or `{stub}_constant` fallback.

## Conflation

```
~/data/openpois/conflation/{version}/
  conflated.parquet
  match_diagnostics.parquet
  summary_by_label.csv
```

- Match rate per label in `summary_by_label.csv` should resemble prior run. Large drifts → parameter regression or crosswalk edit.
- **Attribute-coverage check** (added 2026-07 after the merge-phase column bug): non-null share of contact/address columns per `source` class must be far from zero.
  ```python
  import pandas as pd
  df = pd.read_parquet(path, columns = ["source", "phone", "website", "addr_street"])
  print(df.groupby("source").agg(lambda s: s.notna().mean()))
  ```
  Overture-sourced rows should sit near the snapshot's coverage (~90% phone, ~80% website, ~98% street as of 2026-07); OSM-sourced rows are much sparser but still nonzero. **Near-0% on any source class** means merge-phase column plumbing regressed again (see `spill_rows` + `require_all` in `conflate.py`). Caveat: conflated outputs from **before 2026-07-24 carry this bug** (0% on Overture rows) — don't baseline coverage against them.
- `match_diagnostics.parquet` for per-pair forensics when specific matches look wrong.
- **Territory match rates**: expect **lower** OSM × Overture match rates in territories than in CONUS — smaller mapper communities on both sides mean more source-only POIs. A territory match rate that looks CONUS-like is suspicious (possibly accepting cross-territory candidates with overly loose thresholds, or the conflation polygon clip missed a region).

- **`run_summary.md`** also lists the Overture records that switched, the big stores
  listed twice, and each manual override as applied or unmatched.

## Change-detection sample

The release gate: at least 70% of a random sample of demoted places are really closed,
replaced or moved ([docs/change-detection.md](../../../docs/change-detection.md)).

1. Draw 120 rows with `scripts/conflation/sample_cd_vetting.py`.
2. Split them into files of 15 rows and give each to one agent, with the prompt below. Ask
   Nat before starting the agents.
3. `python scripts/conflation/merge_cd_vetting.py --sample <sample.csv> --results
   <result_*.json> --out <merged.json>`. It refuses the merge when an id was not sent, a
   name does not belong to its id, or no search was made. Send only the listed places
   again.
4. Check the `UNCLEAR` rows once more only if they decide the gate.

Prompt (since 2026-12-29; in December the first pass searched little, left 36 of 120 places
unclear, and twice numbered rows by position instead of using their ids):

```
You check whether places on a map are really gone. Read <FILE>.csv. For each row, OSM
mappers removed, renamed or closed the place in `ghost_prior_name`
(`shadow_event_type`), and Overture still lists it as `name` at `lat`, `lon`.

For EVERY row:
1. Make at least one web search, for the name with the street or the city. The fields in
   the file are not evidence. If the first search does not settle it, search again: for
   recent reviews, for "closed" or "moved", and for what is at that address now.
2. Look at the history of the OSM element (https://www.openstreetmap.org/api/0.6/<type>/<id>/history.json;
   the id is in `shadow_ghost_id`). A mapper may only have merged a point into a building.
3. Choose one verdict:
   CLOSED     closed for good
   REPLACED   another business is there now
   MOVED      it left this address and is open elsewhere
   OPEN_HERE  it is open at this address
   UNCLEAR    two different searches did not settle it
   No result at all means UNCLEAR, never CLOSED.

Write <RESULT>.json: a list with one object per row, in this form and nothing else:
{"overture_id": copied from the row, never a row number, "name": copied from the row,
 "verdict": "...", "confidence": "HIGH" | "MEDIUM" | "LOW", "n_searches": number of
 searches for this row, "osm_change": "...", "evidence": "one or two sentences",
 "urls": [pages you opened or whose search result you read]}
```

## Confidence calibration

```
~/data/openpois/conflation/{version}/
  conflated_cd.parquet          # pre-calibration (CD applied)
  conflated.parquet             # canonical, calibrated
  calibration/fit_report.md     # read this first (acceptance, rates, impact)
  calibration/{segment}_curve.parquet + _metadata.json   # grid curves
  calibration_bayes/            # the three fits: draws, diagnostics, figures
  calibration/ht_review_<round>.pdf   # design-weighted check of the deployed map
  calibration/biggest_movers.csv, shift_by_label.csv
  viz/calibration_{curves,reliability,shift}.png
```

Read `fit_report.md` first — see the "Reading the fit report" section of
[docs/confidence-calibration.md](../../docs/confidence-calibration.md) for what
each table means. Then check the deployed output:

- **Row count preserved exactly** against `conflated_cd.parquet`. Calibration
  must never add or drop a row.
- **Range and interval invariants** — these should all be zero:
  ```python
  import duckdb
  print(duckdb.sql(f"""
    SELECT COUNT(*) rows,
      SUM(CASE WHEN conf_mean < 0 OR conf_mean > 1 THEN 1 ELSE 0 END) out_of_range,
      SUM(CASE WHEN conf_mean IS NULL OR isnan(conf_mean) THEN 1 ELSE 0 END) null_conf,
      SUM(CASE WHEN conf_lower > conf_mean + 1e-9 THEN 1 ELSE 0 END) lower_gt_mean,
      SUM(CASE WHEN conf_upper < conf_mean - 1e-9 THEN 1 ELSE 0 END) upper_lt_mean
    FROM read_parquet('{path}')"""))
  ```
- **Monotonicity of the deployed map**: within a segment, a higher input score
  must never yield a lower calibrated value. Check the grids directly (each 1-D
  `conf_mean` column non-decreasing in `score`; the matched grid non-decreasing
  along both axes), then bin the deployed scores for inversions; there should be
  none.
- **Flag counts are plausible**: `shadow_cd` should equal the change-detection
  row count exactly and `unnamed_extrapolated` the unnamed-OSM count. From
  October 2026 there is no `missing_conf` flag: an Overture score of 0.5 is an
  ordinary score, and a missing one fails the ingest.
- **Shadow rows untouched**: every `shadow_matched` row must satisfy
  `conf_mean = conf_mean_uncalibrated`, and shadow rows are the **only** rows
  where `conf_lower > conf_mean` — CD demotes the mean and leaves the interval
  as written, so this inversion on exactly the `shadow_cd` rows (and zero
  others) is the expected signature, not a defect (verified identical on
  20260730 and 20260902).
- **Design-weighted (HT) check**: open `calibration/ht_review_<round>.pdf` (flag
  counts are in `ht_review_<round>.md` beside it; `make calibrate` runs it, and on a
  reuse month run `scripts/conflation/ht_review.py` beside the copied curves). Read the share of bins beyond 1 and 2 SD against the 32%
  and 5% chance baseline, and look at every bin beyond 2 SD. It never fails a run.
- **The curves are the Bayesian mixture.** Every `<segment>_metadata.json` shows
  `method: bayes_fixed_mixture`, `lookup: grid`, `score_decimals: 6` and an
  `acceptance` block with `all: true` (and no `accepted: false`, which marks a test
  export). The matched file also shows `index_mode: grid`. Curves with a `pool` or
  `index` block are v4 curves: stale for October 2026 on (method-change override in
  docs/confidence-calibration.md).
- **Deployed impact is explainable.** The fit report's deployed-impact table gives
  each segment's mean and the share of POIs moving by more than 0.05 and 0.10
  against the prior release. The October 2026 switch from v4 is a method change, so
  shifts are expected; sanity-check `shift_by_label.csv` for movers that the curves
  do not explain.
- **Curves are release-specific.** If `snapshot_overture` or the turnover model
  moved but `versions.calibration` did not, the curves are stale — re-export the
  handoff from openpois-validator and refit.

## Site

- Open the deployed site (or `npm run dev` locally after a constants.js bump).
- Browser console: no CORS, no 404s on `data.source.coop` URLs.
- Filter dropdown: each source (OSM / Overture / Conflated) loads.
- Popups non-empty; taxonomy legend rendered; all three layers visible from zoom 10, and no "layer unavailable" banner.
- Overture filter panel lists the L0 groups, and the popup shows a taxonomy path.
- **PMTiles completeness.** The archives must keep every POI at their top zoom
  (`publish.pmtiles.extend_zooms_if_still_dropping`). For a dense z14 tile (Midtown
  Manhattan is z14 4824/6157), sum the features of its children at the archive's top
  zoom (`tippecanoe-decode <archive> z x y`; byte 101 of the header is the top zoom)
  and compare with the source rows inside the tile's bounds. The sum should be at
  least the row count (edge buffers duplicate some points). Before 2026-10-03 the
  archives stopped at z14 and kept 19-75% of POIs there.
- **Post-territory-expansion runs**: pan to all 4 new territories — Guam (~+144°E) and American Samoa (~-170°W) are the longitudes most likely to expose tile-wrap or PMTiles edge bugs that haven't been exercised before. Verify points render at all 4 territories. Geocoder check: `"Hagåtña"`, `"Charlotte Amalie"`, `"Saipan"`, `"Pago Pago"` should resolve in the search bar (Stadia `boundary.country` now includes `PR,VI,GU,MP,AS`).

## Published release (Source Cooperative)

Verify by reading the *public* path, which is the legacy flat bucket and not the
proxy the upload wrote through:

```python
import pyarrow.dataset as ds, pyarrow.fs as pafs
fs = pafs.S3FileSystem(anonymous = True, region = "us-west-2")
BASE = "us-west-2.opendata.source.coop/henryspatialanalysis/openpois"
d = ds.dataset(f"{BASE}/<version>/conflated-parquet/", filesystem = fs,
               format = "parquet", partitioning = "hive")
print(d.count_rows(), len(d.schema.names))
```

- **Row count and column count** must match the local partitioned tree.
- **Schema is a superset of the previous release** — diff `d.schema.names`
  against the prior version's, so third-party queries keep working. Additions
  are fine; a disappearance is a regression.
- **`latest/` matches the new version**, since it is mirrored last and is what
  the site and all README quickstarts default to. Compare its row count to the
  dated folder.
- A `NoSuchBucket` here means you used the *write* addressing by mistake; see
  the access-path table in [docs/data-versioning.md](../../docs/data-versioning.md).

## Recording issues

Anything anomalous becomes a GitHub issue, so follow-ups don't drop: propose it to Nat at the end of the session. Also propose a comment or a close for each issue in the milestone that this run was meant to cover, and move the rest to the next milestone. From October 2026, the calibration QA includes the standard Horvitz–Thompson check: per-bin design-weighted gold rates against the deployed map, in the review PDF `calibration/ht_review_<round>.pdf`. It never fails a run. Bins more than ±1 SD off are marked for Nat's review; about 32% of bins cross 1 SD by chance, so read the share flagged against that. See issue #67.
