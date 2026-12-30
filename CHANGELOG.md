# Changelog

## Unreleased

Code changes for the next release. No data has been published with them yet.

- **OSM dataset: new names for the confidence columns.** `turnover_conf_mean`,
  `turnover_conf_lower` and `turnover_conf_upper` hold the turnover-model result, which is
  not the calibrated probability called `conf_mean` in the conflated dataset. The next
  release has both names; the one after drops `conf_mean`, `conf_lower` and `conf_upper`
  from `osm-parquet/`.
- **Ids survive when a mapper replaces a point by its building.** The new area takes over
  the id if it has the same name, lies within 50 m, and is the only candidate.
  `id_changes.parquet` has the new type `element_merged`. Between 2026-11-24-v0 and
  2026-12-17-v0 this would have kept 338 ids.
- **Recycling centres** (`amenity=recycling` with `recycling_type=centre`) are included
  under Other Amenity. Containers stay out.
- **Optional matching rules, all off** (`conflation.match_options`): big stores measured to
  their outline, no match between a large site and a differently named part of it, unnamed
  places scored on the evidence they have, and shared websites counted less. Also
  optional: keep showing the Overture record of the last release. Matching is unchanged
  until one is turned on.
- **The snapshot keeps each Overture record's providers and last update.**
- **Version details in the README are recorded by the pipeline**, not typed by hand.
- **Manual overrides:** a missing file stops the run, and the run summary lists each
  override.
- **Website:** the address of the map holds the source and the selected place types, and a
  Share button copies it.

## 2026-12-17-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-12-16                                  |
| Overture release       | `2026-12-16.0` (pinned)                     |
| OSM snapshot rows      | 4,628,985                                   |
| Overture snapshot rows | 17,756,657                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 18,863,023  | 17,222,801   | +1,640,222 (+9.52%)     |
| Matched OSM × Overture       | 1,965,187   | 1,888,519    | +76,668 (+4.06%)        |
| OSM-only                     | 2,649,321   | 2,709,362    | −60,041 (−2.22%)        |
| Overture-only                | 14,248,515  | 12,624,920   | +1,623,595 (+12.86%)    |
| Shadow-matched (CD penalty)  | 29,404      | 27,414       | +1,990 (+7.26%)         |
| Shared labels                | 104         | 104          | 0                       |

Growth follows the upstream Overture release, which is 13.2% larger than 2026-11-18.0
(1,519,712 rows were removed by internal dedup). Overture's US coverage grew about 10%
in every top-level category, food and drink most (+18%). Of the 2.48M new GERS ids,
about 1.35M carry a confidence of exactly 0.77, and most of the new ids sampled list
Foursquare as a source. More matches and the identifier change below account for most
of the fall in OSM-only rows. Match *rates* fall for food labels (Restaurant 21.1% →
17.7%) because the Overture denominator grew, while matched counts rose for every
label.

Confidence moves against 2026-11-24-v0 (unflagged rows): Overture-only mean
`conf_mean` 0.637 → 0.634, OSM-only 0.816 → 0.816, matched 0.899 → 0.899.

The calibration curves are the 2026-10-01-v0 curves, reused for the third time. Overture's
confidence scores moved more this month than last but stayed within the reuse rule:
between 2026-11-18.0 and 2026-12-16.0, on 15,272,340 shared GERS ids, RMSE 0.068, mean
difference +0.012, 5.5% of POIs moving by more than 0.1 (limits 0.10, 0.03, 10%). A
one-off check against the Overture release the curves were fitted on gave the same
result (RMSE 0.068, +0.012, 5.5%).

**Change-detection release gate: passed.** In a random sample of 120 demoted
(`shadow_cd`) POIs, checked against web evidence, 86 (71.7%) were really closed,
replaced or moved, against a bar of 70%; 19 were still open and 15 could not be
settled. Renames (25 of 29) and `disused:`-style closures (25 of 27) were reliable;
outright OSM deletions were not (23 of 45), since many are clean-up rather than closure.

**Known issues.** The calibration curves were validated before Overture added the
roughly 1.35M new records described above, so their calibration on this new source mix
is unchecked; the next validation round will sample them as a separate stratum. Matches
between nested facilities on one site (a university and one of its departments, a
resort and its water park) remain the main source of wrong matches.

No manual overrides were applied in this release.

### Methods changes vs. prior release

- **Change detection measures survivor distance to polygon outlines.** A demotion is
  suppressed when a same-named POI still exists in current OSM within 150 m. That
  distance was measured to the survivor's centroid, so a school or park redrawn as a
  large campus or park area sat too far away and its old node's deletion demoted a
  place that is still open. Distance is now measured to the nearest edge of a polygon
  survivor (zero inside it). This suppressed 980 more demotions; in a sample of 120 of
  them, 101 (84%) were still open and 10 (8%) were really gone.
- **Identifier evidence ignores same-company websites and corporate phone numbers.**
  Two websites on the same registrable domain but with different paths (a store-locator
  page and the corporate home page, or two URL schemes for one chain) no longer count
  as disagreeing; they count as no evidence. A phone number shared by more than 25 POIs
  in a source is treated as absent. Before, such pairs were scored as conflicting
  identifiers and fell below the match threshold: this release matches 10,712 more
  pairs, and Aldi stores matched rise from 1,204 to 1,862. In a web-checked sample the
  newly matched pairs were the same place in 26 of 30 (score 0.70–0.80) and 28 of 30
  (0.80–0.84) cases.
- **Department Store type scores keep their pre-split floor for one release.** When
  Department Store was split out of Clothing Store in 2026-11-24-v0, its type scores
  had little evidence behind them, which unmatched supermarkets paired with Overture
  department-store records (mostly Walmart). For this release each Department Store
  type score is at least what Clothing Store scored before the split (62 cells raised;
  Supermarket × Department Store 0.419). The floor expires after this release.
- **Monitoring and tooling.** The remote stage watcher reports CPU use and flags a stage
  whose log has not grown for an hour; `--test` change-detection runs read and write
  only `_test` files.

## 2026-11-24-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-11-24                                  |
| Overture release       | `2026-11-18.0` (pinned)                     |
| OSM snapshot rows      | 4,612,368                                   |
| Overture snapshot rows | 15,692,722                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 17,222,801  | 16,873,428   | +349,373 (+2.07%)       |
| Matched OSM × Overture       | 1,888,519   | 1,871,280    | +17,239 (+0.92%)        |
| OSM-only                     | 2,709,362   | 2,675,717    | +33,645 (+1.26%)        |
| Overture-only                | 12,624,920  | 12,326,431   | +298,489 (+2.42%)       |
| Shadow-matched (CD penalty)  | 27,414      | 26,012       | +1,402 (+5.39%)         |
| Shared labels                | 104         | 102          | +2                      |

Growth follows the upstream Overture release (+2.2% rows month-over-month, of which
1,159,395 were removed by internal dedup) and, on the OSM side, the park exemption
below. Two labels are new (Small Grocery, Department Store).

Confidence moves against 2026-10-22-v0 (unflagged rows): Overture-only mean
`conf_mean` 0.640 → 0.637, OSM-only 0.817 → 0.816, matched 0.901 → 0.899.

The calibration curves are the 2026-10-01-v0 curves, reused verbatim: Overture's
confidence scores did not drift between releases 2026-10-21.0 and 2026-11-18.0 (on
15,092,680 shared GERS ids: RMSE 0.022, mean difference +0.0003, 0.70% of POIs moving
by more than 0.1), which is within the reuse rule.

**Change-detection release gate: passed.** In a random sample of 120 demoted
(`shadow_cd`) POIs, checked against web evidence, 90 (75%) were really closed,
replaced or moved, against a bar of 70%; 12 were still open and 18 could not be
settled. Renames and `disused:`-style closures were reliable; most wrong demotions
were schools whose OSM node was redrawn as a campus area.

**Known issues.** About 700 Aldi stores are listed twice (once from OSM, once from
Overture): Overture changed Aldi's store URLs in 2026-11-18.0, so the two no longer
agree and the pair scores below the match threshold. Up to 349 supermarkets (mostly
Walmart) that matched an Overture department-store record in 2026-10-22-v0 are
unmatched for a related reason: their type score fell when Department Store was split
out of Clothing Store. Both are on the list for the next release.

No manual overrides were applied in this release.

### Methods changes vs. prior release

- **New label: Small Grocery.** OSM `shop=grocery`, `greengrocer`, `food`, `produce`,
  `specialty_grocer` and `organic` (about 2,450 features, previously *Other Shop*). It has
  no Overture category of its own: Overture files small grocers under `grocery_store`,
  which stays *Supermarket*, and a matched place takes its OSM label.
- **New label: Department Store.** OSM `shop=department_store` (about 12,200) and Overture
  `department_store` (about 30,500) move out of *Clothing Store*. Off-price chains tagged
  `department_store` (Ross, TJ Maxx, Marshalls, Burlington) and Overture's Walmart rows in
  that category are included; `superstore` stays *Supermarket*. Until the next refit the
  turnover model rates both new labels from its average across labels.
- **Type scores for new labels.** `build_type_affinity.py` relabels the prior run's
  confirmed pairs for labels added since, and an OSM-only label inherits its prior from
  `conflation.type_affinity_prior_parents`.
- **`make conflate_reuse PRIOR=<v>`** runs a month that reuses the prior calibration curves
  instead of refitting. `reuse_calibration.py` copies them into the new version's
  `calibration/` with a provenance note, and refuses when the Overture drift gate breached
  or was not run.
- **Same-brand OSM duplicates are merged.** OSM maps many places twice with valid
  tags: a drugstore building (`shop=chemist`) and the pharmacy counter inside it
  (`amenity=pharmacy`), two canopies of one fuel station, a church building and its
  grounds. Each was released as its own POI. A new stage, `dedup_osm_brand.py`, runs on
  the merged rows before the stable ids and folds an OSM-only row into a kept row of the
  same label within 50 m whose brand matches (brand, else name, with generic words such
  as "pharmacy" dropped; token_set_ratio >= 90). A row matched to Overture is always
  kept, and Overture-only rows are never touched. It runs for 19 labels chosen by spot
  check (Pharmacy, Gas Station, Fast Food, Hotel, Restaurant, Bank, Place of Worship,
  Self-Storage, Car Dealer, Supermarket, Discount Store, Recreation, Car Wash, Real
  Estate, Tire Store, Car Rental, Pet Store, Bar, Kindergarten); ATMs, charge points,
  clinics and kids / sub-brand stores are left alone (table in
  `scripts/conflation/README.md` section 8). On 2026-10-22 it absorbs 8,940 rows into
  8,727 kept rows (Pharmacy 4,332, Gas Station 2,111, Fast Food 560, Hotel 380, ...).
  The absorbed element's id is recorded as `merged_into` the kept row's id in
  `id_changes.parquet`.
- **New column `absorbed_osm_keys`** (list<string>, null when empty): the OSM elements
  merged into the row, as `node/123` / `way/456` / `relation/789`, so a lookup by OSM
  element still finds the place.
- **A kept node takes the building's geometry.** When the kept row is an OSM node and a
  building way or relation was merged into it, the row's geometry is the building's
  (2,334 rows on 2026-10-22). `bbox` and `geohash` follow the new geometry;
  `match_distance_m` still describes the OSM x Overture link. In this release the
  stage absorbs 8,936 elements into 8,722 kept rows.
- **Unnamed playgrounds and pitches in public parks are kept.** The residential-landuse
  exclusion now exempts a point that also falls inside a public `leisure=park` /
  `leisure=recreation_ground` polygon (`access` not private). US residential blocks
  often enclose city parks, and the rule was dropping their unnamed playgrounds and
  pitches (Canyon Rim Park, Millcreek UT). Measured on the 2026-11-21 US extract it
  restores 31,710 of the 264,091 rows the rule drops (Recreation 15,573, Playground
  12,985, Swimming Pool 1,583, Park 1,029, Other Amenity 537). On the 2026-11-24
  extract it restores 32,381.
- **New column `airside`**: the OSM `airside` tag, carried like `access` (null for
  Overture-only rows). `yes` marks a place past airport security, which a traveller
  outside the airport cannot reach (318 rows in this release). Releases before
  2026-11-24-v0 carry it as all null.

## Stable ids (v1 re-issue of every release, 2026-10-26)

Every release from 2026-04-23 to 2026-10-22 was re-issued as `<date>-v1`. The
only changes from `-v0` are:

- **`unified_id` is now release-stable and unique.** It is an opaque
  `opoi_` + 16-character id that stays with a place as long as either of its
  source records (OSM element or Overture place) persists. The old
  `matched:<osm>_<overture>` / `osm:<osm_id>` / `overture:<overture_id>` ids
  changed whenever a match partner changed, and `osm:<osm_id>` collided for a
  node and a way with the same number (148 duplicates in 2026-10-22-v0). The ids
  were replayed forward from 2026-04-23, so they can be followed across the whole
  history. When two places merge, the OSM side's id survives.
- **New `ids/` folder** in every release: `id_registry.parquet` (every source key
  seen so far and its id), `id_changes.parquet` (ids minted, merged, split,
  retired or revived since the previous release) and, in the v1 re-issues,
  `id_migration_v0_v1.parquet` (each row's v0 id and its v1 id).
- **`osm_id` is int64** in every v1 release (it was a double up to 2026-09-02).
- The conflated PMTiles of 2026-10-22-v1 carry the new ids and `overture_id`.
  Older v1 folders keep their v0 tiles, whose `unified_id` is the v0 id.

Confidence values, row sets and every other column are identical to v0. The
`-v0` folders stay published, with a pointer to v1.

Share of the prior release's ids still present:

| Release | Rows | v1 ids kept | v0 ids kept |
| ---------- | ---------- | ------: | ------: |
| 2026-05-21 | 17,989,377 | 95.02% | 90.43% |
| 2026-06-27 | 14,278,577 | 78.25% | 73.81% |
| 2026-07-30 | 14,613,331 | 84.80% | 79.53% |
| 2026-09-02 | 15,586,580 | 96.51% | 95.19% |
| 2026-10-01 | 16,591,754 | 96.89% | 96.03% |
| 2026-10-22 | 16,873,428 | 99.01% | 98.44% |

The June and July dips follow rows leaving the data, not id churn: 2026-06-27
has 3.7M fewer rows than 2026-05-21, and 2026-07-30 introduced the non-POI and
private-property exclusions. Those ids are retired in either scheme.

Id changes against the prior release:

| Release | Carried forward | Minted | Merged | Split | Retired | Revived | Replaced (guard) |
| ---------- | ---------: | --------: | ------: | ------: | --------: | ------: | ----: |
| 2026-04-23 | 0 | 17,788,585 | 0 | 0 | 0 | 0 | 0 |
| 2026-05-21 | 16,901,845 | 1,087,532 | 196,343 | 189,207 | 689,423 | 0 | 1,432 |
| 2026-06-27 | 14,109,320 | 169,257 | 92,075 | 65,768 | 3,819,282 | 32,730 | 1,773 |
| 2026-07-30 | 12,802,549 | 1,810,782 | 87,878 | 376,404 | 2,082,058 | 694,761 | 1,686 |
| 2026-09-02 | 14,370,292 | 1,216,288 | 98,565 | 40,693 | 410,533 | 267,421 | 1,976 |
| 2026-10-01 | 15,343,513 | 1,248,241 | 25,506 | 33,943 | 458,861 | 242,351 | 1,504 |
| 2026-10-22 | 16,557,628 | 315,800 | 26,004 | 30,540 | 137,256 | 129,719 | 883 |

"Replaced (guard)": an OSM element retagged as a different business (its name
fails the change-detection name gate) gets a new id.

## 2026-10-22-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-10-21                                  |
| Overture release       | `2026-10-21.0` (pinned)                     |
| OSM snapshot rows      | 4,552,550                                   |
| Overture snapshot rows | 15,360,783                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 16,873,428  | 16,591,754   | +281,674 (+1.70%)       |
| Matched OSM × Overture       | 1,871,280   | 1,855,640    | +15,640 (+0.84%)        |
| OSM-only                     | 2,675,717   | 2,673,948    | +1,769 (+0.07%)         |
| Overture-only                | 12,326,431  | 12,062,166   | +264,265 (+2.19%)       |
| Shadow-matched (CD penalty)  | 26,012      | 25,412       | +600 (+2.36%)           |
| Shared labels                | 102         | 102          | —                       |

A routine monthly refresh with no methods change. Growth follows the upstream
Overture release (+2.4% rows month-over-month, of which 1,143,160 were removed
by internal dedup). Per-label match rates are within one percentage point of
2026-10-01-v0.

Confidence moves against 2026-10-01-v0 (unflagged rows): Overture-only mean
`conf_mean` 0.641 → 0.640, OSM-only 0.817 → 0.817, matched 0.902 → 0.901. At
most 0.5% of POIs in any segment move by more than 0.05.

### Methods changes vs. prior release

- **None to the published method.** The calibration curves are the
  2026-10-01-v0 curves, reused verbatim: Overture's confidence scores did not
  drift between releases 2026-09-23.1 and 2026-10-21.0 (on 14,964,964 shared
  GERS ids: RMSE 0.018, mean difference +0.0007, 0.46% of POIs moving by
  more than 0.1), which is within the reuse rule.
- **Type-affinity table rebuilt** against the 2026-10-21.0 category hierarchy
  from the 2026-10-01-v0 matches.
- **Change-detection release gate still deferred.** The vetted precision
  sample of ≥ 100 demoted POIs, deferred in 2026-10-01-v0, was not measured
  for this release either.
- No manual overrides were applied in this release.

## 2026-10-01-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-09-29                                  |
| Overture release       | `2026-09-23.1` (pinned)                     |
| OSM snapshot rows      | 4,535,124                                   |
| Overture snapshot rows | 15,003,463                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 16,591,754  | 15,586,580   | +1,005,174 (+6.45%)     |
| Matched OSM × Overture       | 1,855,640   | 1,817,729    | +37,911 (+2.09%)        |
| OSM-only                     | 2,673,948   | 2,685,038    | −11,090 (−0.41%)        |
| Overture-only                | 12,062,166  | 11,083,813   | +978,353 (+8.83%)       |
| Shadow-matched (CD penalty)  | 25,412      | 31,411       | −5,999 (−19.10%)        |
| Shared labels                | 102         | 102          | —                       |

Growth again follows the upstream Overture release (+8.8% rows month-over-month,
of which 1,066,183 were removed by internal dedup, against 864,165 last month).
The shadow-matched count falls with the stricter same-entity rule below.

Confidence moves against 2026-09-02-v0, from the new calibration (unflagged
rows): Overture-only mean `conf_mean` 0.683 → 0.644 (60.4% of POIs move by more
than 0.05, 3.9% by more than 0.10); OSM-only 0.817 → 0.817; matched 0.908 →
0.903 (9.8% and 2.1%).

### Methods changes vs. prior release

- **New `overture-pmtiles/` folder (added 2026-10-02).** `overture.pmtiles`
  tiles this release's Overture input snapshot, and
  `overture_categories.json` counts its POIs by taxonomy L0 and
  `basic_category`. The tile properties follow Overture's current Places
  schema: `basic_category` for filtering, plus `taxonomy_primary` and the full
  `taxonomy_hierarchy` path. The files were added to the published version.
- **All three PMTiles archives rebuilt (2026-10-03) so no POI is dropped.**
  The original archives stopped at z14, and tippecanoe's density-based
  dropping kept only 29% of conflated POIs in a Midtown Manhattan z14 tile
  (44% in downtown LA, 75% in north Seattle). Deeper views only enlarge z14,
  so the dropped POIs were missing at every zoom. The archives now add zoom
  levels past z14 until the top zoom drops nothing. The parquet datasets are
  unchanged.
- **`overture_categories_alternate` follows Overture's new taxonomy.** Overture
  removed its deprecated `categories` field in release 2026-09-23.1, so the
  column now holds `taxonomy.alternates`: the same idea (secondary categories),
  in the new taxonomy's vocabulary. Matching never read it.
- **An Overture confidence of exactly 0.5 is an ordinary score.** Earlier
  releases flagged these rows `calibration_flag = 'missing_conf'`, on the
  belief that conflation had imputed 0.5 for a missing provider confidence.
  No Overture release we have ingested has had a missing confidence (0, 1,178
  and 2,767 rows at exactly 0.5 in the June, July and August 2026 releases,
  all Overture's own values), so the flag is gone and those rows are
  calibrated like any other Overture row. The ingest now stops on a missing or
  out-of-range confidence instead of filling a placeholder.
- **Monthly ghost history rolls forward from daily diffs.** When the turnover
  model is not refit, `download.osm.history_mode: incremental` (now the
  default) builds `osm_data` by rolling last month's history parquets forward
  with Geofabrik's public daily diffs, about 0.4 GB a month instead of the
  23.4 GB full-history extract. Ghost building is unchanged. Two differences
  from a full build: same-day edits collapse into one version, and deletions
  are stamped with the diff's cut time (median 13 h, at most 24 h after the
  real deletion). Backtest (roll `osm_data/20260724` forward 2026-07-13 →
  2026-08-18, then compare with the full `20260902` build on shared nodes):
  named, labeled ghosts 99.06% recall and 99.25% precision (gate ≥ 97%).
  Renames are the weakest type (98.0% / 95.5%) because bursts of same-day
  renames collapse. The rolled history matched the September snapshot's node
  state better than the full build did (99.99% vs 99.91% timestamp match).
  Rolled history is not used for refits.
- **Confidence is calibrated by three Bayesian monotone-spline models.** The
  published `conf_mean` is the posterior mean of P(the POI exists and is open)
  from one model per detection segment: a monotone curve over the Overture
  confidence for Overture-only POIs, a monotone curve over the OSM turnover
  score for OSM-only POIs, and a surface over both scores, monotone in each,
  for matched POIs. The models are fitted in JAX
  (`openpois.conflation.calibration_bayes`) to the validation sample. Gold
  rows count as labelled; rows with only an LLM verdict enter through a
  mixture likelihood whose verdict rates, P(verdict | exists) and P(verdict |
  gone) over all three verdicts (unverifiable included), are fixed from the
  gold, design-weighted. Rates taken among definitive verdicts only would
  bias the curves low, since closed POIs are far more often unverifiable
  (Overture: 56% of closed POIs get a definitive verdict, against 90% of open
  ones); the corrected rates raise the Overture curve by about 0.02. The July
  and October 2026 validation rounds are pooled. All three fits pass the
  acceptance rule (no divergences, R̂ ≤ 1.005, bulk and tail ESS ≥ 1,300);
  the matched fit samples at target acceptance 0.998. Against the pooled
  gold, design-weighted, the deployed map is calibrated in the large in every
  segment (Overture 0.642 against a gold rate of 0.640). It cannot follow one
  feature of the Overture gold: POIs scored below about 0.29 exist more often
  (0.67) than those scored 0.29 to 0.85 (0.40 to 0.49), which a monotone curve
  must average out. `conf_lower` / `conf_upper` are the 95% posterior interval; for
  matched POIs it is too narrow (about 0.75 coverage in simulation), a known
  limitation to be fixed. This replaces the v4 binned curves of the July and
  September releases, which are retired; the matched interaction index and
  bin-level bands that had been planned for this release were superseded
  before shipping. In cross-validation on round 20260730 the same model with
  fixed fractional labels instead of the mixture tied the v4 curves (pooled
  relative Brier 0.996, 95% interval 0.990 to 1.002); the mixture form has not
  been cross-validated. Each release now also carries a design-weighted review of the
  deployed map (`calibration/ht_review_<round>.pdf`), which compares it with
  the validation sample's rates, silver labels corrected for
  misclassification.
- **Change detection demotes only same-entity ghosts.** The shadow matcher
  now requires the ghost's prior name / brand to match the Overture name /
  brand (`min_prior_name_match_score` 0 → 70 on normalised names: accents,
  case, punctuation, legal suffixes and a shared trailing category token
  removed; token subset / superset pairs pass). This reverses the May-2026
  "decision rule A" choice and deletes the rule that *dropped*
  subset/superset pairs as obvious same-entity matches. Motivation: a 57-row
  web-verified sample of 2026-09-02-v0 `shadow_cd` rows measured the loose
  matcher at 31% precision (different-name demotions 76% spurious, same-name
  62% spurious). Guards shipped with it: unnamed ghosts never demote; a
  `substantial_rename` ghost is skipped when Overture already carries the
  new name; the current-OSM-survivor filter searches the full filtered
  snapshot (nodes, ways, relations) within 150 m (was rated POIs within
  50 m); ghosts older than 3 years are dropped at run time; named
  `lifecycle_prefix_added` / `primary_tag_deleted` ghosts are now emitted.
  This release has 25,412 shadow-matched rows, against 31,411 in
  2026-09-02-v0.
  **Release gate deferred.** The planned gate, ≥ 70% precision (listing
  actually closed / moved) on a hand- or LLM-vetted sample of ≥ 100 demoted
  POIs, was not measured before this release, so the precision of the new
  matcher is unmeasured. The vetted sample is carried to the next release.
- **Manual confidence overrides, applied after calibration.** New last
  stage of `make conflate` (`apply_manual_overrides.py`) reads a
  hand-curated CSV (`unified_id, overture_id, action, reason, date,
  report_id`) appended by the Close triage lane and forces `exclude` rows
  to `conf_mean = conf_lower = conf_upper = 0` (`calibration_flag =
  'manual_exclude'`) and `include` rows to 1 (`'manual_include'`). Rows are
  kept, so schema and counts are unchanged; the two new flag values join
  `shadow_cd` and `unnamed_extrapolated`. No overrides were applied in this
  release.
- **Type-affinity table rebuilt** against the 2026-09-23.1 category hierarchy
  from the 2026-09-02-v0 matches.

## 2026-09-02-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-09-01                                  |
| Overture release       | `2026-08-19.0` (pinned)                     |
| OSM snapshot rows      | 4,508,280                                   |
| Overture snapshot rows | 13,785,024                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 15,586,580  | 14,613,331   | +973,249 (+6.66%)       |
| Matched OSM × Overture       | 1,817,729   | 1,787,072    | +30,657 (+1.72%)        |
| OSM-only                     | 2,685,038   | 2,678,337    | +6,701 (+0.25%)         |
| Overture-only                | 11,083,813  | 10,147,922   | +935,891 (+9.22%)       |
| Shadow-matched (CD penalty)  | 31,411      | 30,340       | +1,071                  |
| Shared labels                | 102         | 102          | —                       |

Growth is driven by the upstream Overture release (+9.3% rows month-over-month,
of which 864,165 were removed again by internal dedup). The OSM snapshot is
−5.4% vs July: this is the first pull with the value-scoped ingest filter
applied at PBF-filter time, and the removed rows are entirely non-destination
object values (e.g. `tourism=information`, `tourism=picnic_site`) that the July
taxonomy overhaul had already unlabelled.

### Methods changes vs. prior release

- **Confidence calibration reused, not refit.** A new monthly drift gate
  (`scripts/overture/compare_confidence.py`) compares Overture confidence on
  matched GERS ids across releases; 2026-08-19.0 passed with wide margin
  (RMSE 0.036, mean bias +0.005, 2.0% of POIs moving |Δ| > 0.1), so the July
  validation round's fitted curves were applied verbatim to this release.
  **`conf_mean` is therefore directly comparable to 2026-07-30-v0.** The
  decision rule is documented in the repo
  (`.claude/docs/confidence-calibration.md`).
- **Shadow-match threshold now 0.70.** `min_shadow_match_score` was raised
  0.50 → 0.70 after the July run and takes effect here (first release built
  with it).
- **Crosswalk updates for Overture's August taxonomy.** The
  `beauty_service` → `personal_or_beauty_service` rename and the
  `food_delivery_service` move under `lifestyle_services` are remapped to their
  prior shared labels; the `place_of_worship` restructure is absorbed by the
  existing cascade. No shared labels added or removed.
- **Type-affinity table rebuilt** against the 2026-08-19.0 category hierarchy
  (k = 100, identifier-confirmed pairs from the July conflation).

## 2026-07-30-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-07-24                                  |
| Overture release       | `2026-07-22.0` (pinned)                     |
| OSM snapshot rows      | 4,764,221                                   |
| Overture snapshot rows | 12,606,804                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 14,613,331  | 14,922,534   | −309,203 (−2.07%)       |
| Matched OSM × Overture       | 1,787,072   | —            | see note                |
| OSM-only                     | 2,678,337   | —            | see note                |
| Overture-only                | 10,147,922  | —            | see note                |
| Shadow-matched (CD penalty)  | 30,340      | —            | —                       |
| Shared labels                | 102         | 93           | +9                      |

Row counts are not directly comparable to the 2026-06-27 release: the July run
also introduced the taxonomy overhaul and two non-POI exclusions (the
residential-landuse spatial rule and the wildcard → inclusion-set change).

### Methods changes vs. prior release

- **Confidence calibration (new, headline change).** `conf_mean` on the
  conflated dataset is now a **calibrated probability that the POI exists and
  is currently open to the public**, estimated from an independent validation
  sample (7,504 researched POIs, 2,362 with human-confirmed status) via a
  design-based two-phase estimator, and fitted separately per detection
  segment. This replaces three uncalibrated constants: the `0.588/0.412`
  matched blend, the flat `×0.7` downweight on Overture-only confidence, and
  the OSM-only passthrough. **`conf_mean` is therefore not comparable to any
  earlier release**; `conf_mean_uncalibrated` retains the old-style value.
  Matched POIs now combine both source scores through a *fitted* log-odds pool
  rather than a fixed linear blend.
  - New columns: `conf_mean_uncalibrated`, `calibration_flag`.
  - `conf_lower` / `conf_upper` are now populated for **all** segments; they
    were null for every Overture-only row in prior releases.
  - Mean `conf_mean` by segment: matched 0.878 → 0.907, OSM-only 0.780 →
    0.802, Overture-only 0.570 → 0.684.
  - `conf_mean` in `osm-parquet/` is unchanged and remains the *uncalibrated*
    OSM turnover posterior. The two datasets' confidence columns are no longer
    numerically comparable — see the README.
- **Taxonomy overhaul.** Crosswalk wildcards for `amenity`/`office`/`leisure`/
  `tourism` replaced with explicit inclusion sets; only `shop` and `healthcare`
  keep a wildcard. Shared labels 93 → 102.
- **Non-POI exclusions.** Unnamed POIs inside `landuse=residential` polygons,
  and unnamed POIs with `access=private|no`, are no longer published.
- **Match scoring rework.** Type affinity replaces the exact/0.5/0 type tiers,
  real identifier scoring, per-pair conditional component weights, and
  `min_match_score` raised 0.50 → 0.70.

## 2026-05-21-v0

### Snapshot inputs

| Source                 | Value                                       |
| ---------------------- | ------------------------------------------- |
| OSM snapshot date      | 2026-05-21                                  |
| Overture release       | `2026-05-20.0` (pinned)                     |
| OSM snapshot rows      | 8,799,633                                   |
| Overture snapshot rows | 13,458,763                                  |
| Boundary footprint     | US + all territories (PR, USVI, GU, MP, AS) |

### Conflated output

| Metric                       | This run    | Prior        | Δ                       |
| ---------------------------- | ----------- | ------------ | ----------------------- |
| Total rows                   | 17,989,377  | 17,788,585   | +200,792 (+1.13%)       |
| Matched OSM × Overture       | 2,696,484   | 2,677,091    | +19,393 (+0.72%)        |
| OSM-only                     | 6,103,149   | 6,031,413    | +71,736 (+1.19%)        |
| Overture-only                | 9,189,744   | 9,080,081    | +109,663 (+1.21%)       |
| Shadow-matched (CD penalty)  | 47,925      | n/a          | new — first run with change detection |
| Shared labels                | 93          | 93           | unchanged set           |

### Methods changes vs. prior release

- **Change detection (new).** Post-conflation pass that reconstructs "ghost" POIs from OSM history (deleted or renamed nodes) and uses them to penalize unmatched Overture POIs that shadow-match a ghost. Penalty multiplies the Overture row's `conf_mean` by the per-`shared_label` δ from the fitted turnover model. 47,925 rows penalized this run. Adds audit columns to every conflated row: `shadow_matched`, `shadow_ghost_id`, `shadow_event_type`, `shadow_event_timestamp`, `shadow_score`, `shadow_distance_m`, `original_conf_mean`. **PR #29**; design in `docs/change-detection.md`.
- **US territory expansion.** Spatial footprint widened from CONUS + PR to include all US territories (PR, USVI, GU, MP, AS). Affects both snapshots and the conflation domain. **PR #31**.
- **Wider metadata propagation.** Additional OSM and Overture metadata fields now flow through to the conflated parquet (website, wikidata, wikipedia, etc.). **PR #30**.
- **PMTiles re-tuned.** Zoom range narrowed to Z10–Z14 with `--drop-densest-as-needed`, so feature drops cascade through low zooms instead of failing tile builds. Site updated with zoom-aware point styling. **PR #33**.
- **Covering bbox in partitioned parquet.** GeoParquet 1.1 `bbox` struct column emitted via `write_covering_bbox=True`, enabling DuckDB row-group pruning on viewport queries. **PR #32**.
- **Overture release pinned.** `download.overture.release_date` set to `2026-05-20.0` (was `null` = auto-detect latest). Future runs against the same pin are deterministic.
- **Pipeline memory hardening (uncommitted on `lifecycle/may-2026-release`).** Both `apply_change_detection.py` and the partitioned-write helper hit the 24 GB WSL cap on nationwide inputs. The CD writer now mutates in place and streams the output parquet in row-group chunks via `pyarrow.parquet.ParquetWriter`; the geohash partition writer drops one full-partition copy (numpy `argsort` + `iloc` instead of pandas `sort_values`) and streams large partitions in chunks. See `src/openpois/conflation/change_detection.py` and `src/openpois/io/geohash_partition.py`.

### Taxonomy changes

**Overture crosswalk** (`src/openpois/conflation/data/taxonomy_crosswalk_overture_maps.csv`, uncommitted on `lifecycle/may-2026-release`): 7 new entries under `services_and_business.family_service`, previously unmapped and dropped from the partitioned output.

| Overture sub-category         | Maps to            |
| ----------------------------- | ------------------ |
| `funeral_service`             | Other Professional |
| `adoption_service`            | Other Professional |
| `family_service_center`       | Other Professional |
| `nanny_service`               | Other Professional |
| `genealogist`                 | Other Professional |
| `elder_care_planning`         | Other Professional |
| `mobility_equipment_service`  | Other Shop         |

This is the proximate cause of the +22,715 row jump (+8.45%) in **Other Professional**.

No OSM-side taxonomy changes since 2026-04-23.

### Top label-level row-count changes

| Shared label        | This run    | Prior       | Δ rows    | Δ %     | Δ matched |
| ------------------- | ----------- | ----------- | --------- | ------- | --------- |
| Specialty Store     | 1,026,395   | 917,422     | +108,973  | +11.88% | +753      |
| Other Amenity       | 3,858,315   | 3,819,068   | +39,247   | +1.03%  | +3,124    |
| Clothing Store      | 317,177     | 288,506     | +28,671   | +9.94%  | +779      |
| Other Professional  | 291,500     | 268,785     | +22,715   | +8.45%  | 0         |
| Other Healthcare    | 995,881     | 1,016,112   | −20,231   | −1.99%  | +54       |
| (unlabeled)         | 701,209     | 719,862     | −18,653   | −2.59%  | +1,506    |
| Car Dealer          | 182,314     | 164,517     | +17,797   | +10.82% | +521      |
| Restaurant          | 718,472     | 702,020     | +16,452   | +2.34%  | +1,092    |
| Supermarket         | 193,777     | 179,783     | +13,994   | +7.78%  | +361      |
| Recreation          | 1,302,776   | 1,293,338   | +9,438    | +0.73%  | −510      |

Drivers:
- Most positive movers (Specialty Store, Clothing Store, Car Dealer, Supermarket, Bakery, Charging Station) track Overture's snapshot growth (+2.5% overall) landing in shared labels with moderate base counts.
- **Other Professional** also reflects the new `family_service` crosswalk entries above.
- **Other Healthcare** dropping by ~20k against a larger Overture snapshot is worth a closer look — likely an Overture taxonomy reshuffle inside `health_and_medical` upstream. Flagged for QA, not blocking.

### Version pins

| Key                       | This run                 | Prior                    |
| ------------------------- | ------------------------ | ------------------------ |
| `versions.conflation`     | 20260521                 | 20260423                 |
| `versions.snapshot_osm`   | 20260521                 | 20260417                 |
| `versions.snapshot_overture` | 20260521              | 20260423                 |
| `versions.osm_data`       | 20260521                 | 20260515                 |
| `versions.ghost_osm`      | 20260521                 | 20260515                 |
| `versions.model_output`   | 20260422_by_shared_label | 20260422_by_shared_label (unchanged — model not refit this cycle) |
