# openpois — running to-do

Short running list of in-progress / upcoming work. Edit freely; trim older completed items when the list gets long. Date items `YYYY-MM-DD` when added.

## Next monthly run: January 2027 checklist (raise every item before starting)

Added 2026-12-18 from the 2026-12-17 run.

0. **Validate the calibration on Overture's new records.** 2026-12-16.0 added about 2.48M
   US ids; about 1.35M sit at confidence exactly 0.77 (was 324K in November), mostly
   Foursquare-sourced, 71% with a phone and almost none with a brand. The October curves
   never saw this mix (Nat, 2026-12-18: published with a CHANGELOG flag). The next
   validation round samples them as their own stratum; tie November item 0 (pooling drift
   checks) to that round.
1. **The Department Store floor expires.** `conflation.type_affinity_split_floor` names
   `until_conflation: "20261217"`; the January `build_type_affinity.py` warns and skips
   it. Compare Supermarket x Department Store match counts before and after, and remove the
   config entry (and `type_affinity_floor.csv`) once the empirical term covers the label.
2. **December item 2 (structural-edit changesets), deferred.** It needs changeset ids,
   which incremental history does not carry; schedule it for a full-history month. Hard
   deletes are again the weak class: 23/45 gone in the December sample (renames 25/29,
   lifecycle prefixes 25/27).
3. **November items 0, 2, 3, 4 deferred again** (Nat, 2026-12-17).
4. **Nested-facility matches.** All four wrong pairs in the December identifier-rule
   sample were a site and one of its parts (university and department, resort and water
   park, hospital and one physician). A candidate for a type-pair or polygon-containment
   rule.
5. **Vetting prompts.** In December the first-pass agents leaned on the CSV fields and ran
   few searches, and twice numbered rows by position; 36/120 CD rows came back UNCLEAR and
   a second, search-required pass settled 21. Require searches in the first pass, and check
   `row` ids against the batch before merging.

## Next monthly run: November 2026 checklist (raise every item before starting)

Added 2026-10-02 from the October run. List these to Nat before any step runs.
Carried through the 2026-10-22 run (Nat, 2026-10-22): items 0–3 deferred again, item 4
did not apply (no refit), items 5–7 followed. Items 8–9 added from that run.
**2026-11-24 run (Nat, 2026-11-24): items 0, 2, 3, 4 deferred again; 1, 5–12 done** (see
"2026-11-24 run: outcome" below). Carry 0, 2, 3, 4 into December.

0. **Pooling drift checks were skipped in October; one fails.** The pooling plan
   (`.claude/plans/bayesian-monotone-calibration.md` ~l.1210) requires two checks before
   pooling rounds: (1) per-round verdict rates, kept separate if they differ beyond
   binomial error; (2) per-round gold rate by score bin, no pooling on a systematic gap.
   Neither gated the 2026-10-01-v0 fit. Check (1) on the forward rates the mixture uses
   (raw, design-weighted): Overture P(LLM exists | gone) 0.043 in July (ESS 379) against
   0.155 in October (ESS 91), z = +2.85, the lineage cases (a different business at the
   spot reads as "exists"); every other rate within about 1 SD (OSM P(exists | gone) z −2.2
   on 0 events, ESS 11, not reliable). Check (2): the October Overture rows sit below the
   pooled curve inside score bins (HT, z +3.9 October-only). Decide with Nat: per-round
   forward rates in the mixture (per-row rates by round in `prepare_data`), and whether
   the Overture curve is refit and re-published before November.
1. **Change-detection precision sample (the deferred release gate).** 2026-10-01-v0
   shipped without it (Nat, 2026-10-02; CHANGELOG records it as deferred). Vet ≥ 100
   `shadow_cd` rows from a release; ≥ 70% must be really closed or moved.
2. **The matched-surface band under-coverage** (Nat: before November). See "Bayesian
   matched surface: close the under-coverage".
3. **Urbanicity in the calibration model** (Nat, 2026-09-27: reconsider in November).
4. **Matched sampler budget.** Under the all-verdict forward rates the matched fit
   diverged once at target acceptance 0.995 (both seeds tried) and passed at 0.998 with
   seed 20261002, taking 28 min. Expect that cost, or reparameterise; see the run log in
   `conflation/20261001/calibration_bayes/`.
5. **Set `publish.version_metadata` by hand** (Overture release, Geofabrik extract
   date) until "Auto-capture the three per-version README fields" lands; on 2026-10-01
   both were a month stale and only the README render caught it.
6. **Package and publish order** (`.claude/plans/remote-monthly-run.md` §4 steps 8–9,
   fixed 2026-10-02): both `format_for_upload.py` runs, the upload `--dry-run` before
   the credentials, `source-coop login` just before `creds put` (the token lasted under
   an hour), and a whole-dataset read in the published-release checks.
7. **Three PMTiles archives now, all extended past z14** (2026-10-03). Packaging runs
   `scripts/overture/prepare_pmtiles.py` too (the site's Overture layer is self-hosted;
   `tiles.overturemaps.org` blocks openpois.org). Expect roughly OSM 0.5 GB (top zoom
   14), conflated 4.7 GB and Overture 6.4 GB (top zoom 16). The upload sends ~11.6 GB and
   then re-uploads the archives into `latest/` (the proxy cannot server-side copy over
   5 GB); on 2026-10-03 each pass took about 2 minutes from openpois-01. Run the
   verify-pipeline-run tile-completeness check before publishing.
8. **Done 2026-11-24: `make conflate_reuse PRIOR=<v>`** runs a curve-reuse month; the copy
   step is `scripts/conflation/reuse_calibration.py` (refuses a drift breach).
9. **`type_affinity.csv` needs `git add -f`** (gitignored directory, tracked file); the
   copy-back-and-commit steps are in the conflate-snapshots skill, step 4b.
10. **Verify the four stages added 2026-11-23 for Close.City location reports** (CHANGELOG
    "Unreleased"). (a) `osm_brand_dedup`: absorbed count near 8,940 over the 19 accepted
    labels (2026-10-22 dry run), `osm_brand_dedup_dropped.parquet` written, `merged_into`
    rows in `id_changes`, and `absorbed_osm_keys` populated on the kept rows. (b) The
    residential-exclusion park exemption restored about 31,700 unnamed POIs (needs a fresh
    OSM pull). (c) `airside` is populated on OSM rows and null on Overture-only rows.
    (d) Tell Close: its loader drops `airside=yes` rows once the column exists.
    **Done 2026-11-27:** Close's loader dropped the `airside=yes` rows at its poi v694 load
    (the Albany airport wine bar, node/9435604703, is off the map).

11. **First-in-November checks for Close.City** (wtm.ingest plans and to-dos, reviewed
    2026-11-24). After the snapshot and history: the three ghost nodes are deletions in the
    new history (14408507147 Bosta Kitchen, 14408528601 Dunkin' Chalkstone, 14408564687
    Public Espresso); Canyon Rim playgrounds restored; `airside=yes` on node/9435604703; the
    2026-11-22/23 OSM edits of `location_report_osm_todo.md` present (node/14408627476 new).
    After conflation: the three ghosts demoted their Overture rows; Dunkin' on Academy Ave
    (93 m away, Providence) was NOT demoted; CVS and Walgreens in Shepherdsville KY one row
    each; `id_changes` counts plausible (first real bump on stable ids).
12. **New labels Small Grocery and Department Store** (2026-11-24): the type-affinity
    rebuild must log the relabelled elements; `summarize.py` shows Small Grocery with no
    Overture-only rows; compare match rates and match counts of the two labels and
    *Clothing Store*, *Other Shop* with October. Close must add both labels to its
    crosswalk and `PROMOTABLE_LABELS` before its next bump, or most department stores
    leave its map.
    **Done 2026-11-27 (Close poi v694):** Department Store is Close type 373 (12,908 POIs, Targets
    keep grocery through `PROMOTABLE_LABELS`); Small Grocery rides Close's supermarket
    classifier. Note for upstream: in 2026-11-24-v0 Overture `addr_state` arrives as ISO 3166-2
    (`US-CA`) where earlier releases had `CA`; Close now normalises it, but other consumers
    that cut the field to two characters get "US".

## Next monthly run: December 2026 checklist (raise every item before starting)

Added 2026-11-25 from the 2026-11-24 run.
**2026-12-17 run (Nat, 2026-12-17): items 1 (outline distance), 3, 4 (a), 5, 6 done; item 2
deferred** (see "2026-12-17 run: outcome" below).

1. **Change detection: schools.** In the 120-row `shadow_cd` precision sample (gate passed,
   90/120 = 75%, `conflation/20261124/cd_sample/shadow_cd_vetting_20261124.xlsx`), 6 of 11
   School/University rows were still open: mappers delete or strip a school node when they
   redraw the campus as an area, and the area's centroid can sit outside the 150 m
   same-name survivor filter. Exclude School/University ghosts, or measure the survivor
   filter to the polygon outline instead of its centroid.
2. **Change detection: structural edits.** Most other wrong demotions are hard deletes or
   tag deletions whose changeset comment names a structural edit ("Merge POI with
   Building", retag, school grounds revised, spam removal, DWG revert). Renames (29/31)
   and lifecycle prefixes (15/17) were reliable; hard deletes and tag deletions 64%. Fetch
   changeset comments for ghost events and drop the structural ones; re-measure.
3. **Identifier disagreement that isn't evidence (Aldi).** Overture moved Aldi's URLs from
   `stores.aldi.us/...` to `www.aldi.us/store/...` in 2026-11-18.0, and about 700 Aldi
   OSM x Overture pairs fell below 0.70. Overture's Aldi phone is one corporate number
   (855-955-2534), so the phone also "disagrees". Treat a website pair that shares a
   registrable domain but differs in host/path as not comparable, and a phone shared by
   many Overture POIs as not comparable (the inverse-frequency item below); then the pair
   scores without identifier weights. Precision-by-band check before adopting.
4. **Department Store type score.** Splitting Department Store out of Clothing Store
   dropped Supermarket x Department Store from 0.419 to 0.316, and up to 349 of 1,628
   October Supermarket x department_store matches (mostly Walmart) were lost. Decide
   whether a label split out of another inherits the parent's column as a floor for one
   release, or whether the empirical term should stop being row-max normalised for such
   cells.
5. **Silent stalls.** `openpois-remote.sh watch` reports only at the end of a stage, so the
   stable-id OR-join ran 4.5 h unnoticed. Add a no-progress branch (log unchanged for N
   minutes while the runner is alive).
6. **Docs from this run.** full-data-pull: the snapshot re-parses finished extracts (only
   download and filter are skipped), and `overwrite_download: true` re-downloads 12 GB on a
   resume; `compare_taxonomy.py` needs `--prior-snapshot` after the config bump, or the
   month-over-month diff is skipped. `make apply_cd TEST=1` reads `conflated_baseline.parquet`
   while `conflate.py --test` writes `conflated_baseline_test.parquet`.

## 2026-12-17 run: outcome (2026-12-18)

Released as `2026-12-17-v0` (Overture `2026-12-16.0`, Geofabrik 2026-12-16) from
`run/2026-12-17` on openpois-01, the first run on Ubuntu 24.04 with the uv + pixi
toolchain; no refit, no validation round. 18,863,023 rows (+9.5%), driven by Overture's
+13.2% (see January item 0). Both drift gates passed (vs 2026-11-18.0: RMSE 0.068, bias
+0.012, 5.5% > 0.1; vs the release the curves were fitted on: the same), so the 20261001
curves were reused a third time. Change-detection gate passed: 86/120 gone (71.7%;
`conflation/20261217/cd_sample/shadow_cd_vetting_20261217.xlsx`). The outline-distance
rule spared 980 demotions, 101/120 sampled still open. The identifier rule matched 10,712
more pairs (26/30 and 28/30 same place in the 0.70-0.80 and 0.80-0.84 bands, against bars
of 87% and 97%; Nat kept it), and Aldi matches rose 1,204 -> 1,862
(`id_rule_vetting/identifier_rule_vetting_20261217.xlsx`).

## 2026-11-24 run: outcome (2026-11-26)

Released as `2026-11-24-v0` (Overture `2026-11-18.0`, Geofabrik 2026-11-24, history through
US seq 2453) from `run/2026-11-24` on openpois-01; no refit, no validation round. Drift gate
pass (RMSE 0.022, bias +0.0003, 0.70% moving > 0.1), so the 20261001 curves were reused via
the new `make conflate_reuse`. 17,222,801 rows (+2.1%); two new labels (Small Grocery,
Department Store). The three Close ghost nodes demoted their Overture rows (0.69 -> ~0.11);
the Academy Ave Dunkin' was not demoted. Change-detection gate (item 1) passed: 90/120
gone (75%). Brand dedup absorbed 8,936; park exemption restored 32,381. Known regressions
(December items 3-4): ~700 Aldi pairs unmatched after Overture's URL change; up to 349
supermarket x department_store pairs lost with the label split.

Run problems, each fixed and committed on the branch: Geofabrik dropped connections on the
US PBF; the USVI extract moved (`d30dba2`); `make` targets hid failures behind `tee`
(`23010d1`); the tie-break used `osm_type` after dropping it (`ead9b0a`); a `--test`
conflation overwrote the production dedup audit (`5ca6273`, `72ea21b`; the polluted run was
discarded); the stable-id alias join used `OR` and ran for hours (`6a279d8`, `7b4a754`);
Source Coop's proxy rejects bulk deletes in the `latest/` mirror (`8ac215d`). Publishing
removed `latest/ids/id_migration_v0_v1.parquet` (it lives on in `2026-10-22-v1/ids/`).

## 2026-10-22 run: outcome (2026-10-23)

Released as `2026-10-22-v0` (Overture `2026-10-21.0`, Geofabrik 2026-10-21) from
`run/2026-10-22` on openpois-01, with no refit and no validation round. Drift gate pass
(RMSE 0.018, bias +0.0007, 0.46% moving > 0.1), so the 20261001 curves were reused.
16,873,428 rows (+1.7%), per-label match rates within 1 pp of October, calibrated means
unchanged to 0.001. `conflate_to_cd` peaked at 23.3 GB RSS, 2h17m. Upload 6 min.

## October 2026 run: outcome (2026-10-02)

Released as `2026-10-01-v0` from `feature/matched-index-modes` on openpois-01. Items 1–4,
6, 7, 9 and 10 of the October checklist done; 5 obsolete. Item 8: `conflate_to_cd`
peaked at 21.9 GB RSS on the 61 GiB instance, so the headroom item is about the laptop
only. Calibration needed one model fix (forward rates over all verdicts, 03e4fa0) and
two matched refits; the published parquet was briefly unreadable whole (fixed 67cc114,
re-uploaded). Details in CHANGELOG and the items below.

## In progress

- [ ] **No manual-overrides CSV exists yet.** Added 2026-09-30. `versions.manual_overrides:
  "20260924"` points at `~/data/openpois/manual_overrides/20260924/manual_overrides.csv`,
  which is on neither the laptop nor openpois-01, so `apply_manual_overrides` has been a
  logged no-op on every run (as designed for a missing file). Find out where the Close
  triage lane writes its rows, then place the file there or point
  `conflation.manual_overrides.path` at it, before the first run that should apply pins.

## Upcoming

- [x] **`unified_id` is not unique for OSM rows.** Done 2026-10-26: ids are now
  opaque, release-stable `opoi_` ids carried through a source-key registry
  (`stable_ids.py`), and every release was re-issued as `-v1`. See
  [plans/stable-unified-ids.md](plans/stable-unified-ids.md).
- [ ] **Re-offer the next candidate to cross-chunk dedup losers.** Added 2026-10-26
  (deferred from the stable-id work). An OSM POI that loses its Overture partner in
  `_dedup_chunk_parquets` falls through to OSM-only instead of trying its next
  candidate. Changes the match set and so the calibration inputs; needs its own
  precision check.
- [ ] **Stabilise the Overture dedup winner.** Added 2026-10-26 (deferred). The
  internal dedup can flip its winner month to month and drops the loser from the
  output; 99,581 of September's 864,165 losers were published in October. The
  stable-id stage recovers the id through the dedup alias edge, but the published
  `overture_id` still flips.
- [ ] **OSM element merges retire ids.** Added 2026-10-26. When mappers fold a node
  into a way, the node's key vanishes and its `unified_id` is retired with no
  successor. A spatial + name link from a vanished OSM key to a new key nearby
  would let the stable-id stage carry it.
- [ ] **wtm.ingest: consume the stable ids.** Added 2026-10-26. Close.City should
  migrate its stored `unified_id` references with `ids/id_migration_v0_v1.parquet`
  and follow `merged_into` / `split_from` rows in `ids/id_changes.parquet` on each
  bump instead of treating a new id as delete + add.

- [x] **Obsolete 2026-09-30 (v4 retired; Nat).** **October 2026 run: refit calibration once (method change).** Added 2026-09-26. `matched_index_mode` is now `interaction` and `band_aggregation` is `bin`, so the prior curves (pool-mode, old band) must not be reused even if the Overture drift gate passes. Run `make fit_calibration` against `versions.calibration: 20260730`, then check `fit_report.md`: the interaction coefficients should be close to the round-20260730 fit (a3 ≈ −11, `a1+a3` active) and matched curve metadata should show `index_mode: interaction`, `score_decimals: 6`. The overture curve also shifts at this refit because of the `build_lookup` edge fix. See the "Method-change override" in [docs/confidence-calibration.md](docs/confidence-calibration.md).
- [ ] **Close the remaining band under-coverage (smoothing bias).** Added 2026-09-26. With `band_aggregation: bin`, simulated coverage of the nominal 95% band is 0.89 (matched), 0.91 (osm), 0.66 (overture). What remains is kernel smoothing bias where the curve bends, worst at the Overture atoms (0.919912, 0.990219). Candidates: an atom-aware bandwidth, or giving each atom its own cell in the overture curve. Re-check with `scripts/conflation/simulate_band_coverage.py --truths osm_1d,overture_1d`. Until then the published bands are narrower than a true 95%.
- [ ] **Bayesian matched surface: close the under-coverage (before November).** Added 2026-09-30 (Nat: skip in October, pick up before November).
  - **Finding.** The matched 95% posterior band covers 0.75 in-family, and 0.67 in the flat high-Overture region; Overture is 0.95 and OSM 0.91.
  - **Diagnosis.** The band width matches sampling noise (half-width 0.018 against 1.96 × SD = 0.0165). Coverage fails through pointwise smoothing bias (corr(coverage, |bias| / half-width) = −0.96). The bias is worst where the true surface climbs steeply to its ~0.94–0.96 ceiling (−0.03 to −0.09).
  - **Candidates.** Local flexibility near the ceiling (more knots in the high-Overture band, or adaptive smoothing variances); a credible level recalibrated by simulation (the coverage study as the calibration map); a coarser matched grid. A looser τ_M alone does not help (S6_taumatched4 moved the surface 0.003).
  - **Re-test.** `simulate_bayes_recovery.py` in_family.
  - **Refs.** Design doc §12.1; execution log decision 20.
- [x] **Monotonicity check: merge sub-floor bins instead of skipping them.** Done
  2026-09-30: `calibration_fit.merge_thin_bins`, called by `fit_calibration.py`. Added 2026-09-26. The fit report's per-axis table gives no z for a pair involving a bin with < 5 gold. On round 20260730 a one-row bin (0.91967–0.919912) hides the overture segment's v4 §4.6 reversal. Merge thin bins into a neighbour in `calibration_fit.atom_aware_edges` / `axis_monotonicity_table`.
- [x] **Obsolete 2026-09-30 (v4 retired; Nat).** **Re-test the matched interaction on the next validation round.** Added 2026-09-26. The October switch to `interaction` rests on a consistent-sign but small gain (≈ −0.0003 Brier; interval excluding zero in 6/20 seeds). More matched gold with `overture_confidence` < 0.92 (currently 91 of 444) would settle whether the substitutive interaction is real. Oversample that column in the next draw and re-run `compare_matched_index.py`.

- [ ] **Conflation merge-phase memory headroom.** Added 2026-09-02. The 20260902 run
  peaked at 21.9 GB RSS (pre-merge reload of both frames) against the 24 GB WSL cap,
  driven by Overture release growth (13.8M rows, +9.3% m/m). One or two more months
  of growth risks the documented VM-crash mode. Chunk or column-scope the merge
  reload in `conflate.py` before the November run.
- [ ] **Decide whether `.env.json` credential support should be retired.** Added 2026-07-30. Source Coop now issues credentials only through the `source-coop` CLI (OIDC/STS), so the static-file path in `openpois.io.credentials` is a fallback that can no longer be populated from the dashboard. It still works if someone pastes a valid block, and keeping it costs little, but leaving two paths invites the confusion that cost time on 2026-07-30: a stale `.env.json` plus the old direct-S3 addressing produced `InvalidAccessKeyId`, which reads like a bad key rather than a wrong access path. If it is kept, the loader should at least say which source it used (it now does) and the config comment should note the file is legacy.
- [ ] **`publish.credentials_file` is now only referenced by the fallback path.** Added 2026-07-30. Harmless, but worth a look next time the publish config is touched: `upload_to_source_coop.py` still resolves and passes it even though the CLI normally wins.

- [ ] **Condition the calibration curves on category, not score alone.** Added 2026-07-30. The biggest known weakness of the v4 calibration. The OSM curve tops out near 0.87 because ~22% of even the highest-scoring OSM records are LLM-unverifiable and only ~65% of those are real — and that ceiling is applied to every category equally, so stable institutional labels get pulled *down*: `Place of Worship` 0.92 → 0.85, with `School`, `Post Office` and `Public Safety` similar (see `calibration/shift_by_label.csv`). A long-established, frequently-edited church does not share an unnamed pitch's unverifiability profile, but a segment-marginal curve cannot tell them apart. Fix is to condition the class-mix term on a coarse category grouping, or model verifiability directly as a covariate. Needs more gold per cell than round 20260730 has; the 2,500-per-segment sample was balanced on category but not sized for per-category curves. See [docs/confidence-calibration.md](docs/confidence-calibration.md) and the 2026-07-30 v4 writeup §8. **Downstream evidence 2026-09-23** (wtm.ingest cutoff revisit, 233 POIs): category misfit removed 17 of 154 existing places, and Seattle's Overture-only 0.75–0.85 records were real only ~40–65% of the time against a national match — so a geography term (metro turnover) belongs in the same conditioning discussion as category. **2026-10-02:** pooled design-weighted gold shows Overture-only POIs scored below ~0.29 exist more often (0.67) than those at 0.29–0.85 (0.40–0.49); a monotone score-only curve has to average that out, which category or source covariates might explain.
- [x] **Missing Overture confidence: premise retired.** Closed 2026-09-30; replaces the
  "Emit `overture_confidence_imputed`" and "Measure the missing-confidence stratum"
  items. No Overture snapshot has ever had a missing confidence, so every 0.5 was a
  genuine provider score. The ingest now fails on a missing or out-of-range value,
  `merge.py` no longer fills 0.5, and the `missing_conf` flag and the validator's
  `overture_missing_conf` stratum are gone. See docs/confidence-calibration.md.
- [ ] **Decide whether the standalone OSM dataset should carry a calibrated confidence.** Added 2026-07-30. `conf_mean` now means different things in the two published datasets: calibrated P(exists and open) in `conflated-parquet/`, but the raw uncalibrated turnover posterior in `osm-parquet/`. Documented in the published README, but it is a real trap for third parties. Calibrating the OSM dataset is not straightforward: our curves are per detection *segment*, and the standalone OSM file contains POIs that matched Overture, so applying the osm-only curve to them would be the wrong curve. Options are (a) leave as is with clearer naming, (b) rename the OSM column to something like `turnover_conf_mean`, which is a breaking schema change, or (c) join the conflation result to carry each POI's segment-correct calibrated value, which changes what the dataset *is*.
- [ ] **Variance-based phase-2 allocation for the next validation round.** Added 2026-07-30. Round 20260730's audit allocation was retrofitted (a census plus a step-C top-up) rather than designed. The v4 writeup §7.2 gives the rule: allocate gold ∝ `N_v·√(q_v(1−q_v))` across LLM-verdict classes, using this round's fitted class rates. Also retire the superseded `audit:` knobs in the validator config (`n_enriched`, `n_random_kappa`, `n_unverifiable_phone`), which still encode the pre-v4 enrichment logic.
- [ ] **Speed up the streamed label partitioning.** Added 2026-07-30. `write_label_partitioned_from_parquet` does one filtered scan of the source per partition — 102 scans of a 2.5 GB file for the conflated tree — because the file is not sorted by `shared_label`, so row-group statistics prune nothing. It is memory-safe (the point of the change) but I/O-bound. Sorting the canonical parquet by `shared_label` before partitioning, or writing a sorted intermediate, would let pyarrow prune row groups and cut this to roughly a single pass. Not urgent; the step is minutes, not hours.

- [ ] **`test_zie_recovery_lambda_and_delta` is flaky by construction (~1 run in 12).** `test_multi_observation_individuals_recover_lambda` in the same file shares the cause (failed once in the 2026-09-30 full run, then passed 3 of 3). Added 2026-07-27. `jax_rng()` returns `jrd.PRNGKey(randint(2**32 - 1))` — unseeded — so `tests/test_constant_lambda_simulation.py` simulates fresh data every run and then asserts the truth lies inside a **95% credible interval**. That fails about 5% of the time by definition; measured 11/12 passes over repeated runs. Pre-existing (last touched in e64f143), unrelated to the conflation work, but it makes a green suite non-reproducible and will erode trust in CI. Fix by threading a fixed seed into the test (a `jax_rng(seed=...)` parameter, defaulting to the current behaviour) rather than by loosening the tolerances, which would weaken what the test actually checks.

- [ ] **Renormalise match weights over components that have evidence.** Added 2026-07-27. A null name scores a neutral 0.5, so an unnamed OSM POI caps at `0.20 + 0.40 + 0.40x0.5 = 0.80` however perfect its distance and type: only 1.1% of unnamed matches reach 0.80+, against 73.3% of named ones. Sampling shows those matches are ~83% correct, so the cap is an artefact, not a quality signal. The identifier component already solves this by redistributing its weight when absent; do the same for name. Would let unnamed features score on merit and un-compress the upper scale further. See [docs/match-scoring.md](docs/match-scoring.md).
- [ ] **Inverse-frequency weighting for identifiers.** Added 2026-07-27. The identifier subscore treats `westernunion.com` (34,162 POIs) and a one-off restaurant URL as equal evidence. Only 72% of Overture websites belong to a single POI. Weighting by inverse frequency — the `u` probability of Fellegi-Sunter — would make a rare identifier near-conclusive and a chain URL nearly worthless. Prerequisite for the escape hatch of allowing candidates beyond `max_radius_m` when a *rare* identifier matches, which today is impossible since candidate generation is purely spatial.
- [ ] **Fellegi-Sunter scoring core.** Added 2026-07-27. The principled destination: estimate m/u per field and score as `sum log(m/u)` instead of a hand-weighted mean. Weights fall out of the data, output is calibrated log-odds so the threshold has probabilistic meaning, and distance enters as a binned agreement pattern. Rewrite of the scoring core; wants the type-affinity input and the two items above first. References in [docs/type-affinity-metric.md](docs/type-affinity-metric.md).
- [ ] **`min_shadow_match_score` at 0.70 — first exercised in `20260730`, needs a sanity read.** Added 2026-07-27, updated 2026-07-28. Set after the `20260729` run and first applied by the `20260730` conflation: **30,340 shadow matches (down from 62,248 at 0.50), mean penalty factor 0.1962 (up from 0.1731)**. Halving the match count while raising the mean penalty is the expected shape — the survivors are the higher-scoring, more confident shadows — but nothing has verified that 0.70 sits in the right place on the *shadow* matcher's own score distribution, which is not the main matcher's scale (all-zero L0 bits, no affinity table, always the no-identifier weight set). Plot the shadow-score histogram and check what 0.70 excludes. **Note this landed in the same run as the residential exclusion and the wildcard→inclusion-set change**, so a `20260729`→`20260730` diff of Overture *confidence* values confounds all three; the row-count diff is unaffected (the shadow threshold changes scores, not row counts).

- [ ] **Regenerate the dispersion diagnostics for the `20260727_by_shared_label` fit.** Added 2026-07-26. The full-data refit wrote every artifact except `dispersion_summary.csv` / `dispersion_subgroup.csv` / `dispersion_calibration.csv`: the draw-streamed PPC was still running (12.3 GB RSS) when the rating step started concurrently, leaving ~4 GB of guest memory, so the dispersion step was stopped to protect the critical path. Nothing downstream consumes those files — rating needs only `param_draws.parquet` + `factor_lookups.csv`. Regenerate off the saved fit with `scripts/exploratory/run_dispersion_on_fit.py` when the machine is otherwise idle.
    - *Related gotcha worth remembering:* `osm_turnover.py` writes `param_draws.parquet` and `factor_lookups.csv` **before** it runs the dispersion diagnostics, so "artifacts present" is not the same as "fit process finished". Any automation that chains off the fit should wait for process exit, not for those files to appear, or it will run concurrently with the most memory-hungry stage of the fit.

- [ ] **Verify the ingest-time unnamed-private/no exclusion on the 2026-08 pull.** Code landed 2026-07-26 (`download.osm.excluded_access` → `_drop_unnamed_private_rows` in `src/openpois/io/osm_snapshot.py`), but it only takes effect the next time the snapshot is *built* — the 2026-07 snapshot predates it and used the post-hoc `scripts/osm_snapshot/apply_access_exclusion.py`. On the next pull, confirm: (a) the fresh `osm_snapshot.parquet` already excludes them (roughly 8.7% fewer rows than the unfiltered count, mostly `leisure=swimming_pool`), (b) `apply_access_exclusion.py` reports 0 dropped and can then be dropped from the runbook, (c) the `make rate` → conflate path no longer needs a manual re-apply step. Keep the script until (b) is observed.
- [ ] **Verify the ingest-time residential-landuse exclusion on the 2026-08 pull.** Added 2026-07-27. Code landed 2026-07-27 (`download.osm.residential_exclusion` → `openpois.osm.residential`, wired into `scripts/osm_snapshot/download.py` between the snapshot build and the PBF cleanup), but like the `access` item above it only takes effect the next time the snapshot is *built*; the 2026-07 snapshot used the post-hoc `scripts/osm_snapshot/apply_residential_exclusion.py` on both `osm_snapshot.parquet` and `osm_snapshot_rated.parquet`. On the next pull confirm: (a) `landuse_residential.parquet` was written for the new version and its polygon count is within a few percent of this month's, (b) the fresh `osm_snapshot.parquet` already excludes them and `apply_residential_exclusion.py --report-only` reports 0 dropped, (c) the drop rate is within a few points of this month's measured figure, (d) the filtered POI PBF is measurably smaller than 2026-07's now that `amenity`/`office`/`leisure`/`tourism` are value-scoped, and (e) ghost counts moved only for tag values the Gate 1 review omitted. Keep the post-hoc script until (b) is observed.
- [ ] **Split the deferred POI types out of the "Other" catch-alls.** Added 2026-07-27. The 2026-07-27 wildcard review folded several sizeable, coherent groups into existing catch-alls rather than giving them their own `shared_label`, because each needs an Overture-side deep dive first (without a `taxonomy_crosswalk_overture_maps.csv` mapping a new label is OSM-only and can never match an Overture POI): **Fountain** (`amenity=fountain`, 39,076 — larger than many existing labels, currently *Other Amenity*), **Correctional Facility** (`amenity=prison`, 3,353, currently *Public Safety*), **Transit Station** (`amenity=bus_station` + `ferry_terminal`, 3,467, currently *Other Amenity*), **Senior Living** (`amenity=nursing_home` + `retirement_home`, 1,730, currently *Other Healthcare* — see also the `social_facility` subtag note in the `craft` item below), and **Coworking** (`office=coworking` + `amenity=coworking_space`, 899, currently *Other Professional*). Each split also needs a `match_radii.csv` radius, possibly a `top_level_matches.csv` pair, a `build_type_affinity.py` rebuild and a full `sync-taxonomy` pass. See [docs/taxonomy-setup.md](docs/taxonomy-setup.md).
- [ ] **`amenity=recycling` needs a `recycling_type` guard, not a crosswalk row.** Added 2026-07-27. Omitted wholesale in the 2026-07-27 wildcard review because 11,064 of its 15,168 rows are `recycling_type=container` (97% unnamed kerbside bins) against only 2,722 `centre` (26% unnamed, genuine destinations). The `(osm_key, osm_value)` crosswalk cannot express the split, so the centres are collateral damage. Fix needs either a third crosswalk dimension or a targeted pre-label rule keyed on the `recycling_type` column, which is already in `download.osm.extract_keys`. Same shape of problem as the `social_facility` subtag split.
- [ ] **Fix link rot in the agent docs.** Added 2026-07-27. `time-varying-models.md`, `turnover-model-methodology.md` and others link to repo paths as `src/openpois/...` / `config.yaml`, which from `.claude/docs/` resolve to `.claude/docs/src/...` and 404. ~87 broken relative links across files not touched by the 2026-07 conflation work. They should be `../../src/openpois/...` and `../../config.yaml`. Mechanical fix; a link-check in CI would stop it recurring.
- [ ] **Per-region calibration knob for the change-detection penalty.** Added 2026-05-19. Today `conflation.change_detection.default_delta` is a single global scalar (with per-`shared_label` overrides from the fitted turnover model). The model was fit on national OSM-history data, so the per-group δ values are a national average of OSM editor reliability. That assumption breaks in regions where OSM is sparse or stale — e.g., a "Restaurant deletion" in a rural county where OSM has low edit traffic may not be an actual closure, just an unmaintained entry. We should add a release-valve: allow `default_delta` (and ideally the per-`shared_label` deltas) to be overridden per state (or per Census place/county). Cleanest landing spot is a new optional CSV at `directories.model_output.regional_overrides` keyed by `(state_fips, shared_label) → delta_override`, and `change_detection.load_delta_lookup` would merge it in after the national values. Until we have a vetted set from a non-Seattle region we don't have data to calibrate this, but the hook should be in place. Tracking against the asymmetric-blindness problem documented in the May 2026 plan at `~/.claude/plans/our-current-deduplication-strategy-wild-graham.md`.
- [ ] **Auto-capture the three per-version README fields** so the publish step doesn't need `publish.version_metadata` overrides. Added 2026-04-24. Today `build_version_readme` in [src/openpois/publish/build_readme.py](../src/openpois/publish/build_readme.py) falls back to config overrides or best-effort guesses; aim is for the pipeline to write authoritative values alongside the data it produces, and the publish step to just read them. **2026-10-02:** both overrides were a month stale for `2026-10-01-v0` (Overture `2026-08-19.0`, OSM `2026-09-01`) and were caught only by rendering the README; the OSM extract date is in the download log (`us-YYMMDD.osm.pbf`).
    - *OSM snapshot date* — `scripts/osm_snapshot/download.py` should write a `~/data/openpois/snapshots/osm/<version>/download_metadata.json` containing `{"downloaded_at": "<ISO date>", "pbf_url": "..."}` after the PBF download completes. `_resolve_osm_snapshot_date` then reads that file before falling back to the version string.
    - *Overture release* — `scripts/overture/download.py` already resolves a concrete release (pinned or auto-detected) inside `download_overture_snapshot`; currently only the `.parts/<release>/` directory records it and `.parts/` is deleted on success. Surface the resolved release by writing `~/data/openpois/snapshots/overture/<version>/download_metadata.json` with `{"release": "2026-04-15.0", ...}` before the cleanup step. `_resolve_overture_release` reads that file ahead of the `.parts/` heuristic.
    - *Turnover-model commit* — `scripts/models/osm_turnover.py` should capture `git rev-parse HEAD` at training time and either (a) extend `config.write_self("model_output")` to include a `git_commit` entry or (b) drop a `git_commit.txt` next to the model artifacts. `_resolve_model_commit` reads that value instead of the publish-time HEAD, which is the right fingerprint if code has changed between training and publishing.
    - Publishing behaviour: if any of the three files is missing, keep the current fallback (and print a visible warning) so old pipeline runs still publish cleanly.
- [ ] **DuckDB `ST_Distance_Sphere` returns wrong distances in v1.4.1.** Added 2026-05-19. The bundled spherical distance is off by ~25 % at continental scale (NYC → LA registers as ~4,900 km vs the correct ~3,940 km) and similarly inflated at small scales (a Seattle 65 m pair reads as 43 m). [src/openpois/conflation/change_detection.py](../src/openpois/conflation/change_detection.py) used to depend on it for the R1 current-OSM-survivor filter and silently produced ~4 spurious suppressions per Seattle run as a result; the implementation has been switched to a sklearn BallTree haversine query. Any *new* use of `ST_Distance_Sphere` anywhere in the pipeline should be audited — prefer BallTree or shapely-on-projected-CRS. Tracked separately from the WSL2 httpfs pin below; both should be revisited when we bump DuckDB.
- [ ] Watch for a DuckDB release that fixes the WSL2 httpfs "Information loss on integer cast" crash (issue #21669, fix PR #21395). Once a tagged release ships with the fix and a full `scripts/overture/download.py` run on WSL2 completes, we can unpin from `duckdb==1.4.1` and revert the per-part download to a single-query DuckDB scan. Added 2026-04-17.
- [ ] Watch for Overture L0/L1 → flat `basic_category` migration. Predicted for ~June 2026 but has **not** happened as of the `2026-07-22.0` release (still nested `taxonomy.hierarchy[]`, deepened to four levels in June). The deprecated `categories` field is slated for removal in the **September 2026** release. If the flat migration lands, the crosswalk CSV + `assign_overture_shared_label` will need updating. See [docs/taxonomy-setup.md](docs/taxonomy-setup.md). Added 2026-04-16.
- [ ] **Widen `craft` ingest on the next OSM pull.** Added 2026-07-27. `craft` is value-scoped in the ingest filter, so adding values requires re-downloading the history + snapshot PBFs (none are on disk). Queue for the next monthly refresh: `distillery` (623) → Bar, `signmaker` (~1,244) → Print and Copy Shop, `floorer` (490) + `locksmith` (152) → Home Service, `pottery` (404) → Specialty Store. Same for a `social_facility=*` subtag column in `download.osm.extract_keys`, which would split `amenity=social_facility` (19,360, currently all → Community Center) into nursing/assisted-living vs shelters and food banks — the prerequisite for a **Senior Living** shared_label, which was deferred for lack of an OSM side (Overture has `senior_living_facility`, 71k).
- [ ] **Mirror the Overture crosswalk-liveness check on the OSM side.** Added 2026-07-27. `compare_taxonomy.py` §6 now flags crosswalk rows naming Overture values that no longer exist. Nothing does the equivalent for `taxonomy_crosswalk_openstreetmap.csv` against the tag values actually present in the snapshot, so a deprecated or retagged OSM value would rot silently. Also worth reporting unmapped-but-common values under the value-scoped keys (`historic`, `craft`, `landuse`), since those now go unlabeled rather than falling to a wildcard.
- [ ] **Walmart Supercenter duplicates reported by Close users (big-box conflation).** Added 2026-09-25. Two Close location reports flag one real Walmart appearing twice, one OSM object plus a second record: Ithaca, NY (OSM way/107643102; Close dest_ids 9574710 and 3746065, both "Walmart Supercenter", 0 m apart; reported 2025-01-16, report `a7830b6a-b95b-4ea1-b981-4bf66724a631`) and Huntsville, AL (OSM way/728262122; reported in the June 2026 batch, report `9b12a0ec-904a-4dc6-b1a9-98c199851d0f`; the reviewer found only one OSM Walmart there, so the second row came from conflation, not OSM). **Neither reproduces in 2026-09-02-v0**: Ithaca now has one Walmart Supercenter (the OSM way; 3746065 is gone) and Huntsville one matched OSM+Overture Walmart (conf 0.986), so the July match-scoring rework most likely merged them; both Close reports were closed as fixed upstream on 2026-09-25. Open work: confirm the mechanism, then guard it. Big-box stores are mapped as large OSM building ways whose Overture point can sit far from the way's centroid, so the same store can fall outside `max_radius_m`, and department listings ("Walmart Pharmacy", "Walmart Auto Care Center") are legitimate separate rows that a naive fix would wrongly merge. Candidate guard: distance to the OSM way outline (or point-in-polygon) rather than to its centroid for building-way matches, plus a QA count of same-brand, same-name pairs within 100 m per release. Stopgap if one resurfaces: an `apply_manual_overrides` exclude on the Overture unified_id, carrying the report id.
- [x] **Done 2026-11-24: the Small Grocery label.** **Map `shop=grocery` and `shop=greengrocer` out of the `shop,*` catch-all.** Added 2026-10-21. `taxonomy_crosswalk_openstreetmap.csv` has no row for either value, so both fall to `shop,*` → *Other Shop*, a label Close does not load. Found through 8 Close location reports (June 2026 additions mapped by njhenry) that the wtm.ingest audit could not find in Close: in `2026-10-01-v0` they are present at conf 0.87–0.96, but as *Other Shop*: Bavyas Indian Grocery (node/13963507959), Desi Brothers (13963507963), Mi Ranchito Market (13963337806), Riverwards Produce Market (13963505850), A&N House of Produce (13963505847), SÜPRMARKT (13963337812). The OSM wiki discourages `shop=grocery` (`supermarket` or `convenience` by size), but it is still in use on real food stores; `greengrocer` is a fruit-and-vegetable store. Decide the label for each (*Supermarket*, *Convenience Store*, or a new produce/grocery label with an Overture-side mapping), then run the `sync-taxonomy` pass. Count how many US features carry each value before choosing. wtm.ingest tracks the Close side in `.claude/docs/unresolved_todos.md` §27.
- [ ] **Ways (and relations) as ghost sources.** Added 2026-09-24. `build_ghosts.py` emits nodes only because the per-version parquets carry node `lat`/`lon` as pseudo-tags but no way geometry, so a deleted / `disused:`-retagged / renamed building way never produces a ghost even though named ways are now first-class survivors on the other side of the rule (the 150 m full-snapshot survivor filter). The same-entity rule made named lifecycle ghosts admissible (F2b), which makes the gap visible: a shop mapped as a building way that gets `disused:shop=*` is invisible to change detection. Needs a position source for prior way versions — either replay node refs from the history PBF at ghost-build time (osmium `--with-history` keeps them) or persist a per-(way, version) centroid during `osm_history_pbf` ingestion. Measure the share of `disused:*` / deleted POI ways in the history first to size the payoff.
- [ ] **HT review: add gold-only z per bin.** Added 2026-10-02. The corrected rate gives
  every silver row one q per (segment, verdict), flat across score, while the true
  P(exists | verdict, s) rises with s; that bends the corrected rate toward "map too low
  at low scores, too high at high scores" and produced most of the October Overture
  flags. The gold-only Hajek rate is already in the bin table; flag on it too (Kish ESS
  SD), or model q(s) per verdict.
- [ ] **Coverage-study generator still uses Se/Sp among definitive verdicts.** Added
  2026-10-02. `simulate_bayes_recovery.py` draws verdicts from `raw_se`/`raw_sp` plus
  separate unverifiable rates, which is self-consistent but no longer the production
  mixture (rates over all verdicts since 03e4fa0). Re-check matched coverage under the
  production likelihood before quoting the 0.75 figure again.
- [ ] **Commit or drop `tests/test_calibration_ht.py`'s per-round test.** Added 2026-10-02.
  Uncommitted in the working tree: checks that a stacked multi-round table gets
  per-round design weights in the HT correction rates (passes on current code).

## Recently done
- 2026-10-03: **Self-hosted Overture layer and complete PMTiles.** Overture's tile
  CDN started blocking openpois.org referers (403), so the site's Overture layer went
  blank. The Overture snapshot now carries `basic_category`, `taxonomy_primary` and
  `taxonomy_hierarchy`; `overture-pmtiles/` (archive + filter-category JSON) was added
  to 2026-10-01-v0; the site filters Overture by L0 group -> `basic_category` and shows
  the full taxonomy path; a "layer unavailable" banner covers any unreadable archive.
  The same pass found every archive dropping 25-80% of POIs in dense z14 tiles for good;
  all three were rebuilt with `extend_zooms_if_still_dropping` and re-published.

_(trim after a few weeks)_
- [x] **October 2026 release `2026-10-01-v0`** — 2026-10-02. Bayesian mixture calibration
  pooled over rounds 20260730 + 20261001, HT review in every run, validation round
  20261001 (1,000 rows, 329 gold), all on openpois-01. Mid-run fixes: forward rates over
  all verdicts (03e4fa0); per-segment NUTS seed (c4bfbb2); partition writer typed from
  the dataset schema (1122ab5, 67cc114) after mixed types made the first upload
  unreadable as a whole for ~18 min; dry run without credentials (9e83f48); OSM
  partitioning added to the package step (fb548e7); README version labels (bcd2efe).
- [x] **Stale download-test mocks — 5 failures** — 2026-10-02 (8004090). Tests now patch
  `download_resilient` and cover the two-pass history filter.

- [x] **Two non-POI exclusions: residential landuse + wildcard inclusion sets** — 2026-07-28. `access=private` only catches features a mapper tagged, so the 2026-07 validation round still found the OSM-only segment dominated by unnamed imagery-traced features on private land. Added a second, mapper-independent rule: `landuse=residential` polygons, extracted by their own osmium pass (the POI ingest filter value-scopes `landuse`), against which unnamed POIs of scoped private-prone types are dropped — 250,905 rows (5.00%), half of all unnamed swimming pools. Investigating it surfaced an unrelated leak: the `amenity`/`office`/`leisure`/`tourism` `*` crosswalk rows were publishing 157,460 rows the taxonomy had no opinion about, mostly street furniture and `office=yes`; replaced with explicit rows on a destination-vs-object criterion (165 kept, 82 omitted of the 247 values seen ≥20 times), dropping a further 61,764. Only `shop` and `healthcare` keep a catch-all. Shipped together as conflation `20260730` (14,613,331 rows); the ledger reconciles exactly once the 3,466 matched-to-Overture-only demotions are accounted for. See [docs/conflation-match-status-by-label-20260728.md](docs/conflation-match-status-by-label-20260728.md), the two verification items above, and the "Exclusion" section of [docs/data-sources.md](docs/data-sources.md).
- [x] **Conflation taxonomy overhaul + match-scoring rework** — 2026-07-27. Single-source `shared_label`s went 32 → 1 (only `Car Rental`, which has no Overture category). Root causes were two silent defects, not missing crosswalk rows: `conflate.py` loaded 4 of 9 OSM tag columns so 817k labelled POIs were dropped by `drop_unlabeled`; and the Overture crosswalk had rotted to 45% dead rows after Overture's Feb/Mar-2026 restructure, with L0 catch-alls hiding it from the monthly QA check. Crosswalk rewritten (246 rows, 0 stale, L0-fallback share 10.5% → 2.97%), 9 labels added, `historic=*` value-scoped, `amenity=marketplace` split by name. Then the matcher: type score replaced by a derived affinity table, `compute_identifier_scores` implemented (it was a stub returning 0.5 for every pair), per-pair weight sets, `min_match_score` 0.50 → 0.70 off a precision-by-band review. Score range went from a degenerate 0.5-0.9 to 0.7-1.0. See [docs/match-scoring.md](docs/match-scoring.md), [docs/type-affinity-metric.md](docs/type-affinity-metric.md) and the dated match-status tables.
- [x] **Enforce full-data turnover fits** — 2026-07-26. `poi_sample_fraction` now defaults to 1.0, and `apply_model_random_effects.py` reads the sample fraction out of the fit's own `config.yaml` and refuses to rate from a subsample without `--allow-sampled-fit`. The 2026-07-27 run nearly shipped a 1% fit: sampling diagnostics were pristine (0/2000 divergent) but the `amenity_msa` interaction had collapsed from ~4,000 active cells to 18.
- [x] **Apply the unnamed-private/no exclusion at ingest** — 2026-07-26. Predicate moved into the snapshot build (`download.osm.excluded_access`). Takes effect from the 2026-08 pull; verification item above.

- [x] Stream the change-detection baseline read to bound peak memory — 2026-07-25. `apply_shadow_match` in [src/openpois/conflation/change_detection.py](../src/openpois/conflation/change_detection.py) used to load the whole conflated baseline with one `gpd.read_parquet`. After the #787e131 fix restored every Overture contact/address column the baseline is 49 columns wide, and that single read peaked ~22 GB and OOM-crashed the 24 GB WSL guest during `make apply_cd`. Now it reads only the 8 columns the shadow matcher needs, computes the confidence + audit updates, and streams the full baseline out row-group by row-group (new `_write_cd_output`), copying pass-through columns straight from disk. Peak dropped to ~10 GB; validated with a unit test + a 500k-row integration run (pass-through byte-identical, penalty math unchanged).
- [x] Auto-check taxonomy diffs when switching Overture versions — 2026-07-25. Added `scripts/overture/compare_taxonomy.py`, which diffs the release's distinct `(L0..L3)` tuples against the prior snapshot and the crosswalk and flags allowlisted-but-unmapped categories. Closes the 2026-04-16 item. Used for the `2026-07-22.0` check (no crosswalk changes needed).
- [x] Trim peak memory in `scripts/conflation/conflate.py` — 2026-04-17. Landed four changes in one PR: (1) chunk match dtypes narrowed to int32/float32; (2) chunk matches streamed to disk-only parquets, no `part_dfs` RAM accumulation; (3) pandas concat+sort+drop_duplicates replaced with DuckDB `ROW_NUMBER()` dedup over the checkpoint parquet glob with a bounded memory limit; (4) `osm_gdf`/`overture_gdf` dropped during chunked matching and reloaded with narrow merge-only columns before the merge step. Also added `log_rss()` phase-boundary instrumentation via `/proc/self/status` (no psutil dep). `--test` run peak 9.35 GB, down from 17 GB on the last full CONUS run; full-run measurement pending.
- [x] Instrument conflate.py phase boundaries — 2026-04-17. Shipped together with the memory trim above; `log_rss()` prints RSS + VmHWM at each phase (load, taxonomy, drop-gdfs, matching, merge reload, save).
- [x] Fix: CONUS Overture download crashed DuckDB on httpfs scans — 2026-04-17. Refactored [src/openpois/io/overture.py](../src/openpois/io/overture.py) to per-part resumable download + final filter-in-DuckDB; pinned `duckdb==1.4.1` to dodge bug #21669. Full run produced 13,054,244 POIs.

---

**Agent note:** When uncommitted changes are present in the repo, do not assume they belong in "In progress" here — confirm with the user first. This file is curated, not auto-synced to git status.
