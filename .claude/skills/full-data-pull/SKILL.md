---
name: full-data-pull
description: Use when the user wants to refresh the independent POI snapshots (OSM, Overture) and rate the OSM snapshot for conflation. Triggers: "refresh all snapshots", "do a new data pull", "download new OSM/Overture", "monthly data refresh", "pull the latest POI data". Does NOT include conflation or Source Cooperative publishing — those live in conflate-snapshots.
---

# Full data pull

Downloads the snapshot sources (50 US states + DC + 5 inhabited territories: PR, VI, GU, MP, AS), refreshes the OSM history that drives ghost reconstruction, and applies the rating model to OSM so conflation can run.

> **Before any step: raise the open issues.** List the milestone of this release, for
> example `gh issue list --milestone "January 2027 release"`, and the issues with
> `waiting/event`. Raise each with Nat, and confirm which go into this run before
> starting. Move the others to the next milestone.

## Remote run (openpois-01)

Since October 2026 the national run executes on the AWS instance `openpois-01`
(r7i.2xlarge, 64 GiB; SSH alias `ec2-openpois`), not on the laptop, whose 24 GB WSL cap
the conflation peak had nearly reached. The commands in this skill are unchanged; they
run there through `scripts/remote/openpois-remote.sh`, which launches each stage
detached (`run <stage> -- <cmd>`), heartbeats it for a Monitor (`watch <log>`), and
pulls the tier-1 results back into the same local paths (`pull <version>`). Start and
stop the instance with `~/bin/ec2-openpois start|stop`; stop it whenever the next step
waits on Nat.

- Config changes are made **locally** on the month's run branch (`run/YYYY-MM`), pushed,
  and pulled with `openpois-remote.sh sync run/YYYY-MM`. Never edit on the remote.
- Last month's outputs that this run reads (history base, prior Overture snapshot,
  `conflated.parquet` + `calibration/`, the pinned model) stay on the remote disk between
  runs; `openpois-remote.sh prune --apply` removes everything else after the publish.
- Validation stays local: `pull <version> --conflated` brings down the 2.5 GB file that
  `openpois-validator` draws from, and `push-handoff <round>` sends the handoff back.
- Procedure and rationale: [plans/remote-monthly-run.md](../../plans/remote-monthly-run.md).

## Prerequisites

- Project env synced (`uv sync`); run scripts with `uv run python ...`.
- For OSM: `osmium` on PATH (`pixi global install osmium-tool`, in `~/.pixi/bin`).
- Boundary cache at `directories.boundary` (auto-downloads on first use).
- A fitted model exists for the OSM rating step (see [skills/model-history-pipeline](../model-history-pipeline/SKILL.md)).
- For OSM history in `history_mode: full` only: a fresh Geofabrik OAuth cookie file at `download.osm.history_cookie_file` (Netscape format; any OSM account works). See [docs/data-sources.md](../../docs/data-sources.md#osm-history-geofabrik-full-history-pbfs). The monthly default, `incremental`, uses the public diff feeds and needs no cookie.

## Steps

1. **Bump versions in `config.yaml`** — sources release on independent cadences, don't force them to match:
   ```yaml
   versions:
     snapshot_osm: "YYYYMMDD"
     snapshot_overture: "YYYYMMDD"
     osm_data: "YYYYMMDD"     # bumps each month — history is refreshed for ghosts
     ghost_osm: "YYYYMMDD"    # pinned to osm_data; bumps in lockstep
   ```
   **Before bumping `osm_data`, set `download.osm.incremental_history.base_version` to the current `osm_data` value** (last month's run), and set `versions.id_registry` to the current `versions.conflation`; see "Two settings name last month's outputs" in [docs/data-versioning.md](../../docs/data-versioning.md). The monthly history build rolls that run forward with Geofabrik's daily diffs (`download.osm.history_mode: incremental`, the default since 2026-09-26) instead of re-downloading the ~23 GB full history. A refit month uses `history_mode: full` instead; see [skills/model-history-pipeline](../model-history-pipeline/SKILL.md).

   `model_output` does **not** bump unless you're re-fitting λ from scratch (see [skills/model-history-pipeline](../model-history-pipeline/SKILL.md)). See [docs/data-versioning.md](../../docs/data-versioning.md).

   **Also advance `download.osm.end_date` each month** to this run's cutoff — the Overture release date is a convenient anchor (e.g. `2026-07-22`). It bounds the history window: the osmium time-filter in `full` mode, and the last daily diff fetched (the last one stamped ≤ `end_date`) in `incremental` mode, which refuses to run when `end_date` is not after the base's coverage. Leaving it pinned to a fixed past date silently drops every edit after that date from **both** ghost reconstruction and any λ refit — the history stops moving forward even though you re-download it. `start_date` stays fixed at `2016-01-01`.

2. **Run the downloads** (independent — order doesn't matter, can run in parallel):

   ```bash
   python scripts/osm_snapshot/download.py     # 4 Geofabrik PBFs → osm_snapshot.parquet + landuse_residential.parquet
   python scripts/overture/download.py         # DuckDB over S3   → overture_snapshot.parquet
   make download_history                       # history_mode: incremental → roll base_version forward with ~30 daily diffs
   ```
   Run `make download_history PLAN=1` first: it prints the diff sequences each of the four feeds would fetch (US, PR, USVI, American Oceania) without downloading anything. Incremental history downloads ~0.4 GB/month and takes ~15–20 min: download ~10 min over the throttled Geofabrik link, XML parse ~6 s/file, replay and parquet write a few minutes. The output lands in the new `osm_data/<v>/` with a `history_coverage.json`.

   **Gotcha — diff retention (~131 days).** If the base run is older than that, the run fails with `DiffsUnavailableError` (the first needed sequence has been pruned). Set `history_mode: full` for that month (cookie required) and point `base_version` at it afterwards. A chain of 12 incremental months logs a warning; schedule a full run then. The run also refuses when the taxonomy crosswalk has **widened** the ingest filter since the base; newly scoped values would have no earlier history, so run `full`.

   Each snapshot download also writes `download_metadata.json` beside its output: the
   date of the OSM data, or the Overture release. The published README and the Overture
   tiles read it, so there is nothing to type into `publish.version_metadata`. **If you
   reuse a snapshot from before 2026-12-29,** it has no such file: write it by hand, for
   example `{"osm_snapshot_date": "2026-12-16"}`. See
   [docs/data-versioning.md](../../docs/data-versioning.md).

   Each loader pulls 4 extracts in sequence: `us`, `pr`, `usvi`, `american_oceania`. Per-source details, auth, and schema quirks are in [docs/data-sources.md](../../docs/data-sources.md).

   **After the Overture download, run the monthly confidence-drift gate** (quick, ~2 min):
   ```bash
   python scripts/overture/compare_confidence.py   # prior month auto-detected
   ```
   It compares confidence on matched GERS ids vs the prior local snapshot and prints the
   decision metrics. The pass/breach rule and what each outcome means for the
   calibration stage live in
   [docs/confidence-calibration.md](../../docs/confidence-calibration.md) ("Curves do
   not transport across releases"). Also run
   `python scripts/overture/compare_taxonomy.py --strict` **before** downloading — it is the schema + crosswalk-drift pre-flight (see
   [docs/taxonomy-setup.md](../../docs/taxonomy-setup.md)). Once `versions.snapshot_overture` is bumped, its default prior snapshot is the
   new (not yet downloaded) one and the month-over-month diff is skipped without an
   error, so pass the prior month explicitly:
   `--prior-snapshot ~/data/openpois/snapshots/overture/<prior>/overture_snapshot.parquet`.

   **After the OSM download, run the crosswalk check** (reporting only, never fails a run):
   ```bash
   python scripts/osm_snapshot/compare_crosswalk.py
   ```
   It lists crosswalk rows that match no place, and common `craft`, `historic` and
   `landuse` values with no row. The ingest filter drops those values, so the counts come
   from `tag_counts.csv`, which the download writes from the raw US file before deleting
   it. Bring new values to Nat; ones left out on purpose go under
   `download.osm.crosswalk_check.reviewed` in `config.yaml`.

   **Gotcha — interrupted snapshot runs**: all 4 extracts share `~/data/openpois/snapshots/osm/<v>/parse_chunks/`. If a run dies between extracts, leftover chunks from extract N may be silently mistaken for extract N+1's parsed output on resume (the parser short-circuits on existing chunks). Before resuming an interrupted snapshot run, nuke the work dir:
   ```bash
   rm -rf ~/data/openpois/snapshots/osm/{version}/parse_chunks/
   ```
   This forces a clean re-parse of whichever extract was in flight; completed extracts (which write their own per-extract intermediate parquet next to the final output) are still skipped.

   **Gotcha — a resume re-parses every extract.** Only the download and the osmium filter are skipped for an extract that already finished; the pyosmium parse runs again for each of the four, so a resume costs most of the original run. Leave `download.osm.overwrite_download` at `false` for a resume: `true` re-downloads the 12 GB US PBF too.

   **After both the snapshot and history finish, run `make check_history`**: history vs snapshot node QA, PASS at ≥ 99.5% timestamp match (see [skills/verify-pipeline-run](../verify-pipeline-run/SKILL.md)).

   **Gotcha — `download_history.py` is for ghost regeneration only**: do **not** re-run `scripts/osm_data/format_tabular.py` or `scripts/models/osm_turnover.py` in the monthly cycle — those are part of the model-fit pipeline, which stays pinned to `versions.model_output`. The monthly history refresh only feeds `build_ghosts.py` (invoked by `make conflate`).

   **Gotcha — per-territory 404 tolerance**: if Geofabrik stops publishing a territory's `*-internal.osh.pbf`, the loader logs a warning, skips that extract, and continues. The territory's POIs still flow through downstream stages but the rater falls back to the global-mean δ for its `shared_label`s.

3. **Apply the rating model to OSM** → `osm_snapshot_rated.parquet`:
   ```bash
   make rate     # scripts/osm_snapshot/apply_model_random_effects.py
   ```
   Rates each POI from its own `(shared_label, MSA, urban_rural)` cell using the
   production `random_effects` fit at `{osm_data.apply_model.model_stub}_by_shared_label`.
   **Do not use `apply_model.py`** — it's the legacy per-group rater and mis-rates
   the random_effects model. The rater refuses to run against a fit trained on a
   POI subsample; see [skills/model-history-pipeline](../model-history-pipeline/SKILL.md).

   > **Both non-POI exclusions run inline at snapshot build** — confirmed on the
   > 2026-09 pull (the first under the new flow), so the old post-hoc scripts
   > (`apply_access_exclusion.py`, `apply_residential_exclusion.py`) are needed
   > only for snapshots built before 2026-07-26/27. Note the access exclusion is
   > **silent** (no log line); verify it with a count instead — unnamed
   > `access=private|no` rows in the snapshot must be 0. The residential
   > exclusion logs `Residential exclusion: N rows kept`. See the "Exclusion"
   > section of [docs/data-sources.md](../../docs/data-sources.md).

4. **Optional schema snapshot** — produces small CSV snippets for spec review:
   ```bash
   python scripts/snapshots/load_samples.py
   ```

## Verification

Hand off to [skills/verify-pipeline-run](../verify-pipeline-run/SKILL.md). Baseline totals (as of 2026-04-17, pre-territory-expansion):
- OSM: ~7.78M POIs
- Overture: ~13.05M POIs (jumped from ~7.23M after widening `download.overture.taxonomy_allowlist` to include `services_and_business` + `lifestyle_services` sub-branches)

**2026-09 baselines (history; see the latest table below).** Both exclusions now run at snapshot
build, so the snapshot and rated files carry the same count:

| stage | rows |
|---|--:|
| parse + inline access exclusion | 4,763,499 |
| after inline residential landuse (final = rated) | 4,508,280 (−5.4%) |

The September count is **−5.4% vs July's 4,764,221** for a one-time reason: it
was the first pull with the value-scoped ingest filter applied at PBF-filter
time, which removed non-destination object values (`tourism=information` −77k,
`tourism=picnic_site` −22k, and kin) that July still ingested and only
unlabelled later. From October onward expect small month-over-month *growth*
from ~4.51M; a >5% swing at the same stage is again a flag. The history
parquets took the same one-time narrowing (`osm_versions` 21.2M → 15.1M rows),
but **labeled ghosts were stable** (596,255 → 602,432) — compare labeled
ghosts, not raw history rows.

Overture 20260819: 13,785,024 (+9.3% on July's 12,606,804; conflation-time
internal dedup removed 864,165 of those). The Overture extraction gained
`brand_wikidata` on 2026-07-26 — a snapshot without it still conflates, but
identifier scoring loses the Wikidata clause.

Conflated output for reference: `20260730` = 14,613,331 rows (matched 1,787,072 /
OSM-only 2,678,337 / Overture-only 10,147,922).

**Latest baselines (2026-12-17 run; compare the next run against these):**

| dataset | 20261124 | 20261217 | change |
|---|--:|--:|--:|
| OSM snapshot = rated (Geofabrik extract date) | 4,612,368 (11-24) | 4,628,985 (12-16) | +0.4% |
| Overture snapshot (release) | 15,692,722 (`2026-11-18.0`) | 17,756,657 (`2026-12-16.0`) | +13.2% |
| Overture removed by conflation-time dedup | 1,159,395 | 1,519,712 | |
| Conflated total | 17,222,801 | 18,863,023 | +9.5% |
| matched / OSM-only / Overture-only | 1.889M / 2.709M / 12.625M | 1.965M / 2.649M / 14.249M | |
| shadow-matched (CD) | 27,414 | 29,404 | |

The 20261217 Overture jump is upstream (Overture's US count rose about 10% in every L0;
about 1.35M new records sit at confidence exactly 0.77, mostly Foursquare-sourced), not
a pipeline fault. Matched rose further from the identifier-comparability change
(+10,712 pairs). PMTiles: OSM 0.47 GB, conflated 5.84 GB, Overture 7.05 GB.

`check_history` matched 99.908% of snapshot node timestamps on 20261217
(99.907% on 20261124).

**First territory-inclusive run (≥ 2026-05-21)**: expect ~20–50K additional POIs combined across the 4 new territories (GU/VI/MP/AS). The first such run has no per-territory baseline yet — record actuals in the verify-pipeline-run output so future runs have a comparison point.

Flag >5% drops against the prior run *of the same scope*. Don't compare a territory-inclusive run against a pre-expansion baseline as if a drop has occurred.

## Next

- To publish, continue with [skills/conflate-snapshots](../conflate-snapshots/SKILL.md).
- To update the frontend after publishing, continue with [skills/update-site](../update-site/SKILL.md).
