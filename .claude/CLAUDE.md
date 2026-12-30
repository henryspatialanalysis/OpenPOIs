# CLAUDE.md

Guidance for Claude Code working in this repository. Deep-dives live in [skills/](skills/) and [docs/](docs/); this file is orientation.

## Environment setup

```bash
uv sync              # .venv from uv.lock (Python from .python-version); openpois editable
```

Python executable: `.venv/bin/python`, or prefix commands with `uv run`. Add a
dependency with `uv add <pkg>` (runtime) or `uv add --group scripts <pkg>`, which
updates `pyproject.toml` and `uv.lock`; commit both. `osmium` and `tippecanoe` are
not Python packages: on this machine they come from `pixi global` (`~/.pixi/bin`)
and `~/.local/bin`.

> **Note on data paths.** Examples in this directory show resolved paths under `~/data/openpois/...`, which is the maintainer's configured `directories.*.path` value in `config.yaml`. Substitute your own `directories.*.path` root when reading them; the layout under that root is set by `config.yaml`.

## Common commands

```bash
uv run pytest            # Run tests (model fits skipped)
uv run pytest --model    # Also run the MCMC model-fit tests; only when model-fitting code changes
```

Style: Black (format-on-save in VSCode). Lint: flake8 + pylint, configured in `pyproject.toml`.

## Architecture at a glance

**openpois** models POI stability over time from OpenStreetMap history, and produces unified OSM + Overture snapshots for web consumption. Work splits into four pipelines:

| Pipeline | Skill |
|---|---|
| Fit λ from OSM history, rate current snapshots | [skills/model-history-pipeline](skills/model-history-pipeline/SKILL.md) |
| Iterate model variants on a pinned history run | [skills/iterate-model-types](skills/iterate-model-types/SKILL.md) |
| Refresh the POI snapshots (OSM / Overture) | [skills/full-data-pull](skills/full-data-pull/SKILL.md) |
| Conflate OSM + Overture, calibrate confidence, partition, publish to Source Cooperative | [skills/conflate-snapshots](skills/conflate-snapshots/SKILL.md) |
| Bump the frontend to the new data version | [skills/update-site](skills/update-site/SKILL.md) |
| Post-run QA on any of the above | [skills/verify-pipeline-run](skills/verify-pipeline-run/SKILL.md) |

## Where things live

| Path | Purpose |
|---|---|
| [src/openpois/io/](../src/openpois/io/) | I/O adapters: OSM history/snapshot, Overture, Census boundary |
| [src/openpois/osm/](../src/openpois/osm/) | OSM-specific transforms: `format_observations`, `change_plots` |
| [src/openpois/models/](../src/openpois/models/) | JAX/BlackJAX empirical Bayes: `ModelFitter`, model registry |
| [src/openpois/conflation/](../src/openpois/conflation/) | OSM×Overture matching: `taxonomy`, `match`, `merge` |
| [scripts/](../scripts/) | End-to-end pipelines using config.yaml — not installed, reference only |
| [site/](../site/) | Vue 3 + Vite frontend |

## Reference docs

- [docs/data-sources.md](docs/data-sources.md) — URLs, auth, schema quirks for every source. Includes the two private-property exclusions: unnamed `access=private|no`, and unnamed POIs of scoped types inside a `landuse=residential` polygon (`openpois.osm.residential`, built by a second osmium pass since the POI ingest filter value-scopes `landuse`).
- [docs/taxonomy-setup.md](docs/taxonomy-setup.md) — crosswalk CSVs, build_taxonomy.py, frontend sync, and the crosswalk-derived value-scoped PBF ingest filter (`build_osm_tag_filter_expressions`). Since 2026-07-27 **only `shop` and `healthcare` keep a `*` wildcard**; the `amenity`/`office`/`leisure`/`tourism` wildcards were replaced with explicit inclusion sets on a destination-vs-object criterion. They were labelling 157,460 rows of street furniture and untyped placeholders, of which **61,764 lose their label entirely** — the rest fall through to a lower-priority key, since `assign_osm_shared_label` skips an unmapped value rather than stopping there. Removing a wildcard also narrows the *ingest* filter, and the history pipeline shares it.
- [docs/match-scoring.md](docs/match-scoring.md) — how a candidate pair is scored: the four components, the **per-pair weight sets** (identifier evidence is present on only ~1 pair in 6, so its weight is redistributed when absent), the `min_match_score: 0.70` threshold and the precision-by-band sampling that set it, why identifiers must not short-circuit matching (72% of Overture websites are unique; `subway.com` covers 10,834 POIs), and why unnamed OSM POIs cap at 0.80 yet are still ~83% correct.
- [docs/type-affinity-metric.md](docs/type-affinity-metric.md) — the derived type score replacing exact/0.5/0 tiers: Lin (1998) information-content similarity over the Overture hierarchy blended with a confusion matrix from identifier-confirmed pairs, `k = 100`. Includes the alternatives considered (PMI, Wu-Palmer, Fellegi-Sunter) with references, and why the empirical term may only *add* evidence.
- [docs/data-versioning.md](docs/data-versioning.md) — `versions:` block, path resolution, external references
- [docs/package-versioning.md](docs/package-versioning.md) — semver bumps for the Python package + Vue site + Sphinx docs (distinct from data versioning)
- [docs/partitioning-strategy.md](docs/partitioning-strategy.md) — Hive layout of the partitioned Parquet (`shared_label` for conflated, `primary_tag` for OSM), query patterns, when each layout applies
- [docs/turnover-model-methodology.md](docs/turnover-model-methodology.md) — statistical derivation of the POI turnover model with ZIE extension. §9 documents the 2026-06 overdispersion investigation: the dispersion diagnostics module, the failed Weibull/Lomax frailty experiments, the finding that the apparent overdispersion is an edit-triggered **informative-sampling** artifact (fixable by calendar-grid resampling, not a likelihood change), and the **under-reporting** gap (λ̂ is a lower bound on true turnover). §9.6 also documents the **lifecycle-prefix closure signal** — a `disused:`/`was:`/… prefix on a POI's primary tag (with `name` kept plain) is now scored as a soft-delete turnover event in `format_observations`, gated on `osm_data.lifecycle_closure_prefixes`; the prefix set lives in `openpois.osm.lifecycle`.
- [docs/confidence-calibration.md](docs/confidence-calibration.md) — how published `conf_mean` becomes a calibrated **P(exists and is open)**. **From the October 2026 run: three Bayesian monotone-spline models with the fixed-rate mixture label layer** (1-D Overture-only, 1-D OSM-only, 2-D matched surface; fit separately, since with fixed Se/Sp the posterior factorizes), posterior mean and 95% posterior band exported as grid curves through the §5.1 acceptance gate (`export_bayes_curves.py`; a failing segment stops the run), fit on the private validation handoff (`data/calibration/<round>/`, gitignored) with earlier rounds pooled (`conflation.calibration.pooled_rounds`). The matched band under-covers (~0.75), a known issue for November. The v4 estimator (log-odds pool, interaction index, binned bands) calibrated releases 20260730 and 20260902 and is retired; it stays documented as history. Also: the **method-change override** of the monthly curve-reuse rule, the deploy edge rules (`shadow_cd` rows left as change detection wrote them, `unnamed_extrapolated`; `missing_conf` retired 2026-09-30), the standard design-weighted HT review PDF, and no provisional calibration in a validation month (`make conflate_to_cd`). **Calibration runs after change detection** — CD multiplies `conf_mean` by δ, so the order cannot be swapped.
- [plans/bayesian-monotone-calibration.md](plans/bayesian-monotone-calibration.md) — **Bayesian calibration: design and Phase 1 record** (production from October 2026 in its fixed-rate mixture form; see docs/confidence-calibration.md). Monotone quadratic-spline curves per segment (2-D, doubly monotone for matched), fit in JAX. The preferred "arm C" data layer uses gold labels plus LLM verdicts as fractional labels at fixed, design-weighted gold concordance rates. It ties production in 10-fold CV (pooled relative Brier 0.996 [0.990, 1.002]); its matched bands under-cover (0.75). The companion `-notes.md` is the execution log (entries 1–25). Code: `src/openpois/conflation/calibration_bayes.py` and `scripts/conflation/*bayes*`. From October the fit pools validation rounds (`conflation.calibration.pooled_rounds`): curves and silver-label rates, each round under its own design; CV scores the current round only.
- [docs/change-detection.md](../docs/change-detection.md) — *(in the Sphinx tree, not `.claude/docs/`)* — OSM-history-derived ghost POIs, shadow matching, and the per-`shared_label` δ penalty applied to Overture. Canonical entry point is `make conflate`, which runs `build_ghosts` → `conflate.py --output-suffix=baseline` → `apply_change_detection.py` → `calibrate` → `apply_manual_overrides`, so all national runs get the CD penalty, the confidence calibration and the manual pins by default. CD writes `conflated_cd.parquet`; the calibration stage produces the canonical `conflated.parquet`, which the overrides stage then rewrites in place. Since 2026-09-24 CD demotes only **same-entity** ghosts (name gate 70 on normalised names, rename-direction guard, 150 m full-snapshot survivor filter, 3-year ghost age) and every matcher change must clear the ≥ 70% precision release gate documented there.
- [docs/time-varying-models.md](docs/time-varying-models.md) — experimental/parked `constant_breakpoint` (two-rate, tag-age) turnover model: rationale, key files, how to run, the inconclusive 2026-06-08 nationwide result (t_B collapses to ~days, non-identified), and why the random-effects extension was not built. Production `constant`/`random_effects` models are unchanged.
- [docs/source-provenance-tags.md](docs/source-provenance-tags.md) — investigated/parked check on survey-vs-armchair OSM provenance tags (`survey:date`, `source`, `check_date`, changeset-only `imagery_used`): which exist, element vs changeset, the snapshot `source` collision, and the descriptive result (in-person markers on only ~0.5% of POIs — too sparse to downweight on). Run via `scripts/osm_data/source_tag_prevalence.py`.

## Issues

Open work is in **GitHub Issues** (`gh` 2.98 or later), not in Markdown lists. Full guide:
`.claude/docs/issue_tracking.md` in the private repo wtm.ingest.

- **List:** `gh issue list -L 100 --json number,title,labels,milestone`. Never list with
  `body` or `comments`.
- **Read one:** `gh issue view 12 --json title,state,body,comments`. The body is current;
  comments are the history.
- **Before a monthly release,** list its milestone, and raise every issue in it with Nat:
  `gh issue list --milestone "January 2027 release"`.
- **Writing:** at the end of a session, propose one list of new issues, comments and closes.
  One yes from Nat covers it. Search open and closed issues first.
- **Each issue** has one type (Bug, Data quality, Optimization, Feature, Task),
  one `severity/*` and one `area/*` label. Its text has five parts: Now, Problem, Evidence,
  Next step, Done when.
- **Areas:** ingest, taxonomy, conflation, calibration, validation, publish, site, ops.
- **Severity** is the harm if nobody acts until after the next monthly release. The label
  texts explain the levels. Set the type with `gh issue create --type`.
- **Commits** end with the number: `Log each step (#12).` Never "fixes" or "closes".
- **Closing:** only when the result is checked. The comment gives the commit and the evidence.
- **This repo is public:** no server names, private paths, customer names or location reports in
  an issue. Dependabot uses the labels `dependencies`, `github_actions` and `python`.
- **Old list:** [TODO.md](TODO.md) shows where each entry went.

## Gotchas worth surfacing

- **config_versioned**: `Config.get()` raises `ValueError` on null values. For optional fields (e.g., `release_date: null`), pass `fail_if_none=False`. Prefer `config.get_file_path(section, file_key)` over composing `get_dir_path()` + `get()` manually.
- **pyarrow boolean ops propagate nulls.** `pc.or_` / `pc.and_` are *not* Kleene logic, so `or_(is_null(x), equal(x, ""))` evaluates to null for a null `x` — and `Table.filter()` silently **drops** null-mask rows. This over-dropped 2.44M rows in the access exclusion before it was caught. Use `pc.or_kleene` / `pc.and_kleene`, `fill_null` what remains, and assert `mask.null_count == 0` before filtering.
- **DuckDB 1.4.1 cannot register pandas `StringDtype` frames.** `con.register()` on the output of `fetch_df()` raises `Data type 'str' not recognized` under pandas 3. Cast with `.astype(object)` first, or round-trip via parquet.
- **`assign_osm_shared_label` silently skips tag columns that are absent** from the frame. Any caller must load every key in `download.osm.filter_keys` — deriving the column list from `FILTER_KEYS`, never hardcoding it. Omitting one strips the label from every POI whose primary tag lives under that key, and `drop_unlabeled` then deletes them.
- **Never load the conflated parquet whole.** `gpd.read_parquet` on the 20260730 conflated file (14.6M rows × 58 cols) peaks at **21.5 GB RSS against a 24 GB WSL cap**, spills to swap, and eats the Windows C: pagefile — the documented VM-crash mode. Partitioning uses `write_label_partitioned_from_parquet` (one partition at a time); any new national-scale consumer should stream row groups or scope columns. See [docs/partitioning-strategy.md](docs/partitioning-strategy.md).
- **pandas nullable dtypes bite the same way pyarrow does.** `compute_primary_osm_tag` returns `string` dtype, so `labels == value` yields `pd.NA` for unlabeled rows and the resulting mask cannot index or feed `np.flatnonzero`. `.fillna(False)` before `.to_numpy(dtype = bool)`. Sibling of the `pc.or_kleene` gotcha above.
- **Calibration runs after change detection.** CD multiplies `conf_mean` by δ≈0.14, so calibrating first yields a calibrated probability scaled by δ. `apply_cd` writes `conflated_cd.parquet`; the calibration stage writes the canonical `conflated.parquet`. Published `conf_mean` is therefore **not comparable across releases before/after 2026-07-30**, and `conf_mean` in the *OSM* dataset is still the uncalibrated turnover posterior — different quantity, same column name. It is now also published as `turnover_conf_mean`; the old name goes after one release (issue #66).
- **`apply_manual_overrides` runs LAST, after `calibrate`.** It rewrites the canonical `conflated.parquet` in place, forcing `exclude` rows to `conf_mean = conf_lower = conf_upper = 0` (`calibration_flag = 'manual_exclude'`) and `include` rows to 1 (`'manual_include'`). Running it before calibration would let the curves re-scale a forced 0 / 1; running `make calibrate` on its own afterwards silently **undoes** the pins, so re-run `make apply_manual_overrides` after any standalone calibration. Idempotent; a missing CSV (`directories.manual_overrides`, versioned) stops the run; push it with `openpois-remote.sh push-overrides`.
- **Source Coop publishing: writes go through a proxy, reads do not.** Uploads need `endpoint_url = https://data.source.coop`, the **account as the bucket** (`henryspatialanalysis`) and the repo as the first key segment (`openpois/<version>/...`). Talking to AWS S3 directly, or using the old flat bucket `us-west-2.opendata.source.coop`, fails with `InvalidAccessKeyId` **even with valid credentials** — that error means "wrong access path", not "bad key". Anonymous public *reads* still work against the legacy flat bucket, which is what the published README quickstarts use; do not "fix" those to match the write path.
- **Source Coop credentials come from the `source-coop` CLI, not a file.** `source-coop login` (browser, ~1h token) then `openpois.io.credentials` reads them via `source-coop creds`. The CLI is **auth-only** — no upload/sync command, so our own script still transfers. It cannot open a browser under WSL: it prints a URL for the user to open, and `login` cannot be run on their behalf. A full release is ~7 GB against a ~1-hour token, so check the reported expiry first; `latest/` mirrors last, so an expiry mid-transfer never leaves it half-updated.
- **Source Coop's proxy cannot copy large objects server-side.** It does not implement `UploadPartCopy`, and a single `copy_object` stops at 5 GB, so the 6.4 GB Overture PMTiles can only reach `latest/` by uploading the local file again; `mirror_prefix(local_files = ...)` does that for every file the run uploaded. Multi-GB `copy_object` calls also outlast botocore's default 60 s read timeout, so `make_client` sets 900 s. Separately, Source Coop answers Python's default `urllib` User-Agent with 403; send a descriptive one when scripting reads.
- **Geofabrik daily-diff deletes carry the last *live* version and timestamp, not the deletion's.** The regional `*-updates/` feeds are derived extract-to-extract (same-day edits collapse; deletes keep the prior tags and location). `osm_history_incremental` writes a deletion as `last + 1` at the diff file's state time. Reading the delete's own timestamp would age real closures out of the 3-year ghost filter. Rolled (`history_mode: incremental`) history is ghost-grade only, and the refit scripts refuse it. See [docs/data-sources.md](docs/data-sources.md).
- **The site's Overture layer is self-hosted; do not point it back at `tiles.overturemaps.org`.** Since about 2026-10-01 Overture's CloudFront answers any request with an `openpois.org` Referer (any subdomain, any release) with a 403 "Request blocked"; other referers and none still get through. `scripts/overture/prepare_pmtiles.py` tiles our own snapshot into `overture-pmtiles/` on Source Coop. `ol-pmtiles` 2.x swallows a failed archive header and renders nothing, so `site/src/layers/sourceHealth.js` turns that into a "layer unavailable" banner.
- **`unified_id` is carried forward, not recomputed.** Since the 2026-10-26 stable-id work, `assign_stable_ids.py` (inside `make conflate_baseline`) looks each row's source keys up in the **prior** release's `id_registry.parquet` (`versions.id_registry`, bumped monthly to the version being replaced) and mints `opoi_…` ids only for new places. Losing the registry, or running with `--bootstrap`, breaks the id history for every downstream consumer (Close.City, manual overrides), so it is part of the remote carry-forward and is published under `<version>/ids/`. Design: [plans/stable-unified-ids.md](plans/stable-unified-ids.md); code: `src/openpois/conflation/stable_ids.py`. All published releases were re-issued as `-v1` with these ids.
- **`--test` runs write `*_test.parquet`.** Before 2026-07-26 a `--test` conflation overwrote the production `conflated.parquet` with a few thousand Seattle rows, which reads as a successful run until someone checks the row count.

## Running long workflows

**The monthly national run executes on the AWS instance `openpois-01`**, driven from here by `scripts/remote/openpois-remote.sh`; see the "Remote run" section of the full-data-pull skill and [plans/remote-monthly-run.md](plans/remote-monthly-run.md).

When kicking off a long-running pipeline (downloads, rating, conflation, upload), stream stdout to a file you can tail at any time — don't rely on piping through `head`/`tail` or on the background-task's captured-output file, since Python output may stay buffered for long stretches. Prefer:

```bash
python -u scripts/... 2>&1 | tee ~/data/openpois/logs/<step>_<version>.log
```

`python -u` disables output buffering; `tee` lets the shell and a tail watcher both see output in real time.
