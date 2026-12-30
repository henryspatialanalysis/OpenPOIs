---
name: model-history-pipeline
description: Use when the user wants to run the full OSM-history turnover model from scratch — downloading Geofabrik full-history PBFs, formatting observations, fitting lambda, and applying predictions to the current snapshot. Triggers: "run the full history pipeline", "refit the model from scratch", "bump osm_data version and rerun", "new model run", "rerun history modeling for <date>".
---

# Full model history pipeline

End-to-end: Geofabrik full-history PBFs → observations table → fitted λ → rated OSM snapshot.

## Prerequisites

- Geofabrik OAuth cookies at `download.osm.history_cookie_file` (Netscape format). Any OSM account works; export via browser login or `oauth_cookie_client.py`. See [docs/data-sources.md](../../docs/data-sources.md#osm-history-geofabrik-full-history-pbfs).
- Project env synced (`uv sync`; run scripts with `uv run python ...`); `osmium` on PATH via `pixi global` (`~/.pixi/bin`).
- `versions.osm_data` in `config.yaml` set to the target `YYYYMMDD` (bump if this is a new run).
- **`download.osm.history_mode: full`.** A refit needs the full-history download: the monthly default (`incremental`) rolls history forward from daily diffs, which collapse same-day edits and drop user/changeset. `format_tabular.py` and `osm_turnover.py` refuse an incremental `osm_data`. After the refit, set `download.osm.incremental_history.base_version` to this run's `osm_data` version and switch back to `incremental`, so the following months roll forward from the fresh full build.

## Steps

1. **Download full-history PBFs** → `osm_versions.parquet` + `osm_changes.parquet`
   ```bash
   python scripts/osm_data/download_history.py
   ```
   Runs `osmium tags-filter --omit-referenced` then `osmium time-filter`, then pyosmium streams results. Iterates the 4 extracts (`us`, `pr`, `usvi`, `american_oceania`) and applies N-way iterative `(type, id)` dedup before writing the final concatenated parquets. Controlled by `download.osm.*` in config.yaml.

   **Advance `download.osm.end_date` before a refit** to the current cutoff (e.g. the Overture release date) so the fit sees the latest edits — it is the `osmium time-filter` upper bound, and a stale value silently caps the observation window (`start_date` stays `2016-01-01`). This is a standing monthly step; see [skills/full-data-pull](../full-data-pull/SKILL.md) step 1.

   **Gotcha — extract order matters for performance, not correctness.** The dedup keeps a `seen_type_ids` set that grows monotonically across extracts: the first extract is stream-copied as-is, each subsequent extract is filtered against the union of all prior extracts. Put the largest extract first (`us` is already first in `scripts/osm_data/download_history.py`). Reordering to put a small territory first forces the huge `us` extract to be filtered against a tiny seen-set — same correctness, much more wasted work.

   **Gotcha — `_concat_history` memory at nationwide scale.** The `seen_type_ids` set holds one `(str, int)` tuple per element version across all extracts. Python sets of small tuples are ~150 bytes each → at ~50M US versions, the set alone can reach **~7 GB RSS**. This isn't a regression from the pre-territory pairwise (US, PR) version (pass-1 already grew the set during US stream-copy), but it's worth watching peak memory during the final concat step. If the box OOMs, the fix is to spill the seen set to a disk-backed `(type, id)` store (e.g. DuckDB or RocksDB) rather than the in-memory `set`.

   **Gotcha — per-extract 404 tolerance**: if Geofabrik ever stops publishing a territory's `*-internal.osh.pbf`, the loader logs a warning, skips that extract, and continues. The territory's POIs still flow through downstream stages but the rater falls back to the global-mean δ for its `shared_label`s. Pre-flight is cheap — see [docs/data-sources.md](../../docs/data-sources.md#osm-history-geofabrik-full-history-pbfs) for the cookie/URL check.

2. **Format tabular observations** → `osm_observations.parquet`
   ```bash
   python scripts/osm_data/format_tabular.py
   ```
   Uses `osm_data.tag_key` (e.g., `name`) to flag change/deletion per POI version, then assigns shared taxonomy labels from the conflation crosswalk and explodes rows per label. One row = (POI version, shared_label). Rows with no matching taxonomy category are dropped.

   **Before the next refit, load `recycling_type` here (#72).** Since 2026-12-29 a recycling place counts only with `recycling_type=centre`, but `format_tabular.py` keeps only the `download.osm.filter_keys` columns, and `assign_osm_shared_label` cannot apply the rule to a table without that column. Left as it is, roadside bins enter the fit as Other Amenity. See [docs/taxonomy-setup.md](../../docs/taxonomy-setup.md).

3. **Pick a modeling config and fit λ** — see [skills/iterate-model-types](../iterate-model-types/SKILL.md) for choosing `model_type` / `group_key`.
   ```bash
   python scripts/models/osm_turnover.py            # default_model_type: random_effects
   ```
   The config default is now `random_effects` (location-aware: λ on POI type + MSA + urbanicity + interaction), written to `versions.model_output` (`{date}_by_shared_label`).

   The fit also writes `model_metadata.json` with its code commit, which the published README names. Fit from committed code, and keep the file with the model when you copy it to another machine.

   > **Any fit used to rate a snapshot must be a full-data fit.** `poi_sample_fraction` defaults to `1.0` and should stay there — expect **~5.5 h**. Do not "save time" by sampling: at 1% the `amenity_msa` interaction collapses from ~4,000 active cells to ~18, the per-label and per-MSA levels thin out with it, and the resulting confidence estimates are much weaker *and not comparable to the previous month's*. Nothing in the output looks broken, which is what makes it dangerous — the 2026-07-27 run nearly shipped a 1% fit this way. `apply_model_random_effects.py` now reads the sample fraction out of the fit's own `config.yaml` and refuses to rate a sampled fit unless `--allow-sampled-fit` is passed. Sampling is for exploratory sweeps only; pass `--sample-fraction 0.01` on the command line rather than editing the config.

   The `{date}_constant` single-rate baseline is **no longer required** (the random_effects rater partial-pools unseen cells) — fit it only for A/B comparison via `--model-type constant --model-version {date}_constant`.

4. **Apply predictions to the OSM snapshot** → `osm_snapshot_rated.parquet`
   ```bash
   make rate                 # = scripts/osm_snapshot/apply_model_random_effects.py
   ```
   **Use the random_effects rater, not `apply_model.py`.** The production model is multi-factor `random_effects`, whose predictions are per `(shared_label, MSA, urban_rural)` cell. `apply_model_random_effects.py` enriches each snapshot POI with its MSA/urbanicity and reconstructs that POI's **own cell curve** from the posterior draws (unseen levels partial-pool back to the mean — no `_constant` fallback needed). Defaults to the `{apply_model.model_stub}_by_shared_label` fit; override with `make rate MODEL_VERSION=...`.
   `apply_model.py` is the legacy **per-group** rater (constant / random_by_type only) and will mis-rate a random_effects fit — do not use it here.

## Verification

Hand off to [skills/verify-pipeline-run](../verify-pipeline-run/SKILL.md) — in particular:
- Row counts on `osm_versions.parquet` vs previous run (flag >5% drops).
- `fitted_params.csv`: confirm all expected group values present, λ ranges sensible.
- `predictions.csv`: head/tail spot-check.
- `osm_snapshot_rated.parquet`: confirm `conf_mean`/`conf_lower`/`conf_upper` populated for all rows.

## Key code

- Entry: [src/openpois/io/osm_history_pbf.py](../../../src/openpois/io/osm_history_pbf.py) (`download_osm_history`)
- Entry: [src/openpois/osm/format_observations.py](../../../src/openpois/osm/format_observations.py)
- Entry: [src/openpois/models/](../../../src/openpois/models/) — `ModelFitter` (JAX/BlackJAX), model classes
- Registry: [src/openpois/models/osm_models.py](../../../src/openpois/models/osm_models.py) — `MODEL_REGISTRY`, `get_model_class`
