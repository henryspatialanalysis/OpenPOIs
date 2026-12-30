# Create or update the project environment (.venv) from uv.lock
build_env:
	@uv sync;

# Re-resolve uv.lock after editing dependencies in pyproject.toml
lock:
	@uv lock;

# Run the unit test suite (no network calls, runs in seconds)
test:
	@uv run pytest tests/ -v;

# Every Python step runs in the project environment through uv. --frozen uses
# uv.lock as written and never re-resolves mid-pipeline.
PYTHON := uv run --frozen python

# Lint source code, exploratory scripts, and tests
lint:
	@uv run flake8 src/ scripts/ tests/
	@uv run pylint src/openpois/

# Build the site for production
site_build:
	@cd site && npm run build;

# Serve the site locally with hot reload
# Note: does not build Sphinx docs; use site_preview for a full build
site_dev:
	@cd site && npm run dev;

# Generate site/public/taxonomy.html from the conflation data CSVs
build_taxonomy:
	@$(PYTHON) scripts/build_taxonomy.py;

# Full build + local preview: Sphinx docs, Vite production build, then serve
# Mirrors the GitHub Actions workflow; serves at http://localhost:4173
# Uses Python's HTTP server instead of vite preview so /docs/ is served
# correctly (vite preview uses SPA fallback which swallows directory requests)
site_preview:
	@$(PYTHON) scripts/build_taxonomy.py
	@uv run --frozen sphinx-build -b html docs docs/_build/html -q
	@cd site && npm run build
	@cp -r docs/_build/html site/dist/docs
	@$(PYTHON) -m http.server 4173 --directory site/dist;

# -----------------------------------------------------------------------------
# Conflation pipeline (canonical entry point for all national runs)
#
# `make conflate` runs the five steps that produce the published
# conflated.parquet:
#
#   1. build_ghosts.py            - reconstruct "ghost" POI dataset
#                                    from OSM history (deletions,
#                                    primary-tag removals, lifecycle
#                                    prefixes, substantial renames).
#   2. conflate.py                 - OSM x Overture matching as before,
#                                    written to conflated_baseline.parquet
#                                    so the pre-CD result is archived.
#                                    assign_stable_ids.py then replaces
#                                    its provisional unified_id values
#                                    with release-stable ones, carried
#                                    forward through the prior release's
#                                    id registry (versions.id_registry).
#   3. apply_change_detection.py   - penalize Overture POIs that shadow-
#                                    match a same-entity ghost; writes
#                                    conflated_cd.parquet.
#   4. calibrate                   - fit the three Bayesian fixed-rate
#                                    mixture models (overture, osm,
#                                    matched), export them as grid
#                                    curves (stops if any segment fails
#                                    acceptance), and apply them; writes
#                                    the canonical conflated.parquet,
#                                    then the calibration figures and
#                                    the HT review.
#   5. apply_manual_overrides.py   - hand-curated exclude/include pins
#                                    (Close triage CSV), rewritten in
#                                    place over conflated.parquet. Runs
#                                    LAST so a forced conf_mean is never
#                                    re-scaled by calibration.
#
# Each sub-step tees a per-run log under ~/data/openpois/logs/.
#
# Pass TEST=1 to scope to the Seattle bbox:
#     make conflate            # full CONUS
#     make conflate TEST=1     # Seattle bbox dry run
# Under TEST=1 the Bayesian fit and export are skipped: the dry run applies
# the curves already in conflation/<version>/calibration/.
#
# In a validation month the run stops after change detection, because the
# validator samples from conflated_cd.parquet and calibration needs that
# round's handoff:
#     make conflate_to_cd      # steps 1-3
#     ... validation round, handoff ...
#     make calibrate apply_manual_overrides
#
# In a curve-reuse month (drift gate passed, calibration method unchanged, no new
# validation round) no fit runs; the prior version's curves are copied and applied:
#     make conflate_reuse PRIOR=<prior conflation version>
#
# Sub-targets (build_ghosts / conflate_baseline / apply_cd / fit_calibration
# / export_calibration / apply_calibration / calibrate /
# apply_manual_overrides) are exposed for partial re-runs when one stage
# is being iterated on.

TEST ?=
TEST_FLAG := $(if $(TEST),--test,)
LOG_DIR := $(HOME)/data/openpois/logs
LOG_TS := $(shell date +%Y%m%d_%H%M%S)

.PHONY: check_manual_overrides download_history check_history rate conflate conflate_to_cd build_ghosts \
	conflate_baseline apply_cd fit_calibration export_calibration apply_calibration \
	calibrate reuse_calibration conflate_reuse apply_manual_overrides

# Every target that tees a log: pipefail makes a failing step stop make instead of
# taking tee's exit code (a crashed check_history reported success on 2026-11-25, and a
# failed conflate.py must not hand a stale baseline to assign_stable_ids.py).
LOGGED_TARGETS := download_history check_history rate build_ghosts conflate_baseline \
	apply_cd fit_calibration export_calibration apply_calibration calibrate \
	reuse_calibration conflate_reuse apply_manual_overrides
$(LOGGED_TARGETS): SHELL := /bin/bash
$(LOGGED_TARGETS): .SHELLFLAGS := -o pipefail -c

# Build versions.osm_data: the full-history download (history_mode: full) or a
# roll-forward of download.osm.incremental_history.base_version with Geofabrik's
# daily diffs (history_mode: incremental). PLAN=1 prints the diff sequences an
# incremental run would fetch and exits.
download_history:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/osm_data/download_history.py \
		$(if $(PLAN),--plan-only,) \
		2>&1 | tee $(LOG_DIR)/osm_history_$(LOG_TS).log

# QA: the history's last state of each snapshot node must match the snapshot.
check_history:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/osm_data/check_history_vs_snapshot.py \
		2>&1 | tee $(LOG_DIR)/check_history_$(LOG_TS).log

# Rate the OSM snapshot with the production random_effects model (per-POI cell
# reconstruction). Uses apply_model.model_stub from config; pass MODEL_VERSION=
# to override. NOTE: this is the correct rater for random_effects — the older
# apply_model.py is per-group only and must not be used for it.
rate:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/osm_snapshot/apply_model_random_effects.py \
		$(if $(MODEL_VERSION),--model-version $(MODEL_VERSION),) $(TEST_FLAG) \
		2>&1 | tee $(LOG_DIR)/rate_$(LOG_TS).log

build_ghosts:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/conflation/build_ghosts.py \
		2>&1 | tee $(LOG_DIR)/build_ghosts_$(LOG_TS).log

conflate_baseline:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/conflation/conflate.py \
		--output-suffix=baseline $(TEST_FLAG) \
		2>&1 | tee $(LOG_DIR)/conflate_baseline_$(LOG_TS).log
	@$(PYTHON) -u scripts/conflation/assign_stable_ids.py $(TEST_FLAG) \
		2>&1 | tee $(LOG_DIR)/assign_stable_ids_$(LOG_TS).log

apply_cd:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/conflation/apply_change_detection.py \
		--baseline-suffix=baseline --output-suffix=cd $(TEST_FLAG) \
		2>&1 | tee $(LOG_DIR)/apply_cd_$(LOG_TS).log

# Fit the per-segment existence-confidence curves from the validation rounds in
# conflation.calibration.pooled_rounds, then map every POI through them.
# Calibration runs AFTER change detection: the CD penalty multiplies conf_mean,
# so calibrating first would leave a calibrated probability scaled by delta.
#
# fit_calibration runs the three Bayesian fixed-rate mixture fits in parallel
# (run_bayes_phase1.sh MODE=mixture; settings in conflation.calibration.bayes);
# export_calibration (--overwrite: a calibrate run replaces this version's curves)
# turns their draws into grid curves in
# conflation/<version>/calibration/ and exits non-zero, writing nothing
# deployable, if any segment fails the acceptance rule. The v4
# fit_calibration.py is retired.
fit_calibration:
	@mkdir -p $(LOG_DIR)
ifeq ($(TEST),)
	@MODE=mixture bash scripts/conflation/run_bayes_phase1.sh \
		2>&1 | tee $(LOG_DIR)/fit_calibration_$(LOG_TS).log
else
	@echo "TEST=1: skipping the Bayesian fit (applying the existing curves)"
endif

export_calibration:
	@mkdir -p $(LOG_DIR)
ifeq ($(TEST),)
	@$(PYTHON) -u scripts/conflation/export_bayes_curves.py --overwrite \
		2>&1 | tee $(LOG_DIR)/export_calibration_$(LOG_TS).log
else
	@echo "TEST=1: skipping the curve export (applying the existing curves)"
endif

apply_calibration:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/conflation/apply_calibration.py \
		--input-suffix=cd --output-suffix="" $(TEST_FLAG) \
		2>&1 | tee $(LOG_DIR)/apply_calibration_$(LOG_TS).log

calibrate: fit_calibration export_calibration apply_calibration
	@$(PYTHON) -u scripts/conflation/plot_calibration.py \
		2>&1 | tee $(LOG_DIR)/plot_calibration_$(LOG_TS).log
	@$(PYTHON) -u scripts/conflation/ht_review.py \
		2>&1 | tee $(LOG_DIR)/ht_review_$(LOG_TS).log

# Curve-reuse month: copy PRIOR's curves into this version's calibration/ instead of
# fitting. reuse_calibration.py refuses a drift-gate breach; run
# scripts/overture/compare_confidence.py first.
reuse_calibration:
	@test -n "$(PRIOR)" || { echo "Pass PRIOR=<prior conflation version>" >&2; exit 2; }
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/conflation/reuse_calibration.py --prior $(PRIOR) \
		$(if $(OVERWRITE),--overwrite,) \
		2>&1 | tee $(LOG_DIR)/reuse_calibration_$(LOG_TS).log

# Manual exclude/include pins from the Close triage CSV. Must run AFTER
# calibrate: it rewrites conflated.parquet in place and a forced conf_mean
# of 0 / 1 must not be re-scaled by the curves. A missing CSV is an error, unless
# ALLOW_MISSING_OVERRIDES=1. check_manual_overrides runs first in the full targets,
# so a missing or broken file stops them before the hours-long stages.
MISSING_OVERRIDES_FLAG := $(if $(ALLOW_MISSING_OVERRIDES),--allow-missing,)
check_manual_overrides:
	@$(PYTHON) -u scripts/conflation/apply_manual_overrides.py --check \
		$(MISSING_OVERRIDES_FLAG)

apply_manual_overrides:
	@mkdir -p $(LOG_DIR)
	@$(PYTHON) -u scripts/conflation/apply_manual_overrides.py \
		$(TEST_FLAG) $(MISSING_OVERRIDES_FLAG) \
		2>&1 | tee $(LOG_DIR)/apply_manual_overrides_$(LOG_TS).log

# Steps 1-3 only: stop at conflated_cd.parquet, the frame a validation round
# samples from. Run `make calibrate apply_manual_overrides` after the handoff.
conflate_to_cd: build_ghosts conflate_baseline apply_cd
	@echo
	@echo "Conflation through change detection complete."
	@echo "  Output: ~/data/openpois/conflation/<version>/conflated_cd.parquet"
	@echo "  Next, after the validation handoff: make calibrate apply_manual_overrides"

# A curve-reuse month, start to finish. reuse_calibration runs FIRST so that a drift
# breach or a bad PRIOR stops the run before the hours-long conflation. The steps are
# separate sub-makes so their order holds under -j.
conflate_reuse:
	@$(MAKE) check_manual_overrides
	@$(MAKE) reuse_calibration PRIOR=$(PRIOR) OVERWRITE=$(OVERWRITE)
	@$(MAKE) conflate_to_cd
	@$(MAKE) apply_calibration
	@$(PYTHON) -u scripts/conflation/plot_calibration.py \
		2>&1 | tee $(LOG_DIR)/plot_calibration_$(LOG_TS).log
	@$(PYTHON) -u scripts/conflation/ht_review.py \
		2>&1 | tee $(LOG_DIR)/ht_review_$(LOG_TS).log
	@$(MAKE) apply_manual_overrides
	@$(PYTHON) -u scripts/conflation/summarize.py \
		2>&1 | tee $(LOG_DIR)/summarize_$(LOG_TS).log

conflate: check_manual_overrides build_ghosts conflate_baseline apply_cd calibrate apply_manual_overrides
	@echo
	@echo "Conflation pipeline complete."
	@echo "  Canonical output: ~/data/openpois/conflation/<version>/conflated.parquet"
	@echo "  (calibrated + manual overrides applied in place)"
	@echo "  (pre-calibration: conflated_cd.parquet)"
	@echo "  (no-CD archive:   conflated_baseline.parquet)"
	@echo "  Bayesian fits: conflation/<version>/calibration_bayes/"
	@echo "  Grid curves + fit report + HT review: conflation/<version>/calibration/"
	@echo "  Logs under: $(LOG_DIR)/{build_ghosts,conflate_baseline,apply_cd,fit_calibration,export_calibration,apply_calibration,plot_calibration,ht_review,apply_manual_overrides}_$(LOG_TS).log"

# Convenience target to print all of the available targets in this file
# From https://stackoverflow.com/questions/4219255
.PHONY: list
list:
	@LC_ALL=C $(MAKE) -pRrq -f $(lastword $(MAKEFILE_LIST)) : 2>/dev/null | \
		awk -v RS= -F: '/^# File/,/^# Finished Make data base/ \
		{if ($$1 !~ "^[#.]") {print $$1}}' | \
		sort | egrep -v -e '^[^[:alnum:]]' -e '^$@$$'
