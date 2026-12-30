API Reference
=============

conflation
----------

openpois.conflation.match
~~~~~~~~~~~~~~~~~~~~~~~~~

Spatial candidate matching and composite scoring for POI conflation. Provides
a BallTree-based radius search to find nearby OSM–Overture candidate pairs
within category-specific thresholds, a multi-component scorer (distance, name
similarity, taxonomy agreement, shared identifiers), and a greedy one-to-one
assignment step that filters below a minimum composite score.

.. automodule:: openpois.conflation.match
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.merge
~~~~~~~~~~~~~~~~~~~~~~~~~

Merge matched and unmatched POIs into a unified conflated GeoDataFrame.
Produces a superset containing matched OSM–Overture pairs with blended
confidence scores, unmatched OSM POIs at their original confidence, and
unmatched Overture POIs at downweighted confidence. Uses a disk-backed
split-then-concat pattern to avoid peak memory issues at CONUS scale. The
confidence values it emits are *uncalibrated*; the published probabilities come
from ``openpois.conflation.calibration``, applied as the final pipeline stage.

.. automodule:: openpois.conflation.merge
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.calibration_fit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The calibration estimator of the releases 2026-07-30 and 2026-09-02, kept for
comparison; ``openpois.conflation.calibration_bayes`` replaced it in October 2026. It
fits one curve per segment from an external validation sample, with a model-assisted
difference estimator on the validation's two-phase design: a working model for
P(exists | verdict class, score) predicts every phase-1 row, and the design-weighted
residuals of the human-labeled subsample correct it. The matched segment's two scores
are combined by a monotone interaction index.

.. automodule:: openpois.conflation.calibration_fit
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.calibration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Apply fitted calibration curves to a conflated dataset, turning each POI's raw
source score into a calibrated probability that the place exists and is open.
Runs after change detection, streams the parquet a row-group at a time, and
records the edge rules (change-detection-demoted rows, imputed Overture
confidence, unnamed POIs) in a ``calibration_flag`` column.

.. automodule:: openpois.conflation.calibration
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.calibration_bayes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The calibration estimator used for published data since October 2026. Each segment
gets a monotone, range-bounded quadratic B-spline of its score(s); the matched segment's
surface is doubly monotone without constraining the sign of the interaction. The curves
are fit in JAX with BlackJAX NUTS. Human-labeled rows count as labelled, and the LLM
verdicts of the other rows count as fractional labels whose accuracy, P(exists |
segment, verdict), comes from the design-weighted human labels and is passed in as
data.

.. automodule:: openpois.conflation.calibration_bayes
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.calibration_ht
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.calibration_ht
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.taxonomy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Taxonomy crosswalk between OSM tags and the Overture Maps category hierarchy.
Loads four CSV reference files (OSM crosswalk, Overture crosswalk, match radii,
and top-level key-to-L0 mappings) and provides functions to assign each POI a
``shared_label`` string, a per-category spatial match radius, and an L0 bitmask
used for type-agreement scoring.

.. automodule:: openpois.conflation.taxonomy
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.outlines
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.outlines
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.chunking
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.chunking
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.spill
~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.spill
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.dedup_overture
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.dedup_overture
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.dedup_osm_brand
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.dedup_osm_brand
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.stable_ids
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.stable_ids
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.ghost_osm
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.ghost_osm
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.change_detection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.change_detection
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.manual_overrides
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.manual_overrides
   :members:
   :undoc-members:
   :show-inheritance:

openpois.conflation.big_box
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.conflation.big_box
   :members:
   :undoc-members:
   :show-inheritance:


----

io
--

openpois.io.osm_history_pbf
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Download Geofabrik full-history PBFs (US + inhabited territories: Puerto
Rico, US Virgin Islands, plus Guam / NMI / American Samoa via the
``american-oceania`` extract), filter to POI tags with ``osmium tags-filter``,
time-window with ``osmium time-filter``, and parse with pyosmium into
per-version and per-change Parquet tables suitable for the change-rate
model. Uses an OAuth cookie jar against Geofabrik's internal server.
Per-extract failure tolerance: missing-on-server (HTTP 404) territory PBFs
are skipped with a warning rather than aborting the run.

.. automodule:: openpois.io.osm_history_pbf
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.osm_snapshot
~~~~~~~~~~~~~~~~~~~~~~~~

Download a current US-wide OSM POI snapshot from a Geofabrik PBF extract.
Streams the PBF (~11 GB), runs ``osmium tags-filter`` to reduce it to
matching tag keys, then parses nodes and way centroids with pyosmium into
a GeoParquet file. The osmium binary is looked up on PATH first, then next to the
running Python interpreter.

.. automodule:: openpois.io.osm_snapshot
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.overture
~~~~~~~~~~~~~~~~~~~~

Download a current US-wide Overture Maps Places snapshot. Uses DuckDB's
``httpfs`` and ``spatial`` extensions to query Overture GeoParquet files
directly from public S3, filtering by bounding box and L0 taxonomy category.
No authentication is required. Auto-detects the latest Overture release date
from S3 if a specific date is not pinned.

.. automodule:: openpois.io.overture
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.geohash_partition
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Utilities for partitioning POI datasets for downstream query workloads. Two
layouts are supported: geohash-based, for web-map viewport queries, and
label-based (by destination type), for nationwide type-filtered queries. Both
sort rows within each partition by geohash so spatial filters prune via Parquet
row-group statistics, and both emit a GeoParquet 1.1 covering ``bbox`` column.

Label partitioning has an in-memory entry point and a streaming one that reads a
single partition at a time; the streaming variant is required at national scale,
where loading the whole dataset as one GeoDataFrame exhausts memory. The two
produce identical output.

.. automodule:: openpois.io.geohash_partition
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.source_coop
~~~~~~~~~~~~~~~~~~~~~~~

Upload a locally partitioned dataset to Source Cooperative and mirror it to
``latest/``. Walks the Hive partition directory, uploads each Parquet file under
a versioned prefix, server-side copies the version into ``latest/``, and reports
the public URL on completion.

Writes go through Source Cooperative's data proxy, where the S3 bucket is the
**account** and the repository is the first key segment. Both a custom
``endpoint_url`` and that addressing are required: talking to AWS S3 directly, or
using the older flat bucket name, fails authentication. Anonymous public reads are
unaffected and still resolve against the legacy flat bucket.

.. automodule:: openpois.io.source_coop
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.credentials
~~~~~~~~~~~~~~~~~~~~~~~

Load Source Cooperative's short-lived S3 credentials. Prefers the
``source-coop`` CLI, which mints them from a cached browser login and is
self-refreshing while that login is valid; falls back to a static JSON block at
the repo root (``publish.credentials_file``). Tokens last about an hour.

.. automodule:: openpois.io.credentials
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.osm_history_incremental
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.io.osm_history_incremental
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.boundary
~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.io.boundary
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.census_areas
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.io.census_areas
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.indicators
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.io.indicators
   :members:
   :undoc-members:
   :show-inheritance:

openpois.io.pmtiles
~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.io.pmtiles
   :members:
   :undoc-members:
   :show-inheritance:


----

models
------

openpois.models.jax_core
~~~~~~~~~~~~~~~~~~~~~~~~

JAX/BlackJAX helpers: a PRNG factory, a jitted Markov-chain scan, a NUTS
sampler with window adaptation, and a vmap-based predictive-draw utility.

.. automodule:: openpois.models.jax_core
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.model_fitter
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

BlackJAX NUTS fitter for POI change-rate models. Takes an ``event_rate_fun``
plus starting parameters as a pytree, runs window-adapted NUTS to draw from
the posterior, and produces posterior summaries and predictive distributions
of change probability versus time.

.. automodule:: openpois.models.model_fitter
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.osm_models
~~~~~~~~~~~~~~~~~~~~~~~~~~

JAX model classes for OSM turnover. ``ConstantModel`` and
``RandomByTypeModel`` package their own data, priors, and event-rate
functions to hand to ``ModelFitter``. Selectable via ``get_model_class``.

.. automodule:: openpois.models.osm_models
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.setup
~~~~~~~~~~~~~~~~~~~~~

Data-preparation helpers. ``prepare_data_for_model`` filters and groups
observation records and computes the ``tag_years`` elapsed column used as
the per-observation interval length in fitting.

.. automodule:: openpois.models.setup
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.apply
~~~~~~~~~~~~~~~~~~~~~

Apply saved change-rate model predictions to a POI snapshot. Loads
``predictions.csv`` from a versioned model output directory and builds
fast numpy lookup arrays (indexed by group and time step) for both constant
and random-effects model variants.

.. automodule:: openpois.models.apply
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.reconstruct
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.models.reconstruct
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.models.diagnostics
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.dispersion
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.models.dispersion
   :members:
   :undoc-members:
   :show-inheritance:

openpois.models.metrics
~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.models.metrics
   :members:
   :undoc-members:
   :show-inheritance:


----

osm
---

openpois.osm.format_observations
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Convert raw OSM version histories into modelling-ready observation records.
Joins version and change tables to produce one row per element version,
with timestamps for the previous and current tag values and a flag indicating
whether the configured tag changed at this version.

.. automodule:: openpois.osm.format_observations
   :members:
   :undoc-members:
   :show-inheritance:

openpois.osm.change_plots
~~~~~~~~~~~~~~~~~~~~~~~~~

Kaplan-Meier-style tag stability plots using plotnine. Computes the
proportion of tag assignments that remain unchanged over time from
observation records, and renders single-panel and faceted multi-panel
figures saved as PNG files.

.. automodule:: openpois.osm.change_plots
   :members:
   :undoc-members:
   :show-inheritance:

openpois.osm.lifecycle
~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.osm.lifecycle
   :members:
   :undoc-members:
   :show-inheritance:

openpois.osm.residential
~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.osm.residential
   :members:
   :undoc-members:
   :show-inheritance:


----

publish
-------

openpois.publish.build_readme
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.publish.build_readme
   :members:
   :undoc-members:
   :show-inheritance:

openpois.publish.run_metadata
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. automodule:: openpois.publish.run_metadata
   :members:
   :undoc-members:
   :show-inheritance:
