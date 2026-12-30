"""
Fit an empirical Bayes JAX model for OSM POI tag change rates.

Reads ``osm_observations.parquet`` (produced by ``osm_data/format_tabular.py``,
one row per (POI version, shared_label)) and fits a Poisson change-rate
model using BlackJAX NUTS. The model estimates a per-group change rate λ
(events per year). Predictions give the probability that a tag changes
within t years for t = 0.0, 0.1, ..., 10.0. Supports ``constant`` and
``random_by_type`` model specifications.

Random effects are grouped by shared taxonomy label
(``osm_turnover_model.group_key: shared_label`` — the default) so that all
POIs are compared apples-to-apples under a single unified model, instead of
one model per OSM tag key.

Config keys used (config.yaml):
    directories.osm_data                    — input data directory
    directories.model_output                — output directory for results
    osm_turnover_model.group_key            — column to group by (null =
                                              constant model; default
                                              "shared_label")
    osm_turnover_model.group_values         — subset of group values (null = all)
    osm_turnover_model.min_value_count      — minimum observations to include a group
    osm_turnover_model.default_model_type   — "constant" or "random_by_type"
                                              (overridable via --model-type)
    osm_turnover_model.var_prior            — (loc, scale) hyperprior on log_sigma
    osm_turnover_model.logit_delta_prior    — (loc, scale) prior on logit_delta_0
                                              intercept
    osm_turnover_model.logit_delta_var_prior — (loc, scale) tight hyperprior on
                                              log_tau (per-group δ scale)
    osm_turnover_model.n_warmup             — NUTS warmup steps (adaptation)
    osm_turnover_model.n_samples            — posterior draws retained
    osm_turnover_model.n_chains             — number of NUTS chains (vmapped)
    osm_turnover_model.save_full_model      — save param_draws and pickled fitter

Prerequisites:
    Run ``osm_data/format_tabular.py`` first.

Output files (in ``model_output`` directory):
    fitted_params.csv   — posterior summaries per parameter
    predictions.csv     — P(change) at t = 0.0..10.0 years per group
    diagnostics.csv     — per-parameter R-hat / bulk-ESS (multi-chain only)
    inference_data.nc   — ArviZ InferenceData (optional, if arviz installed)
    param_draws.parquet — posterior draws (if save_full_model = true)
"""

import argparse

import jax.numpy as jnp
import numpy as np
import pandas as pd
from config_versioned import Config

from openpois.io.osm_history_incremental import require_full_history
from openpois.models import dispersion, metrics
from openpois.models.model_fitter import ModelFitter
from openpois.models.osm_models import get_model_class
from openpois.models.setup import prepare_data_for_model
from openpois.publish.run_metadata import (
    MODEL_METADATA_FILE,
    git_commit,
    write_metadata,
)

from _re_metadata import build_random_effects_metadata


# Globals
config = Config("~/repos/openpois/config.yaml")

MODEL_DIR = config.get_dir_path("model_output")
OBSERVATIONS_PATH = config.get_file_path("osm_data", "osm_observations")
GROUP_KEY = config.get("osm_turnover_model", "group_key", fail_if_none = False)
GROUP_VALUES = config.get("osm_turnover_model", "group_values", fail_if_none = False)
MIN_VALUE_COUNT = config.get(
    "osm_turnover_model", "min_value_count", fail_if_none = False
)
N_WARMUP = config.get("osm_turnover_model", "n_warmup", fail_if_none = False)
N_SAMPLES = config.get("osm_turnover_model", "n_samples", fail_if_none = False)
N_CHAINS = config.get("osm_turnover_model", "n_chains", fail_if_none = False)
# Back-compat: older configs used `n_draws` for both warmup and sampling.
_LEGACY_N_DRAWS = config.get(
    "osm_turnover_model", "n_draws", fail_if_none = False
)
if N_WARMUP is None:
    N_WARMUP = _LEGACY_N_DRAWS if _LEGACY_N_DRAWS is not None else 1_000
if N_SAMPLES is None:
    N_SAMPLES = _LEGACY_N_DRAWS if _LEGACY_N_DRAWS is not None else 1_000
if N_CHAINS is None:
    N_CHAINS = 1
SAVE_FULL_MODEL = config.get("osm_turnover_model", "save_full_model")
# Standard POI subsampling: fit on a simple random sample of POIs rather than
# the full ~10M observations. A 1% sample gives essentially the same parameter
# estimates for a fraction of the NUTS cost (the likelihood is evaluated over
# far fewer rows). null / 1.0 = no sampling. The sample is taken at the POI
# level (all observation rows of a sampled POI are kept) and is deterministic
# given the seed, so every model type and rerun fits the identical POIs.
POI_SAMPLE_FRACTION = config.get(
    "osm_turnover_model", "poi_sample_fraction", fail_if_none = False
)
POI_SAMPLE_SEED = config.get(
    "osm_turnover_model", "poi_sample_seed", fail_if_none = False
)
if POI_SAMPLE_SEED is None:
    POI_SAMPLE_SEED = 0


def flatten_param_draws(
    param_draws: dict[str, jnp.ndarray],
) -> pd.DataFrame:
    """
    Flatten the pytree from ``ModelFitter.get_parameter_draws`` into a
    DataFrame with one column per scalar parameter, matching the labels
    emitted by ``get_parameter_table`` (e.g. ``log_lambda``, ``epsilon[0]``).
    """
    columns: dict[str, np.ndarray] = {}
    for name, draws in param_draws.items():
        arr = np.asarray(draws)
        n_draws = arr.shape[0]
        flat = arr.reshape(n_draws, -1)
        param_shape = arr.shape[1:]
        for i in range(flat.shape[1]):
            if len(param_shape) == 0:
                label = name
            else:
                idx = np.unravel_index(i, param_shape)
                label = f"{name}[{','.join(str(k) for k in idx)}]"
            columns[label] = flat[:, i]
    return pd.DataFrame(columns)


def sample_pois(
    df: pd.DataFrame, fraction: float, seed: int
) -> pd.DataFrame:
    """Return a simple random sample of ``fraction`` of the POIs in ``df``.

    Sampling is at the POI level — a POI is one unique OSM element
    (``osm_type`` + ``id``) — and every observation row of a sampled POI is
    kept, preserving each POI's full version history for the per-row
    likelihood. The unique POIs are sorted before sampling so the draw is
    independent of input row order and fully reproducible for a given
    ``seed``; this means the constant and random_effects fits (and any rerun)
    train on the identical POI set.
    """
    key_cols = [c for c in ("osm_type", "id") if c in df.columns]
    if not key_cols:
        raise KeyError(
            "Cannot POI-sample: observations lack 'osm_type'/'id' columns "
            f"(have {list(df.columns)})"
        )
    pois = (
        df[key_cols].drop_duplicates().sort_values(key_cols).reset_index(drop = True)
    )
    rng = np.random.default_rng(seed)
    keep = pois[rng.random(len(pois)) < fraction]
    sampled = df.merge(keep, on = key_cols, how = "inner")
    print(
        f"POI sample: {len(keep):,}/{len(pois):,} POIs "
        f"({fraction:.2%}, seed={seed}) -> "
        f"{len(sampled):,}/{len(df):,} observations"
    )
    return sampled


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "Fit a JAX turnover model over OSM observations.",
    )
    parser.add_argument(
        "--model-type",
        choices = [
            "constant", "constant_breakpoint", "random_by_type",
            "random_effects",
        ],
        default = None,
        help = (
            "Override osm_turnover_model.default_model_type for this run."
        ),
    )
    parser.add_argument(
        "--observations",
        default = None,
        help = (
            "Path to an observations parquet to fit instead of the configured "
            "osm_data.osm_observations (e.g. the testing fixture)."
        ),
    )
    parser.add_argument(
        "--model-version",
        default = None,
        help = (
            "Write outputs to this model_output version instead of "
            "versions.model_output (avoids clobbering a pinned fit)."
        ),
    )
    parser.add_argument(
        "--sample-fraction",
        type = float,
        default = None,
        help = (
            "Override osm_turnover_model.poi_sample_fraction for this run. "
            "Use 1.0 to fit on the full dataset (no POI subsampling)."
        ),
    )
    parser.add_argument(
        "--allow-incremental-history",
        action = "store_true",
        help = (
            "Fit on observations from a history rolled forward from daily "
            "diffs (ghost-grade: same-day edits collapsed, no changeset/user)."
        ),
    )
    args = parser.parse_args()
    if args.observations is None:
        require_full_history(
            config.get_dir_path("osm_data"), args.allow_incremental_history,
        )

    model_version = args.model_version
    model_dir = config.get_dir_path("model_output", custom_version = model_version)
    model_dir.mkdir(parents = True, exist_ok = True)
    config.write_self("model_output", custom_version = model_version)
    # Taken now: the working tree may move on during an hours-long fit.
    code_commit = git_commit()

    # Data preparation ------------------------------------------------------>
    observations_path = args.observations or OBSERVATIONS_PATH
    observations_df = pd.read_parquet(observations_path)
    # Standard 1% POI subsample (config: poi_sample_fraction) — a simple random
    # sample of POIs that yields essentially the same estimates far cheaper.
    sample_fraction = (
        args.sample_fraction
        if args.sample_fraction is not None
        else POI_SAMPLE_FRACTION
    )
    if sample_fraction is not None and sample_fraction < 1.0:
        observations_df = sample_pois(
            observations_df, sample_fraction, POI_SAMPLE_SEED
        )
    # t1_col defaults to "last_obs_timestamp" in prepare_data_for_model, so
    # tag_years is the inter-observation interval the per-row Bernoulli-on-
    # Poisson likelihood requires (methodology §1.2).
    obs_sub = prepare_data_for_model(
        data = observations_df,
        group_key = GROUP_KEY,
        group_values = GROUP_VALUES,
        min_value_count = MIN_VALUE_COUNT,
        t2_col = "obs_timestamp",
    )

    # Build model + fitter -------------------------------------------------->
    model_type = args.model_type or config.get(
        "osm_turnover_model", "default_model_type"
    )
    print(f"Model type: {model_type}")
    if model_type == "random_effects":
        metadata = build_random_effects_metadata(config)
    else:
        metadata = {
            "dt_col": "tag_years",
            "group": GROUP_KEY,
            "var_prior": tuple(
                config.get("osm_turnover_model", "var_prior")
            ),
        }
        logit_delta_prior = config.get(
            "osm_turnover_model", "logit_delta_prior", fail_if_none = False
        )
        if logit_delta_prior is not None:
            metadata["logit_delta_prior"] = tuple(logit_delta_prior)
        logit_delta_var_prior = config.get(
            "osm_turnover_model", "logit_delta_var_prior", fail_if_none = False
        )
        if logit_delta_var_prior is not None:
            metadata["logit_delta_var_prior"] = tuple(logit_delta_var_prior)
        # Time-varying λ (constant_breakpoint): log-normal prior on the
        # breakpoint age t_B. Ignored by the other non-RE model types.
        t_breakpoint_prior = config.get(
            "osm_turnover_model", "t_breakpoint_prior", fail_if_none = False
        )
        if t_breakpoint_prior is not None:
            metadata["t_breakpoint_prior"] = tuple(t_breakpoint_prior)
    model = get_model_class(model_type)(
        dataset = obs_sub,
        metadata = metadata,
    )

    fitter = ModelFitter(
        event_rate_fun = model.event_rate_fun,
        starting_params = model.starting_params,
        data = model.data,
        target = model.target,
        num_warmup = N_WARMUP,
        num_samples = N_SAMPLES,
        num_chains = N_CHAINS,
        param_likelihood = model.param_likelihood,
        derive_draws = model.derive_draws,
        log_likelihood_fun = model.log_likelihood_fun,
        log_1md_fun = getattr(model, "log_1md_fun", None),
        verbose = True,
    )
    fitter.fit()

    # Fitted parameter summary --------------------------------------------->
    fitted_params = (
        fitter.get_parameter_table()
        .merge(model.param_ids, on = "parameter", how = "left")
    )
    factor_lookups = getattr(model, "factor_lookups", None)
    long_lookup = None
    if factor_lookups:
        # Multi-factor (random_effects): attach level names by (factor, level_id).
        long_lookup = pd.concat(
            [
                lut.assign(factor = fac)
                for fac, lut in factor_lookups.items()
            ],
            ignore_index = True,
        )
        fitted_params = fitted_params.merge(
            long_lookup.loc[:, ["factor", "level_id", "level_name"]],
            on = ["factor", "level_id"], how = "left",
        )
    elif model.group_lookup is not None:
        fitted_params = fitted_params.merge(
            model.group_lookup, on = "group_id", how = "left"
        )

    # Predictions ----------------------------------------------------------->
    # Emit both regimes (methodology §4.2 Step G): the conditional formula
    # populates p_mean/p_lower/p_upper (δ-independent, right for rating
    # already-observed POIs); the fresh formula populates p_fresh_* (uses δ,
    # right for rating a hypothetical freshly tagged POI).
    predict_times = jnp.arange(101) / 10.0
    predict_data = model.build_predict_data(predict_times)
    conditional = fitter.predict(data = predict_data, mode = "conditional")
    fresh = (
        fitter.predict(data = predict_data, mode = "fresh")
        .rename(columns = {
            "p_mean": "p_fresh_mean",
            "p_lower": "p_fresh_lower",
            "p_upper": "p_fresh_upper",
        })
    )
    predictions = (
        pd.concat([conditional, fresh], axis = 1)
        .assign(t1 = 0.0, units = "years")
    )
    predictions["t2"] = np.asarray(predict_data["dt"])
    cell_lookup = getattr(model, "cell_lookup", None)
    if cell_lookup is not None:
        # Multi-factor (random_effects): one curve per observed cell; label it
        # with the cell's amenity / MSA / urban_rural.
        n_periods = len(predict_times)
        predictions["cell_id"] = np.repeat(
            np.arange(model._n_cells), n_periods
        )
        predictions = (
            predictions.merge(cell_lookup, on = "cell_id", how = "left")
            .sort_values(["cell_id", "t2"], ascending = True)
        )
    elif model.group_lookup is not None:
        predictions["group"] = np.asarray(predict_data["group"])
        predictions = (
            predictions
            .merge(
                model.group_lookup.rename(columns = {"group_id": "group"}),
                on = "group",
                how = "left",
            )
            .sort_values(["group_name", "t2"], ascending = True)
        )

    # Save ----------------------------------------------------------------->
    config.write(
        fitted_params, "model_output", "fitted_params",
        custom_version = model_version,
    )
    config.write(
        predictions, "model_output", "predictions",
        custom_version = model_version,
    )
    if long_lookup is not None:
        # Long-form factor lookup (incl. the interaction's amenity/msa_code
        # components) so the apply step can reconstruct arbitrary cells.
        config.write(
            long_lookup, "model_output", "factor_lookups",
            custom_version = model_version,
        )
    if fitter.diagnostics is not None:
        config.write(
            fitter.diagnostics, "model_output", "diagnostics",
            custom_version = model_version,
        )
    try:
        idata = fitter.to_inference_data()
        idata.to_netcdf(
            str(config.get_file_path(
                "model_output", "inference_data", custom_version = model_version
            ))
        )
    except ImportError:
        print("arviz not installed — skipping inference_data.nc")
    if SAVE_FULL_MODEL:
        # Written directly as Parquet (config_versioned.autowrite has no parquet
        # backend): ~5-10x smaller and faster to reload than CSV for the wide
        # draws table. reconstruct.load_random_effects_draws reads it back.
        param_draws_path = config.get_file_path(
            "model_output", "param_draws", custom_version = model_version
        )
        flatten_param_draws(fitter.get_parameter_draws()).to_parquet(
            param_draws_path, index = False
        )

    # Read by the publishing step, which names the fit's code in the README.
    write_metadata(
        model_dir / MODEL_METADATA_FILE,
        git_commit = code_commit, model_type = model_type,
        poi_sample_fraction = sample_fraction,
    )

    # Predictive-fit metrics (models exposing a pointwise log-likelihood) ----->
    # Keep the per-block (draws x chunk) matrices small enough for a modest box:
    # at national scale (~2k draws, millions of rows) the default 200k chunk can
    # need tens of GB.
    metrics_chunk = 50_000
    if hasattr(model, "build_row_data"):
        summary = metrics.in_sample_metrics(model, fitter, chunk = metrics_chunk)
        print("\nIn-sample metrics:")
        for k, v in summary.items():
            print(f"  {k}: {v}")
        config.write(
            pd.DataFrame([summary]), "model_output", "metrics_summary",
            custom_version = model_version,
        )
        by = [
            c for c in ("shared_label", "msa_code", "urban_rural")
            if c in model.raw_data.columns
        ]
        if by:
            config.write(
                metrics.subgroup_metrics(
                    model, fitter, by = tuple(by), chunk = metrics_chunk
                ),
                "model_output",
                "metrics_subgroup",
                custom_version = model_version,
            )

    # Overdispersion diagnostics ------------------------------------------->
    # Answers the conference question "are the data overdispersed?" — see
    # openpois.models.dispersion. Memory-bounded by streaming one posterior draw
    # at a time, so it is safe at national scale; n_ppc_draws caps the run.
    disp_cols = ("shared_label", "msa_code", "urban_rural", "id")
    if all(c in model.raw_data.columns for c in disp_cols):
        report = dispersion.dispersion_report(model, fitter)
        print("\nOverdispersion diagnostics (φ̂ ≈ 1 ⇒ well specified):")
        for _, r in report["summary"].iterrows():
            print(
                f"  {r['statistic']:>14}: phi_hat={r['phi_hat']:.3f} "
                f"ppp={r['ppp']:.3f} (n_groups≈{r['n_groups']})"
            )
        config.write(
            report["summary"], "model_output", "dispersion_summary",
            custom_version = model_version,
        )
        config.write(
            report["subgroup"], "model_output", "dispersion_subgroup",
            custom_version = model_version,
        )
        config.write(
            report["calibration"], "model_output", "dispersion_calibration",
            custom_version = model_version,
        )
