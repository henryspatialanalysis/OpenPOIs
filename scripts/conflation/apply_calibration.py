#!/usr/bin/env python
"""
Apply fitted existence-confidence calibration curves to a conflated dataset.

Reads a change-detected conflated parquet plus the per-segment curves, and
writes a conflated parquet whose ``conf_mean`` / ``conf_lower`` /
``conf_upper`` are calibrated probabilities that the POI exists and is open.
The pre-calibration value is archived in ``conf_mean_uncalibrated`` and each
edge rule is recorded in ``calibration_flag``.

From October 2026 the curves are the Bayesian fixed-rate mixture grids written
by ``scripts/conflation/export_bayes_curves.py`` (``lookup: grid`` in the
metadata). v4 step and surface curves from the retired
``fit_calibration.py`` still apply, so older curve directories can be
replayed.

Runs AFTER change detection: the CD penalty multiplies ``conf_mean`` by a
per-label delta, and calibrating first would leave a calibrated probability
scaled by ~0.14. Shadow-matched (CD-demoted) rows keep their penalized value.

Config keys used:
  - versions.conflation, versions.calibration
  - directories.conflation.files.conflated

Prerequisites:
  - make apply_cd (or apply_change_detection.py) has produced the input
  - scripts/conflation/export_bayes_curves.py has written the segment curves
    (make fit_calibration export_calibration)

Output file(s):
  - the suffixed conflated parquet (default: canonical conflated.parquet)

Usage:
    python scripts/conflation/apply_calibration.py \
        --input-suffix=cd --output-suffix="" [--test]
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from config_versioned import Config

from openpois.conflation import calibration


def _suffixed_path(
    base_path: Path, suffix: str | None, test: bool = False,
) -> Path:
    """Insert ``_<suffix>``, then ``_test`` for a test run, before the extension.

    The same order as ``conflate.py --test`` (``conflated_baseline_test.parquet``),
    so every stage of a ``make conflate TEST=1`` run reads what the one before wrote.
    """
    parts = [p for p in (suffix, "test" if test else "") if p]
    if not parts:
        return base_path
    return base_path.with_name(
        f"{base_path.stem}_{'_'.join(parts)}{base_path.suffix}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__)
    parser.add_argument(
        "--input-suffix", default = "cd",
        help = ("Suffix of the input parquet (default: 'cd' -> "
                "conflated_cd.parquet, the change-detection output)."),
    )
    parser.add_argument(
        "--output-suffix", default = "",
        help = ("Suffix of the output parquet (default: none -> the canonical "
                "conflated.parquet that downstream steps read)."),
    )
    parser.add_argument(
        "--curves-dir", default = None,
        help = ("Directory holding {segment}_curve.parquet (default: the "
                "conflation version's calibration/ subdirectory)."),
    )
    parser.add_argument(
        "--test", action = "store_true",
        help = "Read/write the *_test.parquet variants.",
    )
    args = parser.parse_args()
    started = time.time()

    config = Config("~/repos/openpois/config.yaml")
    conflated_base = config.get_file_path("conflation", "conflated")
    input_path = _suffixed_path(conflated_base, args.input_suffix, args.test)
    output_path = _suffixed_path(conflated_base, args.output_suffix, args.test)
    if not input_path.exists():
        raise SystemExit(f"Input parquet not found: {input_path}")
    if output_path == input_path:
        raise SystemExit(
            "Input and output resolve to the same path; pass distinct suffixes"
        )

    curves_dir = Path(
        args.curves_dir
        or (config.get_dir_path("conflation") / "calibration")
    )
    curves = calibration.read_curves(curves_dir)
    metadata = calibration.read_curve_metadata(curves_dir)
    pool_params = calibration.pool_params_from_metadata(metadata)
    index_modes = calibration.index_modes_from_metadata(metadata)
    score_decimals = calibration.score_decimals_from_metadata(metadata)

    print(f"Calibration curves: {curves_dir}")
    for segment, lookup in sorted(curves.items()):
        meta = metadata.get(segment, {})
        if calibration.is_grid_lookup(lookup):
            shape = (
                f"{lookup['osm_score'].nunique()} x "
                f"{lookup['overture_score'].nunique()} nodes (bilinear)"
                if calibration.is_grid_surface(lookup)
                else f"{len(lookup)} nodes (linear)"
            )
            print(f"  {segment}: grid, {shape}, "
                  f"method = {meta.get('method', 'unknown')}, "
                  f"tag = {meta.get('tag', 'unknown')}")
            continue
        print(f"  {segment}: {len(lookup)} bins, "
              f"index = {meta.get('score_definition', 'unknown')}")
    for segment, pool in sorted((pool_params or {}).items()):
        if pool and pool.get("form", "pool") == "pool":
            print(f"    {segment} pool: intercept {pool['intercept']:.4f}, "
                  f"osm {pool['coef_osm']:.4f}, "
                  f"overture {pool['coef_overture']:.4f} "
                  f"({pool['method']})")
        elif pool:
            print(f"    {segment} index: {pool['form']} ({pool['method']})")
    print(f"Input:  {input_path}")
    print(f"Output: {output_path}")

    calibration.apply_calibration(
        input_path, output_path, curves, pool_params = pool_params,
        index_modes = index_modes, score_decimals = score_decimals,
    )
    print(f"Done in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
