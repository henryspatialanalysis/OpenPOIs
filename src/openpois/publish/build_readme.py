#   -------------------------------------------------------------
#   Copyright (c) Henry Spatial Analysis. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root for information.
#   -------------------------------------------------------------

"""
Render the top-level and per-version README.md files that ship to Source Coop.

The per-version README is regenerated on every upload and summarises the OSM
snapshot date, Overture release, fitted-model version, and row counts pulled
straight from the partitioned parquet outputs.
"""
from __future__ import annotations

import datetime as dt
import hashlib
from pathlib import Path

import pyarrow.dataset as pads

from openpois.publish.run_metadata import (
    resolve_model_commit,
    resolve_osm_snapshot_date,
    resolve_overture_release,
)

TEMPLATES_DIR = Path(__file__).parent / "templates"


def build_top_readme() -> str:
    """Return the static top-level README text."""
    return (TEMPLATES_DIR / "top_readme.md").read_text()


def load_license() -> str:
    """Return the ODbL license text that ships with the published data."""
    return (TEMPLATES_DIR / "LICENSE").read_text()


def _count_rows(partitioned_dir: Path) -> int:
    """Cheap row count over a partitioned parquet tree; 0 if dir missing."""
    if not partitioned_dir.exists():
        return 0
    dataset = pads.dataset(
        str(partitioned_dir),
        format = "parquet",
        partitioning = "hive",
    )
    return dataset.count_rows()


def _format_int(n: int) -> str:
    return f"{n:,}" if n else "_(not present)_"


def _config_hash(config_path: Path) -> str:
    """Short SHA-256 of the effective config.yaml."""
    return hashlib.sha256(config_path.read_bytes()).hexdigest()[:12]


def build_version_readme(
    config,
    version_folder: str,
    config_path: Path | None = None,
) -> str:
    """Render the per-version README for an upload round.

    Pulls metadata straight from the live ``Config`` object, and row counts
    from the partitioned parquet trees resolved via ``get_file_path``.
    ``config_path`` is used only to compute the short-hash fingerprint; if
    omitted we try the default repo location.
    """
    osm_snapshot_date = resolve_osm_snapshot_date(config)
    overture_release = resolve_overture_release(config)
    model_commit = resolve_model_commit(config)
    calibration_round = config.get("versions", "calibration",
                                   fail_if_none = False) or "not calibrated"

    osm_partitioned = config.get_file_path("snapshot_osm", "partitioned")
    conflated_partitioned = config.get_file_path("conflation", "partitioned")
    osm_rows = _count_rows(osm_partitioned)
    conflated_rows = _count_rows(conflated_partitioned)

    if config_path is None:
        config_path = Path("~/repos/openpois/config.yaml").expanduser()
    config_path = Path(config_path).expanduser()
    config_hash = _config_hash(config_path) if config_path.exists() else "—"

    template = (TEMPLATES_DIR / "version_readme.md.tmpl").read_text()
    return template.format(
        version_folder = version_folder,
        osm_snapshot_date = osm_snapshot_date,
        overture_release = overture_release,
        model_commit = model_commit,
        calibration_round = calibration_round,
        conflated_row_count = _format_int(conflated_rows),
        osm_row_count = _format_int(osm_rows),
        generation_date = dt.date.today().isoformat(),
        config_hash = config_hash,
    )


if __name__ == "__main__":
    # Quick sanity check: render both documents to stdout.
    from config_versioned import Config

    cfg = Config("~/repos/openpois/config.yaml")
    version = cfg.get("versions", "source_coop")
    print("=" * 72)
    print(build_top_readme())
    print("=" * 72)
    print(build_version_readme(cfg, version))
