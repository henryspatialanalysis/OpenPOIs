#   -------------------------------------------------------------
#   Copyright (c) Henry Spatial Analysis. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root for information.
#   -------------------------------------------------------------

"""
What a release was built from: OSM extract date, Overture release, model commit.

Each step that knows one of these writes a small JSON file beside its output:

- ``scripts/osm_snapshot/download.py``: ``download_metadata.json`` with the date of
  the OSM data, read from the header of the downloaded file.
- ``scripts/overture/download.py``: ``download_metadata.json`` with the release used.
- ``scripts/models/osm_turnover.py``: ``model_metadata.json`` with the code commit of
  the fit.

The ``resolve_*`` functions read these files for the published README and the web
tiles. When a file is missing they fall back to ``publish.version_metadata`` in
config.yaml, then to the older rules, and print a warning, because the fallbacks are
easy to leave a month out of date (issue #54).
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DOWNLOAD_METADATA_FILE = "download_metadata.json"
MODEL_METADATA_FILE = "model_metadata.json"


def git_commit(repo: Path = REPO_ROOT) -> str | None:
    """Short SHA of the current HEAD, or None when git is not available."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
            capture_output = True, text = True, check = True, timeout = 5,
        )
    except (subprocess.SubprocessError, FileNotFoundError):
        return None
    return result.stdout.strip() or None


def osm_extract_date(pbf_path: Path | str) -> str | None:
    """``YYYY-MM-DD`` of the data in a Geofabrik extract, from its header.

    This is the date in Geofabrik's dated file names (``us-261216.osm.pbf``), which
    the ``-latest`` URL we download does not show. None when the header has no date.
    """
    # pylint: disable-next=import-outside-toplevel
    import osmium

    reader = osmium.io.Reader(str(pbf_path))
    try:
        stamp = reader.header().get("osmosis_replication_timestamp")
    finally:
        reader.close()
    return stamp[:10] if stamp else None


def write_metadata(path: Path | str, **fields) -> Path:
    """Write ``fields`` plus the time of writing (UTC) as JSON."""
    path = Path(path)
    now = dt.datetime.now(dt.timezone.utc).isoformat(timespec = "seconds")
    path.write_text(json.dumps({**fields, "written_at": now}, indent = 2) + "\n")
    return path


def _recorded(config, dir_key: str, file_name: str, field: str):
    """The recorded value, or None when the file or the field is missing."""
    path = config.get_dir_path(dir_key) / file_name
    if not path.exists():
        return None
    return json.loads(path.read_text()).get(field) or None


def _resolve(config, *, what: str, dir_key: str, file_name: str, field: str,
             config_key: str, fallback) -> str:
    """Recorded value, else the config pin, else ``fallback()``, with warnings."""
    recorded = _recorded(config, dir_key, file_name, field)
    pinned = config.get("publish", "version_metadata", config_key,
                        fail_if_none = False)
    if recorded:
        if pinned and str(pinned) != str(recorded):
            print(
                f"WARNING: {what}: using {recorded!r}, recorded in {file_name}. "
                f"publish.version_metadata.{config_key} says {str(pinned)!r}; "
                "set it to null."
            )
        return str(recorded)
    value, origin = (
        (str(pinned), f"publish.version_metadata.{config_key}") if pinned
        else fallback()
    )
    print(
        f"WARNING: {what}: no {field!r} in "
        f"{config.get_dir_path(dir_key) / file_name}; using {value!r} from "
        f"{origin}. Check it before publishing."
    )
    return value


def _yyyymmdd_to_iso(value) -> str:
    """``YYYYMMDD`` to ``YYYY-MM-DD``; anything else unchanged."""
    value = str(value)
    if len(value) == 8 and value.isdigit():
        return f"{value[:4]}-{value[4:6]}-{value[6:]}"
    return value


def resolve_osm_snapshot_date(config) -> str:
    """``YYYY-MM-DD`` date of the OSM data in this release.

    Last resort: ``versions.snapshot_osm``, the download date, a day or two later.
    """
    return _resolve(
        config, what = "OSM snapshot date", dir_key = "snapshot_osm",
        file_name = DOWNLOAD_METADATA_FILE, field = "osm_snapshot_date",
        config_key = "osm_snapshot_date",
        fallback = lambda: (
            _yyyymmdd_to_iso(config.get("versions", "snapshot_osm")),
            "versions.snapshot_osm (the download date)",
        ),
    )


def resolve_overture_release(config) -> str:
    """Overture release identifier, e.g. ``2026-12-16.0``."""
    def fallback():
        pinned = config.get("download", "overture", "release_date",
                            fail_if_none = False)
        if pinned:
            return str(pinned), "download.overture.release_date"
        return (
            f"{config.get('versions', 'snapshot_overture')} (auto-detected at "
            "download time)",
            "versions.snapshot_overture",
        )

    return _resolve(
        config, what = "Overture release", dir_key = "snapshot_overture",
        file_name = DOWNLOAD_METADATA_FILE, field = "overture_release",
        config_key = "overture_release", fallback = fallback,
    )


def resolve_model_commit(config) -> str:
    """Short SHA of the code that fitted the turnover model in use.

    Last resort: the current HEAD, which is the code of this build and not of the
    fit, or ``unknown`` when git is not available.
    """
    return _resolve(
        config, what = "Turnover-model commit", dir_key = "model_output",
        file_name = MODEL_METADATA_FILE, field = "git_commit",
        config_key = "model_commit",
        fallback = lambda: (git_commit() or "unknown", "the current git HEAD"),
    )
