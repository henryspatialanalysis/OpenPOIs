"""Tests for openpois.publish.run_metadata: what a release was built from."""
from __future__ import annotations

import json

import pytest

from openpois.publish import run_metadata as rm

RESOLVERS = {
    "osm_snapshot_date": (
        rm.resolve_osm_snapshot_date, "snapshot_osm", rm.DOWNLOAD_METADATA_FILE,
        "osm_snapshot_date", "2026-12-16",
    ),
    "overture_release": (
        rm.resolve_overture_release, "snapshot_overture", rm.DOWNLOAD_METADATA_FILE,
        "overture_release", "2026-12-16.0",
    ),
    "model_commit": (
        rm.resolve_model_commit, "model_output", rm.MODEL_METADATA_FILE,
        "git_commit", "211a9ae",
    ),
}


class FakeConfig:
    """The two Config methods the module uses, over plain dicts."""

    def __init__(self, root, **pins):
        self.root = root
        self.values = {
            ("versions", "snapshot_osm"): "20261217",
            ("versions", "snapshot_overture"): "20261216",
            **{("publish", "version_metadata", k): v for k, v in pins.items()},
        }

    def get(self, *keys, fail_if_none = True):
        value = self.values.get(keys)
        if value is None and fail_if_none:
            raise ValueError(keys)
        return value

    def get_dir_path(self, key):
        path = self.root / key
        path.mkdir(exist_ok = True)
        return path


@pytest.mark.parametrize("key", RESOLVERS)
def test_recorded_value_needs_no_pin_and_gives_no_warning(tmp_path, capsys, key):
    resolve, dir_key, file_name, field, value = RESOLVERS[key]
    config = FakeConfig(tmp_path)
    rm.write_metadata(config.get_dir_path(dir_key) / file_name, **{field: value})
    assert resolve(config) == value
    assert "WARNING" not in capsys.readouterr().out


@pytest.mark.parametrize("key", RESOLVERS)
def test_recorded_value_beats_a_stale_pin(tmp_path, capsys, key):
    resolve, dir_key, file_name, field, value = RESOLVERS[key]
    config = FakeConfig(tmp_path, **{key: "stale"})
    rm.write_metadata(config.get_dir_path(dir_key) / file_name, **{field: value})
    assert resolve(config) == value
    assert "stale" in capsys.readouterr().out


@pytest.mark.parametrize("key", RESOLVERS)
def test_missing_file_uses_the_pin_and_warns(tmp_path, capsys, key):
    resolve = RESOLVERS[key][0]
    assert resolve(FakeConfig(tmp_path, **{key: "pinned"})) == "pinned"
    assert "WARNING" in capsys.readouterr().out


def test_last_resorts_warn(tmp_path, capsys):
    config = FakeConfig(tmp_path)
    assert rm.resolve_osm_snapshot_date(config) == "2026-12-17"
    assert rm.resolve_overture_release(config).startswith("20261216 (auto")
    assert rm.resolve_model_commit(config) == (rm.git_commit() or "unknown")
    assert capsys.readouterr().out.count("WARNING") == 3


def test_a_null_field_counts_as_missing(tmp_path, capsys):
    """An extract without a date in its header records null."""
    config = FakeConfig(tmp_path)
    path = config.get_dir_path("snapshot_osm") / rm.DOWNLOAD_METADATA_FILE
    rm.write_metadata(path, osm_snapshot_date = None)
    assert "written_at" in json.loads(path.read_text())
    assert rm.resolve_osm_snapshot_date(config) == "2026-12-17"
    assert "WARNING" in capsys.readouterr().out


def test_extract_date_comes_from_the_file_header(tmp_path):
    import osmium

    for name, stamp, expected in (
        ("dated", "2026-12-16T21:21:05Z", "2026-12-16"), ("undated", None, None),
    ):
        header = osmium.io.Header()
        if stamp:
            header.set("osmosis_replication_timestamp", stamp)
        path = tmp_path / f"{name}.osm.pbf"
        writer = osmium.SimpleWriter(str(path), header = header)
        writer.add_node(osmium.osm.mutable.Node(id = 1, location = (0.0, 0.0)))
        writer.close()
        assert rm.osm_extract_date(path) == expected
