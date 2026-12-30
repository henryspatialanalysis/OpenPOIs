#   -------------------------------------------------------------
#   Copyright (c) Henry Spatial Analysis. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root.
#   -------------------------------------------------------------
"""Count big stores that a release lists twice, once from each source (issue #57)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import shapely
from scipy.spatial import cKDTree

from openpois.conflation.outlines import METRES_PER_DEGREE


def load_big_stores(path: Path | str, names, labels) -> pd.DataFrame:
    """Rows of a conflated file whose name is in ``names`` (any case) and label in
    ``labels``, with their centroid. Reads one row group at a time."""
    parquet_file = pq.ParquetFile(str(path))
    names = pa.array([n.lower() for n in names], type = pa.large_string())
    parts = []
    for group in range(parquet_file.num_row_groups):
        table = parquet_file.read_row_group(
            group, columns = ["unified_id", "source", "name", "shared_label"])
        lower = pc.utf8_lower(table["name"].cast(pa.large_string()))
        keep = pc.fill_null(pc.and_kleene(
            pc.is_in(lower, value_set = names),
            pc.is_in(table["shared_label"].cast(pa.string()),
                     value_set = pa.array(list(labels), type = pa.string())),
        ), False)
        if not pc.any(keep).as_py():
            continue
        shapes = parquet_file.read_row_group(group, columns = ["geometry"]).filter(keep)
        frame = table.filter(keep).to_pandas()
        wkb = np.array(shapes["geometry"].to_pylist(), dtype = object)
        centre = shapely.centroid(shapely.from_wkb(wkb))
        frame["x"], frame["y"] = shapely.get_x(centre), shapely.get_y(centre)
        parts.append(frame)
    if not parts:
        return pd.DataFrame(
            columns = ["unified_id", "source", "name", "shared_label", "x", "y"])
    return pd.concat(parts, ignore_index = True)


def find_duplicates(stores: pd.DataFrame, radius_m: float = 100.0) -> pd.DataFrame:
    """Pairs of an OSM-only and an Overture-only store with the same name within
    ``radius_m`` (centre to centre)."""
    stores = stores.assign(key = stores["name"].str.lower())
    osm = stores[stores["source"] == "osm"].reset_index(drop = True)
    ov = stores[stores["source"] == "overture"].reset_index(drop = True)
    columns = ["name", "osm_unified_id", "overture_unified_id", "distance_m"]
    if osm.empty or ov.empty:
        return pd.DataFrame(columns = columns)

    def plane(frame):
        # The scale varies with latitude, so search a little wider, then measure.
        return np.c_[frame["x"] * np.cos(np.deg2rad(frame["y"])), frame["y"]]

    hits = cKDTree(plane(ov)).query_ball_point(
        plane(osm), 1.5 * radius_m / METRES_PER_DEGREE)
    rows = []
    for i, near in enumerate(hits):
        for j in near:
            if osm["key"][i] != ov["key"][j]:
                continue
            dx = (osm["x"][i] - ov["x"][j]) * np.cos(np.deg2rad(osm["y"][i]))
            metres = float(np.hypot(dx, osm["y"][i] - ov["y"][j]) * METRES_PER_DEGREE)
            if metres <= radius_m:
                rows.append((osm["name"][i], osm["unified_id"][i],
                             ov["unified_id"][j], round(metres, 1)))
    return pd.DataFrame(rows, columns = columns)
