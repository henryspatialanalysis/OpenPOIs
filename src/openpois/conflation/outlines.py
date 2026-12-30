#   -------------------------------------------------------------
#   Copyright (c) Henry Spatial Analysis. All rights reserved.
#   Licensed under the MIT License. See LICENSE in project root.
#   -------------------------------------------------------------
"""
Outlines of large OSM areas, for the matcher.

The matcher works on centroids. For a large building or campus that loses two
facts about an Overture point: how far it is from the *edge*, and whether it lies
*inside*. ``OsmOutlines`` keeps the polygons of the large areas only, in local
metres, and answers both for arrays of (OSM row, point) pairs.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

METRES_PER_DEGREE = np.pi / 180.0 * 6_371_000.0
_POLYGON_TYPES = (3, 6)  # shapely type ids: Polygon, MultiPolygon


@dataclass(frozen = True)
class OsmOutlines:
    """Large polygons, addressed by their row in the OSM table.

    Attributes:
        position: Per OSM row, its index in the arrays below; -1 when the row has
            no outline (a point, or a small area).
        geoms: Polygons in metres on an equirectangular plane scaled at each
            polygon's own latitude. Over the few hundred metres measured here the
            error is far below a metre.
        coslat: The scale of each polygon's x axis.
        extent_m: Distance from the centroid to the far corner of the bounding
            box: the most a centroid distance can overstate an outline distance.
        area_m2: Area.
    """

    position: np.ndarray
    geoms: np.ndarray
    coslat: np.ndarray
    extent_m: np.ndarray
    area_m2: np.ndarray

    def __len__(self) -> int:
        return len(self.geoms)

    def _points(self, idx: np.ndarray, lonlat: np.ndarray) -> np.ndarray:
        return shapely.points(
            lonlat[:, 0] * self.coslat[idx] * METRES_PER_DEGREE,
            lonlat[:, 1] * METRES_PER_DEGREE,
        )

    def distance_m(self, idx: np.ndarray, lonlat: np.ndarray) -> np.ndarray:
        """Metres from each point to polygon ``idx``; 0 inside it."""
        return shapely.distance(self.geoms[idx], self._points(idx, lonlat))

    def row_extent_m(self, rows_with_outline: np.ndarray, cap_m: float) -> np.ndarray:
        """Per OSM row: how far to widen its search, 0 for the other rows."""
        extent = np.zeros(len(self.position))
        rows = np.flatnonzero(rows_with_outline & (self.position >= 0))
        extent[rows] = np.minimum(self.extent_m[self.position[rows]], cap_m)
        return extent


def build_osm_outlines(geoms, min_extent_m: float = 25.0) -> OsmOutlines:
    """Collect the polygons that reach at least ``min_extent_m`` from their centroid.

    ``geoms`` is one geometry per OSM row, in lon/lat degrees.
    """
    geoms = np.asarray(geoms, dtype = object)
    position = np.full(len(geoms), -1, dtype = np.int32)
    rows = np.flatnonzero(np.isin(shapely.get_type_id(geoms), _POLYGON_TYPES))
    polygons = geoms[rows]
    centroids = shapely.get_coordinates(shapely.centroid(polygons))
    # An empty polygon has no centroid; get_coordinates would drop it silently.
    if len(centroids) != len(polygons):
        filled = ~shapely.is_empty(polygons)
        rows, polygons = rows[filled], polygons[filled]
    coslat = np.cos(np.deg2rad(centroids[:, 1]))
    bounds = shapely.bounds(polygons)
    reach_x = np.maximum(
        centroids[:, 0] - bounds[:, 0], bounds[:, 2] - centroids[:, 0],
    ) * coslat
    reach_y = np.maximum(
        centroids[:, 1] - bounds[:, 1], bounds[:, 3] - centroids[:, 1],
    )
    extent = np.hypot(reach_x, reach_y) * METRES_PER_DEGREE
    keep = extent >= min_extent_m
    rows, polygons, coslat, extent = (
        rows[keep], polygons[keep], coslat[keep], extent[keep],
    )
    if len(rows):
        coords, owner = shapely.get_coordinates(polygons, return_index = True)
        coords[:, 0] *= coslat[owner]
        coords *= METRES_PER_DEGREE
        polygons = shapely.set_coordinates(polygons.copy(), coords)
        shapely.prepare(polygons)
    position[rows] = np.arange(len(rows), dtype = np.int32)
    return OsmOutlines(
        position = position, geoms = polygons, coslat = coslat, extent_m = extent,
        area_m2 = shapely.area(polygons),
    )
