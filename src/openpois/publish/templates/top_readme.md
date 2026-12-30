# OpenPOIs

A unified, open dataset for points of interest across the United States. Built from [OpenStreetMap](https://www.openstreetmap.org) and
[Overture Maps](https://overturemaps.org), with per-POI confidence scores
calibrated against a verified validation sample so they read as probabilities
that a place exists and is currently open.

- 🌐 **Interactive map:** <https://openpois.org/>
- 💻 **Source code:** <https://github.com/henryspatialanalysis/openpois>
- 📘 **Data license:** [Open Database License v.1.0](./LICENSE). For more details, see the [Open Data Commons](https://opendatacommons.org/licenses/odbl/1-0/).

## Repository layout

Each refresh writes a new versioned folder. Inside every version:

```
<YYYY-MM-DD-vN>/
├── README.md                     # version metadata (OSM date, Overture release, model)
├── osm-parquet/                  # OSM-only snapshot, hive-partitioned by primary_tag
├── osm-pmtiles/osm.pmtiles       # OSM snapshot as a single PMTiles archive
├── conflated-parquet/            # OSM × Overture conflated snapshot, hive-partitioned by shared_label
├── conflated-pmtiles/conflated.pmtiles
├── overture-pmtiles/             # Overture input snapshot as PMTiles + filter-category counts
└── ids/                          # stable-id registry and change log (see "Stable IDs")
```

`latest/` is a server-side mirror of the most recently published version —
use it for live demos and tutorials, and pin a dated folder
(e.g. `2026-10-22-v1/`) when you need a stable, reproducible reference.

Browse all versions at
<https://source.coop/henryspatialanalysis/openpois>.

## What's in the conflated dataset

One row per real-world POI after matching OpenStreetMap features against
Overture Maps places. Key columns:

| Column | Description |
|---|---|
| `unified_id` | Opaque ID for the place, stable across releases (see Stable IDs) |
| `source` | `matched` (in both sources), `osm`, or `overture` |
| `osm_type`, `osm_id` | Source OSM element (`node` / `way` / `relation` + int64 id), when matched to OSM |
| `overture_id` | Source Overture (GERS) ID, when matched to Overture |
| `name`, `brand` | Preferred display names |
| `shared_label` | Harmonised category across the two source taxonomies |
| `conf_mean` | **Calibrated probability that the POI exists and is currently open to the public** (see Confidence, below) |
| `conf_lower`, `conf_upper` | 95% posterior interval for the calibrated confidence (too narrow for matched POIs; see Confidence) |
| `conf_mean_uncalibrated` | The pre-calibration model value, retained for comparison |
| `calibration_flag` | Null for the ordinary case; otherwise why this row was handled specially (see Confidence) |
| `match_score`, `match_distance_m` | Diagnostics for the OSM × Overture link |
| `osm_conf_mean`, `overture_confidence` | The two raw per-source inputs to the calibration |
| `access` | OSM `access` tag, when the row has an OSM element |
| `airside` | OSM `airside` tag: `yes` marks a place past airport security, which travellers outside the airport cannot reach |
| `absorbed_osm_keys` | OSM elements merged into this row because they mapped the same branded place twice (for example a drugstore building and the pharmacy counter inside it), as `node/123` / `way/456`; null when none |
| `bbox` | GeoParquet 1.1 covering struct, for spatial row-group pruning |
| `geohash` | Within-partition sort key (precision 6) |
| `geometry` | WKB point (EPSG:4326) |

The `osm-parquet/` files contain the same OSM rows before conflation. This data retains the original OSM tags. Its confidence columns are a different measure from the ones above:

| Column in `osm-parquet/` | Meaning |
|---|---|
| `turnover_conf_mean` | Turnover-model probability that the OSM tags are still current, given the edit history. **Not calibrated**; do not compare it with `conf_mean` in `conflated-parquet/` |
| `turnover_conf_lower`, `turnover_conf_upper` | 95% interval for `turnover_conf_mean` |
| `conf_mean`, `conf_lower`, `conf_upper` | **Deprecated.** The same values under their old names. They will be removed in the next release; please move to the `turnover_*` names |

## Stable IDs

`unified_id` (`opoi_` + 16 characters) names a place, not a pairing. It stays
the same from release to release as long as either of the place's source records
persists: an Overture-only place keeps its id when OSM adds it, and a matched
place keeps its id when either partner is replaced. Do not parse it; to join
back to the sources, use `osm_type` + `osm_id` and `overture_id`.

Each release carries, under `ids/`:

| File | Contents |
|---|---|
| `id_registry.parquet` | Every source key seen so far (`osm:n123`, `osm:w123`, `osm:r123`, `ovt:<GERS id>`) and the `unified_id` it last belonged to |
| `id_changes.parquet` | `old_id`, `new_id`, `change`: ids `minted` for new places, `merged_into` another id when two places became one, `split_from` an id when one place became two, `retired` when a place disappeared, `revived` when it returned, `renamed_guard` when an OSM element was retagged as a different business, and `element_merged` when an OSM point was replaced by its building and the place kept its id |
| `id_migration_v0_v1.parquet` | v1 releases only: the old `-v0` id of every row and its new id |

When two places merge, the OSM side's id survives. An id that vanishes for a
release comes back if its source record returns.

Find the stable id of a source record (`osm_type` + `osm_id` works the same way):

```sql
SELECT unified_id, last_release
FROM 's3://us-west-2.opendata.source.coop/henryspatialanalysis/openpois/latest/ids/id_registry.parquet'
WHERE source_key = 'ovt:<overture_id>';   -- or 'osm:n<osm_id>' for a node
```

Every release up to 2026-10-22 was re-issued as a `-v1` folder with these ids,
replayed forward from the first release, so ids can be followed across the
whole history. The `-v0` folders keep their original, unstable ids.

## Confidence

`conf_mean` on the conflated dataset is a **calibrated probability that the place
exists and is open to the public**, not a raw model score. It is produced by
mapping each POI's source score(s) through a curve estimated from an independent
validation sample of POIs whose real-world status was established by research
and human review. A separate Bayesian model is fitted for each detection pattern,
because those populations behave very differently: a monotone surface over both
scores for POIs in both sources, and a monotone curve over the one available
score for OpenStreetMap-only and Overture-only POIs. `conf_mean` is the
posterior mean and `conf_lower` / `conf_upper` the 95% posterior interval. Since
the October 2026 release; earlier releases used binned curves.

Three consequences worth knowing before you filter on it:

- **It is not comparable to previous releases before 2026-07-30.** Earlier
  versions published an uncalibrated blend, and Overture-only rows carried a
  flat downweight. `conf_mean_uncalibrated` holds the old-style value if you
  need to reproduce prior behaviour.
- **The achievable range is narrower than 0–1**, because the calibration
  reports the existence rate observed in the validation sample at each score
  rather than the source's nominal score.
- **The interval for POIs in both sources is too narrow.** In simulation it
  covers the true value about 75% of the time rather than 95%; the 1-D intervals
  are close to nominal. A fix is planned.
- **`osm-parquet/` holds a different measure.** Its `turnover_conf_mean` is the
  OpenStreetMap turnover-model posterior: the probability the feature is still
  current given its edit history. It is *not* calibrated against verified ground
  truth, so do not compare it with `conf_mean` here. In this release it is
  also published under the old name, `conf_mean`.

`calibration_flag` records the exceptions:

| Flag | Meaning |
|---|---|
| *(null)* | Ordinary case: confidence read from the segment's calibration curve |
| `shadow_cd` | Overture row demoted by OpenStreetMap-history change detection; keeps that value, no interval |
| `unnamed_extrapolated` | Unnamed feature, outside the validation sample; calibrated by extrapolation |
| `manual_exclude` | Hand-reviewed as not existing; confidence forced to 0 |
| `manual_include` | Hand-reviewed as existing; confidence forced to 1 |

## Quickstart

Read directly from Source Cooperative's S3 mirror (no authentication):

- **pyarrow / GeoPandas** use `pyarrow.fs.S3FileSystem(anonymous=True)` and a
  bucket-qualified path (no scheme prefix).
- **DuckDB** uses an `s3://` URL plus an anonymous `SECRET` so its glob
  expansion works over the bucket listing.

Every example uses `VERSION = "latest"`; swap in a dated folder (e.g.
`"2026-10-22-v1"`) when you need a reproducible pin.

### Python: pyarrow

```python
import pyarrow.dataset as ds
import pyarrow.fs as pafs

BASE = "us-west-2.opendata.source.coop/henryspatialanalysis/openpois"
VERSION = "latest"   # or pin a specific dated folder, e.g. "2026-10-22-v1"

fs = pafs.S3FileSystem(anonymous = True, region = "us-west-2")
pois = ds.dataset(
    f"{BASE}/{VERSION}/conflated-parquet/",
    filesystem = fs,
    format = "parquet",
    partitioning = "hive",
)
print(pois.schema)
print(f"{pois.count_rows():,} POIs")
```

### Python: DuckDB

```python
import duckdb

BASE = "s3://us-west-2.opendata.source.coop/henryspatialanalysis/openpois"
VERSION = "latest"   # or pin a specific dated folder, e.g. "2026-10-22-v1"

con = duckdb.connect()
con.execute("INSTALL httpfs; LOAD httpfs;")
con.execute("""
    CREATE OR REPLACE SECRET srccoop (
        TYPE s3, PROVIDER config,
        REGION 'us-west-2', URL_STYLE 'path',
        KEY_ID '', SECRET ''
    );
""")
df = con.execute(f"""
    SELECT shared_label, COUNT(*) AS n
    FROM read_parquet('{BASE}/{VERSION}/conflated-parquet/**/*.parquet',
                      hive_partitioning = true)
    GROUP BY shared_label
    ORDER BY n DESC
    LIMIT 20
""").df()
print(df)
```

### Python: GeoPandas

```python
import geopandas as gpd
import pyarrow.fs as pafs

BASE = "us-west-2.opendata.source.coop/henryspatialanalysis/openpois"
VERSION = "latest"   # or pin a specific dated folder, e.g. "2026-10-22-v1"

fs = pafs.S3FileSystem(anonymous = True, region = "us-west-2")
# conflated-parquet is hive-partitioned by shared_label.
gdf = gpd.read_parquet(
    f"{BASE}/{VERSION}/conflated-parquet/shared_label=Cafe/part-0.parquet",
    filesystem = fs,
)
print(gdf.head())
```

### Browser / vector-tile map

The `*-pmtiles/*.pmtiles` archives can be loaded directly by any PMTiles
client (MapLibre + `pmtiles://`, OpenLayers + `ol-pmtiles`, etc.). See
`site/` in the GitHub repo for a working example.

The snippet below is a self-contained HTML page that renders the conflated
PMTiles over MapLibre, coloured by the model's `conf_mean`. Save it as
`openpois.html` and open it in a browser — no build step, no server needed.
PMTiles are authored at zoom 14, so zoom in past z14 to see points.

```html
<!doctype html>
<meta charset="utf-8" />
<title>OpenPOIs — conflated</title>
<link href="https://unpkg.com/maplibre-gl@4/dist/maplibre-gl.css" rel="stylesheet" />
<style>html, body, #map { height: 100%; margin: 0; }</style>
<div id="map"></div>
<script src="https://unpkg.com/maplibre-gl@4/dist/maplibre-gl.js"></script>
<script src="https://unpkg.com/pmtiles@3/dist/pmtiles.js"></script>
<script>
  const BASE = "https://data.source.coop/henryspatialanalysis/openpois";
  const VERSION = "latest";   // or pin a specific dated folder, e.g. "2026-10-22-v1"

  const protocol = new pmtiles.Protocol();
  maplibregl.addProtocol("pmtiles", protocol.tile);

  const map = new maplibregl.Map({
    container: "map",
    style: "https://tiles.openfreemap.org/styles/positron",
    center: [-73.9855, 40.758],   // Times Square
    zoom: 16,
  });

  map.on("load", () => {
    map.addSource("openpois", {
      type: "vector",
      url: `pmtiles://${BASE}/${VERSION}/conflated-pmtiles/conflated.pmtiles`,
      minzoom: 14,
    });
    map.addLayer({
      id: "openpois-points",
      type: "circle",
      source: "openpois",
      "source-layer": "conflated_pois",   // set by publish.pmtiles.conflated_layer_name
      paint: {
        "circle-radius": 4,
        "circle-stroke-width": 1,
        "circle-stroke-color": "#ffffff",
        // Red when stale (conf_mean ≈ 0), green when fresh (≈ 1).
        "circle-color": [
          "interpolate", ["linear"], ["get", "conf_mean"],
          0.0, "#d73027",
          0.3, "#fee08b",
          0.7, "#1a9850",
        ],
      },
    });
    map.on("click", "openpois-points", (e) => {
      const p = e.features[0].properties;
      new maplibregl.Popup()
        .setLngLat(e.lngLat)
        .setHTML(
          `<b>${p.name ?? "(no name)"}</b><br>` +
          `${p.shared_label} · source=${p.source}<br>` +
          `conf_mean = ${Number(p.conf_mean).toFixed(3)}`
        )
        .addTo(map);
    });
  });
</script>
```


## License & attribution

The OpenPOIs dataset is released under the [Open Database License (ODbL) v.1.0](./LICENSE). Any public use must credit OpenStreetMap contributors, the Overture Maps Foundation, and OpenPOIs. Any derivative database must be shared under the same license. See <https://www.openstreetmap.org/copyright> and <https://docs.overturemaps.org/attribution/> for upstream attribution
requirements.

## Citation

If you use this data in research, please cite:

> Henry Spatial Analysis (2026). *OpenPOIs: a unified, confidence-scored
> dataset of U.S. points of interest.* <https://openpois.henryspatialanalysis.com>

## Contact

Questions, bug reports, and contributions welcome via <https://github.com/henryspatialanalysis/openpois/issues>.
