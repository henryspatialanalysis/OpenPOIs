# OpenPOIs website

The map at openpois.org: Vue 3, Vite and OpenLayers.

```bash
npm install
npm run dev       # local server
npm test          # unit tests in tests/, with Node's own test runner
npm run build     # production build in dist/
```

## Map links

The address of the map holds the view, the source and the place types, and the Share
button copies it:

```
#<zoom>/<lat>/<lon>[?source=<source>&show=<types> | &hide=<types>]
#18/40.758/-73.9855?source=osm&show=shop,craft
```

- `source` is `conflated`, `osm` or `overture`. It is left out for `conflated`.
- `show` lists the place types that are on, `hide` the ones that are off, whichever is
  shorter. Neither means the default filters. An empty `show=` means that nothing is on.
- Unknown names are ignored, and older links without the `?` part still work.

The format is in `src/composables/viewLink.js`, with tests in `tests/viewLink.test.js`.
Links that people have shared depend on it, so keep reading the old forms.

## Maintenance

### Taxonomy

The OSM / Overture / conflated filters derive from arrays in
`src/taxonomy.generated.js`, which is regenerated from
`src/openpois/conflation/data/*.csv` by `scripts/build_taxonomy.py`. The file
is gitignored. Use the `sync-taxonomy` skill (or run `build_taxonomy.py`
followed by `check_taxonomy_sync.py`) whenever the CSVs change. Only the
display-label maps in `src/constants.js` are hand-maintained.

### PMTiles URLs

Public data is hosted on Source Cooperative. When a new version is
published, bump the URLs in `src/constants.js`:

- `OSM_PMTILES_URL` and `CONFLATED_PMTILES_URL` — version folder matches
  `versions.source_coop` in `config.yaml`
- `OVERTURE_PMTILES_URL` — bump on each monthly Overture release

Each URL is independent; OSM and conflated versions may differ.
