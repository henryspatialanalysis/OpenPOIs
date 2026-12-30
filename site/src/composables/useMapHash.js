import { fromLonLat, toLonLat } from 'ol/proj'

// #zoom/lat/lon, optionally followed by ?source=...&show=... (see viewLink.js).
const HASH_RE =
  /^#(\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)\/(-?\d+(?:\.\d+)?)(?:\?(.*))?$/

let query = ''
let currentView = null

export function parseMapHash() {
  const m = HASH_RE.exec(window.location.hash)
  if (!m) return null
  return {
    zoom: parseFloat(m[1]),
    center: fromLonLat([parseFloat(m[3]), parseFloat(m[2])]),
    params: new URLSearchParams(m[4] ?? ''),
  }
}

function writeHash() {
  const center = toLonLat(currentView.getCenter())
  const zoom = Math.round(currentView.getZoom() * 10) / 10
  const lat = center[1].toFixed(4)
  const lon = center[0].toFixed(4)
  const suffix = query ? `?${query}` : ''
  window.history.replaceState(null, '', `#${zoom}/${lat}/${lon}${suffix}`)
}

// Keep the source and filters in the URL. Before the map exists the query is only
// stored; the first map move writes it.
export function setHashQuery(value) {
  query = value
  if (currentView) writeHash()
}

export function useMapHash(map) {
  map.on('moveend', () => {
    currentView = map.getView()
    writeHash()
  })
}
