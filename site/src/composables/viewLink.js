// Which source and place types are on, as the query part of the map's URL hash:
//   #18/40.758/-73.9855?source=osm&show=shop,craft
//
// `show` lists the types that are on, `hide` the ones that are off, whichever is
// shorter. Neither means the default filters, so a link without them keeps working.
// An empty `show` means nothing is on. Unknown names in a link are ignored.

export const SOURCES = ['conflated', 'osm', 'overture']
export const DEFAULT_SOURCE = 'conflated'

const join = (items) => items.map(encodeURIComponent).join(',')

// `keys`: every type. `filters`: {key: bool}, a missing key is on.
// `defaults`: the same shape for the filters of a first visit.
export function encodeFilters(keys, filters, defaults) {
  const isOn = (f, key) => f[key] !== false
  if (keys.every((k) => isOn(filters, k) === isOn(defaults, k))) return ''
  const on = keys.filter((k) => isOn(filters, k))
  const off = keys.filter((k) => !isOn(filters, k))
  return off.length < on.length ? `hide=${join(off)}` : `show=${join(on)}`
}

// Null when the link says nothing usable about filters.
export function decodeFilters(keys, params) {
  const read = (name) => new Set((params.get(name) ?? '').split(','))
  if (params.has('show')) {
    const on = read('show')
    // Only names this release does not know: better the default than an empty map.
    if (params.get('show') && !keys.some((k) => on.has(k))) return null
    return Object.fromEntries(keys.map((k) => [k, on.has(k)]))
  }
  if (params.has('hide')) {
    const off = read('hide')
    return Object.fromEntries(keys.map((k) => [k, !off.has(k)]))
  }
  return null
}

export function decodeSource(params) {
  const source = params.get('source')
  return SOURCES.includes(source) ? source : DEFAULT_SOURCE
}

export function encodeView(source, filterQuery) {
  return [source === DEFAULT_SOURCE ? '' : `source=${source}`, filterQuery]
    .filter(Boolean)
    .join('&')
}
