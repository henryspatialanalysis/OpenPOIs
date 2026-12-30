<template>
  <div class="top-bar">
    <SourceToggle
      :active-source="activeSource"
      @update:source="setSource"
    />
    <SearchBar @fly-to="handleFlyTo" />
    <div class="top-bar-right">
      <ShareButton />
      <a href="/about.html" class="about-link">About</a>
      <a
        href="https://henryspatialanalysis.com/"
        target="_blank"
        rel="noopener noreferrer"
        class="brand-logo-link"
      >
        <img src="./assets/logo.png" alt="Henry Spatial Analysis" class="brand-logo" />
      </a>
    </div>
  </div>
  <MapContainer
    ref="mapRef"
    :active-source="activeSource"
    :osm-filters="osmFilters"
    :overture-filters="overtureFilters"
    :conflated-filters="conflatedFilters"
  />
  <AmenityFilter
    :active-source="activeSource"
    :osm-filters="osmFilters"
    :overture-filters="overtureFilters"
    :conflated-filters="conflatedFilters"
    :conflated-labels="CONFLATED_LABELS"
    @update:osm-filters="osmFilters = $event"
    @update:overture-filters="overtureFilters = $event"
    @update:conflated-filters="conflatedFilters = $event"
  />
</template>

<script setup>
import { computed, ref, watch } from 'vue'
import ShareButton from './components/ShareButton.vue'
import SourceToggle from './components/SourceToggle.vue'
import SearchBar from './components/SearchBar.vue'
import MapContainer from './components/MapContainer.vue'
import AmenityFilter from './components/AmenityFilter.vue'
import {
  OSM_FILTER_KEYS,
  CONFLATED_LABELS,
} from './constants.js'
import { parseMapHash, setHashQuery } from './composables/useMapHash.js'
import { useOvertureCategories } from './composables/useOvertureCategories.js'
import {
  decodeFilters,
  decodeSource,
  encodeFilters,
  encodeView,
} from './composables/viewLink.js'

// A shared link carries the source and, for that source, the place types.
const linkParams = parseMapHash()?.params ?? new URLSearchParams()
const activeSource = ref(decodeSource(linkParams))
const mapRef = ref(null)

function fromLink(source, keys, defaults) {
  const linked = activeSource.value === source ? decodeFilters(keys, linkParams) : null
  return ref(linked ?? defaults)
}

const OSM_KEYS = OSM_FILTER_KEYS.map((f) => f.key)
const OSM_DEFAULTS = Object.fromEntries(OSM_KEYS.map((k) => [k, true]))
const CONFLATED_DEFAULTS = Object.fromEntries(
  CONFLATED_LABELS.map((lbl) => [lbl, !lbl.startsWith('Other ')])
)
const osmFilters = fromLink('osm', OSM_KEYS, OSM_DEFAULTS)
const conflatedFilters = fromLink('conflated', CONFLATED_LABELS, CONFLATED_DEFAULTS)
// {filterKey: false} hides an Overture category; empty = everything on. The
// categories are loaded from the release, so a link's choice is applied when they
// arrive.
const overtureFilters = ref({})
const { groups: overtureGroups } = useOvertureCategories()
const overtureKeys = computed(() =>
  overtureGroups.value.flatMap((g) => g.categories.map((c) => c.key))
)
let overtureLinkPending = activeSource.value === 'overture'
watch(overtureKeys, (keys) => {
  if (!overtureLinkPending || !keys.length) return
  overtureLinkPending = false
  overtureFilters.value = decodeFilters(keys, linkParams) ?? {}
}, { immediate: true })

// Leaving the Overture view drops a choice that never arrived.
watch(activeSource, () => { overtureLinkPending = false }, { flush: 'sync' })

const viewQuery = computed(() => {
  const [keys, filters, defaults] = {
    osm: [OSM_KEYS, osmFilters.value, OSM_DEFAULTS],
    overture: [overtureKeys.value, overtureFilters.value, {}],
    conflated: [CONFLATED_LABELS, conflatedFilters.value, CONFLATED_DEFAULTS],
  }[activeSource.value]
  return encodeView(activeSource.value, encodeFilters(keys, filters, defaults))
})
// Until the Overture categories arrive, keep the link's own query in the URL.
watch(viewQuery, (query) => {
  setHashQuery(overtureLinkPending ? linkParams.toString() : query)
}, { immediate: true })

function setSource(src) {
  activeSource.value = src
}

function handleFlyTo(bbox) {
  if (mapRef.value) {
    mapRef.value.flyToBbox(bbox)
  }
}
</script>
