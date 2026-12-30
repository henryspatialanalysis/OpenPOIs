import assert from 'node:assert/strict'
import { test } from 'node:test'
import {
  decodeFilters, decodeSource, encodeFilters, encodeView,
} from '../src/composables/viewLink.js'

const KEYS = ['Bakery', 'Bar', 'Café & Tea', 'Other Shop']
const DEFAULTS = { Bakery: true, Bar: true, 'Café & Tea': true, 'Other Shop': false }
const roundTrip = (filters) =>
  decodeFilters(KEYS, new URLSearchParams(encodeFilters(KEYS, filters, DEFAULTS)))

test('default filters add nothing to the URL', () => {
  assert.equal(encodeFilters(KEYS, DEFAULTS, DEFAULTS), '')
  assert.equal(encodeView('conflated', ''), '')
  assert.equal(decodeFilters(KEYS, new URLSearchParams('')), null)
})

test('every choice of types survives the link', () => {
  for (let bits = 0; bits < 2 ** KEYS.length; bits++) {
    const filters = Object.fromEntries(KEYS.map((k, i) => [k, Boolean(bits & (1 << i))]))
    assert.deepEqual(roundTrip(filters) ?? DEFAULTS, filters)
  }
})

test('nothing selected differs from the default', () => {
  const none = Object.fromEntries(KEYS.map((k) => [k, false]))
  assert.equal(encodeFilters(KEYS, none, DEFAULTS), 'show=')
  assert.deepEqual(roundTrip(none), none)
})

test('the shorter list is written', () => {
  const one = { Bakery: false, Bar: true, 'Café & Tea': false, 'Other Shop': false }
  assert.equal(encodeFilters(KEYS, one, DEFAULTS), 'show=Bar')
  const most = { Bakery: false, Bar: true, 'Café & Tea': true, 'Other Shop': true }
  assert.equal(encodeFilters(KEYS, most, DEFAULTS), 'hide=Bakery')
})

test('unknown names and sources are ignored', () => {
  const params = new URLSearchParams('source=bing&show=Bar,Gone')
  assert.equal(decodeSource(params), 'conflated')
  assert.deepEqual(Object.values(decodeFilters(KEYS, params)), [false, true, false, false])
  assert.equal(decodeFilters(KEYS, new URLSearchParams('show=Gone')), null)
})

test('source is written only when it is not the default', () => {
  assert.equal(encodeView('osm', 'show=shop'), 'source=osm&show=shop')
  assert.equal(decodeSource(new URLSearchParams('source=osm&show=shop')), 'osm')
})
