import test from 'node:test'
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { predict, chance, forecast, suspicious, reasons } from './app/model.js'
import * as L from './app/ledger.js'
const read = f => JSON.parse(readFileSync(new URL(`./app/${f}`, import.meta.url)))
const model = read('model.json'), fixtures = read('fixtures.json')

test('browser model matches the notebook', () => {
  for (const f of fixtures) predict(f, model).forEach((p, i) => assert.ok(Math.abs(p - f.expected[i]) < 1e-3, `${p} vs ${f.expected[i]}`))
})
test('waiting chance rises as the check-in gets closer', () => {
  const c = [.8, .5, .3]
  assert.ok(Math.abs(chance(c, 0, 30) - .5) < 1e-9 && Math.abs(chance(c, 30, 90) - .6) < 1e-9)
  assert.ok(chance(c, 29, 30) > chance(c, 7, 30))
})
test('forecast stays between zero and the total', () => {
  const f = forecast([{ amount: 50, p: .5 }, { amount: 10, p: .9 }], { shock: .5, width: 1.3 })
  assert.equal(f.mean, 34); assert.ok(f.low >= 0 && f.high <= 60)
})
test('reasons are finite', () => assert.ok(reasons(fixtures[0], model).every(r => r.label && Number.isFinite(r.size))))

const fresh = (history = []) => ({ day: 0, photos: [], pledges: [], history: { R: history }, pets: [{ id: 1, name: 'Milo', rescuer: 'R', listed: 0, monthly: 100, curve: [.8, .5, .3], checked: [] }] })
const status = s => s.pledges.map(p => p.status)
test('still waiting charges, and the same photo cannot be reused', () => {
  const s = fresh(), [pet] = s.pets
  L.pledge(s, pet, 60, 'you'); assert.throws(() => L.pledge(s, pet, 41, 'you')); assert.throws(() => L.pledge(s, pet, 1.5, 'you')); assert.throws(() => L.pledge(s, pet, -5, 'you'))
  assert.throws(() => L.checkIn(s, pet, true, 'a', model))
  L.advance(s, 30); assert.throws(() => L.checkIn(s, pet, true, '', model))
  assert.equal(L.checkIn(s, pet, true, 'a', model).total, 60); assert.deepEqual(status(s), ['charged'])
  assert.throws(() => L.checkIn(s, pet, true, 'b', model))
  L.pledge(s, pet, 20, 'you'); L.advance(s, 90); assert.throws(() => L.checkIn(s, pet, true, 'a', model))
})
test('adopted or silent means nobody pays', () => {
  const a = fresh(); L.pledge(a, a.pets[0], 10, 'you'); L.checkIn(a, a.pets[0], false, '', model); assert.deepEqual(status(a), ['released'])
  const b = fresh(); L.pledge(b, b.pets[0], 10, 'you'); L.advance(b, 33); assert.deepEqual(status(b), ['promised']); L.advance(b, 34); assert.deepEqual(status(b), ['released'])
})
test('implausible rescuers have payouts held, honest ones do not', () => {
  const h = n => Array.from({ length: 20 }, (_, i) => ({ p: .5, waiting: i < n }))
  assert.ok(suspicious(h(20), model) && !suspicious(h(11), model) && !suspicious(h(20).slice(0, 5), model))
  const s = fresh(h(20)); L.pledge(s, s.pets[0], 10, 'you'); L.advance(s, 30)
  assert.equal(L.checkIn(s, s.pets[0], true, 'a', model).status, 'held')
})
test('clock always finds the next event, then stops', () => {
  const s = fresh(); let n = 0
  for (let d; (d = L.nextEvent(s)) !== undefined; n++) { assert.ok(d > s.day && n < 10); L.advance(s, d) }
  assert.equal(n, 4)
})
