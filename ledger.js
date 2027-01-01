// Pledge rules. Pure functions on a plain state object, so they can be tested and later moved to a server.
import { chance, suspicious } from './model.js'
export const CHECKS = [30, 90], GRACE = 3

export const age = (s, pet) => s.day - pet.listed
export const nextCheck = (s, pet) => pet.adopted ? undefined : CHECKS.find(c => c > age(s, pet))
export const openCheck = (s, pet) => pet.adopted ? undefined : CHECKS.find(c => c <= age(s, pet) && age(s, pet) <= c + GRACE && !pet.checked.includes(c))
export const promised = (s, pet, check) => s.pledges.filter(p => p.pet === pet.id && p.check === check && p.status === 'promised').reduce((t, p) => t + p.amount, 0)
export const room = (s, pet) => nextCheck(s, pet) ? Math.max(0, pet.monthly - promised(s, pet, nextCheck(s, pet))) : 0
export const chanceNow = (s, pet) => chance(pet.curve, age(s, pet), nextCheck(s, pet))

export function pledge(s, pet, amount, who) {
  if (!Number.isInteger(amount) || amount < 1) throw Error('Enter a whole amount of RM1 or more.')
  if (amount > room(s, pet)) throw Error(`${pet.name} only needs RM${room(s, pet)} more.`)
  s.pledges.push({ pet: pet.id, amount, who, check: nextCheck(s, pet), status: 'promised' })
}

function settle(s, pet, check, status) {
  let total = 0
  for (const p of s.pledges) if (p.pet === pet.id && p.status === 'promised' && (check === null || p.check === check)) { p.status = status; total += p.amount }
  return total
}

// A rescuer's answer. "Still waiting" needs a photo that has not been used before.
export function checkIn(s, pet, waiting, photoHash, model) {
  const check = openCheck(s, pet)
  if (waiting && !check) throw Error('No check-in is open for this pet.')
  if (waiting && !photoHash) throw Error('Add a photo taken today.')
  if (waiting && s.photos.includes(photoHash)) throw Error('This photo was already used for a check-in. Take a new one.')
  if (!waiting) {
    if (check) (s.history[pet.rescuer] ??= []).push({ p: chance(pet.curve, 0, check), waiting: false })
    pet.adopted = true
    return { status: 'released', total: settle(s, pet, null, 'released') }
  }
  s.photos.push(photoHash)
  pet.checked.push(check)
  const history = (s.history[pet.rescuer] ??= [])
  history.push({ p: chance(pet.curve, 0, check), waiting: true })
  const status = suspicious(history, model) ? 'held' : 'charged'
  return { status, total: settle(s, pet, check, status) }
}

// Move the clock. A check-in nobody answered within the grace period releases its pledges.
export function advance(s, day) {
  s.day = day
  const missed = []
  for (const pet of s.pets) for (const c of CHECKS)
    if (!pet.adopted && !pet.checked.includes(c) && age(s, pet) > c + GRACE) { pet.checked.push(c); missed.push({ pet, total: settle(s, pet, c, 'released') }) }
  return missed
}

export function nextEvent(s) {
  const days = s.pets.filter(p => !p.adopted).flatMap(p => CHECKS.filter(c => !p.checked.includes(c)).map(c => openCheck(s, p) === c ? p.listed + c + GRACE + 1 : p.listed + c))
  return days.length ? Math.min(...days.filter(d => d > s.day)) : undefined
}
