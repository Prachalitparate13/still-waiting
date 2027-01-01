import { predict, reasons, forecast, suspicious, chance } from './model.js'
import * as L from './ledger.js'

const $ = id => document.getElementById(id)
const rm = n => `RM${Math.round(n).toLocaleString('en-MY')}`
// Text is always added as text nodes, so pet names and descriptions can never inject HTML.
function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props)
  e.append(...kids.flat().filter(k => k != null && k !== false)); return e
}

const MINE = 'Your rescue', KEY = 'still-waiting-v2'
const COMMON = { Gender: 'Female', MaturitySize: 'Medium', FurLength: 'Short', Vaccinated: 'Yes', Sterilized: 'Yes', Health: 'Healthy', Fee: 0 }
const SAMPLE = [
  ['Milo', 'Harapan Rescue', 12, 180, 110, { Type: 'Dog', Breed1: 'Mixed Breed', Age: 36, Gender: 'Male', PhotoAmt: 2, Description: 'Milo was rescued from a market. He is shy at first, then loyal and gentle. Good with other dogs.' }, '#b98150'],
  ['Cotton', 'Harapan Rescue', 4, 120, 45, { Type: 'Cat', Breed1: 'Domestic Medium Hair', Age: 2, PhotoAmt: 6, FurLength: 'Medium', Vaccinated: 'No', Sterilized: 'No', Description: 'Playful kitten, litter trained and eating well. Adopter must keep her indoors and spay her when old enough.' }, '#e9dfd0'],
  ['Bruno', 'Harapan Rescue', 47, 220, 140, { Type: 'Dog', Breed1: 'Mixed Breed', Age: 84, Gender: 'Male', MaturitySize: 'Large', PhotoAmt: 1, Health: 'Minor Injury', Description: 'Senior boy with a healed leg. Calm house dog.' }, '#4d4a48'],
  ['Kopi', 'Quick Paws', 21, 150, 60, { Type: 'Cat', Breed1: 'Domestic Short Hair', Age: 14, PhotoAmt: 3, Description: 'Kopi is a friendly stray who loves people. Vaccinated and neutered.' }, '#8a6a52'],
  ['Mochi', 'Quick Paws', 2, 200, 30, { Type: 'Dog', Breed1: 'Shih Tzu', Age: 30, MaturitySize: 'Small', FurLength: 'Long', PhotoAmt: 5, Fee: 200, Description: 'Owner is moving overseas. Toilet trained, used to children and apartment living.' }, '#d8b98a'],
]
let model, state, basket = []

function seed() {
  const history = (n, waiting) => Array.from({ length: n }, (_, i) => ({ p: .4 + .03 * (i % 7), waiting: i < waiting }))
  state = { day: 60, nextId: 1, photos: [], pledges: [], pets: [], history: { 'Harapan Rescue': history(18, 9), 'Quick Paws': history(20, 20) } }
  for (const [name, rescuer, days, monthly, given, form, coat] of SAMPLE) {
    const pet = add({ name, rescuer, monthly, coat, form: { ...COMMON, ...form } }, state.day - days)
    pet.checked = L.CHECKS.filter(c => c < days)
    L.pledge(state, pet, given, 'others')
  }
}
function add({ name, rescuer, monthly, form, coat }, listed) {
  const pet = { id: state.nextId++, name, rescuer, monthly, form, coat, listed, checked: [], curve: predict(form, model) }
  state.pets.push(pet); return pet
}
function save() { try { localStorage.setItem(KEY, JSON.stringify(state)) } catch { /* private browsing: the demo still works, it just is not remembered */ } }
function say(text, bad = false) { const s = $('status'); s.hidden = !text; s.textContent = text; s.className = bad ? 'bad' : '' }
// Run a user action, show its error if it has one, then save and redraw.
async function act(fn) { try { say(await fn() ?? '') } catch (e) { say(e.message, true) } save(); render() }

function face(pet) {
  const dog = pet.form.Type === 'Dog', t = document.createElement('template')
  const coat = /^#[0-9a-f]{6}$/i.test(pet.coat) ? pet.coat : '#b98150'
  t.innerHTML = `<svg class="face" viewBox="0 0 100 100" role="img"><rect width="100" height="100" rx="14" fill="#cfe5df"/><g fill="${coat}" stroke="#17322d" stroke-width="2.5" stroke-linejoin="round">${dog
    ? '<path d="M28 36Q8 34 14 66Q24 74 32 54Z"/><path d="M72 36Q92 34 86 66Q76 74 68 54Z"/><ellipse cx="50" cy="54" rx="27" ry="30"/><ellipse cx="50" cy="67" rx="14" ry="11" fill="#fff"/>'
    : '<path d="M22 50L24 18L44 32Z"/><path d="M78 50L76 18L56 32Z"/><ellipse cx="50" cy="56" rx="31" ry="27"/>'}</g><g fill="#17322d"><circle cx="39" cy="50" r="3.5"/><circle cx="61" cy="50" r="3.5"/><path d="M45 61h10l-5 6z"/></g>${dog ? '' : '<path d="M8 58l20 3M8 69l20-3M92 58l-20 3M92 69l-20-3" stroke="#17322d" stroke-width="1.5"/>'}</svg>`
  t.content.firstChild.setAttribute('aria-label', `Drawing of a ${dog ? 'dog' : 'cat'}`)
  return t.content.firstChild
}
function dots(p) { const n = Math.round(p * 10); return el('div', { className: 'dots', ariaHidden: 'true' }, Array.from({ length: 10 }, (_, i) => el('i', { className: i < n ? 'on' : '' }))) }
const years = m => m < 24 ? `${m} ${m === 1 ? 'month' : 'months'}` : `${Math.floor(m / 12)} years`
const petOf = id => state.pets.find(p => p.id === id)

function petCard(pet) {
  const check = L.nextCheck(state, pet), due = L.openCheck(state, pet)
  const facts = `${pet.form.Breed1}, ${years(pet.form.Age)}. Listed ${L.age(state, pet)} days ago by ${pet.rescuer}.`
  const body = el('div', {}, el('h3', { textContent: pet.name }), el('p', { className: 'facts', textContent: facts }), el('p', { textContent: pet.form.Description }))
  if (due) body.append(el('p', { textContent: `Day ${due} check-in is open. Waiting for the rescuer’s answer.` }))
  if (!check) body.append(el('p', { textContent: 'This pet has passed the last check-in, so new promises are closed.' }))
  else {
    const p = L.chanceNow(state, pet), inBasket = basket.filter(b => b.pet === pet.id).reduce((t, b) => t + b.amount, 0)
    const room = L.room(state, pet) - inBasket, done = pet.monthly - L.room(state, pet), days = check - L.age(state, pet)
    body.append(dots(p), el('p', { textContent: `About ${Math.round(p * 10)} in 10 pets like ${pet.name} are still waiting ${days} ${days === 1 ? 'day' : 'days'} from now.` }),
      el('div', { className: 'bar' }, Object.assign(el('i'), { style: `width:${100 * done / pet.monthly}%` })),
      el('p', { className: 'small', textContent: `${rm(done)} promised of the ${rm(pet.monthly)} that next month costs` }),
      el('div', { className: 'amounts' }, [5, 10, 25].map(amount => el('button', { textContent: `Promise RM${amount}`, disabled: amount > room, ariaLabel: `Promise RM${amount} to ${pet.name}`, onclick: () => { basket.push({ pet: pet.id, amount }); say(''); render() } }))))
  }
  return el('article', { className: 'pet' }, face(pet), body)
}

function totals(list) {
  const pets = new Map()
  for (const b of list) pets.set(b.pet, (pets.get(b.pet) ?? 0) + b.amount)
  return forecast([...pets].map(([id, amount]) => ({ amount, p: L.chanceNow(state, petOf(id)) })), model)
}
const WORD = { promised: 'promised', charged: 'paid', released: 'not charged', held: 'on hold for review' }
function renderMine() {
  const out = []
  if (basket.length) {
    const t = totals(basket)
    out.push(el('ul', {}, basket.map((b, i) => el('li', {}, `${petOf(b.pet).name}, RM${b.amount}`, el('button', { textContent: 'Remove', ariaLabel: `Remove RM${b.amount} for ${petOf(b.pet).name}`, onclick: () => { basket.splice(i, 1); render() } })))),
      el('p', { className: 'total' }, 'Most you could pay', el('b', { textContent: rm(t.total) })), el('p', { className: 'total' }, 'On average you’d pay', el('b', { textContent: rm(t.mean) })),
      el('button', { className: 'main', textContent: `Promise ${rm(t.total)} (simulated)`, onclick: () => act(() => {
        const wanted = basket; basket = []
        const draft = structuredClone(state)
        for (const b of wanted) L.pledge(draft, draft.pets.find(p => p.id === b.pet), b.amount, 'you')
        state = draft; return 'Promised. You will only be charged for pets still waiting at their check-in.'
      }) }))
  }
  const mine = state.pledges.filter(p => p.who === 'you')
  if (mine.length) out.push(el('ul', {}, mine.map(p => el('li', {}, `${petOf(p.pet).name}, RM${p.amount}, day ${p.check}`, el('span', { textContent: WORD[p.status] })))),
    el('p', { className: 'total' }, 'Paid so far', el('b', { textContent: rm(mine.filter(p => p.status === 'charged').reduce((t, p) => t + p.amount, 0)) })))
  if (!out.length) out.push(el('p', { textContent: 'Choose an amount next to a pet to start. Nothing is charged today.' }))
  $('mine').replaceChildren(...out)
}

async function hash(file) { return [...new Uint8Array(await crypto.subtle.digest('SHA-256', await file.arrayBuffer()))].map(b => b.toString(16).padStart(2, '0')).join('') }
function renderChecks() {
  const due = state.pets.filter(p => L.openCheck(state, p))
  $('checks').replaceChildren(...due.map(pet => {
    const photo = el('input', { type: 'file', accept: 'image/*' })
    const answer = (waiting, demo) => act(async () => {
      const file = photo.files[0]
      if (waiting && !demo && file && !file.type.startsWith('image/')) throw Error('Choose an image file.')
      const h = !waiting ? '' : demo ? `demo-${crypto.randomUUID()}` : file ? await hash(file) : ''
      const r = L.checkIn(state, pet, waiting, h, model)
      basket = basket.filter(b => !petOf(b.pet).adopted)
      return !waiting ? `${pet.name} has a home! ${rm(r.total)} in promises released. Nobody pays.`
        : r.status === 'held' ? `${rm(r.total)} for ${pet.name} is on hold. ${pet.rescuer} reports far more waiting pets than expected, so a person should review it.`
        : `${pet.name} is still waiting. ${rm(r.total)} charged (simulated) for next month’s care.`
    })
    return el('article', { className: 'pet' }, face(pet), el('div', {}, el('h3', { textContent: `Is ${pet.name} still waiting?` }), el('p', { className: 'facts', textContent: `${pet.rescuer}, day ${L.openCheck(state, pet)} check-in. No answer within ${L.GRACE} days means nobody pays.` }),
      el('label', {}, 'Photo taken today', photo),
      el('div', { className: 'amounts' }, el('button', { className: 'main', textContent: 'Still waiting', onclick: () => answer(true) }), el('button', { textContent: 'Adopted', onclick: () => answer(false) }), el('button', { textContent: 'Still waiting, use a demo photo', onclick: () => answer(true, true) }))))
  }), ...(due.length ? [] : [el('p', { textContent: 'None today. Skip to the next check-in to see one.' })]))
}

const field = (label, input, wide) => el('label', { className: wide ? 'wide' : '' }, label, input)
const pick = (name, options, value) => { const s = el('select', { name }, options.map(o => { const [v, t] = [o].flat(); return el('option', { value: v, textContent: t ?? v, defaultSelected: v === value }) })); return s }
const number = (name, value, min, max) => el('input', { name, type: 'number', defaultValue: value, min, max, step: 1, required: true })
function buildForm() {
  const breeds = Object.keys(model.weights).filter(k => k.startsWith('Breed1=')).map(k => k.slice(7)).filter(b => b !== 'Other')
  const yn = ['Yes', 'No', ['Not Sure', 'Not sure']]
  $('add').append(field('Name', el('input', { name: 'name', required: true, maxLength: 40 })), field('Dog or cat', pick('Type', ['Dog', 'Cat'], 'Dog')),
    field('Breed', pick('Breed1', [...breeds, 'Other'], 'Mixed Breed')), field('Age in months', number('Age', 12, 0, 255)), field('Sex', pick('Gender', ['Female', 'Male'], 'Female')),
    field('Adult size', pick('MaturitySize', ['Small', 'Medium', 'Large'], 'Medium')), field('Fur', pick('FurLength', ['Short', 'Medium', 'Long'], 'Short')),
    field('Vaccinated', pick('Vaccinated', yn, 'No')), field('Neutered', pick('Sterilized', yn, 'No')), field('Health', pick('Health', ['Healthy', ['Minor Injury', 'Minor injury'], ['Serious Injury', 'Serious injury']], 'Healthy')),
    field('Photos in listing', number('PhotoAmt', 3, 0, 30)), field('Adoption fee (RM)', number('Fee', 0, 0, 3000)), field('Care cost per month (RM)', number('monthly', 150, 10, 2000)),
    field('Coat colour for the drawing', el('input', { name: 'coat', type: 'color', defaultValue: '#b98150' })), field('Description', el('textarea', { name: 'Description', maxLength: 5000 }), true), el('button', { className: 'main', textContent: 'List this pet' }))
  $('add').oninput = renderEstimate
  $('add').onsubmit = e => { e.preventDefault(); act(() => {
    const f = read(); if (!f.name) throw Error('Give the pet a name.')
    const pet = add({ ...f, rescuer: MINE }, state.day); $('add').reset(); renderEstimate(); return `${pet.name} is listed. Donors can now make promises.`
  }) }
}
function read() {
  const f = Object.fromEntries(new FormData($('add')))
  const { name, monthly, coat, ...form } = f
  for (const k of ['Age', 'PhotoAmt', 'Fee']) form[k] = Number(form[k])
  return { name: name.trim(), monthly: Number(monthly), coat, form }
}
function renderEstimate() {
  const f = read(), ok = ['Age', 'PhotoAmt', 'Fee', 'monthly'].every(n => $('add').elements[n].checkValidity())
  if (!ok) return $('estimate').replaceChildren(el('p', { textContent: 'Fix the highlighted numbers to see an estimate.' }))
  const curve = predict(f.form, model)
  $('estimate').replaceChildren(el('ul', {}, [7, 30, 90].map((d, i) => el('li', {}, `Still waiting on day ${d}`, el('b', { textContent: `${Math.round(curve[i] * 100)}%` })))),
    el('p', { textContent: 'What moves it most:' }), el('ul', {}, reasons(f.form, model).map(r => el('li', {}, r.label, el('span', { textContent: r.longer ? 'longer wait' : 'shorter wait' })))),
    el('p', { className: 'small', textContent: 'Changing these may not change the wait. They only go along with it.' }))
}

function renderAside() {
  const rescuers = [...new Set(state.pets.map(p => p.rescuer))]
  $('cash').replaceChildren(el('ul', {}, rescuers.map(r => {
    const open = state.pledges.filter(p => p.status === 'promised' && petOf(p.pet).rescuer === r)
    const byPet = new Map(); for (const p of open) byPet.set(p.pet, { pet: petOf(p.pet), check: p.check, amount: (byPet.get(p.pet)?.amount ?? 0) + p.amount })
    const f = forecast([...byPet.values()].map(b => ({ amount: b.amount, p: chance(b.pet.curve, Math.min(L.age(state, b.pet), b.check), b.check) })), model)
    return el('li', {}, r, el('span', { textContent: f.total ? `${rm(f.mean)} of ${rm(f.total)} promised, likely ${rm(f.low)} to ${rm(f.high)}` : 'no open promises' }))
  })))
  $('trust').replaceChildren(el('ul', {}, Object.entries(state.history).map(([r, h]) => el('li', {}, r, el('span', { textContent: `${h.filter(x => x.waiting).length} of ${h.length} waiting, about ${Math.round(h.reduce((t, x) => t + x.p, 0))} expected. ${suspicious(h, model) ? '⚠ Payouts held' : h.length < 10 ? 'Too few to judge' : '✓ Plausible'}` })))))
}

function render() {
  $('day').textContent = `Demo clock: day ${state.day}`
  $('skip').disabled = L.nextEvent(state) === undefined
  $('pets').replaceChildren(...state.pets.filter(p => !p.adopted).sort((a, b) => b.id - a.id).map(petCard))
  renderMine(); renderChecks(); renderAside()
}

function show(tab) {
  for (const b of document.querySelectorAll('[data-tab]')) b.ariaPressed = String(b.dataset.tab === tab)
  $('donate').hidden = tab !== 'donate'; $('rescue').hidden = tab !== 'rescue'
}
for (const b of document.querySelectorAll('[data-tab]')) b.onclick = () => show(b.dataset.tab)
$('skip').onclick = () => act(() => {
  basket = [] // prices and check-in dates change with the clock
  const missed = L.advance(state, L.nextEvent(state)).filter(m => m.total)
  show('rescue')
  return missed.length ? `No check-in for ${missed.map(m => m.pet.name).join(', ')}, so ${rm(missed.reduce((t, m) => t + m.total, 0))} in promises was released.` : ''
})
$('reset').onclick = () => { basket = []; act(() => { seed(); return 'The demo is back to the start.' }) }

try {
  const r = await fetch('model.json'); if (!r.ok) throw Error(r.status)
  model = await r.json()
  try { state = JSON.parse(localStorage.getItem(KEY)) } catch { state = null }
  if (!state?.pets) seed()
  buildForm(); renderEstimate(); render()
} catch (e) { console.error(e); say('The app could not load. Check your connection and reload the page.', true) }
