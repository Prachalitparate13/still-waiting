// The waiting-time model. features() must match features() in notebook.py; test.mjs checks that.
const sigmoid = x => 1 / (1 + Math.exp(-x))

export function features(pet, m) {
  const words = pet.Description.trim().split(/\s+/).filter(Boolean).length
  const x = {}
  for (const [k, v] of Object.entries({ Age: pet.Age, PhotoAmt: pet.PhotoAmt, Fee: pet.Fee, Words: words }))
    for (const c of m.knots[k]) x[`${k}>${c}`] = Math.max(0, Math.log1p(v) - Math.log1p(c))
  if (pet.Fee === 0) x['Fee=0'] = 1
  for (const c of m.cats) x[c === 'Breed1' && !m.weights[`Breed1=${pet.Breed1}`] ? 'Breed1=Other' : `${c}=${pet[c]}`] = 1
  return x
}

// Chance of still waiting on day 7, 30 and 90 after listing.
export function predict(pet, m) {
  const logit = [...m.bias]
  for (const [k, v] of Object.entries(features(pet, m))) m.weights[k]?.forEach((w, i) => { logit[i] += w * v })
  let left = 1
  return logit.map(l => (left *= sigmoid(l)))
}

// Chance of still waiting on day `due`, given that the pet is still waiting `age` days after listing.
// shortcut: the daily chance is taken as constant between day 7, 30 and 90; refit if daily outcomes become available.
export function chance(curve, age, due) {
  const days = [0, 7, 30, 90], s = [1, ...curve]
  const at = d => {
    const i = Math.max(1, days.findIndex(x => x >= d))
    return s[i - 1] * (s[i] / s[i - 1]) ** ((d - days[i - 1]) / (days[i] - days[i - 1]))
  }
  return at(due) / at(age)
}

const LABEL = { Age: 'Age', PhotoAmt: 'Number of photos', Fee: 'Adoption fee', Words: 'Length of description', Type: 'Dog or cat', Breed1: 'Breed', Gender: 'Sex', MaturitySize: 'Size', FurLength: 'Fur length', Vaccinated: 'Vaccination', Sterilized: 'Neutering', Health: 'Health' }
// What pushes this pet's wait up or down compared with the average listing, up to day 30.
export function reasons(pet, m) {
  const x = features(pet, m), sum = {}
  for (const [k, w] of Object.entries(m.weights)) {
    const g = k.match(/^\w+/)[0]
    sum[g] = (sum[g] ?? 0) + (w[0] + w[1]) * ((x[k] ?? 0) - m.mean[k])
  }
  return Object.entries(sum).map(([g, v]) => ({ label: LABEL[g], longer: v > 0, size: Math.abs(v) })).sort((a, b) => b.size - a.size).slice(0, 3)
}

// items: [{ amount, p }], one per pet. All pledges on a pet are charged or released together.
export function forecast(items, m) {
  const sum = f => items.reduce((t, i) => t + f(i), 0)
  const total = sum(i => i.amount), mean = sum(i => i.amount * i.p)
  const sd = Math.sqrt(sum(i => i.amount ** 2 * i.p * (1 - i.p)) + (m.shock * sum(i => i.amount * i.p * (1 - i.p))) ** 2)
  return { total, mean, sd, low: Math.max(0, mean - m.width * sd), high: Math.min(total, mean + m.width * sd) }
}

// history: [{ p, waiting }]. True when far more pets are reported waiting than the model finds plausible.
export function suspicious(history, m) {
  if (history.length < 10) return false
  const f = forecast(history.map(h => ({ amount: 1, p: h.p })), m)
  return (history.filter(h => h.waiting).length - f.mean) / f.sd > m.limit
}
