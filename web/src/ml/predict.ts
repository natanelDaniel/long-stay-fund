// In-browser adoption-wait model. Mirrors src/features.py and src/build_model.py exactly:
// tools/predict-parity.mts checks these functions against Python outputs.
import type { ListingInput, PhotoCheck, PhotoReport, Prediction, WhatIf } from './types'

interface Tree {
  f: number[]
  t: (number | number[])[]
  c: number[]
  dl: number[]
  m: number[]
  l: number[]
  r: number[]
  v: number[]
  root: number
  sets?: (Set<number> | null)[]
}
interface TreesModel {
  features: string[]
  num_class: number
  class_days: number[]
  trees: Tree[]
  photo_defaults?: Record<string, number>
}
interface TextModel {
  terms: string[]
  idf: number[]
  w: number[]
  b: number
  index?: Map<string, number>
}
interface LinearModel {
  mean: number[]
  std: number[]
  w: number[]
  b: number
}
interface HeadsModel {
  mean: number[]
  std: number[]
  heads: Record<string, { type: 'linear' | 'logistic'; w: number[]; b: number }>
}
// The standard listing for each pet type ("1" dog, "2" cat): one fixed value for every listing-controlled feature.
type StandardListing = Record<string, Record<string, number>>
export interface Models {
  trees: TreesModel
  text: TextModel
  image: LinearModel
  heads: HeadsModel
  standard: StandardListing
}

export const FLAGS = ['Subject Focus', 'Eyes', 'Face', 'Near', 'Action', 'Accessory', 'Group', 'Collage', 'Human', 'Occlusion', 'Info', 'Blur']
const flagCol = (f: string) => 'p_' + f.toLowerCase().replace(/ /g, '_')
const NO_NAME = /no name|unknown|not named/
// Everything a rescuer decides about the listing itself. The rest describes the pet, its state or its rescuer.
export const LISTING_CONTROLLED = ['Fee', 'VideoAmt', 'PhotoAmt', 'desc_words', 'has_name', 'text_score', 'image_score', 'paw_score', ...FLAGS.map(flagCol)]

export function prepareModels(m: Models): Models {
  m.text.index = new Map(m.text.terms.map((t, i) => [t, i]))
  for (const tree of m.trees.trees) tree.sets = tree.t.map((t, i) => (tree.c[i] === 1 ? new Set(t as number[]) : null))
  // A standard listing that missed a listing feature would leave that feature under the rescuer's control.
  const want = [...LISTING_CONTROLLED].sort().join()
  for (const type of ['1', '2']) {
    const ref = m.standard?.[type]
    const ok = ref && Object.keys(ref).sort().join() === want && Object.values(ref).every(Number.isFinite)
    if (!ok || LISTING_CONTROLLED.some((k) => !m.trees.features.includes(k))) {
      throw new Error('The model files do not match this page. Please reload the page.')
    }
  }
  return m
}

// ---- text: sklearn TfidfVectorizer(ngram_range=(1,2), sublinear_tf, l2) + ridge ----
export function tokenize(text: string): string[] {
  const out: string[] = []
  for (const m of text.toLowerCase().matchAll(/[\p{L}\p{N}_]+/gu)) if ([...m[0]].length >= 2) out.push(m[0])
  return out
}

export function textScore(text: TextModel, description: string): number {
  const toks = tokenize(description)
  const counts = new Map<number, number>()
  const add = (term: string) => {
    const j = text.index!.get(term)
    if (j !== undefined) counts.set(j, (counts.get(j) ?? 0) + 1)
  }
  toks.forEach((t) => add(t))
  for (let i = 0; i + 1 < toks.length; i++) add(toks[i] + ' ' + toks[i + 1])
  let norm = 0
  const vals: [number, number][] = []
  counts.forEach((c, j) => {
    const v = (1 + Math.log(c)) * text.idf[j]
    vals.push([j, v])
    norm += v * v
  })
  norm = Math.sqrt(norm)
  let s = text.b
  if (norm > 0) for (const [j, v] of vals) s += (v / norm) * text.w[j]
  return s
}

// ---- photo: ridge on standardised embedding + Pawpularity heads ----
function standardised(e: Float32Array | number[], mean: number[], std: number[]): Float64Array {
  const z = new Float64Array(mean.length)
  for (let i = 0; i < mean.length; i++) z[i] = (e[i] - mean[i]) / std[i]
  return z
}
const dot = (a: Float64Array, w: number[]) => {
  let s = 0
  for (let i = 0; i < w.length; i++) s += a[i] * w[i]
  return s
}

export function photoFeatures(m: Models, emb: Float32Array | number[] | null): Record<string, number> {
  const out: Record<string, number> = { image_score: NaN, paw_score: NaN }
  FLAGS.forEach((f) => (out[flagCol(f)] = NaN))
  if (!emb) return out
  out.image_score = dot(standardised(emb, m.image.mean, m.image.std), m.image.w) + m.image.b
  const z = standardised(emb, m.heads.mean, m.heads.std)
  const paw = m.heads.heads.pawpularity
  out.paw_score = dot(z, paw.w) + paw.b
  for (const f of FLAGS) {
    const h = m.heads.heads[f]
    out[flagCol(f)] = 1 / (1 + Math.exp(-(dot(z, h.w) + h.b)))
  }
  return out
}

// ---- features in the exact training order ----
export function featureVector(m: Models, x: ListingInput, emb: Float32Array | number[] | null): Float64Array {
  const d = x.description.trim()
  const name = x.name.trim()
  const vals: Record<string, number> = {
    Type: x.type, Age: x.ageMonths, Breed1: x.breed1, Breed2: x.breed2, Gender: x.gender,
    Color1: x.color1, Color2: x.color2, Color3: x.color3, MaturitySize: x.maturitySize, FurLength: x.furLength,
    Vaccinated: x.vaccinated, Dewormed: x.dewormed, Sterilized: x.sterilized, Health: x.health,
    Quantity: x.quantity, Fee: x.fee, State: x.state, VideoAmt: x.videoAmt, PhotoAmt: x.photoAmt,
    desc_words: d === '' ? 0 : d.split(/\s+/).length,
    has_name: name !== '' && !NO_NAME.test(name.toLowerCase()) ? 1 : 0,
    pure_breed: (x.breed2 === 0 || x.breed2 === x.breed1) && x.breed1 !== 307 ? 1 : 0,
    rescuer_count: x.rescuerListings,
    text_score: textScore(m.text, x.description),
    ...photoFeatures(m, emb),
  }
  return Float64Array.from(m.trees.features, (f) => vals[f])
}

// ---- LightGBM trees (same missing-value and categorical rules as LightGBM) ----
function leafValue(t: Tree, x: Float64Array): number {
  let n = t.root
  while (n >= 0) {
    const fv = x[t.f[n]]
    let left: boolean
    if (t.c[n] === 1) {
      left = !Number.isNaN(fv) && fv >= 0 && t.sets![n]!.has(Math.trunc(fv))
    } else {
      const mt = t.m[n]
      const v = Number.isNaN(fv) && mt !== 2 ? 0 : fv
      if ((mt === 1 && Math.abs(v) <= 1e-35) || (mt === 2 && Number.isNaN(v))) left = t.dl[n] === 1
      else left = v <= (t.t[n] as number)
    }
    n = left ? t.l[n] : t.r[n]
  }
  return t.v[~n]
}

export function classProbs(m: Models, x: Float64Array): number[] {
  const k = m.trees.num_class
  const raw = new Array(k).fill(0)
  m.trees.trees.forEach((t, i) => (raw[i % k] += leafValue(t, x)))
  const mx = Math.max(...raw)
  const e = raw.map((r) => Math.exp(r - mx))
  const s = e.reduce((a, b) => a + b, 0)
  return e.map((v) => v / s)
}

// ---- photo checks shown to rescuers ----
// Only traits whose presence goes with a different long-stay rate in the 14,652 training
// photos, overall and among pets up to 3 months old (results/v2_photo_flag_association.txt).
// Blur and occlusion showed no consistent link, so they are not used as advice.
const CHECKS: { key: string; col: string; label: string; goodWhenPresent: boolean; tip: string; singleOnly?: boolean }[] = [
  { key: 'face', col: 'p_face', label: 'Face visible', goodWhenPresent: true, tip: "Use a main photo where the pet's face is clearly visible." },
  { key: 'eyes', col: 'p_eyes', label: 'Eyes visible', goodWhenPresent: true, tip: "Take the photo at the pet's eye level so both eyes show." },
  { key: 'near', col: 'p_near', label: 'Pet fills the frame', goodWhenPresent: true, tip: 'Move closer so the pet fills most of the photo.' },
  { key: 'collage', col: 'p_collage', label: 'Single photo, not a collage', goodWhenPresent: false, tip: 'Use one photo as the main picture and add the others separately.' },
  { key: 'info', col: 'p_info', label: 'No text on the photo', goodWhenPresent: false, tip: 'Avoid text, stickers or watermarks on the main photo.' },
  { key: 'group', col: 'p_group', label: 'One pet in the main photo', goodWhenPresent: false, tip: 'Show only this pet in the main photo.', singleOnly: true },
]

export function photoReport(pf: Record<string, number>, quantity = 1): PhotoReport | null {
  if (Number.isNaN(pf.paw_score)) return null
  const checks: PhotoCheck[] = CHECKS.filter((c) => !c.singleOnly || quantity === 1).map((c) => {
    const p = pf[c.col]
    const good = c.goodWhenPresent ? p >= 0.5 : p < 0.5
    return { key: c.key, label: c.label, probability: p, good, tip: good ? '' : c.tip }
  })
  return { appeal: Math.max(0, Math.min(100, pf.paw_score)), checks }
}

// ---- anti-gaming: goals and ranking are capped by the same pet with the standard listing ----
// The care goal grows with the predicted wait, so a rescuer could raise it by making the listing worse
// (fewer photos, no description, a poor photo, a high fee). The goal and the feed ranking therefore use the
// lower of two predictions: the listing as it is, and the same pet with the standard listing, where every
// listing-controlled feature takes a fixed value for the pet's type (models/standard_listing.json, made by
// the notebook). Nothing in the listing can move that second prediction, so no listing can give a pet a
// bigger goal or a higher feed score than the standard listing would. It still follows the pet's own
// details (type, age, breed, sex, colours, size, coat, health answers, number of pets), its state and the
// rescuer's listing count.
export function standardListing(m: Models, x: Float64Array): Float64Array {
  const out = Float64Array.from(x)
  const ref = m.standard[String(x[m.trees.features.indexOf('Type')])]
  if (!ref) throw new Error('No standard listing for this type of pet.')
  for (const [k, v] of Object.entries(ref)) out[m.trees.features.indexOf(k)] = v
  return out
}

export function predictWith(m: Models, input: ListingInput, emb: Float32Array | null, dailyCost: number): Prediction {
  const x = featureVector(m, input, emb)
  const asIs = fromVector(m, x, dailyCost, photoReport(photoFeatures(m, emb), input.quantity))
  const std = classProbs(m, standardListing(m, x))
  const stdDays = std.reduce((s, v, k) => s + v * m.trees.class_days[k], 0)
  const goalDays = Math.min(asIs.expectedDays, stdDays)
  return { ...asIs, goalDays, careGoalRM: Math.round(goalDays * dailyCost), needScore: Math.min(asIs.pLongStay, std[4]) }
}

function fromVector(m: Models, x: Float64Array, dailyCost: number, photo: PhotoReport | null): Prediction {
  const p = classProbs(m, x)
  const expectedDays = p.reduce((s, v, k) => s + v * m.trees.class_days[k], 0)
  return {
    classProbs: p as Prediction['classProbs'],
    pLongStay: p[4],
    expectedDays,
    goalDays: expectedDays,
    careGoalRM: Math.round(expectedDays * dailyCost),
    needScore: p[4],
    photo,
  }
}

// ---- what-if suggestions: only changes a rescuer can make; associations, not causes ----
export function whatIfWith(m: Models, input: ListingInput, emb: Float32Array | null, dailyCost: number): WhatIf[] {
  const base = featureVector(m, input, emb)
  const before = fromVector(m, base, dailyCost, null)
  const col = (name: string) => m.trees.features.indexOf(name)
  const tries: [string, (x: Float64Array) => void][] = []
  const words = base[col('desc_words')]
  if (input.photoAmt < 5) {
    const add = Math.max(2, 3 - input.photoAmt)
    tries.push([`Add ${add} more photo${add > 1 ? 's' : ''}`, (x) => (x[col('PhotoAmt')] = input.photoAmt + add)])
  }
  if (words < 60) tries.push(['Write a longer description (about 80 words)', (x) => (x[col('desc_words')] = 80)])
  if (base[col('has_name')] === 0) tries.push(['Give the pet a name', (x) => (x[col('has_name')] = 1)])
  if (input.fee > 0) tries.push(['Waive the adoption fee', (x) => (x[col('Fee')] = 0)])
  const pf = photoFeatures(m, emb)
  const report = photoReport(pf, input.quantity)
  if (report && report.checks.some((c) => !c.good)) {
    const better: Record<string, number> = { p_face: 0.95, p_eyes: 0.9, p_near: 0.95, p_collage: 0.02, p_info: 0.02, p_group: 0.05 }
    tries.push(['Use a clearer main photo (see the photo checks)', (x) => {
      for (const c of report.checks) if (!c.good) x[col('p_' + c.key)] = better['p_' + c.key]
    }])
  }
  if (!emb && m.trees.photo_defaults) {
    const defaults = m.trees.photo_defaults
    tries.push(['Add a photo', (x) => {
      for (const [k, v] of Object.entries(defaults)) x[col(k)] = v
      x[col('PhotoAmt')] = Math.max(1, input.photoAmt)
    }])
  }
  const out: WhatIf[] = []
  for (const [change, apply] of tries) {
    const x = Float64Array.from(base)
    apply(x)
    const after = fromVector(m, x, dailyCost, null)
    const deltaDays = after.expectedDays - before.expectedDays
    if (deltaDays < -0.5) out.push({ change, pLongStay: after.pLongStay, expectedDays: after.expectedDays, deltaDays })
  }
  return out.sort((a, b) => a.deltaDays - b.deltaDays)
}
