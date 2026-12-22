// Checks src/ml/predict.ts against the Python model on 120 synthetic listings (made by the
// notebook's last section, so no competition listing is in predict_fixtures.json).
// Run from web/: node --experimental-strip-types tools/predict-parity.mts
// It also checks the anti-gaming cap: the same pet with the standard listing must match Python, and
// no listing change (photos, description, name, fee, videos, the photo itself) may move it.
import { readFileSync } from 'node:fs'
import { classProbs, featureVector, predictWith, prepareModels, standardListing, type Models } from '../src/ml/predict.ts'
import type { ListingInput } from '../src/ml/types.ts'

const load = (p: string) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'))
const m: Models = prepareModels({
  trees: load('../public/models/trees.json'),
  text: load('../public/models/text_model.json'),
  image: load('../public/models/image_model.json'),
  heads: load('../public/models/photo_heads.json'),
  standard: load('../public/models/standard_listing.json'),
})
const fixtures = load('./predict_fixtures.json')

let maxFeat = 0
let maxProb = 0
let maxStd = 0
let worst = ''
let missing = 0
let moved = 0
let overCap = 0
const LONG = 'friendly playful healthy vaccinated '.repeat(40)
const changes: Partial<ListingInput>[] = [
  { photoAmt: 0 }, { photoAmt: 1 }, { photoAmt: 10 }, { description: '' }, { description: LONG },
  { fee: 0 }, { fee: 500 }, { name: '' }, { videoAmt: 3 },
]
for (const fx of fixtures) {
  const r = fx.raw
  const input: ListingInput = {
    type: r.Type, name: r.Name ?? '', ageMonths: r.Age, breed1: r.Breed1, breed2: r.Breed2, gender: r.Gender,
    color1: r.Color1, color2: r.Color2, color3: r.Color3, maturitySize: r.MaturitySize, furLength: r.FurLength,
    vaccinated: r.Vaccinated, dewormed: r.Dewormed, sterilized: r.Sterilized, health: r.Health,
    quantity: r.Quantity, fee: r.Fee, state: r.State, videoAmt: r.VideoAmt, photoAmt: r.PhotoAmt,
    description: r.Description ?? '', rescuerListings: fx.rescuer_count,
  }
  const x = featureVector(m, input, fx.embedding)
  fx.expected.features.forEach((e: number | null, i: number) => {
    const a = x[i]
    const d = e === null ? (Number.isNaN(a) ? 0 : Infinity) : Math.abs(a - e)
    if (d > maxFeat) {
      maxFeat = d
      worst = `${m.trees.features[i]} js=${a} py=${e}`
    }
  })
  const p = classProbs(m, x)
  p.forEach((v, k) => (maxProb = Math.max(maxProb, Math.abs(v - fx.expected.probs[k]))))
  if (!fx.expected.standard_probs) {
    missing++
    continue
  }
  const s = classProbs(m, standardListing(m, x))
  s.forEach((v, k) => (maxStd = Math.max(maxStd, Math.abs(v - fx.expected.standard_probs[k]))))
  // No listing change may move the cap, and no listing may go over it.
  const emb = fx.embedding ? Float32Array.from(fx.embedding) : null
  const capRM = Math.round(s.reduce((t, v, k) => t + v * m.trees.class_days[k], 0) * 3.3)
  const variants = [{ input, emb }, { input, emb: null }, ...changes.map((c) => ({ input: { ...input, ...c }, emb }))]
  for (const v of variants) {
    const sv = classProbs(m, standardListing(m, featureVector(m, v.input, v.emb)))
    if (sv.some((val, k) => val !== s[k])) moved++
    const pv = predictWith(m, v.input, v.emb, 3.3)
    if (pv.careGoalRM > capRM || pv.needScore > s[4]) overCap++
  }
}
console.log(
  `rows ${fixtures.length}  max feature diff ${maxFeat.toExponential(2)} (${worst})  max prob diff ${maxProb.toExponential(2)}` +
    `  standard-listing prob diff ${maxStd.toExponential(2)}  missing standard_probs ${missing}` +
    `  cap moved by a listing change ${moved}  goal or need over the cap ${overCap}`,
)
process.exit(maxProb < 1e-4 && maxStd < 1e-4 && missing === 0 && moved === 0 && overCap === 0 ? 0 : 1)
