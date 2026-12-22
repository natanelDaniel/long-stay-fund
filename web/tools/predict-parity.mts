// Checks src/ml/predict.ts against the Python model on 120 synthetic listings (made by the
// notebook's last section, so no competition listing is in predict_fixtures.json).
// Run from web/: node --experimental-strip-types tools/predict-parity.mts
import { readFileSync } from 'node:fs'
import { classProbs, featureVector, prepareModels, presentedWell, type Models } from '../src/ml/predict.ts'
import type { ListingInput } from '../src/ml/types.ts'

const load = (p: string) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'))
const m: Models = prepareModels({
  trees: load('../public/models/trees.json'),
  text: load('../public/models/text_model.json'),
  image: load('../public/models/image_model.json'),
  heads: load('../public/models/photo_heads.json'),
})
const fixtures = load('./predict_fixtures.json')

let maxFeat = 0
let maxProb = 0
let maxGood = 0
let worst = ''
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
  if (fx.expected.good_probs) {
    const g = classProbs(m, presentedWell(m, x, input.quantity, fx.embedding !== null))
    g.forEach((v, k) => (maxGood = Math.max(maxGood, Math.abs(v - fx.expected.good_probs[k]))))
  }
}
console.log(`rows ${fixtures.length}  max feature diff ${maxFeat.toExponential(2)} (${worst})  max prob diff ${maxProb.toExponential(2)}  presented-well prob diff ${maxGood.toExponential(2)}`)
process.exit(maxProb < 1e-4 && maxGood < 1e-4 ? 0 : 1)
