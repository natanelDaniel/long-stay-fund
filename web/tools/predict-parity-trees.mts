// Feeds Python's exact feature values into the JS trees: isolates tree evaluation from feature rounding.
import { readFileSync } from 'node:fs'
import { classProbs, prepareModels, type Models } from '../src/ml/predict.ts'
const load = (p: string) => JSON.parse(readFileSync(new URL(p, import.meta.url), 'utf8'))
const m: Models = prepareModels({ trees: load('../public/models/trees.json'), text: load('../public/models/text_model.json'),
  image: load('../public/models/image_model.json'), heads: load('../public/models/photo_heads.json'),
  standard: load('../public/models/standard_listing.json') })
let max = 0
for (const fx of load('./predict_fixtures.json')) {
  const x = Float64Array.from(fx.expected.features, (v: number | null) => (v === null ? NaN : v))
  classProbs(m, x).forEach((v, k) => (max = Math.max(max, Math.abs(v - fx.expected.probs[k]))))
}
console.log(`trees only: max prob diff ${max.toExponential(2)}`)
