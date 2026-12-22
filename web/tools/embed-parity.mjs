// Parity check: preprocess() + poolTokens() from src/ml/embed.ts (the file the app ships) run under Node,
// against the Python vectors in tools/parity-ref.json, plus the effect on the photo heads
// (public/models/photo_heads.json: appeal score + 12 photo-flag probabilities).
//
// Run from web/:
//   node --experimental-strip-types tools/embed-parity.mjs [--backend node|web] [--raw <dir>] [--n 50]
//     --backend node  onnxruntime-node (native CPU, same numbers as Python's onnxruntime)   [default]
//     --backend web   onnxruntime-web (the browser's WASM build, 1 thread): same numbers as Chrome
//     --raw <dir>     also feed the PIL-decoded pixels (<id>.rgb) and check the tensor against PIL's (<id>.chw):
//                     separates the resize from JPEG-decoder differences
// Make the reference first (from the project root):
//   ./.venv/Scripts/python -P -E web/tools/make_parity_ref.py 50 <dir>
import fs from 'node:fs'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import jpeg from 'jpeg-js'
import { poolTokens, preprocess } from '../src/ml/embed.ts'

const here = path.dirname(fileURLToPath(import.meta.url))
const web = path.resolve(here, '..')
const root = path.resolve(web, '..')
const imgDir = path.join(root, 'data', 'extracted', 'petfinder-adoption-prediction', 'train_images')
const args = process.argv.slice(2)
const opt = (name) => {
  const i = args.indexOf(name)
  return i >= 0 ? args[i + 1] : undefined
}
const backend = opt('--backend') ?? 'node'
const rawDir = opt('--raw')
const ref = JSON.parse(fs.readFileSync(path.join(here, 'parity-ref.json'), 'utf8'))
const rows = ref.rows.slice(0, Number(opt('--n') ?? ref.rows.length))
const heads = JSON.parse(fs.readFileSync(path.join(web, 'public', 'models', 'photo_heads.json'), 'utf8'))

const f32 = (b64) => {
  const buf = Buffer.from(b64, 'base64')
  return new Float32Array(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength))
}
const cosine = (a, b) => {
  let ab = 0, aa = 0, bb = 0
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
  return ab / Math.sqrt(aa * bb)
}
const maxAbs = (a, b) => {
  let m = 0
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]))
  return m
}
const stats = (xs) => ({ min: Math.min(...xs), mean: xs.reduce((s, x) => s + x, 0) / xs.length, max: Math.max(...xs) })
// photo heads, as src/features.py photo_head_features(): z = (emb - mean) / std, linear / logistic
function headOutputs(v) {
  const z = Array.from(v, (x, i) => (x - heads.mean[i]) / heads.std[i])
  const out = {}
  for (const [name, h] of Object.entries(heads.heads)) {
    let s = h.b
    for (let i = 0; i < z.length; i++) s += z[i] * h.w[i]
    out[name] = h.type === 'logistic' ? 1 / (1 + Math.exp(-s)) : s
  }
  return out
}

let ort
if (backend === 'web') {
  ort = await import('onnxruntime-web') // Node resolves this to the WASM build (dist/ort.node.min.mjs)
  ort.env.wasm.numThreads = 1 // like a page that is not cross-origin isolated
} else {
  ort = await import('onnxruntime-node')
}
const modelPath = path.join(web, 'public', 'models', 'dinov2-small-int8.onnx')
const session = await ort.InferenceSession.create(backend === 'web' ? new Uint8Array(fs.readFileSync(modelPath)) : modelPath)
async function embed(chw) {
  const out = await session.run({ pixel_values: new ort.Tensor('float32', chw, [1, 3, 224, 224]) })
  return poolTokens(out.last_hidden_state.data)
}

const res = { jsB1: [], jsNpz: [], jsB1Abs: [], jsNpzAbs: [], pyNpz: [], pixDiff: [], pixMax: [], tensorAbs: [], tensorBad: [], rawB1: [], rawB1Abs: [], ms: [] }
const headPairs = { 'JS (jpeg-js) vs Python batch-1': [], 'JS (jpeg-js) vs npz': [], 'Python batch-1 vs npz': [], 'PIL pixels -> JS vs Python batch-1': [], 'PIL pixels -> JS vs npz': [] }
const addHeads = (key, a, b) => headPairs[key].push([headOutputs(a), headOutputs(b)])
for (const row of rows) {
  const b1 = f32(row.emb_b1)
  const npz = f32(row.emb_npz)
  res.pyNpz.push(cosine(b1, npz))
  addHeads('Python batch-1 vs npz', b1, npz)

  // 1) the full JS path: jpeg-js decode -> preprocess -> ORT -> poolTokens
  const img = jpeg.decode(fs.readFileSync(path.join(imgDir, row.file)), { useTArray: true, formatAsRGBA: true, maxMemoryUsageInMB: 1024 })
  const t0 = performance.now()
  const chw = preprocess(new Uint8ClampedArray(img.data.buffer, img.data.byteOffset, img.data.length), img.width, img.height)
  res.ms.push(performance.now() - t0)
  const v = await embed(chw)
  res.jsB1.push(cosine(v, b1)); res.jsB1Abs.push(maxAbs(v, b1))
  res.jsNpz.push(cosine(v, npz)); res.jsNpzAbs.push(maxAbs(v, npz))
  addHeads('JS (jpeg-js) vs Python batch-1', v, b1)
  addHeads('JS (jpeg-js) vs npz', v, npz)

  // 2) PIL-decoded pixels -> the same preprocess: isolates the resize from the JPEG decoder
  if (rawDir) {
    const raw = fs.readFileSync(path.join(rawDir, `${row.id}.rgb`))
    const w = raw.readUInt32LE(0), h = raw.readUInt32LE(4)
    const rgb = raw.subarray(8)
    const rgba = new Uint8ClampedArray(w * h * 4)
    for (let i = 0, j = 0; i < w * h; i++, j += 3) {
      rgba[i * 4] = rgb[j]; rgba[i * 4 + 1] = rgb[j + 1]; rgba[i * 4 + 2] = rgb[j + 2]; rgba[i * 4 + 3] = 255
    }
    if (w === img.width && h === img.height) {
      let sum = 0, mx = 0
      for (let i = 0; i < w * h * 4; i++) {
        if ((i & 3) === 3) continue
        const d = Math.abs(rgba[i] - img.data[i]); sum += d; mx = Math.max(mx, d)
      }
      res.pixDiff.push(sum / (w * h * 3)); res.pixMax.push(mx)
    }
    const pyBuf = fs.readFileSync(path.join(rawDir, `${row.id}.chw`))
    const py = new Float32Array(pyBuf.buffer.slice(pyBuf.byteOffset, pyBuf.byteOffset + pyBuf.byteLength))
    const mine = preprocess(rgba, w, h)
    let bad = 0
    for (let i = 0; i < mine.length; i++) if (mine[i] !== py[i]) bad++
    res.tensorAbs.push(maxAbs(mine, py)); res.tensorBad.push(bad)
    const vr = await embed(mine)
    res.rawB1.push(cosine(vr, b1)); res.rawB1Abs.push(maxAbs(vr, b1))
    addHeads('PIL pixels -> JS vs Python batch-1', vr, b1)
    addHeads('PIL pixels -> JS vs npz', vr, npz)
  }
}

const fmt = (name, xs, digits = 5) => {
  const s = stats(xs)
  console.log(`${name.padEnd(54)} min ${s.min.toFixed(digits)}  mean ${s.mean.toFixed(digits)}  max ${s.max.toFixed(digits)}`)
}
const runtime = backend === 'web' ? 'onnxruntime-web (WASM, 1 thread)' : 'onnxruntime-node'
console.log(`${rows.length} photos, ${runtime} ${ort.env.versions?.common ?? ''} vs Python onnxruntime ${ref.onnxruntime}, Pillow ${ref.pillow}`)
fmt('cosine  JS (jpeg-js) vs Python batch-1', res.jsB1)
fmt('max|d|  JS (jpeg-js) vs Python batch-1', res.jsB1Abs, 4)
fmt('cosine  JS (jpeg-js) vs npz (batch 32)', res.jsNpz)
fmt('max|d|  JS (jpeg-js) vs npz (batch 32)', res.jsNpzAbs, 4)
fmt('cosine  Python batch-1 vs npz (batch 32)', res.pyNpz)
fmt('preprocess ms (jpeg-js pixels)', res.ms, 1)
if (rawDir) {
  fmt('tensor  PIL pixels -> JS preprocess vs PIL: max|d|', res.tensorAbs, 7)
  fmt('tensor  values that differ (of 150528)', res.tensorBad, 0)
  fmt('cosine  PIL pixels -> JS path vs Python batch-1', res.rawB1, 6)
  fmt('max|d|  PIL pixels -> JS path vs Python batch-1', res.rawB1Abs, 5)
  if (res.pixDiff.length) {
    fmt('decoder jpeg-js vs PIL: mean |d| per channel (0-255)', res.pixDiff, 3)
    fmt('decoder jpeg-js vs PIL: max |d|', res.pixMax, 0)
  }
}
console.log('photo heads: |difference| in appeal score points (0-100 scale) and in flag probabilities (all 12 flags)')
console.log(`  ${''.padEnd(40)} appeal mean / max | flag prob mean / max (worst flag)`)
for (const [key, pairs] of Object.entries(headPairs)) {
  if (!pairs.length) continue
  let paw = 0, pawSum = 0, prob = 0, probSum = 0, nProb = 0, worst = ''
  for (const [a, b] of pairs) {
    for (const name of Object.keys(a)) {
      const d = Math.abs(a[name] - b[name])
      if (heads.heads[name].type === 'linear') { paw = Math.max(paw, d); pawSum += d } else {
        probSum += d; nProb++
        if (d > prob) { prob = d; worst = name }
      }
    }
  }
  console.log(`  ${key.padEnd(40)} ${(pawSum / pairs.length).toFixed(2).padStart(5)} / ${paw.toFixed(2).padStart(5)} | ${(probSum / nProb).toFixed(4)} / ${prob.toFixed(3)} (${worst})`)
}
