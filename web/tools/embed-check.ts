// Browser check for src/ml/embed.ts (dev tool, see embed-check.html).
import { embedImage, embedRgba, EMBED_DIM } from '../src/ml/embed'

interface Row { id: string; file: string; size: [number, number]; emb_npz: string; emb_b1: string }

const out = document.getElementById('out') as HTMLPreElement
const lines: string[] = []
const log = (s: string) => {
  lines.push(s)
  out.textContent = lines.join('\n')
}

const f32 = (b64: string) => {
  const bin = atob(b64)
  const bytes = new Uint8Array(bin.length)
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i)
  return new Float32Array(bytes.buffer)
}
const cosine = (a: Float32Array, b: Float32Array) => {
  let ab = 0, aa = 0, bb = 0
  for (let i = 0; i < a.length; i++) { ab += a[i] * b[i]; aa += a[i] * a[i]; bb += b[i] * b[i] }
  return ab / Math.sqrt(aa * bb)
}
const maxAbs = (a: Float32Array, b: Float32Array) => {
  let m = 0
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]))
  return m
}
const summary = (xs: number[], d = 5) =>
  `min ${Math.min(...xs).toFixed(d)}  mean ${(xs.reduce((s, x) => s + x, 0) / xs.length).toFixed(d)}  max ${Math.max(...xs).toFixed(d)}`

async function main() {
  const ref = (await (await fetch('/tools/parity-ref.json')).json()) as { rows: Row[] }
  const n = Number(new URLSearchParams(location.search).get('n') ?? ref.rows.length)
  const rows = ref.rows.slice(0, n)
  log(`crossOriginIsolated=${globalThis.crossOriginIsolated}  hardwareConcurrency=${navigator.hardwareConcurrency}`)

  const times: number[] = []
  const cosB1: number[] = []
  const cosNpz: number[] = []
  const absB1: number[] = []
  for (const [i, row] of rows.entries()) {
    const blob = await (await fetch(`/tools/parity-images/${row.file}`)).blob()
    const t0 = performance.now()
    const v = await embedImage(blob)
    const ms = performance.now() - t0
    if (v.length !== EMBED_DIM) throw new Error(`length ${v.length}`)
    times.push(ms)
    const b1 = f32(row.emb_b1)
    cosB1.push(cosine(v, b1))
    absB1.push(maxAbs(v, b1))
    cosNpz.push(cosine(v, f32(row.emb_npz)))
    if (i === 0) {
      log(`first image (${row.file}, ${row.size.join('x')}): ${ms.toFixed(0)} ms incl. runtime + model load`)
      log(`first values: ${Array.from(v.slice(0, 6), (x) => x.toFixed(4)).join(', ')}`)
      log(`python b1:    ${Array.from(b1.slice(0, 6), (x) => x.toFixed(4)).join(', ')}`)
    }
  }
  const warm = times.slice(1).sort((a, b) => a - b)
  if (warm.length) log(`warm per image (${warm.length}): median ${warm[warm.length >> 1].toFixed(0)} ms, mean ${(warm.reduce((s, x) => s + x, 0) / warm.length).toFixed(0)} ms`)
  log(`cosine vs Python batch-1:   ${summary(cosB1)}`)
  log(`max|d| vs Python batch-1:   ${summary(absB1, 4)}`)
  log(`cosine vs npz (batch 32):   ${summary(cosNpz)}`)

  // The other two input types take the same path after decoding.
  const url = `/tools/parity-images/${rows[0].file}`
  const img = new Image()
  img.src = url
  await img.decode()
  const vImg = await embedImage(img)
  const bmp = await createImageBitmap(await (await fetch(url)).blob(), { colorSpaceConversion: 'none' })
  const vBmp = await embedImage(bmp)
  const b1 = f32(rows[0].emb_b1)
  log(`HTMLImageElement input: cosine ${cosine(vImg, b1).toFixed(5)}; ImageBitmap input: cosine ${cosine(vBmp, b1).toFixed(5)}`)

  // ?raw=1: tools/parity-raw/<id>.rgb (PIL-decoded pixels from make_parity_ref.py, local only) separate
  // the JPEG decoder from the model runtime.
  if (new URLSearchParams(location.search).get('raw')) {
    const pixMean: number[] = []
    const pixMax: number[] = []
    const pixSame: number[] = []
    const cosRaw: number[] = []
    for (const row of rows) {
      const res = await fetch(`/tools/parity-raw/${row.id}.rgb`)
      if (!res.ok || (res.headers.get('content-type') ?? '').includes('html')) continue // missing file -> SPA fallback page
      const buf = new Uint8Array(await res.arrayBuffer())
      const dv = new DataView(buf.buffer)
      const w = dv.getUint32(0, true)
      const h = dv.getUint32(4, true)
      const pil = new Uint8ClampedArray(w * h * 4)
      for (let i = 0, j = 8; i < w * h; i++, j += 3) {
        pil[i * 4] = buf[j]; pil[i * 4 + 1] = buf[j + 1]; pil[i * 4 + 2] = buf[j + 2]; pil[i * 4 + 3] = 255
      }
      // the browser's decode, same calls as embed.ts
      const bm = await createImageBitmap(await (await fetch(`/tools/parity-images/${row.file}`)).blob(), { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
      const bw = bm.width
      const bh = bm.height
      const ctx = new OffscreenCanvas(bw, bh).getContext('2d', { willReadFrequently: true })!
      ctx.drawImage(bm, 0, 0)
      const mine = ctx.getImageData(0, 0, bw, bh).data
      bm.close()
      if (bw === w && bh === h) {
        let sum = 0, mx = 0, same = 0
        for (let i = 0; i < mine.length; i++) {
          if ((i & 3) === 3) continue
          const d = Math.abs(mine[i] - pil[i])
          sum += d; mx = Math.max(mx, d); if (d === 0) same++
        }
        pixMean.push(sum / (w * h * 3)); pixMax.push(mx); pixSame.push(same / (w * h * 3))
      }
      cosRaw.push(cosine(await embedRgba(pil, w, h), f32(row.emb_b1)))
    }
    if (cosRaw.length) {
      log(`raw (${cosRaw.length} photos): PIL pixels -> embedRgba vs Python batch-1 cosine: ${summary(cosRaw, 6)}`)
      log(`raw: browser decode vs PIL decode, mean |d| per channel: ${summary(pixMean, 3)}; max |d|: ${summary(pixMax, 0)}; share identical: ${summary(pixSame, 4)}`)
    } else log('raw: no tools/parity-raw files found')
  }
  log('done')
  ;(window as unknown as { __embedCheck: unknown }).__embedCheck = { done: true, text: lines.join('\n') }
}

main().catch((err: unknown) => {
  log(`ERROR: ${err instanceof Error ? err.stack ?? err.message : String(err)}`)
  ;(window as unknown as { __embedCheck: unknown }).__embedCheck = { done: true, error: String(err), text: lines.join('\n') }
})
