// In-browser photo embedding with the quantized DINOv2-small ONNX model.
// Must give the same vectors as src/embed_images.py (the linear heads were trained on those):
//   PIL convert("RGB") -> BICUBIC resize, shortest edge 256 -> centre crop 224 -> /255 -> ImageNet mean/std,
//   output = [CLS token, mean of the 256 patch tokens] = 768 floats.
// preprocess() is a line-by-line port of Pillow's Resample.c (8-bit path), so on the same RGB pixels it
// returns the exact same tensor as Python. Checked by web/tools/embed-parity.mjs and web/tools/embed-check.html.
import type { InferenceSession } from 'onnxruntime-web'

export const EMBED_DIM = 768
export const MODEL_URL = '/models/dinov2-small-int8.onnx'

const CROP = 224
const SHORT_EDGE = 256
const TOKENS = 257 // 1 CLS + 16 x 16 patches
const HIDDEN = 384
// numpy does this arithmetic in float32; Math.fround reproduces it bit for bit.
const MEAN = [0.485, 0.456, 0.406].map(Math.fround)
const STD = [0.229, 0.224, 0.225].map(Math.fround)

// ---------- Pillow BICUBIC resample (libImaging/Resample.c), 8 bits per channel ----------

const PRECISION_BITS = 32 - 8 - 2
const ONE = 1 << PRECISION_BITS
const HALF = 1 << (PRECISION_BITS - 1)

function bicubicFilter(x: number): number {
  const a = -0.5
  if (x < 0) x = -x
  if (x < 1) return ((a + 2) * x - (a + 3)) * x * x + 1
  if (x < 2) return (((x - 5) * x + 8) * x - 4) * a
  return 0
}

interface Coeffs {
  ksize: number
  bounds: Int32Array // per output pixel: first input index, number of taps
  kk: Int32Array // fixed-point weights, ksize per output pixel
}

// precompute_coeffs() + normalize_coeffs_8bpc() for box (0, inSize), bicubic support 2.
function precomputeCoeffs(inSize: number, outSize: number): Coeffs {
  const scale = inSize / outSize
  const filterscale = scale < 1 ? 1 : scale
  const support = 2 * filterscale // widens with the downscale factor = antialiasing
  const ksize = Math.ceil(support) * 2 + 1
  const ss = 1 / filterscale
  const bounds = new Int32Array(outSize * 2)
  const kk = new Int32Array(outSize * ksize)
  const k = new Float64Array(ksize)
  for (let xx = 0; xx < outSize; xx++) {
    const center = (xx + 0.5) * scale
    let xmin = Math.trunc(center - support + 0.5)
    if (xmin < 0) xmin = 0
    let xmax = Math.trunc(center + support + 0.5)
    if (xmax > inSize) xmax = inSize
    xmax -= xmin
    let ww = 0
    for (let x = 0; x < xmax; x++) {
      const w = bicubicFilter((x + xmin - center + 0.5) * ss)
      k[x] = w
      ww += w
    }
    for (let x = 0; x < xmax; x++) {
      const w = ww !== 0 ? k[x] / ww : k[x]
      kk[xx * ksize + x] = w < 0 ? Math.trunc(-0.5 + w * ONE) : Math.trunc(0.5 + w * ONE)
    }
    bounds[xx * 2] = xmin
    bounds[xx * 2 + 1] = xmax
  }
  return { ksize, bounds, kk }
}

function clip8(acc: number): number {
  const v = acc >> PRECISION_BITS
  return v < 0 ? 0 : v > 255 ? 255 : v
}

/** Python's round(): halves go to the even neighbour. */
function pyRound(x: number): number {
  const f = Math.floor(x)
  const d = x - f
  if (d > 0.5) return f + 1
  if (d < 0.5) return f
  return f % 2 === 0 ? f : f + 1
}

// Accumulation is int32 like Pillow's C code (Math.imul / |0 keep V8 on integer ops; no overflow:
// 255 * 2^22 * sum|w| < 2^31).

// Horizontal pass for output columns [left, left + CROP) of rows [rowFirst, rowFirst + rows): RGBA -> RGB.
function horizontalPass(rgba: Uint8ClampedArray, width: number, rowFirst: number, rows: number, left: number, c: Coeffs, tmp: Uint8Array): void {
  const { ksize, bounds, kk } = c
  let o = 0
  for (let y = 0; y < rows; y++) {
    const rowBase = (y + rowFirst) * width * 4
    for (let xx = left; xx < left + CROP; xx++) {
      const xmax = bounds[xx * 2 + 1]
      const kb = xx * ksize
      let p = rowBase + bounds[xx * 2] * 4
      let s0 = HALF
      let s1 = HALF
      let s2 = HALF
      for (let x = 0; x < xmax; x++, p += 4) {
        const w = kk[kb + x]
        s0 = (s0 + Math.imul(rgba[p], w)) | 0
        s1 = (s1 + Math.imul(rgba[p + 1], w)) | 0
        s2 = (s2 + Math.imul(rgba[p + 2], w)) | 0
      }
      tmp[o++] = clip8(s0)
      tmp[o++] = clip8(s1)
      tmp[o++] = clip8(s2)
    }
  }
}

// Crop columns without a horizontal resize (width already right).
function copyColumns(rgba: Uint8ClampedArray, width: number, rowFirst: number, rows: number, left: number, tmp: Uint8Array): void {
  let o = 0
  for (let y = 0; y < rows; y++) {
    let p = ((y + rowFirst) * width + left) * 4
    for (let x = 0; x < CROP; x++, p += 4) {
      tmp[o++] = rgba[p]
      tmp[o++] = rgba[p + 1]
      tmp[o++] = rgba[p + 2]
    }
  }
}

// Vertical pass for output rows [top, top + CROP); tmp row 0 is input row rowFirst. RGB -> RGB.
function verticalPass(tmp: Uint8Array, rowFirst: number, top: number, c: Coeffs, crop: Uint8Array): void {
  const { ksize, bounds, kk } = c
  const stride = CROP * 3
  let o = 0
  for (let yy = top; yy < top + CROP; yy++) {
    const ymax = bounds[yy * 2 + 1]
    const kb = yy * ksize
    const base = (bounds[yy * 2] - rowFirst) * stride
    for (let xx = 0; xx < stride; xx += 3) {
      let p = base + xx
      let s0 = HALF
      let s1 = HALF
      let s2 = HALF
      for (let y = 0; y < ymax; y++, p += stride) {
        const w = kk[kb + y]
        s0 = (s0 + Math.imul(tmp[p], w)) | 0
        s1 = (s1 + Math.imul(tmp[p + 1], w)) | 0
        s2 = (s2 + Math.imul(tmp[p + 2], w)) | 0
      }
      crop[o++] = clip8(s0)
      crop[o++] = clip8(s1)
      crop[o++] = clip8(s2)
    }
  }
}

// HWC uint8 -> CHW float32: (x / 255 - mean) / std, each step rounded to float32 like numpy.
function normalize(crop: Uint8Array): Float32Array {
  const plane = CROP * CROP
  const out = new Float32Array(3 * plane)
  const f = Math.fround
  for (let c = 0; c < 3; c++) {
    const m = MEAN[c]
    const d = STD[c]
    const o = c * plane
    for (let i = 0; i < plane; i++) out[o + i] = f(f(f(crop[i * 3 + c] / 255) - m) / d)
  }
  return out
}

/**
 * RGBA pixels (row-major, 4 bytes per pixel, alpha ignored like PIL's convert("RGB"))
 * -> float32 CHW tensor 3 x 224 x 224, exactly as src/embed_images.py prepares it.
 * Only the pixels inside the centre crop are computed; each one goes through the same two
 * passes (horizontal into 8 bits, then vertical) as Pillow, so the numbers are identical.
 */
export function preprocess(rgba: Uint8ClampedArray, width: number, height: number): Float32Array {
  if (!(width >= 1 && height >= 1) || rgba.length < width * height * 4) throw new Error('preprocess: bad image size')
  const s = SHORT_EDGE / Math.min(width, height)
  const outW = Math.max(CROP, pyRound(width * s))
  const outH = Math.max(CROP, pyRound(height * s))
  const left = Math.floor((outW - CROP) / 2)
  const top = Math.floor((outH - CROP) / 2)
  // Pillow skips a pass when that side keeps its size.
  const vert = outH !== height ? precomputeCoeffs(height, outH) : null
  const rowFirst = vert ? vert.bounds[top * 2] : top
  const rowLast = vert ? vert.bounds[(top + CROP - 1) * 2] + vert.bounds[(top + CROP - 1) * 2 + 1] : top + CROP
  const rows = rowLast - rowFirst
  const tmp = new Uint8Array(rows * CROP * 3)
  if (outW !== width) horizontalPass(rgba, width, rowFirst, rows, left, precomputeCoeffs(width, outW), tmp)
  else copyColumns(rgba, width, rowFirst, rows, left, tmp)
  let crop = tmp
  if (vert) {
    crop = new Uint8Array(CROP * CROP * 3)
    verticalPass(tmp, rowFirst, top, vert, crop)
  }
  return normalize(crop)
}

/** last_hidden_state of one image (257 x 384, row-major) -> [CLS, mean of patch tokens] (768). */
export function poolTokens(hidden: Float32Array): Float32Array {
  if (hidden.length < TOKENS * HIDDEN) throw new Error('poolTokens: expected 257 x 384 values')
  const out = new Float32Array(EMBED_DIM)
  out.set(hidden.subarray(0, HIDDEN), 0)
  const sum = new Float64Array(HIDDEN)
  for (let t = 1; t < TOKENS; t++) {
    const base = t * HIDDEN
    for (let c = 0; c < HIDDEN; c++) sum[c] += hidden[base + c]
  }
  for (let c = 0; c < HIDDEN; c++) out[HIDDEN + c] = sum[c] / (TOKENS - 1)
  return out
}

// ---------- browser side: decode, ONNX Runtime Web session ----------

type Ort = typeof import('onnxruntime-web/wasm')

let ortPromise: Promise<{ ort: Ort; session: InferenceSession }> | null = null
let queue: Promise<unknown> = Promise.resolve()

async function createSession(): Promise<{ ort: Ort; session: InferenceSession }> {
  // Loaded on first use so the ~0.4 MB runtime and the WASM file stay out of the first page load.
  // The ?url imports make Vite serve (dev) or emit with a hash (build) the runtime's own .mjs/.wasm,
  // and wasmPaths points ONNX Runtime at them, so nothing depends on Vite's dependency pre-bundling.
  const [ort, wasmUrl, mjsUrl] = await Promise.all([
    import('onnxruntime-web/wasm'),
    import('onnxruntime-web/ort-wasm-simd-threaded.wasm?url'),
    import('onnxruntime-web/ort-wasm-simd-threaded.mjs?url'),
  ])
  ort.env.wasm.wasmPaths = { wasm: wasmUrl.default, mjs: mjsUrl.default }
  // Threads need SharedArrayBuffer, i.e. a cross-origin isolated page (COOP + COEP headers).
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1
  const session = await ort.InferenceSession.create(MODEL_URL, {
    executionProviders: ['wasm'],
    graphOptimizationLevel: 'all',
  })
  return { ort, session }
}

function getSession(): Promise<{ ort: Ort; session: InferenceSession }> {
  if (!ortPromise) {
    ortPromise = createSession().catch((err: unknown) => {
      ortPromise = null // allow a retry after a failed load
      throw err
    })
  }
  return ortPromise
}

/** Starts downloading the model and the runtime (optional; embedImage does it on first use). */
export async function loadEmbedder(): Promise<void> {
  await getSession()
}

async function toRgba(src: Blob | HTMLImageElement | ImageBitmap): Promise<{ data: Uint8ClampedArray; width: number; height: number }> {
  let bitmap: ImageBitmap
  let owned = false
  if (typeof ImageBitmap !== 'undefined' && src instanceof ImageBitmap) {
    bitmap = src
  } else {
    if (typeof HTMLImageElement !== 'undefined' && src instanceof HTMLImageElement && !src.complete) await src.decode()
    // colorSpaceConversion 'none': raw decoded values, like PIL, which ignores ICC profiles.
    // EXIF orientation is applied (browser default), so a phone photo is embedded upright.
    bitmap = await createImageBitmap(src, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' })
    owned = true
  }
  try {
    const { width, height } = bitmap
    if (!width || !height) throw new Error('embedImage: empty image')
    let ctx: OffscreenCanvasRenderingContext2D | CanvasRenderingContext2D | null
    if (typeof OffscreenCanvas !== 'undefined') {
      ctx = new OffscreenCanvas(width, height).getContext('2d', { willReadFrequently: true })
    } else {
      const canvas = document.createElement('canvas')
      canvas.width = width
      canvas.height = height
      ctx = canvas.getContext('2d', { willReadFrequently: true })
    }
    if (!ctx) throw new Error('embedImage: no 2D canvas')
    ctx.drawImage(bitmap, 0, 0)
    return { data: ctx.getImageData(0, 0, width, height).data, width, height }
  } finally {
    if (owned) bitmap.close()
  }
}

type Ready = ReturnType<typeof getSession>

function startSession(): Ready {
  const ready = getSession()
  ready.catch(() => undefined) // the caller awaits it later; this only avoids an "unhandled rejection" report meanwhile
  return ready
}

async function runModel(pixels: Float32Array, ready: Ready): Promise<Float32Array> {
  const { ort, session } = await ready
  // One run at a time on the shared session.
  const job = queue.then(async () => {
    const input = new ort.Tensor('float32', pixels, [1, 3, CROP, CROP])
    const result = await session.run({ pixel_values: input })
    const hidden = result.last_hidden_state
    try {
      return poolTokens(hidden.data as Float32Array)
    } finally {
      hidden.dispose()
    }
  })
  queue = job.catch(() => undefined)
  return job
}

/** Photo -> 768-d DINOv2 vector (CLS + mean patch token), matching src/embed_images.py. */
export async function embedImage(src: Blob | HTMLImageElement | ImageBitmap): Promise<Float32Array> {
  const ready = startSession() // download the model while the photo is decoded and resized
  const { data, width, height } = await toRgba(src)
  return runModel(preprocess(data, width, height), ready)
}

/** Same as embedImage for pixels that are already decoded (RGBA, row-major, e.g. from getImageData). */
export async function embedRgba(rgba: Uint8ClampedArray, width: number, height: number): Promise<Float32Array> {
  const ready = startSession()
  return runModel(preprocess(rgba, width, height), ready)
}
