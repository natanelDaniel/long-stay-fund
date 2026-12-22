// Records a DRAFT demo video of the Long Stay Fund site (PetFinder.my AI Fur Good entry), and its stills.
// Everything stays on this PC: the site is served from web/dist by a `vite preview` this script starts on
// 127.0.0.1, it is driven in a separate headless Chrome with a temporary profile (never your own Chrome),
// the voice is synthesized offline (Kokoro-82M through web/tools/tts_kokoro.py, or the Windows SAPI voice),
// and the outputs are written under writeup/. The only network requests are the site's own: localhost,
// plus the web fonts the site loads from fontshare.
//
//   node web/tools/record-demo.mjs            video:  writeup/video/demo-draft.mp4, demo-draft.srt, narration-draft.wav
//   node web/tools/record-demo.mjs --stills   stills: writeup/screenshots/01-feed.png ... 07-funds.png, writeup/cover.png
//   node web/tools/record-demo.mjs --all      both, one after the other (one Chrome at a time)
//   node web/tools/record-demo.mjs --plan     only synthesize the narration and print the scene timing
//
// Options:
//   --tts kokoro | sapi               voice engine (default kokoro). Kokoro needs Python with kokoro-onnx (PYTHON,
//                                     else the repo's .venv) and its model files in ~/.cache/kokoro-onnx (KOKORO_DIR):
//                                     see web/tools/tts_kokoro.py. sapi is the basic offline Windows voice.
//   --voice af_heart                  voice (default af_heart, a US English voice; am_michael is a US male voice).
//                                     With --tts sapi: default "Microsoft Zira Desktop", else the first English voice.
//   --speed 1                         Kokoro speed. Keep 1: if the video runs over 3:00, shorten the script instead.
//   --rate 0                          SAPI rate, the same rule.
//   --photo <file>                    rescuer photo for the listing doctor, a file in web/public/demo/photos
//   --scenes 3,4                      record only these scenes, to writeup/video/demo-partial.* (quick checks)
//   --build | --no-build              force or skip `npm run build` (default: only if web/dist is older than the sources)
//   --port 4175                       port for the preview server this script starts (it refuses a port in use)
//   --scale 2                         device scale factor of the stills (2 gives 2560 x 1440 PNGs)
//   --keep-frames                     keep the temporary frame folder (debugging)
//   --force                           record even if the narration is longer than 3:00
//
// How: each scene's narration (the > quoted lines of writeup/VIDEO_SCRIPT.md, one clip per sentence) is
// synthesized first and timed; the scene then drives the page while it speaks, so it lasts its narration plus
// about 0.4 s (longer only if the page has to wait, for example for the photo model). Page.startScreencast
// frames go to a temporary folder (at most one per 1/30 s slot), and ffmpeg assembles a constant 30 fps
// H.264 MP4 with the narration and captions burned in from the SRT this script writes.
import { spawn, spawnSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { fileURLToPath } from 'node:url'

// ---------- configuration ----------

const HERE = path.dirname(fileURLToPath(import.meta.url))
const WEB = path.resolve(HERE, '..')
const REPO = path.resolve(WEB, '..')
const SCRIPT_MD = path.join(REPO, 'writeup', 'VIDEO_SCRIPT.md')
const VIDEO_DIR = path.join(REPO, 'writeup', 'video')
const SHOTS_DIR = path.join(REPO, 'writeup', 'screenshots')
const COVER_PNG = path.join(REPO, 'writeup', 'cover.png')
const PETS_JSON = path.join(WEB, 'public', 'demo', 'pets.json')
const PHOTOS_DIR = path.join(WEB, 'public', 'demo', 'photos')
const CHROME = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const FFMPEG = process.env.FFMPEG ?? findFfmpeg()
const FFPROBE = FFMPEG.replace(/ffmpeg(\.exe)?$/i, 'ffprobe$1')

/** ffmpeg from PATH, else from winget's Gyan.FFmpeg package (winget does not put it on an open shell's PATH). */
function findFfmpeg() {
  const which = spawnSync(process.platform === 'win32' ? 'where' : 'which', ['ffmpeg'], { encoding: 'utf8', windowsHide: true })
  if (which.status === 0 && which.stdout.trim()) return which.stdout.split(/\r?\n/)[0].trim()
  const packages = path.join(process.env.LOCALAPPDATA ?? '', 'Microsoft', 'WinGet', 'Packages')
  if (process.env.LOCALAPPDATA && fs.existsSync(packages)) {
    for (const pkg of fs.readdirSync(packages).filter((d) => d.startsWith('Gyan.FFmpeg'))) {
      for (const build of fs.readdirSync(path.join(packages, pkg))) {
        const exe = path.join(packages, pkg, build, 'bin', 'ffmpeg.exe')
        if (fs.existsSync(exe)) return exe
      }
    }
  }
  return 'ffmpeg'
}

const W = 1280
const H = 720
const FPS = 30
const MAX_TOTAL_S = 180
const LEAD_MS = 150 // a scene's first sentence starts this long after its first frame
const GAP_MS = 300 // pause between two sentences of a scene
const TAIL_MS = 300 // a scene ends this long after its last sentence (with the lead: about 0.45 s)
const END_HOLD_MS = 1500 // the end card stays up a little longer
// A dog seen from the side: "Face visible" and "Eyes visible" fail, which the narration's "a face that is hard
// to see" describes.
const DEFAULT_PHOTO = '6a5fc85cc.webp'
// The adoption fee the rescuer enters. With this photo the doctor's top suggestion is then "Waive the adoption fee"
// (about 5 days sooner); the video applies it, and the care goal stays put because it is already capped by the
// standard listing (no fee). The site with this photo and 3 years: about 86 days with the fee, 81 without, care
// goal RM 218 both times.
const FEE_RM = 100
const END_TITLE = 'Long Stay Fund'
const END_LINE = 'Live demo, code and notebook: links in the writeup'
// The hosts allow PetFinder.my photos in the demo and the video with proper credit (competition forum, Dec 2026).
const END_CREDIT = 'Pet photos and listings: PetFinder.my, from the competition’s data, shown with the hosts’ permission.'
// libass style of the burned-in captions. Sizes are in the 384 x 288 space ffmpeg gives SRT files, which is
// scaled 2.5 times at 720p: FontSize 12 = 30 px, MarginV 14 = 35 px from the bottom, MarginL/R 24 = 80 px.
// BorderStyle 4 draws one box behind the whole caption in BackColour (alpha 48: about 72 % opaque).
const CAPTION_STYLE = [
  'FontName=Segoe UI Semibold',
  'FontSize=12',
  'PrimaryColour=&H00FFFFFF',
  'BackColour=&H48000000',
  'OutlineColour=&H48000000',
  'BorderStyle=4',
  'Outline=4',
  'Shadow=0',
  'MarginV=14',
  'MarginL=24',
  'MarginR=24',
  'Alignment=2',
  'WrapStyle=0',
].join(',')
// Words each voice reads badly; the captions keep the written form. Checked with the phonemes tts_kokoro.py
// prints: Kokoro drops the dot of PetFinder.my and says "ring-jit" for ringgit (the Malay word has a hard g),
// but spells AUC and says DuitNow well as written ("A U C" would make its A the article "uh").
const SAY_AS = {
  kokoro: [
    [/PetFinder\.my/g, 'Pet Finder dot my'],
    [/\bringgit\b/g, 'ring-git'],
  ],
  sapi: [
    [/PetFinder\.my/g, 'Pet Finder dot my'],
    [/DuitNow/g, 'Duit Now'],
    [/\bAUC\b/g, 'A U C'],
    [/\bQR\b/g, 'Q R'],
  ],
}
const sayAs = (text, tts) => SAY_AS[tts].reduce((t, [re, to]) => t.replace(re, to), text)

const USAGE = fs
  .readFileSync(fileURLToPath(import.meta.url), 'utf8')
  .split(/\r?\n/)
  .filter((l, i, a) => l.startsWith('//') && a.slice(0, i).every((x) => x.startsWith('//')))
  .map((l) => l.replace(/^\/\/ ?/, ''))
  .join('\n')

// ---------- small utilities ----------

const sleep = (ms) => new Promise((r) => setTimeout(r, Math.max(0, ms)))
const T0 = Date.now()
const log = (...a) => console.log(`[${((Date.now() - T0) / 1000).toFixed(1).padStart(6)} s]`, ...a)
const easeInOut = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2)
const fmtTime = (ms) => {
  const s = ms / 1000
  return `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`
}

const cleanups = []
const onCleanup = (fn) => cleanups.push(fn)
async function runCleanups() {
  while (cleanups.length) {
    const fn = cleanups.pop()
    try {
      await fn()
    } catch (e) {
      console.error(`cleanup: ${e.message}`)
    }
  }
}

/** Stops a process this script started, with its children. Never called for a process that already exited. */
function killTree(child) {
  if (!child?.pid || child.exitCode !== null || child.signalCode !== null) return
  if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(child.pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true })
  else child.kill('SIGKILL')
}

async function removeDir(dir, tries = 15) {
  for (let i = 0; i < tries; i++) {
    try {
      fs.rmSync(dir, { recursive: true, force: true })
      return true
    } catch {
      await sleep(1000)
    }
  }
  return false
}

function newestMtime(p) {
  if (!fs.existsSync(p)) return 0
  const st = fs.statSync(p)
  if (!st.isDirectory()) return st.mtimeMs
  let m = st.mtimeMs
  for (const e of fs.readdirSync(p)) m = Math.max(m, newestMtime(path.join(p, e)))
  return m
}

// ---------- arguments ----------

function parseArgs(argv) {
  const a = { mode: 'video', tts: 'kokoro', voice: null, speed: 1, rate: 0, photo: null, scenes: null, build: 'auto', port: 4175, scale: 2, keepFrames: false, force: false }
  for (let i = 0; i < argv.length; i++) {
    const k = argv[i]
    const val = () => {
      if (i + 1 >= argv.length) throw new Error(`${k} needs a value`)
      return argv[++i]
    }
    if (k === '--stills') a.mode = 'stills'
    else if (k === '--all') a.mode = 'all'
    else if (k === '--plan') a.mode = 'plan'
    else if (k === '--tts') a.tts = val()
    else if (k === '--voice') a.voice = val()
    else if (k === '--speed') a.speed = Number(val())
    else if (k === '--rate') a.rate = Number(val())
    else if (k === '--photo') a.photo = val()
    else if (k === '--scenes') a.scenes = val().split(',').map(Number)
    else if (k === '--build') a.build = 'force'
    else if (k === '--no-build') a.build = 'skip'
    else if (k === '--port') a.port = Number(val())
    else if (k === '--scale') a.scale = Number(val())
    else if (k === '--keep-frames') a.keepFrames = true
    else if (k === '--force') a.force = true
    else if (k === '--help' || k === '-h') {
      console.log(USAGE)
      process.exit(0)
    } else throw new Error(`unknown option ${k} (see --help)`)
  }
  if (!(a.tts in SAY_AS)) throw new Error(`--tts must be ${Object.keys(SAY_AS).join(' or ')}`)
  a.voice ??= a.tts === 'kokoro' ? 'af_heart' : 'Microsoft Zira Desktop'
  if (!Number.isInteger(a.rate) || a.rate < -10 || a.rate > 10) throw new Error('--rate must be an integer from -10 to 10')
  if (!(a.speed >= 0.5 && a.speed <= 2)) throw new Error('--speed must be from 0.5 to 2')
  return a
}

// ---------- pets (the same ranking as web/src/lib/data.tsx, for a fresh profile: nothing sponsored yet) ----------

function fixText(s) {
  const codes = [...s].map((c) => c.charCodeAt(0))
  if (!codes.some((c) => c > 0x7f) || codes.some((c) => c > 0xff)) return s
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(Uint8Array.from(codes))
  } catch {
    return s
  }
}

/** Port of cleanName() in web/src/lib/format.ts. */
function cleanName(raw) {
  let s = fixText(raw || '')
  s = s.replace(/\*[^*]*\*/g, ' ')
  s = s.replace(/\([^)]*\)/g, ' ')
  s = s.replace(/\s+[A-Z]{0,2}\d[\d-]{3,}\s*$/, ' ')
  s = s.replace(/\s{2,}/g, ' ').trim()
  return s || 'No name yet'
}

const needOf = (p) => (Number.isFinite(p.needScore) ? p.needScore : p.pLongStay)
const rankPets = (pets) => [...pets].sort((a, b) => needOf(b) - needOf(a) || b.pLongStay - a.pLongStay)

function pickPhoto(arg, pets) {
  const file = arg ? (path.isAbsolute(arg) ? arg : fs.existsSync(path.resolve(arg)) ? path.resolve(arg) : path.join(PHOTOS_DIR, arg)) : path.join(PHOTOS_DIR, DEFAULT_PHOTO)
  if (!fs.existsSync(file)) throw new Error(`photo not found: ${file}`)
  const id = path.basename(file).replace(/\.[^.]+$/, '')
  const pet = pets.find((p) => p.id === id)
  const type = pet?.type ?? 1 // the form starts on Dog
  return { file, type, name: type === 2 ? 'Mimi' : 'Coco' }
}

// ---------- narration ----------

/** The > quoted lines of each "## N. Title (m:ss-m:ss)" section, split into sentences. */
function loadNarration(pet) {
  const md = fs.readFileSync(SCRIPT_MD, 'utf8')
  const scenes = []
  let cur = null
  for (const raw of md.split(/\r?\n/)) {
    const line = raw.trim()
    const h = line.match(/^##\s+(\d+)\.\s+(.*?)\s*(?:\((\d+):(\d+)\s*[-–]\s*(\d+):(\d+)\))?$/)
    if (h) {
      const budgetS = h[3] ? Number(h[5]) * 60 + Number(h[6]) - (Number(h[3]) * 60 + Number(h[4])) : null
      cur = { n: Number(h[1]), title: h[2], budgetS, quote: [] }
      scenes.push(cur)
    } else if (cur && line.startsWith('>')) cur.quote.push(line.replace(/^>\s?/, ''))
  }
  const out = scenes
    .filter((s) => s.quote.length)
    .map((s) => ({
      n: s.n,
      title: s.title,
      budgetS: s.budgetS,
      sentences: s.quote
        .join(' ')
        .replace(/\s+/g, ' ')
        .trim()
        .split(/(?<=[.!?])\s+(?=[A-Z0-9"“[])/)
        .map((text) => {
          return { text: /\[(pet|age)\]/.test(text) ? petSentence(text, pet) : text }
        }),
    }))
  if (!out.length) throw new Error(`no narration found in ${SCRIPT_MD}`)
  return out
}

/** "...why this pet may wait: [pet] is [age] old and ..." filled from the reasons the pet page really shows. */
function petSentence(template, pet) {
  const name = cleanName(pet.name)
  const colon = template.indexOf(':')
  const lead = colon > 0 ? template.slice(0, colon + 1) : `The page explains why ${name} may wait:`
  const clauses = (pet.reasons ?? []).map(reasonClause).filter(Boolean).slice(0, 2)
  if (!clauses.length) return `${lead.replace(/:$/, '').replace('this pet', name)}.`
  return `${lead} ${name} ${clauses.join(', and ')}.`
}

function reasonClause(reason) {
  let m
  if ((m = reason.match(/^Older pets wait longer \((.+)\)$/))) return `is ${m[1]}`
  if ((m = reason.match(/^(Dogs|Cats) with a similar look have waited longer$/))) return `looks like ${m[1].toLowerCase()} that have waited longer`
  if (reason === 'Listed by an individual rescuer') return 'is listed by an individual rescuer'
  if (reason === 'Mixed breed') return 'is a mixed breed'
  if (reason.startsWith('Has an adoption fee')) return 'has an adoption fee'
  return null
}

// ---------- offline speech: Windows SAPI through System.Speech (--tts sapi) ----------

const TTS_PS1 = `param([string]$JobPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Speech
$job = Get-Content -Raw -Encoding UTF8 -LiteralPath $JobPath | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
  $voices = @($s.GetInstalledVoices() | Where-Object { $_.Enabled } | ForEach-Object { $_.VoiceInfo })
  $pick = $voices | Where-Object { $_.Name -eq $job.voice } | Select-Object -First 1
  if (-not $pick) { $pick = $voices | Where-Object { $_.Culture.Name -like 'en-*' } | Select-Object -First 1 }
  if (-not $pick) { throw 'No English SAPI voice is installed.' }
  $s.SelectVoice($pick.Name)
  $s.Rate = [int]$job.rate
  $s.Volume = 100
  $fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(22050, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
  foreach ($item in $job.items) {
    $s.SetOutputToWaveFile($item.path, $fmt)
    $s.Speak([string]$item.text)
  }
  $s.SetOutputToNull()
  Write-Output ('VOICE=' + $pick.Name)
} finally { $s.Dispose() }
`

// ---------- offline speech: Kokoro-82M (the default, web/tools/tts_kokoro.py), and the runner for both engines ----------

const KOKORO_DIR = process.env.KOKORO_DIR ?? path.join(os.homedir(), '.cache', 'kokoro-onnx')
const KOKORO_FILES = { model: 'kokoro-v1.0.onnx', voices: 'voices-v1.0.bin' }

/** PYTHON, else the repo's virtual environment, else python on PATH. */
function findPython() {
  if (process.env.PYTHON) return process.env.PYTHON
  const venv = path.join(REPO, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
  return fs.existsSync(venv) ? venv : 'python'
}

/** Runs one speech job; returns the voice name the engine reports. */
function runTts(tts, { voice, rate, speed }, dir, items) {
  const job = path.join(dir, 'tts.json')
  let cmd
  let argv
  if (tts === 'kokoro') {
    const files = Object.fromEntries(Object.entries(KOKORO_FILES).map(([k, f]) => [k, path.join(KOKORO_DIR, f)]))
    for (const f of Object.values(files)) if (!fs.existsSync(f)) throw new Error(`Kokoro model file missing: ${f} (see web/tools/tts_kokoro.py, or use --tts sapi)`)
    fs.writeFileSync(job, JSON.stringify({ ...files, voice, speed, lang: 'en-us', items }))
    cmd = findPython()
    // -P -E: no current-folder or PYTHON* variables on the module path; the helper only imports installed packages.
    argv = ['-P', '-E', path.join(HERE, 'tts_kokoro.py'), job]
  } else {
    const ps1 = path.join(dir, 'tts.ps1')
    fs.writeFileSync(ps1, TTS_PS1)
    fs.writeFileSync(job, JSON.stringify({ voice, rate, items }))
    cmd = 'powershell.exe'
    argv = ['-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass', '-File', ps1, job]
  }
  const r = spawnSync(cmd, argv, { encoding: 'utf8', windowsHide: true, timeout: 15 * 60_000 })
  if (r.status !== 0) throw new Error(`speech synthesis (${tts}) failed:\n${r.stderr || r.stdout || r.error?.message}`)
  return r.stdout.match(/VOICE=(.+)/)?.[1].trim() ?? voice
}

// Clips already spoken, by engine + voice + speed + text: a re-recording skips the synthesis (Kokoro needs
// minutes of CPU on a slow PC, and a busy CPU makes the page's own photo model slow during the recording).
const TTS_CACHE = path.join(VIDEO_DIR, 'tts-cache')

/** Synthesizes every sentence to its own WAV (or takes it from the cache), trims the silence around it and stores pcm + ms on the sentence. */
function synthesize(scenes, args, dir) {
  const setting = args.tts === 'kokoro' ? args.speed : args.rate
  const items = scenes.flatMap((sc) =>
    sc.sentences.map((s, i) => {
      const say = sayAs(s.text, args.tts)
      const key = createHash('sha256').update(JSON.stringify([args.tts, args.voice, setting, say])).digest('hex').slice(0, 20)
      return { s, say, tmp: path.join(dir, `s${sc.n}-${i}.wav`), cached: path.join(TTS_CACHE, `${args.tts}-${key}.wav`) }
    }),
  )
  const todo = items.filter((it) => !fs.existsSync(it.cached))
  let voice = `${args.tts === 'kokoro' ? 'Kokoro ' : ''}${args.voice}`
  if (todo.length) {
    voice = runTts(args.tts, args, dir, todo.map((it) => ({ path: it.tmp, text: it.say })))
    // Into the cache only after the whole job succeeded, so a failed run never leaves a cut clip behind.
    fs.mkdirSync(TTS_CACHE, { recursive: true })
    for (const it of todo) fs.copyFileSync(it.tmp, it.cached)
  }
  log(`narration: ${items.length - todo.length} of ${items.length} clips from ${path.relative(REPO, TTS_CACHE)}`)
  for (const { s, cached } of items) {
    const wav = readWav(cached)
    s.rate = wav.rate
    s.pcm = trimSilence(wav.pcm, wav.rate)
    s.ms = (s.pcm.length / 2 / wav.rate) * 1000
  }
  if (new Set(items.map(({ s }) => s.rate)).size > 1) throw new Error('narration clips differ in sample rate; delete the tts-cache folder and run again')
  return voice
}

function readWav(file) {
  const b = fs.readFileSync(file)
  if (b.toString('ascii', 0, 4) !== 'RIFF' || b.toString('ascii', 8, 12) !== 'WAVE') throw new Error(`${file} is not a WAV file`)
  let fmt = null
  let pcm = null
  for (let off = 12; off + 8 <= b.length; ) {
    const id = b.toString('ascii', off, off + 4)
    const size = b.readUInt32LE(off + 4)
    if (id === 'fmt ') fmt = { channels: b.readUInt16LE(off + 10), rate: b.readUInt32LE(off + 12), bits: b.readUInt16LE(off + 22) }
    if (id === 'data') pcm = b.subarray(off + 8, Math.min(b.length, off + 8 + size))
    off += 8 + size + (size % 2)
  }
  if (!fmt || !pcm || fmt.channels !== 1 || fmt.bits !== 16) throw new Error(`${file}: expected 16-bit mono PCM`)
  return { rate: fmt.rate, pcm }
}

function trimSilence(pcm, rate, threshold = 300, padMs = 40) {
  const n = pcm.length / 2
  let a = 0
  let b = n - 1
  while (a < n && Math.abs(pcm.readInt16LE(a * 2)) < threshold) a++
  while (b > a && Math.abs(pcm.readInt16LE(b * 2)) < threshold) b--
  const pad = Math.round((rate * padMs) / 1000)
  return pcm.subarray(Math.max(0, a - pad) * 2, (Math.min(n - 1, b + pad) + 1) * 2)
}

function wavFile(pcm, rate) {
  const h = Buffer.alloc(44)
  h.write('RIFF', 0, 'ascii')
  h.writeUInt32LE(36 + pcm.length, 4)
  h.write('WAVEfmt ', 8, 'ascii')
  h.writeUInt32LE(16, 16)
  h.writeUInt16LE(1, 20) // PCM
  h.writeUInt16LE(1, 22) // mono
  h.writeUInt32LE(rate, 24)
  h.writeUInt32LE(rate * 2, 28)
  h.writeUInt16LE(2, 32)
  h.writeUInt16LE(16, 34)
  h.write('data', 36, 'ascii')
  h.writeUInt32LE(pcm.length, 40)
  return Buffer.concat([h, pcm])
}

const plannedMs = (sc, last) =>
  LEAD_MS + sc.sentences.reduce((t, s) => t + s.ms, 0) + GAP_MS * Math.max(0, sc.sentences.length - 1) + TAIL_MS + (last ? END_HOLD_MS : 0)

/** Prints the planned length of each scene; refuses (unless --force) when the whole runs over 3:00. */
function checkPlan(scenes, force) {
  const rows = scenes.map((sc, i) => ({ sc, ms: plannedMs(sc, i === scenes.length - 1) }))
  const total = rows.reduce((t, r) => t + r.ms, 0)
  console.log('Planned scenes (narration + lead/tail):')
  for (const { sc, ms } of rows) {
    const words = sc.sentences.reduce((t, s) => t + s.text.split(/\s+/).length, 0)
    console.log(`  ${sc.n}. ${sc.title.padEnd(16)} ${(ms / 1000).toFixed(1).padStart(5)} s  ${String(words).padStart(3)} words` + (sc.budgetS ? `  (storyboard ${sc.budgetS} s)` : ''))
  }
  console.log(`  total ${fmtTime(total)} (limit 3:00)`)
  if (total > MAX_TOTAL_S * 1000) {
    const over = rows.map((r) => ({ ...r, extra: r.ms / 1000 - (r.sc.budgetS ?? r.ms / 1000) })).sort((a, b) => b.extra - a.extra)
    const worst = over.filter((r) => r.extra > 0)
    const msg =
      `The narration runs ${fmtTime(total)}, ${(total / 1000 - MAX_TOTAL_S).toFixed(1)} s over 3:00. ` +
      (worst.length
        ? `Shorten ${worst.map((r) => `scene ${r.sc.n} (${r.sc.title}, ${r.extra.toFixed(1)} s over its storyboard time)`).join(', then ')}.`
        : 'Shorten the longest scene.') +
      ' The voice is not sped up.'
    if (!force) throw new Error(msg)
    console.log(`WARNING: ${msg}`)
  }
  return total
}

// ---------- build and preview server ----------

function maybeBuild(mode) {
  if (mode === 'skip') return
  const index = path.join(WEB, 'dist', 'index.html')
  const stale = !fs.existsSync(index) || Math.max(...['src', 'public', 'index.html', 'vite.config.ts'].map((f) => newestMtime(path.join(WEB, f)))) > fs.statSync(index).mtimeMs
  if (mode !== 'force' && !stale) return
  log('npm run build')
  const r = spawnSync('npm run build', { cwd: WEB, shell: true, stdio: 'inherit', windowsHide: true })
  if (r.status !== 0) throw new Error('npm run build failed')
}

async function answers(port) {
  try {
    await fetch(`http://127.0.0.1:${port}/`, { signal: AbortSignal.timeout(1500) })
    return true
  } catch {
    return false
  }
}

async function startServer(port) {
  if (await answers(port)) throw new Error(`Port ${port} is already in use. This script only uses a server it starts itself: pass --port <free port>.`)
  const vite = path.join(WEB, 'node_modules', 'vite', 'bin', 'vite.js')
  const child = spawn(process.execPath, [vite, 'preview', '--port', String(port), '--strictPort', '--host', '127.0.0.1'], {
    cwd: WEB,
    stdio: ['ignore', 'pipe', 'pipe'],
    windowsHide: true,
  })
  let out = ''
  child.stdout.on('data', (d) => (out += d))
  child.stderr.on('data', (d) => (out += d))
  for (let i = 0; i < 150; i++) {
    await sleep(200)
    if (child.exitCode !== null) throw new Error(`vite preview exited:\n${out}`)
    if (await answers(port)) {
      log(`preview server (pid ${child.pid}) on http://127.0.0.1:${port}`)
      return child
    }
  }
  killTree(child)
  throw new Error(`vite preview did not answer on port ${port}:\n${out}`)
}

// ---------- Chrome and the DevTools protocol ----------

class Cdp {
  constructor(ws) {
    this.ws = ws
    this.next = 0
    this.pending = new Map()
    this.listeners = new Map()
    ws.onmessage = (ev) => {
      const m = JSON.parse(typeof ev.data === 'string' ? ev.data : Buffer.from(ev.data).toString('utf8'))
      if (m.id !== undefined) {
        const p = this.pending.get(m.id)
        if (!p) return
        this.pending.delete(m.id)
        if (m.error) p.reject(new Error(`${p.method}: ${m.error.message}`))
        else p.resolve(m.result)
      } else if (m.method) for (const fn of this.listeners.get(m.method) ?? []) fn(m.params)
    }
    ws.onclose = () => {
      for (const p of this.pending.values()) p.reject(new Error('Chrome closed the DevTools connection'))
      this.pending.clear()
    }
  }

  static async connect(url) {
    const ws = new WebSocket(url)
    await new Promise((resolve, reject) => {
      ws.onopen = resolve
      ws.onerror = () => reject(new Error(`could not connect to ${url}`))
    })
    return new Cdp(ws)
  }

  send(method, params = {}) {
    return new Promise((resolve, reject) => {
      const id = ++this.next
      this.pending.set(id, { resolve, reject, method })
      this.ws.send(JSON.stringify({ id, method, params }))
    })
  }

  on(method, fn) {
    if (!this.listeners.has(method)) this.listeners.set(method, new Set())
    this.listeners.get(method).add(fn)
    return () => this.listeners.get(method).delete(fn)
  }

  once(method, ms = 15000) {
    return new Promise((resolve, reject) => {
      const off = this.on(method, (p) => {
        off()
        clearTimeout(timer)
        resolve(p)
      })
      const timer = setTimeout(() => {
        off()
        reject(new Error(`timed out waiting for ${method}`))
      }, ms)
    })
  }

  close() {
    try {
      this.ws.close()
    } catch {
      /* already closed */
    }
  }
}

/** A separate headless Chrome with its own temporary profile. Returns the page connection and a stop(). */
async function startChrome() {
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'record-demo-chrome-'))
  const proc = spawn(
    CHROME,
    [
      '--headless=new',
      '--remote-debugging-port=0',
      `--user-data-dir=${profile}`,
      '--no-first-run',
      '--no-default-browser-check',
      '--disable-extensions',
      '--disable-sync',
      '--disable-features=Translate,MediaRouter,OptimizationHints',
      `--window-size=${W},${H}`,
      '--hide-scrollbars',
      '--mute-audio',
      '--force-color-profile=srgb',
      '--disable-background-timer-throttling',
      '--disable-renderer-backgrounding',
      '--disable-backgrounding-occluded-windows',
      'about:blank',
    ],
    { stdio: 'ignore', windowsHide: true },
  )
  const exited = new Promise((resolve) => proc.once('exit', resolve))
  let cdp = null
  const stop = async () => {
    if (cdp) {
      await Promise.race([cdp.send('Browser.close').catch(() => {}), sleep(5000)])
      cdp.close()
    }
    await Promise.race([exited, sleep(5000)])
    killTree(proc) // only if our Chrome is still running
    if (!(await removeDir(profile, 5))) {
      // Helper processes of our Chrome can outlive it for a while; they are the ones started with our profile.
      stopProcessesUsing(profile)
      if (!(await removeDir(profile))) log(`could not remove the temporary Chrome profile ${profile}`)
    }
  }
  try {
    let port
    for (let i = 0; i < 100 && !port; i++) {
      await sleep(300)
      if (proc.exitCode !== null) throw new Error(`headless Chrome exited with code ${proc.exitCode}`)
      try {
        port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0].trim()
      } catch {
        /* not yet */
      }
    }
    if (!port) throw new Error('headless Chrome did not start')
    const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()
    const target = targets.find((t) => t.type === 'page')
    if (!target) throw new Error('headless Chrome has no page')
    cdp = await Cdp.connect(target.webSocketDebuggerUrl)
    const v = await cdp.send('Browser.getVersion')
    log(`${v.product} (headless, pid ${proc.pid}, temporary profile)`)
    return { cdp, stop }
  } catch (e) {
    await stop()
    throw e
  }
}

/** Stops leftover processes whose command line names our own temporary profile (so they can only be ours). */
function stopProcessesUsing(profile) {
  if (process.platform !== 'win32') return
  const needle = path.basename(profile).replace(/[^\w-]/g, '')
  if (!needle.startsWith('record-demo-chrome-')) return
  spawnSync(
    'powershell.exe',
    [
      '-NoProfile',
      '-NonInteractive',
      '-Command',
      `Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'chrome.exe' -and $_.CommandLine -like '*${needle}*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }`,
    ],
    { stdio: 'ignore', windowsHide: true },
  )
}

// ---------- helpers that live in the page (injected into every document) ----------

function pageLib(cursorOn) {
  if (window.__demo) return
  const D = (window.__demo = { cursorOn })
  const ease = (t) => (t < 0.5 ? 4 * t * t * t : 1 - (-2 * t + 2) ** 3 / 2)
  const frame = () => new Promise((r) => requestAnimationFrame(r))
  // Route changes scroll to the top at once in the recording (the site's smooth scrolling made it glide).
  const css = `
html{scroll-behavior:auto !important}
#__demo-cursor{position:fixed;inset:auto;left:0;top:0;width:0;height:0;margin:0;padding:0;border:0;background:none;overflow:visible;pointer-events:none;opacity:0;transition:opacity .3s}
#__demo-cursor.on{opacity:1}
#__demo-cursor i{position:absolute;left:-11px;top:-11px;width:22px;height:22px;border-radius:50%;box-sizing:border-box}
#__demo-cursor .dot{background:rgba(18,17,15,.5);border:2px solid #fff;box-shadow:0 1px 8px rgba(0,0,0,.4)}
#__demo-cursor .ring{border:2px solid #fff;box-shadow:0 0 0 1px rgba(0,0,0,.25);opacity:0}
#__demo-cursor.press .ring{animation:__demo-ring .55s ease-out}
#__demo-cursor.press .dot{animation:__demo-press .3s ease-out}
@keyframes __demo-ring{from{transform:scale(.7);opacity:1}to{transform:scale(2.6);opacity:0}}
@keyframes __demo-press{50%{transform:scale(.75)}}
.__demo-hl{outline:3px solid #256f82 !important;outline-offset:6px;border-radius:4px;transition:outline-color .4s}
.__demo-hl-dark{outline:3px solid #8cc9d8 !important;outline-offset:3px;transition:outline-color .4s}
.__demo-hide{transition:none !important}
`
  let el = null
  let x = -100
  let y = -100
  const ensureStyle = () => {
    if (document.getElementById('__demo-style') || !document.head) return
    const st = document.createElement('style')
    st.id = '__demo-style'
    st.textContent = css
    document.head.append(st)
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', ensureStyle)
  else ensureStyle()
  const ensure = () => {
    if (el && el.isConnected) return el
    ensureStyle()
    el = document.createElement('div')
    el.id = '__demo-cursor'
    el.setAttribute('popover', 'manual')
    el.setAttribute('aria-hidden', 'true')
    el.innerHTML = '<i class="ring"></i><i class="dot"></i>'
    document.body.append(el)
    D.raise()
    return el
  }
  const place = () => {
    if (el) el.style.transform = `translate(${x}px, ${y}px)`
  }
  // The cursor is a popover so it can sit in the top layer, above the sponsor dialog.
  D.raise = () => {
    if (!el || !el.isConnected) return
    try {
      if (el.matches(':popover-open')) el.hidePopover()
      el.showPopover()
    } catch {
      /* not supported: the cursor stays under dialogs */
    }
  }
  addEventListener(
    'mousemove',
    (e) => {
      if (!D.cursorOn) return
      ensure()
      x = e.clientX
      y = e.clientY
      place()
      el.classList.add('on')
    },
    true,
  )
  D.pulse = () => {
    if (!el || !D.cursorOn) return
    el.classList.remove('press')
    void el.offsetWidth
    el.classList.add('press')
  }
  addEventListener('mousedown', () => D.pulse(), true)
  D.hideCursor = () => el?.classList.remove('on')
  // A modal dialog enters the top layer after the cursor: put the cursor back on top.
  new MutationObserver((list) => {
    if (list.some((m) => m.target.tagName === 'DIALOG' && m.target.open)) D.raise()
  }).observe(document, { subtree: true, attributes: true, attributeFilter: ['open'] })

  /** 'label:Name' = the control of that label; 'text:sel|words' = the i-th match of sel containing words. */
  D.q = (sel, i = 0) => {
    if (typeof sel !== 'string') return sel
    if (sel.startsWith('label:')) {
      const t = sel.slice(6)
      const l = [...document.querySelectorAll('label')].find((n) => n.textContent.trim() === t)
      return l ? document.getElementById(l.htmlFor) : null
    }
    if (sel.startsWith('text:')) {
      const [s, t] = sel.slice(5).split('|')
      return [...document.querySelectorAll(s)].filter((n) => n.textContent.includes(t))[i] ?? null
    }
    return document.querySelectorAll(sel)[i] ?? null
  }
  D.box = (sel, i = 0) => {
    const n = D.q(sel, i)
    if (!n) return null
    const r = n.getBoundingClientRect()
    return { x: r.left, y: r.top, w: r.width, h: r.height, top: r.top + scrollY }
  }
  D.scrollTo = async (top, ms, boxSel) => {
    const box = boxSel ? D.q(boxSel) : null
    const max = box ? box.scrollHeight - box.clientHeight : document.documentElement.scrollHeight - innerHeight
    const to = Math.max(0, Math.min(max, top))
    const from = box ? box.scrollTop : scrollY
    const set = (v) => (box ? (box.scrollTop = v) : scrollTo({ top: v, behavior: 'instant' }))
    if (Math.abs(to - from) < 1 || !ms) return set(to)
    const t0 = performance.now()
    for (;;) {
      const t = Math.min(1, (performance.now() - t0) / ms)
      set(from + (to - from) * ease(t))
      if (t >= 1) break
      await frame()
    }
  }
  D.hl = (sel, on, i = 0) => {
    const n = D.q(sel, i)
    if (!n) return
    const cls = n.closest('.doctor__panel') ? '__demo-hl-dark' : '__demo-hl'
    n.classList.toggle(cls, on)
  }
  D.hlOff = () => document.querySelectorAll('.__demo-hl,.__demo-hl-dark').forEach((n) => n.classList.remove('__demo-hl', '__demo-hl-dark'))
  /** Hide entrance (.rv) elements at once, so the scene can start on an empty card and let them rise in. */
  D.hideRv = (sel) =>
    document.querySelectorAll(sel).forEach((n) => {
      n.classList.add('__demo-hide')
      n.classList.remove('in')
      void n.offsetWidth
      n.classList.remove('__demo-hide')
    })
  D.showRv = (sel) => document.querySelectorAll(sel).forEach((n) => n.classList.add('in'))
  /** Change a <select> the way a person would, one option at a time (React listens to "change"). */
  D.setSelect = async (sel, values, stepMs) => {
    const n = D.q(sel)
    if (!n) return false
    const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, 'value').set
    for (const v of values) {
      set.call(n, String(v))
      n.dispatchEvent(new Event('change', { bubbles: true }))
      await new Promise((r) => setTimeout(r, stepMs))
    }
    return true
  }
  D.imagesInView = () =>
    [...document.images]
      .filter((i) => {
        const r = i.getBoundingClientRect()
        return r.width > 0 && r.bottom > 0 && r.top < innerHeight && getComputedStyle(i).visibility !== 'hidden'
      })
      .every((i) => i.complete && i.naturalWidth > 0)
  D.endCard = (title, line, credit, ms) => {
    const n = document.createElement('div')
    n.id = '__demo-end'
    n.innerHTML = `<style>
#__demo-end{position:fixed;inset:0;z-index:2147483646;display:grid;place-items:center;background:#dedad3;opacity:0;transition:opacity ${ms}ms ease}
#__demo-end .c{display:grid;justify-items:center;gap:22px;padding:56px 88px 64px;background:#f3f2ef;border-radius:32px;text-align:center}
#__demo-end h1{margin:0;font-family:var(--display);font-weight:500;font-size:104px;line-height:1;letter-spacing:-.03em;color:#12110f}
#__demo-end p{margin:0;font-family:var(--text);font-size:28px;color:#514d47}
#__demo-end p.credit{max-width:40em;margin-top:6px;font-size:17px;color:#6b665e}
</style><div class="c"><svg width="72" height="72" viewBox="0 0 22 22" aria-hidden="true"><rect width="10" height="10" rx="2" fill="#256f82"/><rect x="12" width="10" height="10" rx="2" fill="#256f82"/><rect y="12" width="10" height="10" rx="2" fill="#12110f"/><rect x="12" y="12" width="10" height="10" rx="2" fill="#12110f" opacity=".28"/></svg><h1></h1><p class="line"></p><p class="credit"></p></div>`
    n.querySelector('h1').textContent = title
    n.querySelector('p.line').textContent = line
    n.querySelector('p.credit').textContent = credit
    document.body.append(n)
    requestAnimationFrame(() => requestAnimationFrame(() => (n.style.opacity = '1')))
  }
}

class Page {
  constructor(cdp) {
    this.cdp = cdp
    this.mx = null
    this.my = null
  }

  async init({ scale = 1, cursor = true } = {}) {
    await this.cdp.send('Page.enable')
    await this.cdp.send('Runtime.enable')
    this.cdp.on('Runtime.exceptionThrown', (p) => {
      const d = p.exceptionDetails
      log(`page error: ${(d?.exception?.description ?? d?.text ?? '').split('\n')[0]}`)
    })
    await this.setViewport(W, H, scale)
    await this.cdp.send('Page.addScriptToEvaluateOnNewDocument', { source: `(${pageLib.toString()})(${JSON.stringify(cursor)})` })
    await this.cdp.send('Page.setInterceptFileChooserDialog', { enabled: true })
  }

  setViewport(width, height, deviceScaleFactor) {
    return this.cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor, mobile: false })
  }

  async goto(url, ready, timeout = 30000) {
    const loaded = this.cdp.once('Page.loadEventFired', timeout)
    await this.cdp.send('Page.navigate', { url })
    await loaded
    if (ready) await this.waitFor(ready, timeout)
    await this.eval(() => document.fonts.ready.then(() => true))
  }

  async eval(fn, ...args) {
    const expression = `(${fn.toString()})(${args.map((a) => (a === undefined ? 'undefined' : JSON.stringify(a))).join(',')})`
    const r = await this.cdp.send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true })
    if (r.exceptionDetails) throw new Error(`in the page: ${r.exceptionDetails.exception?.description ?? r.exceptionDetails.text}`)
    return r.result.value
  }

  async waitFor(fn, timeout = 15000, ...args) {
    const end = Date.now() + timeout
    for (;;) {
      if (await this.eval(fn, ...args)) return true
      if (Date.now() > end) throw new Error(`timed out waiting for ${fn.toString().slice(0, 120)}`)
      await sleep(100)
    }
  }

  box(sel, i = 0) {
    return this.eval((s, j) => window.__demo.box(s, j), sel, i)
  }

  async mouseTo(x, y, ms = 650) {
    if (this.mx === null || ms <= 0) {
      this.mx = x
      this.my = y
      await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x, y, button: 'none', buttons: 0 })
      return
    }
    const [x0, y0] = [this.mx, this.my]
    const arc = Math.min(40, Math.hypot(x - x0, y - y0) * 0.08)
    const t0 = Date.now()
    for (;;) {
      const t = Math.min(1, (Date.now() - t0) / ms)
      const e = easeInOut(t)
      const px = x0 + (x - x0) * e
      const py = y0 + (y - y0) * e - Math.sin(Math.PI * e) * arc
      await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseMoved', x: px, y: py, button: 'none', buttons: 0 })
      if (t >= 1) break
      await sleep(10)
    }
    this.mx = x
    this.my = y
  }

  /** Moves the cursor to a point of an element: ax/ay are fractions of its box, dx/dy pixels. */
  async pointAt(sel, { i = 0, ax = 0.5, ay = 0.5, dx = 0, dy = 0, ms = 650 } = {}) {
    const b = await this.box(sel, i)
    if (!b) {
      log(`(no element ${sel})`)
      return null
    }
    await this.mouseTo(b.x + b.w * ax + dx, b.y + b.h * ay + dy, ms)
    return b
  }

  async click() {
    const p = { x: this.mx, y: this.my, button: 'left', clickCount: 1 }
    await this.cdp.send('Input.dispatchMouseEvent', { type: 'mousePressed', buttons: 1, ...p })
    await sleep(70)
    await this.cdp.send('Input.dispatchMouseEvent', { type: 'mouseReleased', buttons: 0, ...p })
  }

  async clickAt(sel, opts) {
    const b = await this.pointAt(sel, opts)
    if (!b) return false
    await sleep(140)
    await this.click()
    return true
  }

  pulse() {
    return this.eval(() => window.__demo.pulse())
  }

  async type(text, perChar = 95) {
    for (const ch of text) {
      await this.cdp.send('Input.insertText', { text: ch })
      await sleep(perChar + Math.round(Math.random() * 40))
    }
  }

  /** Selects the whole value of the focused field, so the next typing replaces it (number fields too). */
  async selectField() {
    const ok = await this.eval(() => {
      const el = document.activeElement
      if (!(el instanceof HTMLInputElement || el instanceof HTMLTextAreaElement)) return false
      el.select()
      return true
    })
    if (!ok) throw new Error('selectField: no field has the focus')
    await sleep(60)
  }

  setSelect(sel, values, stepMs = 170) {
    return this.eval((s, v, m) => window.__demo.setSelect(s, v, m), sel, values, stepMs)
  }

  /** Clicks where the cursor is (a file input or its label) and answers the file chooser with these files. */
  async chooseFiles(files, inputSel) {
    const opened = this.cdp.once('Page.fileChooserOpened', 4000).catch(() => null)
    await this.click()
    const ev = await opened
    if (ev?.backendNodeId) {
      await this.cdp.send('DOM.setFileInputFiles', { files, backendNodeId: ev.backendNodeId })
      return
    }
    const r = await this.cdp.send('Runtime.evaluate', { expression: `document.querySelector(${JSON.stringify(inputSel)})` })
    if (!r.result?.objectId) throw new Error(`no file input ${inputSel}`)
    await this.cdp.send('DOM.setFileInputFiles', { files, objectId: r.result.objectId })
  }

  scrollTo(top, ms = 1000, boxSel = null) {
    return this.eval((t, m, b) => window.__demo.scrollTo(t, m, b), top, ms, boxSel)
  }

  /** Scrolls the window so the element's top sits `offset` px below the top of the viewport. */
  async scrollToEl(sel, { i = 0, offset = 80, ms = 1000 } = {}) {
    const b = await this.box(sel, i)
    if (!b) return log(`(no element ${sel})`)
    await this.scrollTo(b.top - offset, ms)
  }

  /** Scrolls a scrolling box (the listing doctor's results panel) so a child sits `offset` px below its top. */
  async scrollBoxTo(boxSel, childSel, { offset = 24, ms = 900 } = {}) {
    const top = await this.eval(
      (p, c, o) => {
        const P = window.__demo.q(p)
        const C = P?.querySelector(c)
        if (!P || !C) return null
        return C.getBoundingClientRect().top - P.getBoundingClientRect().top + P.scrollTop - o
      },
      boxSel,
      childSel,
      offset,
    )
    if (top === null) return log(`(no element ${childSel} in ${boxSel})`)
    await this.scrollTo(top, ms, boxSel)
  }

  hl(sel, on = true, i = 0) {
    return this.eval((s, o, j) => window.__demo.hl(s, o, j), sel, on, i)
  }

  hlOff() {
    return this.eval(() => window.__demo.hlOff())
  }

  hideCursor() {
    return this.eval(() => window.__demo.hideCursor())
  }

  async imagesReady(timeout = 8000) {
    await this.waitFor(() => window.__demo.imagesInView(), timeout).catch(() => log('(some images were still loading)'))
  }

  /** In-app navigation without a reload (React Router listens to popstate). */
  spaGo(pathname) {
    return this.eval((p) => {
      history.pushState({}, '', p)
      dispatchEvent(new PopStateEvent('popstate', { state: {} }))
    }, pathname)
  }

  async shot(file, clip) {
    const r = await this.cdp.send('Page.captureScreenshot', { format: 'png', ...(clip ? { clip: { ...clip, scale: 1 } } : {}) })
    fs.writeFileSync(file, Buffer.from(r.data, 'base64'))
    log(`wrote ${path.relative(REPO, file)}`)
  }
}

// ---------- screencast recorder ----------

/**
 * Frames arrive only when the page changes. Each one is placed in its 1/30 s slot of the current scene; only
 * the last frame of a slot is kept, and it is written to disk as soon as a later slot begins, so at most one
 * frame is held in memory. A scene starts with the frame on screen at that moment.
 */
class Recorder {
  constructor(cdp, dir) {
    this.cdp = cdp
    this.dir = dir
    this.last = null
    this.scene = null
    this.count = 0
    this.lags = []
    cdp.on('Page.screencastFrame', (p) => this.onFrame(p))
  }

  start() {
    return this.cdp.send('Page.startScreencast', { format: 'jpeg', quality: 85, maxWidth: W, maxHeight: H, everyNthFrame: 1 })
  }

  stop() {
    return this.cdp.send('Page.stopScreencast').catch(() => {})
  }

  onFrame({ data, metadata, sessionId }) {
    this.cdp.send('Page.screencastFrameAck', { sessionId }).catch(() => {})
    const arrival = Date.now()
    const stamp = metadata?.timestamp ? metadata.timestamp * 1000 : arrival
    const ts = Math.abs(arrival - stamp) < 1000 ? stamp : arrival // Chrome's stamp, if it is on our clock
    if (this.lags.length < 5000) this.lags.push(arrival - stamp)
    this.last = Buffer.from(data, 'base64')
    const sc = this.scene
    if (!sc) return
    const slot = Math.max(0, Math.floor(((ts - sc.start) * FPS) / 1000))
    if (sc.pending && slot > sc.pending.slot) this.flush()
    sc.pending = { buf: this.last, slot: Math.max(slot, sc.pending?.slot ?? 0) }
  }

  flush() {
    const sc = this.scene
    if (!sc?.pending) return
    const file = `f${String(++this.count).padStart(6, '0')}.jpg`
    fs.writeFileSync(path.join(this.dir, file), sc.pending.buf)
    sc.frames.push({ file, slot: sc.pending.slot })
    sc.pending = null
  }

  begin(n) {
    if (!this.last) throw new Error('no screencast frame yet')
    this.scene = { n, start: Date.now(), frames: [], pending: { buf: this.last, slot: 0 } }
    return this.scene.start
  }

  end() {
    const sc = this.scene
    sc.endAt = Date.now()
    this.flush()
    sc.slots = Math.max(1, Math.round(((sc.endAt - sc.start) * FPS) / 1000))
    this.scene = null
    return sc
  }
}

/** The narration clock of one scene: say(i) starts sentence i (after the previous one and a pause). */
function sceneClock(start, sentences) {
  let next = 0
  let lastEnd = LEAD_MS - GAP_MS
  const t = () => Date.now() - start
  const until = (ms) => sleep(start + ms - Date.now())
  const c = {
    t,
    until,
    async say(i) {
      while (next <= Math.min(i, sentences.length - 1)) {
        await until(lastEnd + GAP_MS)
        const s = sentences[next++]
        s.at = t()
        lastEnd = s.at + s.ms
      }
    },
    /** Waits until a fraction of sentence i has been spoken (no wait if it has not started). */
    async untilFrac(i, f) {
      const s = sentences[i]
      if (s?.at !== undefined) await until(s.at + s.ms * f)
    },
    /** Milliseconds left in sentence i. */
    left(i) {
      const s = sentences[i]
      return s?.at === undefined ? 0 : Math.max(0, s.at + s.ms - t())
    },
    async finish(tail = TAIL_MS) {
      await c.say(sentences.length - 1)
      await until(lastEnd + tail)
    },
  }
  return c
}

// ---------- the scenes ----------

const feedReady = () => document.querySelectorAll('.grid > .kcard').length >= 6 && [...document.querySelectorAll('.plates img')].every((i) => i.complete)
const card = (k, part = '') => `.grid > .kcard:nth-child(${k}) ${part}`.trim()
const panel = (sel) => `.doctor__panel ${sel}`

const SCENES = {
  // 1. Hook: the landing hero rises in, the 28 % fact, then a slow scroll down over the feed of cards.
  1: {
    async prepare(p, env) {
      await p.goto(`${env.base}/`, feedReady)
      await p.imagesReady()
      await p.eval(() => scrollTo({ top: 0, behavior: 'instant' }))
      await sleep(400)
      await p.eval(() => window.__demo.hideRv('.hero .rv'))
      await sleep(400)
    },
    async run(p, c) {
      await p.eval(() => window.__demo.showRv('.hero .rv'))
      await c.say(0) // more than one in four pets was still waiting after 100 days
      await sleep(1300)
      await p.scrollToEl('.facts', { offset: 470, ms: 1300 }) // the facts row clears the caption area
      await p.mouseTo(W * 0.62, H * 0.5, 0)
      await p.pointAt('.facts > div:nth-child(2) dt', { ax: 0.5, ay: 0.55, ms: 900 })
      await c.untilFrac(0, 0.92)
      await c.say(1) // each of those days costs food, vet care and space
      await p.pointAt('.facts > div:nth-child(1) dt', { ax: 0.5, ay: 0.55, ms: 800 })
      await c.untilFrac(1, 0.45)
      await p.mouseTo(W * 0.5, H * 0.62, 700)
      await p.scrollToEl('#feed', { offset: 16, ms: 2300 })
      await c.say(2) // Long Stay Fund raises money for exactly those pets
      await p.scrollToEl('.grid', { offset: 8, ms: Math.max(1500, c.left(2) - 200) })
      await c.finish()
    },
  },

  // 2. The donor: the feed ranked by need, the top pet's page (expected days, reasons, care goal), sponsor a week,
  //    the demo DuitNow QR, "Simulate payment", the thank-you with the week cells filling, the updated care goal.
  2: {
    async prepare(p, env) {
      await p.goto(`${env.base}/`, feedReady)
      await p.eval(() => window.__demo.showRv('.rv'))
      await p.scrollToEl('.grid', { offset: 8, ms: 0 })
      await sleep(900)
      await p.imagesReady()
    },
    async run(p, c) {
      await c.say(0) // Donors see a feed ranked by need.
      await p.pointAt(card(1, '.kcard__risk'), { ax: 0.75, ms: 800 })
      await c.say(1) // the model predicts the wait; the longest waits come first
      await c.untilFrac(1, 0.3)
      await p.pointAt(card(2, '.kcard__risk'), { ax: 0.75, ms: 700 })
      await c.untilFrac(1, 0.55)
      await p.pointAt(card(3, '.kcard__risk'), { ax: 0.75, ms: 700 })
      await c.untilFrac(1, 0.85)
      await p.pointAt(card(1, '.weeks'), { ax: 0.55, ay: 0.3, ms: 800 })
      await c.say(2) // Each pet has a care goal: expected days in care, times RM 3.30 a day
      await p.clickAt(card(1, '.kcard__name a'), { ax: 0.3, ms: 600 })
      await p.waitFor(() => !!document.querySelector('.pet__goal .weeks'))
      await p.pointAt('.pet__risk-text', { ax: 0.45, ay: 0.82, ms: 700 })
      await sleep(700)
      await p.scrollToEl('.reasons', { offset: 40, ms: 1000 })
      await p.pointAt('.pet__goal .muted-note', { ax: 0.4, ay: 0.25, ms: 700 })
      await c.say(3) // why this pet may wait: <the reasons on the page>
      await c.untilFrac(3, 0.35)
      await p.pointAt('.reasons__list li', { i: 0, ax: 0.35, ms: 700 })
      await c.untilFrac(3, 0.72)
      await p.pointAt('.reasons__list li', { i: 1, ax: 0.35, ms: 500 })
      await c.say(4) // A donor sponsors a week for twenty-three ringgit.
      await p.scrollToEl('.give', { offset: 300, ms: 700 })
      await p.clickAt('.give .opt', { i: 0, ax: 0.5, ms: 450 })
      await p.clickAt('.give button[type=submit]', { ax: 0.5, ms: 450 })
      await p.waitFor(() => !!document.querySelector('dialog.sponsor[open] .duitnow'))
      await p.pointAt('dialog.sponsor[open] .duitnow__amount', { ax: 0.3, ms: 500 })
      await c.say(5) // In this demo the payment is simulated.
      await p.clickAt('dialog.sponsor[open] form button[type=submit]', { ax: 0.5, ms: 600 })
      await p.waitFor(() => !!document.querySelector('dialog.sponsor[open] .sponsor__done'), 8000)
      await p.pointAt('dialog.sponsor[open] .sponsor__done .weeks__row', { ax: 0.1, ay: 0.5, ms: 600 })
      await c.say(6) // the money goes straight to the rescuer's DuitNow account
      await c.untilFrac(6, 0.5)
      await p.clickAt('dialog.sponsor[open] .sponsor__actions .btn--ink', { ms: 600 })
      await sleep(200)
      await p.pointAt('.pet__goal .weeks__caption', { ax: 0.25, ms: 600 })
      await c.finish()
    },
  },

  // 3. The rescuer: the listing doctor, a name, 3 years, a photo and an adoption fee of RM 100, the photo checks,
  //    "What would help", then the fee waived: the wait drops while the care goal stays where it was, because the
  //    goal is already capped by the standard listing (no fee). The narration says so, so the scene insists on it.
  3: {
    async prepare(p, env) {
      await p.goto(`${env.base}/pet/${env.pet.id}`, () => !!document.querySelector('.pet__goal'))
      await p.scrollToEl('.give', { offset: 300, ms: 0 })
      await sleep(600)
    },
    async run(p, c, env) {
      await c.say(0) // Rescuers get a free listing doctor.
      await p.scrollTo(0, 800)
      await p.clickAt('.topbar .btn', { ms: 600 })
      await p.waitFor(() => !!document.querySelector('.doctor__panel .results__pct'), 30000)
      await c.say(1) // They enter the pet's details and a photo.
      if (env.photo.type === 2) await p.clickAt('text:.seg--form .seg__opt|Cat', { ms: 500 })
      await p.clickAt('label:Name', { ax: 0.15, ms: 600 })
      await p.type(env.photo.name, 80)
      await p.pointAt('label:Age, years', { ax: 0.3, ms: 450 })
      await p.pulse()
      await p.setSelect('label:Age, years', [1, 2, 3], 160)
      await p.pointAt('label:and months', { ax: 0.3, ms: 400 })
      await p.pulse()
      await p.setSelect('label:and months', [2, 1, 0], 140)
      const reachPhotos = (async () => {
        await p.mouseTo(W * 0.45, H * 0.55, 500)
        await p.scrollToEl('.photos', { offset: 190, ms: 1200 })
        await p.pointAt('.photos__add', { ms: 550 })
        await sleep(120)
        await p.chooseFiles([env.photo.file], '.photos__add input[type=file]')
        // The fee field sits under the captions here: bring it up to y = 540, with the photo still in view at the top.
        await p.scrollToEl('label:Adoption fee, RM', { offset: 540, ms: 700 })
        await p.clickAt('label:Adoption fee, RM', { ax: 0.3, ms: 650 })
        await p.selectField()
        await p.type(String(FEE_RM), 110)
      })()
      await c.say(2) // everything runs in the browser: a small image model looks at the photo
      await reachPhotos
      await p.pointAt(panel('.checks'), { ax: 0.35, ay: 0.7, ms: 900 })
      await p.waitFor(() => !!document.querySelector('.doctor__panel .checks__list, .doctor__panel .checks__error'), 60000)
      await c.say(3) // the photo checks
      await p.scrollBoxTo('.doctor__panel', '.checks', { offset: 20, ms: 900 })
      const nChecks = await p.eval(() => document.querySelectorAll('.doctor__panel .checks__list li').length)
      for (let k = 0; k < nChecks; k++) {
        await p.pointAt(panel('.checks__mark'), { i: k, ax: 0, dx: -16, ms: 380 }) // just left of the check's icon
        await sleep(Math.max(120, (c.left(3) - 1200) / Math.max(1, nChecks - k) - 380))
      }
      await c.say(4) // which changes go with shorter waits, in days
      await p.scrollBoxTo('.doctor__panel', '.helps', { offset: 20, ms: 700 })
      const helps = await p.eval(() => [...document.querySelectorAll('.doctor__panel .helps__change')].map((n) => n.textContent))
      const kFee = helps.findIndex((h) => h.startsWith('Waive the adoption fee'))
      // The narration says waiving the fee shortens the wait and leaves the goal alone: never record anything else.
      if (kFee < 0) throw new Error(`scene 3: no "Waive the adoption fee" suggestion for this photo (got: ${helps.join(' | ') || 'none'})`)
      const goalBefore = await p.eval(() => document.querySelectorAll('.doctor__panel .results__pair > div')[1]?.textContent)
      await p.pointAt(panel('.helps__list li'), { i: kFee, ax: 0.94, ay: 0.72, ms: 500 })
      await p.hl(panel('.helps__list li'), true, kFee)
      await c.untilFrac(4, 0.9)
      // Apply it in the form while the panel shows the numbers drop.
      await p.hlOff()
      await p.scrollTo(0, 600, '.doctor__panel')
      await p.clickAt('label:Adoption fee, RM', { ax: 0.3, ms: 600 })
      await p.selectField()
      await p.type('0', 0)
      await c.say(5) // waiving the fee shortens the wait, but the care goal stays: it is capped by the standard listing
      await p.waitFor(() => !document.querySelector('.doctor__panel .helps__change')?.textContent?.startsWith('Waive'), 5000)
      const goalAfter = await p.eval(() => document.querySelectorAll('.doctor__panel .results__pair > div')[1]?.textContent)
      if (goalAfter !== goalBefore) log(`scene 3: WARNING the care goal moved (${goalBefore} -> ${goalAfter}); the narration says it stays`)
      await p.pointAt(panel('.results__pct'), { ax: 0.5, ay: 0.6, ms: 600 }) // the chance and the days have dropped
      await sleep(500)
      await p.pointAt(panel('.results__pair > div'), { i: 0, ax: 0.5, ay: 0.7, ms: 450 })
      await c.untilFrac(5, 0.42)
      await p.pointAt(panel('.results__pair > div'), { i: 1, ax: 0.45, ay: 0.7, ms: 500 }) // the goal has not moved
      await p.hl(panel('.results__pair > div'), true, 1)
      await c.untilFrac(5, 0.8)
      await p.hlOff()
      await p.pointAt(panel('.results__goalnote'), { ax: 0.35, ay: 0.3, ms: 500 })
      await c.finish()
    },
  },

  // 4. The model: "How we checked it" (grouped cross-validation, what each input adds), calibration points with
  //    their tooltip, the vaccination trap, the browser-notebook parity.
  4: {
    async prepare(p, env) {
      await p.goto(`${env.base}/list`, () => !!document.querySelector('.doctor__panel .results__pct'))
      await sleep(400)
    },
    async run(p, c) {
      await c.say(0) // validated with five-fold cross-validation grouped by rescuer
      await p.scrollTo(0, 800)
      await p.clickAt('.topbar__nav a[href="/how"]', { ms: 600 })
      await p.waitFor(() => !!document.querySelector('.how__checks .calib__pt'), 15000)
      await sleep(250)
      await p.mouseTo(W * 0.45, H * 0.5, 500)
      await p.scrollToEl('#checks-title', { offset: 40, ms: 1600 })
      await p.pointAt('.how__checks .how__text > p', { i: 0, ax: 0.55, ay: 0.3, ms: 700 })
      await c.say(1) // every input adds accuracy ... kappa 0.44, AUC 0.79, good calibration
      const rows = await p.eval(() => document.querySelectorAll('.how__checks table.costs tbody tr').length)
      for (let k = 0; k < rows; k++) {
        await p.pointAt('.how__checks table.costs tbody tr', { i: k, ax: 0.24, ms: 260 })
        await sleep(180)
      }
      await p.pointAt('.how__checks table.costs tbody tr', { i: rows - 1, ax: 0.86, ms: 450 })
      await c.untilFrac(1, 0.66)
      for (const k of [4, 5, 6]) {
        await p.pointAt('.calib__pt .calib__dot', { i: k, ms: k === 4 ? 650 : 380 })
        await sleep(500)
      }
      await c.say(2) // We also avoided a trap.
      await p.mouseTo(W * 0.62, H * 0.6, 450)
      await p.scrollToEl('text:.how__checks .how__text p|A trap we avoided', { offset: 340, ms: 1000 })
      await c.say(3) // vaccinated pets look slower, only because they are older
      await p.hl('text:.how__checks .how__text p|A trap we avoided')
      await p.pointAt('text:.how__checks .how__text p|A trap we avoided', { ax: 0, dx: -16, ay: 0.12, ms: 700 }) // in the margin, off the text
      await c.say(4) // ours only suggests changes to the listing itself
      await c.untilFrac(4, 0.5)
      await p.pointAt('text:.how__checks .how__text p|A trap we avoided', { ax: 0.96, ay: 0.88, ms: 900 }) // after the last line
      await c.say(5) // the browser gives the notebook's predictions to 16 decimal places
      await p.hlOff()
      await p.hl('text:.how__checks .how__text p|notebook')
      await p.pointAt('text:.how__checks .how__text p|notebook', { ax: 0, dx: -16, ay: 0.2, ms: 600 })
      await c.finish()
    },
  },

  // 5. Money and cost: the running-cost table (RM 4 to 25), then what 1,000 visitors could raise (RM 560, about
  //    170 days of care, at least 93 % to the animals): the same figures as the narration.
  5: {
    async prepare(p, env) {
      await p.goto(`${env.base}/how`, () => !!document.querySelector('.how__checks .calib__pt'))
      await p.scrollToEl('text:.how__checks .how__text p|A trap we avoided', { offset: 340, ms: 0 })
      await sleep(900)
    },
    async run(p, c) {
      await p.hlOff()
      await c.say(0) // the site costs between four and twenty-five ringgit a month per thousand users
      await p.mouseTo(W * 0.62, H * 0.5, 400)
      await p.scrollToEl('#cost-title', { offset: 56, ms: 2200 })
      const rows = await p.eval(() => document.querySelectorAll('.how__cost tbody tr').length)
      for (let k = 0; k < rows; k++) {
        await p.pointAt('.how__cost tbody tr', { i: k, ax: 0.92, ms: 300 })
        await sleep(240)
      }
      await p.pointAt('.how__cost tfoot tr', { ax: 0.92, ms: 350 })
      await c.say(1) // a thousand visitors would give about 560 ringgit, about 170 days of care; at least 93 % reaches the animals
      await p.mouseTo(W * 0.5, H * 0.5, 400)
      await p.scrollToEl('#funds-title', { offset: 60, ms: 1400 })
      await p.pointAt('.how__funds .split dt', { i: 0, ax: 0.5, ay: 0.6, ms: 600 }) // RM 560
      await c.untilFrac(1, 0.56)
      await p.pointAt('.how__funds .split dt', { i: 1, ax: 0.5, ay: 0.6, ms: 550 }) // 170 days
      await c.untilFrac(1, 0.78)
      await p.pointAt('.how__funds .split dt', { i: 2, ax: 0.5, ay: 0.6, ms: 550 }) // 93 %
      await c.finish()
    },
  },

  // 6. Close: back to the feed (the top pet now shows a covered week), then the end card.
  6: {
    async prepare(p, env) {
      await p.goto(`${env.base}/how`, () => !!document.querySelector('.how__funds'))
      await p.scrollToEl('#funds-title', { offset: 60, ms: 0 })
      await sleep(900)
    },
    async run(p, c) {
      await c.say(0) // Long Stay Fund: help for the pets who wait longest.
      await p.hideCursor()
      await p.spaGo('/')
      await p.waitFor(feedReady, 10000)
      await sleep(600)
      await p.scrollToEl('.grid', { offset: 8, ms: Math.max(1000, c.left(0) - 200) })
      await c.say(1) // The live demo, the code and the notebook are linked below.
      await p.eval((t, l, c) => window.__demo.endCard(t, l, c, 700), END_TITLE, END_LINE, END_CREDIT)
      await c.finish(TAIL_MS + END_HOLD_MS)
    },
  },
}

// ---------- the video ----------

async function recordVideo(args, env, tmp) {
  const { cdp, stop } = await startChrome()
  onCleanup(stop)
  const page = new Page(cdp)
  await page.init({ scale: 1, cursor: true })

  // The pet the narration talks about is the one the feed really shows first.
  await page.goto(`${env.base}/`, feedReady)
  const topId = await page.eval(() => document.querySelector('.grid > .kcard .kcard__name a')?.getAttribute('href')?.split('/').pop())
  env.pet = env.pets.find((p) => p.id === topId) ?? env.pet
  log(`top pet of the feed: ${cleanName(env.pet.name)} (${env.pet.id})`)

  const narration = loadNarration(env.pet)
  const ttsDir = path.join(tmp, 'tts')
  fs.mkdirSync(ttsDir)
  const voice = synthesize(narration, args, ttsDir)
  log(`narration synthesized with ${voice}`)
  checkPlan(narration, args.force)
  const wanted = args.scenes ?? narration.map((s) => s.n)
  const scenes = narration.filter((s) => wanted.includes(s.n) && SCENES[s.n])
  if (!scenes.length) throw new Error('no scenes to record')
  const partial = scenes.length !== narration.length

  const framesDir = path.join(tmp, 'frames')
  fs.mkdirSync(framesDir)
  const rec = new Recorder(cdp, framesDir)
  await rec.start()
  const recorded = []
  let prev = null
  for (const sc of scenes) {
    if (prev !== sc.n - 1) {
      log(`scene ${sc.n}: preparing`)
      await SCENES[sc.n].prepare(page, env)
      await sleep(300)
    }
    log(`scene ${sc.n}: ${sc.title}`)
    const start = rec.begin(sc.n)
    await SCENES[sc.n].run(page, sceneClock(start, sc.sentences), env)
    const r = rec.end()
    recorded.push({ ...r, sc })
    log(`scene ${sc.n}: ${(r.slots / FPS).toFixed(1)} s (planned ${(plannedMs(sc, sc === narration.at(-1)) / 1000).toFixed(1)} s), ${r.frames.length} frames`)
    prev = sc.n
  }
  await rec.stop()
  const lags = [...rec.lags].sort((a, b) => a - b)
  log(`screencast: ${rec.count} frames kept; frame stamp to arrival, median ${lags[lags.length >> 1]?.toFixed(0)} ms`)
  await stop()

  await assemble(recorded, { framesDir, partial, voice })
  if (!args.keepFrames) await removeDir(framesDir)
  else log(`frames kept in ${framesDir}`)
}

async function assemble(recorded, { framesDir, partial, voice }) {
  fs.mkdirSync(VIDEO_DIR, { recursive: true })
  const stem = partial ? 'demo-partial' : 'demo-draft'
  const mp4 = path.join(VIDEO_DIR, `${stem}.mp4`)
  const srt = path.join(VIDEO_DIR, `${stem}.srt`)
  const wav = path.join(VIDEO_DIR, partial ? 'narration-partial.wav' : 'narration-draft.wav')

  // Frames: a constant 30 fps image sequence, one numbered name per 1/30 s slot. A frame held for several slots
  // gets several names, hard links to the one file (no extra disk space; a copy where a link fails). This keeps
  // ffmpeg away from timestamps: its concat demuxer rounds JPEG timestamps to 1/25 s, which made extra frames.
  const seqDir = path.join(framesDir, 'seq')
  fs.mkdirSync(seqDir, { recursive: true })
  let slotNo = 0
  for (const r of recorded) {
    r.frames.forEach((f, k) => {
      const n = (k + 1 < r.frames.length ? r.frames[k + 1].slot : r.slots) - f.slot
      const src = path.join(framesDir, f.file)
      for (let j = 0; j < n; j++) {
        const dst = path.join(seqDir, `s${String(slotNo++).padStart(6, '0')}.jpg`)
        try {
          fs.linkSync(src, dst)
        } catch {
          fs.copyFileSync(src, dst)
        }
      }
    })
  }

  // Narration and captions, placed where each sentence really started.
  const rate = recorded[0].sc.sentences[0].rate
  const totalSlots = recorded.reduce((t, r) => t + r.slots, 0)
  const pcm = Buffer.alloc(Math.round((totalSlots / FPS) * rate) * 2)
  const cues = []
  let offset = 0 // seconds
  for (const r of recorded) {
    const ss = r.sc.sentences
    ss.forEach((s, k) => {
      if (s.at === undefined) return
      const startS = offset + s.at / 1000
      const at = Math.round(startS * rate) * 2
      if (at < pcm.length) s.pcm.copy(pcm, at, 0, Math.min(s.pcm.length, pcm.length - at))
      const nextAt = ss[k + 1]?.at !== undefined ? offset + ss[k + 1].at / 1000 : offset + r.slots / FPS
      cues.push({ start: startS, end: Math.min(startS + s.ms / 1000 + 0.35, nextAt - 0.05), text: s.text })
    })
    offset += r.slots / FPS
  }
  fs.writeFileSync(wav, wavFile(pcm, rate))
  const stamp = (s) => {
    const ms = Math.max(0, Math.round(s * 1000))
    const p2 = (v, n = 2) => String(v).padStart(n, '0')
    return `${p2(Math.floor(ms / 3600000))}:${p2(Math.floor(ms / 60000) % 60)}:${p2(Math.floor(ms / 1000) % 60)},${p2(ms % 1000, 3)}`
  }
  fs.writeFileSync(srt, cues.map((q, k) => `${k + 1}\r\n${stamp(q.start)} --> ${stamp(q.end)}\r\n${q.text}\r\n`).join('\r\n'))

  // One pass: constant 30 fps, captions burned in on RGB, BT.709 limited range, H.264 + AAC.
  const vf = ['format=rgb24', `subtitles=${path.basename(srt)}:force_style='${CAPTION_STYLE}'`, 'scale=out_color_matrix=bt709:out_range=tv', 'format=yuv420p', 'setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv'].join(',')
  log(`encoding ${path.relative(REPO, mp4)}`)
  const r = spawnSync(
    FFMPEG,
    [
      '-hide_banner',
      '-loglevel',
      'error',
      '-y',
      '-framerate',
      String(FPS),
      '-start_number',
      '0',
      '-i',
      path.join(seqDir, 's%06d.jpg'),
      '-i',
      wav,
      '-vf',
      vf,
      '-c:v',
      'libx264',
      '-preset',
      'slow',
      '-crf',
      '18',
      '-threads',
      '4',
      '-pix_fmt',
      'yuv420p',
      '-colorspace',
      'bt709',
      '-color_primaries',
      'bt709',
      '-color_trc',
      'bt709',
      '-color_range',
      'tv',
      // Speech at a steady loudness (YouTube plays at about -14 LUFS), whichever engine spoke it.
      '-af',
      'loudnorm=I=-16:TP=-1.5:LRA=11',
      '-c:a',
      'aac',
      '-b:a',
      '160k',
      '-ar',
      '48000',
      '-movflags',
      '+faststart',
      mp4,
    ],
    { cwd: VIDEO_DIR, stdio: ['ignore', 'inherit', 'inherit'], windowsHide: true },
  )
  if (r.status !== 0) throw new Error('ffmpeg could not assemble the video')

  const probe = spawnSync(FFPROBE, ['-v', 'error', '-show_entries', 'format=duration', '-of', 'default=nw=1:nk=1', mp4], { encoding: 'utf8', windowsHide: true })
  const dur = Number(probe.stdout.trim()) * 1000
  let t = 0
  console.log('\nScenes in the video:')
  for (const x of recorded) {
    console.log(`  ${x.sc.n}. ${x.sc.title.padEnd(16)} ${fmtTime(t * 1000)} - ${fmtTime((t + x.slots / FPS) * 1000)}  (${(x.slots / FPS).toFixed(1)} s)`)
    t += x.slots / FPS
  }
  console.log(`  total ${fmtTime(dur)}${dur > MAX_TOTAL_S * 1000 ? '  OVER 3:00' : ''}, voice ${voice}`)
  for (const f of [mp4, srt, wav]) console.log(`  ${f}  (${(fs.statSync(f).size / 1e6).toFixed(1)} MB)`)
}

// ---------- stills and cover ----------

async function makeStills(args, env) {
  const { cdp, stop } = await startChrome()
  onCleanup(stop)
  const page = new Page(cdp)
  await page.init({ scale: args.scale, cursor: false })
  fs.mkdirSync(SHOTS_DIR, { recursive: true })
  const shot = (name) => page.shot(path.join(SHOTS_DIR, name))
  const settle = async (ms = 1100) => {
    await page.eval(() => window.__demo.showRv('.rv'))
    await sleep(ms)
    await page.imagesReady()
  }

  // 01: the feed, ranked by need.
  await page.goto(`${env.base}/`, feedReady)
  const topId = await page.eval(() => document.querySelector('.grid > .kcard .kcard__name a')?.getAttribute('href')?.split('/').pop())
  env.pet = env.pets.find((p) => p.id === topId) ?? env.pet
  await page.scrollToEl('.grid', { offset: 8, ms: 0 }) // the first row of cards, whole: photo, risk and week cells
  await settle()
  await shot('01-feed.png')

  // 02: the top pet's page.
  await page.goto(`${env.base}/pet/${env.pet.id}`, () => !!document.querySelector('.pet__goal'))
  await settle()
  await shot('02-pet.png')

  // 03: the sponsor dialog at the demo DuitNow QR.
  await page.scrollToEl('.give', { offset: 300, ms: 0 })
  await page.clickAt('.give button[type=submit]', { ms: 0 })
  await page.waitFor(() => !!document.querySelector('dialog.sponsor[open] .duitnow'))
  await sleep(800)
  await shot('03-sponsor.png')
  await page.eval(() => document.querySelector('dialog.sponsor')?.close())

  // 04: the listing doctor with a photo read and its checks in view.
  await page.goto(`${env.base}/list`, () => !!document.querySelector('.doctor__panel .results__pct'))
  if (env.photo.type === 2) await page.clickAt('text:.seg--form .seg__opt|Cat', { ms: 0 })
  await page.clickAt('label:Name', { ms: 0 })
  await page.type(env.photo.name, 20)
  await page.setSelect('label:Age, years', [3], 50)
  await page.setSelect('label:and months', [0], 50)
  await page.scrollToEl('.photos', { offset: 300, ms: 0 })
  await page.pointAt('.photos__add', { ms: 0 })
  await page.chooseFiles([env.photo.file], '.photos__add input[type=file]')
  await page.waitFor(() => !!document.querySelector('.doctor__panel .checks__list, .doctor__panel .checks__error'), 60000)
  await page.scrollBoxTo('.doctor__panel', '.checks', { offset: 150, ms: 0 })
  await page.mouseTo(W - 4, H - 4, 0)
  await settle(900)
  await shot('04-listing-doctor.png')

  // 05: how we checked it: the inputs table and the calibration chart, one point's numbers shown.
  await page.goto(`${env.base}/how`, () => !!document.querySelector('.how__checks .calib__pt'))
  await page.scrollToEl('#checks-title', { offset: 40, ms: 0 })
  await settle()
  await page.pointAt('.calib__pt .calib__dot', { i: 5, ms: 0 })
  await sleep(400)
  await shot('05-how-checks.png')

  // 06: what it costs to run.
  await page.mouseTo(4, 4, 0)
  await page.scrollToEl('#cost-title', { offset: 56, ms: 0 })
  await settle()
  await shot('06-costs.png')

  // 07: what 1,000 visitors could raise.
  await page.scrollToEl('#funds-title', { offset: 56, ms: 0 })
  await settle()
  await shot('07-funds.png')

  // Cover, 1200 x 630: the landing hero's wordmark, headline and photos, composed into one card.
  await page.setViewport(1200, 630, 1)
  await page.goto(`${env.base}/`, feedReady)
  await page.eval(() => {
    const st = document.createElement('style')
    st.textContent = `
      html, body { overflow: hidden !important; background: var(--ground) !important; }
      .topbar, #feed, .reply, footer, .skip, .hero__lead, .facts, .hero__actions { display: none !important; }
      .sheet { padding: 0 !important; background: var(--ground) !important; }
      .hero.wrap { width: 1200px !important; max-width: none !important; margin: 0 !important; padding: 0 !important; }
      .hero__card { box-sizing: border-box; width: 1200px; height: 630px; border-radius: 0 !important; padding: 56px 64px 56px 76px !important;
        grid-template-columns: minmax(0, 1.08fr) minmax(0, 0.92fr) !important; gap: 36px !important; align-items: center !important; }
      .hero__text { align-content: center; gap: 30px !important; }
      .hero__title { font-size: 96px !important; max-width: 6.2em !important; }
      .cover-mark { display: inline-flex; align-items: center; gap: 12px; font-family: var(--display); font-size: 30px; font-weight: 500; letter-spacing: -0.01em; color: var(--ink); text-decoration: none !important; }
      .plate--0 img { animation: none !important; }
    `
    document.head.append(st)
    const mark = document.querySelector('.topbar .wordmark')?.cloneNode(true)
    if (mark) {
      mark.className = 'cover-mark'
      mark.querySelector('svg')?.setAttribute('width', '30')
      mark.querySelector('svg')?.setAttribute('height', '30')
      document.querySelector('.hero__text')?.prepend(mark)
    }
    document.querySelectorAll('.rv').forEach((n) => n.classList.add('in'))
  })
  await sleep(1200)
  await page.imagesReady()
  await page.shot(COVER_PNG, { x: 0, y: 0, width: 1200, height: 630 })
  await stop()
}

// ---------- main ----------

async function main() {
  const args = parseArgs(process.argv.slice(2))
  for (const [what, file] of [
    ['Chrome', CHROME],
    ['ffmpeg', FFMPEG],
    ['the video script', SCRIPT_MD],
  ])
    if (!fs.existsSync(file)) throw new Error(`${what} not found at ${file}`)
  const pets = JSON.parse(fs.readFileSync(PETS_JSON, 'utf8'))
  const env = { pets, pet: rankPets(pets)[0], photo: pickPhoto(args.photo, pets), base: `http://127.0.0.1:${args.port}` }
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'record-demo-'))
  onCleanup(async () => {
    if (!args.keepFrames && !(await removeDir(tmp))) log(`could not remove ${tmp}`)
  })

  if (args.mode === 'plan') {
    const narration = loadNarration(env.pet)
    const voice = synthesize(narration, args, tmp)
    console.log(`Voice: ${voice}; top pet ${cleanName(env.pet.name)}.`)
    for (const sc of narration) for (const s of sc.sentences) console.log(`  ${sc.n}  ${(s.ms / 1000).toFixed(1).padStart(4)} s  ${s.text}`)
    checkPlan(narration, true)
    return
  }

  maybeBuild(args.build)
  const server = await startServer(args.port)
  onCleanup(() => {
    killTree(server)
    log('preview server stopped')
  })
  if (args.mode === 'video' || args.mode === 'all') await recordVideo(args, env, tmp)
  if (args.mode === 'stills' || args.mode === 'all') await makeStills(args, env)
}

// Helpers for scratch checks (import this file); running it as a script records.
export { Page, Recorder, startChrome, startServer, pickPhoto, onCleanup, runCleanups, sleep, log, sceneClock, maybeBuild, killTree, removeDir, cleanName, rankPets, feedReady, card, panel, readWav, trimSilence, wavFile, runTts, sayAs, FFMPEG, FFPROBE, W, H, FPS, FEE_RM, PETS_JSON }

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  let interrupted = false
  process.on('SIGINT', () => {
    if (interrupted) return
    interrupted = true
    console.log('\nInterrupted: stopping our Chrome and server')
    runCleanups().finally(() => process.exit(130))
  })
  main()
    .then(runCleanups)
    .catch(async (e) => {
      console.error(`\n${e.message}`)
      await runCleanups()
      process.exitCode = 1
    })
}
