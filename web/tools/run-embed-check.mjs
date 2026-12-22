// Runs tools/embed-check.html in a separate headless Chrome (own temporary profile, no extensions)
// and prints what the page reports. Start the check page's server first:
//   npx vite --config tools/vite.embed-check.config.ts            (dev, port 5174)
//   npx vite preview --config tools/vite.embed-check.config.ts    (after a build, port 5174)
// then, from web/:
//   node tools/run-embed-check.mjs [url] [timeout seconds]
import { spawn } from 'node:child_process'
import fs from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const url = process.argv[2] ?? 'http://localhost:5174/tools/embed-check.html'
const timeoutMs = Number(process.argv[3] ?? 900) * 1000
const chromePath = process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe'
const profile = fs.mkdtempSync(path.join(os.tmpdir(), 'embed-check-chrome-'))
const sleep = (ms) => new Promise((r) => setTimeout(r, ms))

const chrome = spawn(chromePath, [
  '--headless=new', '--remote-debugging-port=0', `--user-data-dir=${profile}`,
  '--no-first-run', '--no-default-browser-check', '--disable-extensions', 'about:blank',
], { stdio: 'ignore' })
const exited = new Promise((resolve) => chrome.once('exit', resolve))

let ws
let last = ''
try {
  // Chrome writes the port it picked to <profile>/DevToolsActivePort.
  let port
  for (let i = 0; i < 100 && !port; i++) {
    await sleep(300)
    try { port = fs.readFileSync(path.join(profile, 'DevToolsActivePort'), 'utf8').split('\n')[0].trim() } catch { /* not yet */ }
  }
  if (!port) throw new Error('headless Chrome did not start')
  const targets = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()
  const page = targets.find((t) => t.type === 'page')
  ws = new WebSocket(page.webSocketDebuggerUrl)
  await new Promise((resolve, reject) => { ws.onopen = resolve; ws.onerror = reject })
  let nextId = 0
  const pending = new Map()
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data)
    if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id) }
  }
  const send = (method, params = {}) => new Promise((resolve) => {
    const id = ++nextId
    pending.set(id, resolve)
    ws.send(JSON.stringify({ id, method, params }))
  })
  const version = await send('Browser.getVersion')
  console.log(`${version.result?.product} (headless), ${url}`)
  await send('Page.navigate', { url })
  const t0 = Date.now()
  let done = false
  while (!done && Date.now() - t0 < timeoutMs) {
    await sleep(3000)
    const r = await send('Runtime.evaluate', {
      expression: 'JSON.stringify(window.__embedCheck ?? { text: document.getElementById("out")?.textContent ?? "" })',
      returnByValue: true,
    })
    const v = JSON.parse(r.result?.result?.value ?? '{}')
    if (v.text && v.text !== last) last = v.text
    done = !!v.done
  }
  console.log(last || '(no output)')
  if (!done) console.log(`(timed out after ${timeoutMs / 1000} s)`)
  await Promise.race([send('Browser.close'), sleep(5000)])
} finally {
  ws?.close()
  await Promise.race([exited, sleep(5000)])
  // Make sure the whole headless Chrome tree is gone (it is our own temporary instance).
  if (process.platform === 'win32') spawn('taskkill', ['/PID', String(chrome.pid), '/T', '/F'], { stdio: 'ignore' })
  else chrome.kill('SIGKILL')
  // Chrome's child processes can take a while to let go of the profile's files.
  let removed = false
  for (let i = 0; i < 20 && !removed; i++) {
    await sleep(2000)
    try {
      fs.rmSync(profile, { recursive: true, force: true })
      removed = true
    } catch { /* still in use */ }
  }
  if (!removed) console.log(`(could not remove the temporary profile ${profile})`)
}
