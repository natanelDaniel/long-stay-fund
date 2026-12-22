// Vite config for the dev-only embed check page (tools/embed-check.html); the app keeps using vite.config.ts.
// Same settings as the app, plus its own cacheDir so it can run next to the app's dev server without
// sharing (and re-optimizing) node_modules/.vite, and a build that has only the check page.
//   dev:     npx vite --config tools/vite.embed-check.config.ts      -> http://localhost:5174/tools/embed-check.html
//   build:   npx vite build --config tools/vite.embed-check.config.ts   (writes tools/.dist-check)
//   preview: npx vite preview --config tools/vite.embed-check.config.ts
// The page also fetches tools/parity-ref.json and tools/parity-images/*, which the build does not copy:
// copy them into tools/.dist-check/tools/ before preview.
import react from '@vitejs/plugin-react'
import { fileURLToPath } from 'node:url'
import { defineConfig } from 'vite'

const web = fileURLToPath(new URL('..', import.meta.url))
// EMBED_CHECK_COI=1 sends the two headers that make the page cross-origin isolated, so ONNX Runtime
// can use WASM threads (the same headers production would need).
const headers = process.env.EMBED_CHECK_COI === '1'
  ? { 'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'require-corp' }
  : {}

export default defineConfig({
  root: web,
  cacheDir: fileURLToPath(new URL('../node_modules/.vite-embed-check', import.meta.url)),
  plugins: [react()],
  server: { port: 5174, strictPort: true, headers },
  preview: { port: 5174, strictPort: true, headers },
  build: {
    outDir: fileURLToPath(new URL('./.dist-check', import.meta.url)),
    emptyOutDir: true,
    rollupOptions: { input: { 'embed-check': fileURLToPath(new URL('./embed-check.html', import.meta.url)) } },
  },
})
