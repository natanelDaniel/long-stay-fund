/**
 * A QR-shaped picture for the simulated payment screen. It encodes nothing and cannot be scanned:
 * the modules come from a seeded pattern so each pet and amount gets its own picture.
 */
function hash(s: string): number {
  let h = 2166136261
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return h >>> 0
}

function rng(seed: number) {
  let a = seed || 1
  return () => {
    a ^= a << 13
    a ^= a >>> 17
    a ^= a << 5
    return ((a >>> 0) % 1000) / 1000
  }
}

const N = 29

function inFinder(x: number, y: number): boolean {
  const corners = [
    [0, 0],
    [N - 7, 0],
    [0, N - 7],
  ]
  return corners.some(([cx, cy]) => x >= cx - 1 && x <= cx + 7 && y >= cy - 1 && y <= cy + 7)
}

export function DemoQr({ seed, label }: { seed: string; label: string }) {
  const r = rng(hash(seed))
  const cells: string[] = []
  for (let y = 0; y < N; y++) {
    for (let x = 0; x < N; x++) {
      if (inFinder(x, y)) continue
      if (r() < 0.47) cells.push(`M${x} ${y}h1v1h-1z`)
    }
  }
  const finder = (cx: number, cy: number) =>
    `M${cx} ${cy}h7v7h-7z M${cx + 1} ${cy + 1}v5h5v-5z M${cx + 2} ${cy + 2}h3v3h-3z`
  return (
    <svg className="qr" viewBox={`-2 -2 ${N + 4} ${N + 4}`} role="img" aria-label={label} shapeRendering="crispEdges">
      <rect x={-2} y={-2} width={N + 4} height={N + 4} fill="#fff" />
      <path d={cells.join('')} fill="#111" />
      <path d={`${finder(0, 0)} ${finder(N - 7, 0)} ${finder(0, N - 7)}`} fill="#111" fillRule="evenodd" />
    </svg>
  )
}
