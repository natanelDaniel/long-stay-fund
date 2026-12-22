import { useState } from 'react'

export interface CalibrationPoint {
  predicted: number // mean predicted chance of waiting 100+ days in the bin, 0-1
  actual: number // share of those pets that really waited 100+ days, 0-1
  n: number // pets in the bin
}

// Plot geometry (SVG units). The plot is square so the diagonal sits at 45 degrees.
const W = 360
const H = 330
const L = 48
const R = 16
const T = 16
const B = 54
const PW = W - L - R
const PH = H - T - B
const x = (v: number) => L + v * PW
const y = (v: number) => T + (1 - v) * PH
const TICKS = [0, 0.25, 0.5, 0.75, 1]
const pct = (v: number) => `${Math.round(v * 100)}%`
const count = (v: number) => v.toLocaleString('en-MY')

/**
 * Out-of-fold calibration of P(long stay): one point per bin of predictions.
 * Single series (no legend); the dashed diagonal is the "perfect calibration" reference.
 * Hover or focus a point for its numbers; the same numbers are in the table below the chart.
 */
export function CalibrationChart({ points }: { points: CalibrationPoint[] }) {
  const [active, setActive] = useState<number | null>(null)
  const a = active === null ? null : points[active]
  const line = points.map((p) => `${x(p.predicted).toFixed(1)},${y(p.actual).toFixed(1)}`).join(' ')

  return (
    <figure className="calib">
      <figcaption className="calib__title">
        Predicted chance of a 100-day wait, against what really happened
      </figcaption>
      <div className="calib__plot">
        <svg viewBox={`0 0 ${W} ${H}`} role="group" aria-label="Calibration chart: predicted chance against actual share">
          {TICKS.map((t) => (
            <g key={t} aria-hidden="true">
              <line className="calib__grid" x1={x(0)} x2={x(1)} y1={y(t)} y2={y(t)} />
              <line className="calib__grid" x1={x(t)} x2={x(t)} y1={y(0)} y2={y(1)} />
              <text className="calib__tick" x={L - 8} y={y(t)} dy="0.32em" textAnchor="end">
                {pct(t)}
              </text>
              <text className="calib__tick" x={x(t)} y={y(0) + 18} textAnchor="middle">
                {pct(t)}
              </text>
            </g>
          ))}
          <g aria-hidden="true">
            <line className="calib__ref" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} />
            <text className="calib__ref-label" x={x(0.97)} y={y(0.97) + 16} textAnchor="end">
              Perfect calibration
            </text>
            <text className="calib__axis" x={L + PW / 2} y={H - 8} textAnchor="middle">
              Predicted chance
            </text>
            <text className="calib__axis" transform={`translate(13 ${T + PH / 2}) rotate(-90)`} textAnchor="middle">
              Share that waited 100+ days
            </text>
            <polyline className="calib__line" points={line} />
          </g>
          {points.map((p, i) => (
            <g
              key={i}
              className={`calib__pt${active === i ? ' is-active' : ''}`}
              tabIndex={0}
              role="img"
              aria-label={`Predicted ${pct(p.predicted)}, actually ${pct(p.actual)}, ${count(p.n)} pets`}
              onPointerEnter={() => setActive(i)}
              onPointerLeave={() => setActive((v) => (v === i ? null : v))}
              onFocus={() => setActive(i)}
              onBlur={() => setActive((v) => (v === i ? null : v))}
            >
              <circle className="calib__hit" cx={x(p.predicted)} cy={y(p.actual)} r={14} />
              <circle className="calib__dot" cx={x(p.predicted)} cy={y(p.actual)} r={active === i ? 6 : 4.5} />
            </g>
          ))}
        </svg>
        {a && (
          <div
            className="calib__tip"
            role="status"
            style={{
              left: `${(x(a.predicted) / W) * 100}%`,
              top: `${(y(a.actual) / H) * 100}%`,
            }}
          >
            <strong>{pct(a.actual)} waited</strong>
            <span>
              predicted {pct(a.predicted)} · {count(a.n)} pets
            </span>
          </div>
        )}
      </div>
      <details className="calib__table">
        <summary>Show the numbers</summary>
        <table>
          <thead>
            <tr>
              <th scope="col">Predicted</th>
              <th scope="col">Actually waited</th>
              <th scope="col">Pets</th>
            </tr>
          </thead>
          <tbody>
            {points.map((p, i) => (
              <tr key={i}>
                <td>{pct(p.predicted)}</td>
                <td>{pct(p.actual)}</td>
                <td>{count(p.n)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  )
}
