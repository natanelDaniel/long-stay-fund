/** A probability set as a large figure. The % sign is set in the text face: the display face draws it as a fraction. */
export function Pct({ value, className }: { value: number; className?: string }) {
  return (
    <span className={className}>
      {Math.round(value * 100)}
      <span className="pct-sign">%</span>
    </span>
  )
}
