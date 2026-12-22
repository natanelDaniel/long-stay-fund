import { WEEK_RM, plural, rm } from '../lib/format'

/**
 * The care goal drawn as weeks of care. One cell is one week of food and care;
 * each sponsored week fills one cell.
 */
export function WeekCells({
  raisedRM,
  careGoalRM,
  size = 'sm',
  caption = true,
}: {
  raisedRM: number
  careGoalRM: number
  size?: 'sm' | 'lg'
  caption?: boolean
}) {
  // The goal may cover fewer days than the expected stay (it is capped by the standard listing), so the
  // cells follow the goal. A remainder under a quarter of a week joins the last cell.
  const weeks = Math.max(1, Math.ceil(careGoalRM / WEEK_RM - 0.25))
  const funded = raisedRM >= careGoalRM
  // Cells are counted in money: cell i holds RM [i x week, (i+1) x week), the last one ends at the goal.
  // So one "Sponsor a week" payment fills exactly one cell.
  const cells = Array.from({ length: weeks }, (_, i) => {
    const start = i * WEEK_RM
    const end = i === weeks - 1 ? careGoalRM : Math.min((i + 1) * WEEK_RM, careGoalRM)
    if (funded) return 1
    if (end <= start) return raisedRM >= start ? 1 : 0
    return Math.max(0, Math.min(1, (raisedRM - start) / (end - start)))
  })
  const fullWeeks = cells.filter((f) => f >= 1).length
  const label = `${rm(raisedRM)} of ${rm(careGoalRM)} raised. ${fullWeeks} of ${plural(weeks, 'week')} of care covered.`

  return (
    <div className={`weeks weeks--${size}`}>
      <div className="weeks__row" role="img" aria-label={label}>
        {cells.map((f, i) => (
          <span key={i} className="weeks__cell" style={{ ['--fill' as string]: f }} />
        ))}
      </div>
      {caption && (
        <p className="weeks__caption">
          {funded ? (
            <>
              <strong>Care covered.</strong> {rm(raisedRM)} raised for {plural(weeks, 'week')}.
            </>
          ) : (
            <>
              <strong>{rm(raisedRM)}</strong> of {rm(careGoalRM)} · {fullWeeks} of {plural(weeks, 'week')} covered
            </>
          )}
        </p>
      )}
    </div>
  )
}
