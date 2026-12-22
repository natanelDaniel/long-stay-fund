import { Link } from 'react-router-dom'
import type { PetView } from '../lib/data'
import { cleanName, formatAge, photoSrc, rm, WEEK_RM } from '../lib/format'
import { Pct } from './Pct'
import { useSponsor } from './SponsorDialog'
import { WeekCells } from './WeekCells'

export function PetCard({ pet, eager = false, index = 0 }: { pet: PetView; eager?: boolean; index?: number }) {
  const { open } = useSponsor()
  const name = cleanName(pet.name)
  const src = photoSrc(pet.photo)
  const href = `/pet/${pet.id}`

  return (
    <article className="kcard rv" style={{ ['--d' as string]: index % 4 }} aria-labelledby={`pet-${pet.id}`}>
      <Link to={href} className="kcard__photo" tabIndex={-1} aria-hidden="true">
        {src && <img src={src} alt="" width={400} height={400} loading={eager ? 'eager' : 'lazy'} decoding="async" />}
      </Link>
      <div className="kcard__body">
        <h3 className="kcard__name" id={`pet-${pet.id}`}>
          <Link to={href}>{name}</Link>
        </h3>
        <p className="kcard__meta">
          {pet.gender} · {formatAge(pet.ageMonths)} · {pet.breed}
          <br />
          {pet.state}
          {pet.mine && ' · listed by you'}
        </p>
        <div className="kcard__risk">
          <span className="kcard__risk-label">Likely to wait 100+ days</span>
          <Pct className="kcard__pct" value={pet.pLongStay} />
        </div>
        <WeekCells raisedRM={pet.raisedRM} careGoalRM={pet.careGoalRM} />
      </div>
      <div className="kcard__stub">
        {pet.funded ? (
          <p className="kcard__covered">
            Care covered for now. <Link to={href}>See {name}</Link>
          </p>
        ) : (
          <button type="button" className="btn btn--accent btn--block" onClick={() => open(pet.id, WEEK_RM)}>
            Sponsor a week · {rm(WEEK_RM)}
            <span className="sr-only"> for {name}</span>
          </button>
        )}
      </div>
    </article>
  )
}
