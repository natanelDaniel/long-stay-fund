import { useState, type FormEvent } from 'react'
import { Link, useParams } from 'react-router-dom'
import { DAILY_COST_RM } from '../ml'
import { PetCard } from '../components/PetCard'
import { Pct } from '../components/Pct'
import { useSponsor } from '../components/SponsorDialog'
import { WeekCells } from '../components/WeekCells'
import { BUILD_HINT, useData } from '../lib/data'
import { cleanName, fixText, formatAge, MONTH_RM, petNoun, photoSrc, plural, possessive, rm, WEEK_RM } from '../lib/format'
import { MAX_AMOUNT_RM, MIN_AMOUNT_RM } from '../lib/store'
import { usePageTitle } from '../lib/usePageTitle'

export function PetPage() {
  const { id = '' } = useParams()
  const { demoStatus, byId, pets } = useData()
  const pet = byId.get(id)
  usePageTitle(pet ? cleanName(pet.name) : { loading: 'Loading', ready: 'Pet not found', missing: 'Demo pets missing', error: 'Pet not loaded' }[demoStatus])

  // A pet published in this browser shows at once; a demo pet waits for the demo file.
  if (!pet && demoStatus === 'loading') {
    return (
      <section className="wrap page-pad">
        <p className="empty">Loading…</p>
      </section>
    )
  }
  if (!pet) {
    return (
      <section className="wrap page-pad">
        <h1 className="page-title">
          {demoStatus === 'missing' ? 'The demo pets are missing' : demoStatus === 'error' ? 'This pet could not be loaded' : 'We could not find this pet'}
        </h1>
        <p className="lead">
          {demoStatus === 'missing'
            ? `This copy of the site does not have them. ${BUILD_HINT}`
            : demoStatus === 'error'
              ? 'Check the connection, then refresh the page.'
              : 'The listing may have been removed, or the link is incomplete.'}
        </p>
        <Link to="/" className="btn btn--ink">
          See all pets waiting
        </Link>
      </section>
    )
  }

  const name = cleanName(pet.name)
  const src = photoSrc(pet.photo)
  const more = pets.filter((p) => p.id !== pet.id && !p.funded).slice(0, 3)
  const days = Math.round(pet.expectedDays)
  // The goal can cover fewer days than the expected stay: it is capped at the same pet with the standard listing.
  const goalDays = Math.round(pet.careGoalRM / DAILY_COST_RM)
  const goalBelowStay = pet.expectedDays - pet.careGoalRM / DAILY_COST_RM >= 1

  const facts: [string, string][] = [
    ['Animal', pet.type === 1 ? 'Dog' : 'Cat'],
    ['Breed', pet.breed],
    ['Sex', pet.gender],
    ['Age', formatAge(pet.ageMonths)],
    ['State', pet.state],
    ['Vaccinated', pet.vaccinated],
    ['Sterilised', pet.sterilized],
    ['Adoption fee', pet.fee ? rm(pet.fee) : 'Free'],
    ['Photos in the listing', String(pet.photoCount)],
  ]

  return (
    <>
      <div className="wrap crumbs">
        <Link to="/" className="text-link">
          All pets waiting
        </Link>
      </div>
      <article className="pet wrap" aria-labelledby="pet-title">
        <div className="pet__photo">
          {src ? (
            <img src={src} alt={`${name}, a ${petNoun(pet.type)} listed in ${pet.state}`} width={480} height={480} fetchPriority="high" />
          ) : (
            <div className="pet__nophoto">No photo yet</div>
          )}
        </div>

        <div className="pet__sheet">
          <h1 id="pet-title" className="pet__name">
            {name}
          </h1>
          <p className="pet__meta">
            {pet.gender === 'Group' ? `A group of ${pet.quantity} ${petNoun(pet.type)}s` : `${pet.gender} ${petNoun(pet.type)}`} ·{' '}
            {formatAge(pet.ageMonths)} · {pet.state}
          </p>

          <div className="pet__risk">
            <p className="pet__pct">
              <Pct value={pet.pLongStay} />
            </p>
            <p className="pet__risk-text">
              chance that {name} is still waiting for a home after 100 days. Expected days in care in the first 100 days:
              about {days}.
            </p>
          </div>

          {pet.reasons.length > 0 && (
            <section className="reasons" aria-labelledby="reasons-title">
              <h2 id="reasons-title" className="block-title">
                Why {name} may wait
              </h2>
              <ul className="reasons__list">
                {pet.reasons.map((r) => (
                  <li key={r}>{r}</li>
                ))}
              </ul>
              <p className="muted-note">These come from patterns in 15,000 past listings, not from {name} as an individual.</p>
            </section>
          )}

          <section className="pet__goal" aria-labelledby="goal-title">
            <h2 id="goal-title" className="block-title">
              {possessive(name)} care goal
            </h2>
            <WeekCells raisedRM={pet.raisedRM} careGoalRM={pet.careGoalRM} size="lg" />
            <p className="muted-note">
              {rm(pet.careGoalRM)} covers about {plural(goalDays, 'day')} of food and care at RM {DAILY_COST_RM.toFixed(2)} a day.
              {goalBelowStay && ' The care goal is capped at what this pet would get with a standard listing, so a weaker listing can’t raise it above that.'}
            </p>
          </section>

          <SponsorBox petId={pet.id} name={name} funded={pet.funded} />

          <section className="money" aria-labelledby="money-title">
            <h2 id="money-title" className="block-title">
              Where your money goes
            </h2>
            <p>
              You pay the rescuer caring for {name} directly, by DuitNow QR. Long Stay Fund never holds the money and
              takes no fee. Rescuers spend it on food, litter, vaccines and vet visits while {name} waits for a home.
            </p>
          </section>
        </div>
      </article>

      <section className="about wrap" aria-labelledby="about-title">
        <div className="about__words rv">
          <h2 id="about-title" className="section-title">
            About {name}
          </h2>
          {pet.description ? (
            <blockquote className="about__quote">
              <p>{fixText(pet.description)}</p>
              <footer>From the rescuer’s listing on PetFinder.my</footer>
            </blockquote>
          ) : (
            <p className="muted-note">The rescuer has not written a description yet.</p>
          )}
        </div>
        <dl className="facts-table rv" style={{ ['--d' as string]: 1 }}>
          {facts.map(([k, v]) => (
            <div key={k}>
              <dt>{k}</dt>
              <dd>{v}</dd>
            </div>
          ))}
        </dl>
      </section>

      {more.length > 0 && (
        <section className="morepets wrap" aria-labelledby="more-title">
          <h2 id="more-title" className="section-title">
            Also waiting
          </h2>
          <div className="grid">
            {more.map((p, i) => (
              <PetCard key={p.id} pet={p} index={i} />
            ))}
          </div>
        </section>
      )}
    </>
  )
}

function SponsorBox({ petId, name, funded }: { petId: string; name: string; funded: boolean }) {
  const { open } = useSponsor()
  const [choice, setChoice] = useState<'week' | 'month' | 'custom'>('week')
  const [custom, setCustom] = useState('')
  const [error, setError] = useState('')

  const amount = choice === 'week' ? WEEK_RM : choice === 'month' ? MONTH_RM : Math.round(Number(custom))
  const valid = Number.isFinite(amount) && amount >= MIN_AMOUNT_RM && amount <= MAX_AMOUNT_RM

  const submit = (e: FormEvent) => {
    e.preventDefault()
    if (!valid) {
      setError(`Enter an amount between ${rm(MIN_AMOUNT_RM)} and ${rm(MAX_AMOUNT_RM)}.`)
      return
    }
    setError('')
    open(petId, amount)
  }

  return (
    <form className="give" onSubmit={submit} aria-labelledby="give-title">
      <h2 id="give-title" className="block-title">
        {funded ? `${possessive(name)} care is covered for now` : `Sponsor ${name}`}
      </h2>
      {funded && <p className="muted-note">You can still give; the rescuer will put it towards the next weeks.</p>}
      <div className="give__options" role="radiogroup" aria-label="Amount">
        <label className="opt">
          <input type="radio" name="give" checked={choice === 'week'} onChange={() => setChoice('week')} />
          <span className="opt__rm">{rm(WEEK_RM)}</span>
          <span className="opt__what">1 week</span>
        </label>
        <label className="opt">
          <input type="radio" name="give" checked={choice === 'month'} onChange={() => setChoice('month')} />
          <span className="opt__rm">{rm(MONTH_RM)}</span>
          <span className="opt__what">1 month</span>
        </label>
        <label className="opt opt--custom">
          <input type="radio" name="give" checked={choice === 'custom'} onChange={() => setChoice('custom')} />
          <span className="opt__rm opt__input">
            <span aria-hidden="true">RM</span>
            <input
              type="number"
              inputMode="numeric"
              min={MIN_AMOUNT_RM}
              max={MAX_AMOUNT_RM}
              placeholder="Other"
              value={custom}
              aria-label="Other amount in ringgit"
              onFocus={() => setChoice('custom')}
              onChange={(e) => {
                setChoice('custom')
                setCustom(e.target.value)
              }}
            />
          </span>
          <span className="opt__what">Your amount</span>
        </label>
      </div>
      {error && (
        <p className="form-error" role="alert">
          {error}
        </p>
      )}
      <button type="submit" className="btn btn--accent btn--block btn--big">
        {valid ? `Sponsor ${name} · ${rm(amount)}` : `Sponsor ${name}`}
      </button>
    </form>
  )
}
