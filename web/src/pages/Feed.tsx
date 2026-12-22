import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { PetCard } from '../components/PetCard'
import { BUILD_HINT, useData, type PetView } from '../lib/data'
import { cleanName, pct, photoSrc, plural } from '../lib/format'
import { usePageTitle } from '../lib/usePageTitle'

const PAGE = 24

type Kind = 'all' | 'dog' | 'cat'

export function Feed() {
  usePageTitle(null)
  const { labelStatus, demoStatus, pets } = useData()
  const [params, setParams] = useSearchParams()
  const kind = (['dog', 'cat'].includes(params.get('kind') ?? '') ? params.get('kind') : 'all') as Kind
  const state = params.get('state') ?? ''
  const [shown, setShown] = useState(PAGE)

  const states = useMemo(() => {
    const m = new Map<string, number>()
    for (const p of pets) m.set(p.state, (m.get(p.state) ?? 0) + 1)
    return [...m.entries()].sort((a, b) => b[1] - a[1])
  }, [pets])

  const list = useMemo(
    () =>
      pets.filter(
        (p) => (kind === 'all' || (kind === 'dog' ? p.type === 1 : p.type === 2)) && (!state || p.state === state),
      ),
    [pets, kind, state],
  )

  const setFilter = (key: 'kind' | 'state', value: string) => {
    const next = new URLSearchParams(params)
    if (!value || value === 'all') next.delete(key)
    else next.set(key, value)
    setParams(next, { replace: true, preventScrollReset: true })
    setShown(PAGE)
  }

  const top = pets.filter((p) => !p.funded && p.photo).slice(0, 3)
  const noun = kind === 'dog' ? 'dog' : kind === 'cat' ? 'cat' : 'pet'

  return (
    <>
      <section className="hero wrap" aria-labelledby="hero-title">
        <div className="hero__card">
          <div className="hero__text">
            <h1 id="hero-title" className="hero__title rv">
              Some pets wait months for a home.
            </h1>
            <p className="hero__lead rv" style={{ ['--d' as string]: 1 }}>
              Fund their care while they wait. A model trained on 15,000 past PetFinder.my listings estimates how long
              each pet will stay in care, and the pets in greatest need come first.
            </p>
            <dl className="facts rv" style={{ ['--d' as string]: 2 }}>
              <div>
                <dt>RM 3.30</dt>
                <dd>buys one day of food and care</dd>
              </div>
              <div>
                <dt>
                  28<span className="pct-sign">%</span>
                </dt>
                <dd>of pets in the data were still waiting after 100 days</dd>
              </div>
              <div>
                <dt>RM 0</dt>
                <dd>is kept by us; you pay the rescuer</dd>
              </div>
            </dl>
            <div className="hero__actions rv" style={{ ['--d' as string]: 3 }}>
              <a href="#feed" className="btn btn--accent">
                Meet the pets who need help most
              </a>
              <Link to="/list" className="text-link">
                I am a rescuer
              </Link>
            </div>
          </div>
          <Plates pets={top} />
        </div>
      </section>

      <section id="feed" className="feed wrap" aria-labelledby="feed-title">
        <div className="feed__head rv">
          <div>
            <h2 id="feed-title" className="section-title">
              Who needs help most
            </h2>
            <p className="feed__count" aria-live="polite">
              {demoStatus === 'loading'
                ? 'Loading the pets…'
                : demoStatus === 'ready' || list.length > 0
                  ? `${plural(list.length, noun)}, ranked by the chance of waiting more than 100 days, capped at the chance with a standard listing.`
                  : 'No demo pets to show.'}
            </p>
          </div>
          <div className="filters">
            <div className="seg" role="radiogroup" aria-label="Dogs or cats">
              {(['all', 'dog', 'cat'] as Kind[]).map((k) => (
                <label key={k} className="seg__opt">
                  <input type="radio" name="kind" value={k} checked={kind === k} onChange={() => setFilter('kind', k)} />
                  <span>{k === 'all' ? 'All pets' : k === 'dog' ? 'Dogs' : 'Cats'}</span>
                </label>
              ))}
            </div>
            <label className="select">
              <span className="sr-only">State</span>
              <select value={state} onChange={(e) => setFilter('state', e.target.value)}>
                <option value="">All states</option>
                {states.map(([s, n]) => (
                  <option key={s} value={s}>
                    {s} ({n})
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        {demoStatus === 'missing' && (
          <p className="empty">
            The demo pets are not in this copy of the site. {BUILD_HINT}
            {labelStatus === 'ready' && ' The listing doctor works without them.'}
          </p>
        )}
        {demoStatus === 'error' && <p className="empty">The pets could not be loaded. Please refresh the page.</p>}
        {demoStatus === 'ready' && list.length === 0 && (
          <p className="empty">
            No {noun}s are listed in {state} right now.{' '}
            <button type="button" className="link-btn" onClick={() => setFilter('state', '')}>
              Show all states
            </button>
          </p>
        )}

        <div className="grid">
          {list.slice(0, shown).map((p, i) => (
            <PetCard key={p.id} pet={p} eager={i < 3} index={i} />
          ))}
        </div>
        {list.length > shown && (
          <div className="more">
            <button type="button" className="btn btn--ink" onClick={() => setShown((n) => n + PAGE)}>
              Show {Math.min(PAGE, list.length - shown)} more
            </button>
            <p className="more__note">
              Showing {shown} of {list.length}
            </p>
          </div>
        )}
      </section>

      <section className="reply" aria-labelledby="reply-title">
        <div className="reply__inner wrap">
          <p className="reply__para rv">
            Rescuers know their animals best. What they rarely see is which parts of a listing make people scroll past,
            and how long that will keep a pet in their care.
          </p>
          <div className="reply__card rv" style={{ ['--d' as string]: 1 }}>
            <h2 id="reply-title" className="reply__title">
              Caring for a pet?
            </h2>
            <p>
              List it here. While you type, the listing doctor shows the wait risk, the care goal and the changes that would
              help most.
            </p>
            <Link to="/list" className="btn btn--ink btn--bar">
              Open the listing doctor
            </Link>
          </div>
        </div>
      </section>
    </>
  )
}

function Plates({ pets }: { pets: PetView[] }) {
  if (!pets.length) return <div className="plates" aria-hidden="true" />
  return (
    <div className="plates rv" style={{ ['--d' as string]: 2 }}>
      {pets.map((p, i) => (
        <Link key={p.id} to={`/pet/${p.id}`} className={`plate plate--${i}`} aria-label={`${cleanName(p.name)}, ${pct(p.pLongStay)} likely to wait 100+ days`}>
          <img src={photoSrc(p.photo) ?? undefined} alt="" width={400} height={400} fetchPriority={i === 0 ? 'high' : 'auto'} />
          <span className="plate__caption" aria-hidden="true">
            <span className="plate__name">{cleanName(p.name)}</span>
            <span className="plate__pct">{pct(p.pLongStay)} likely to wait 100+ days</span>
          </span>
        </Link>
      ))}
    </div>
  )
}
