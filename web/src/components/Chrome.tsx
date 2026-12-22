import { Link, NavLink } from 'react-router-dom'
import { useData } from '../lib/data'
import { photoSrc } from '../lib/format'

/** The mark: four week cells, two of them covered. */
export function Mark({ size = 22 }: { size?: number }) {
  return (
    <svg className="mark" width={size} height={size} viewBox="0 0 22 22" aria-hidden="true">
      <rect x="0" y="0" width="10" height="10" rx="2" fill="var(--accent)" />
      <rect x="12" y="0" width="10" height="10" rx="2" fill="var(--accent)" />
      <rect x="0" y="12" width="10" height="10" rx="2" fill="currentColor" />
      <rect x="12" y="12" width="10" height="10" rx="2" fill="currentColor" opacity="0.28" />
    </svg>
  )
}

export function Header() {
  return (
    <header className="topbar">
      <div className="topbar__inner">
        <Link to="/" className="wordmark">
          <Mark />
          <span>Long Stay Fund</span>
        </Link>
        <nav className="topbar__nav" aria-label="Main">
          <NavLink to="/" end>
            Pets waiting
          </NavLink>
          <NavLink to="/how">
            How it <span className="nowrap">works</span>
          </NavLink>
        </nav>
        <Link to="/list" className="btn btn--ink btn--small">
          List a pet
        </Link>
      </div>
    </header>
  )
}

const SCALLOPS = 14

export function Footer() {
  // The stamp is a photo of a cat still waiting, from the demo listings. The first seven photos already appear
  // on the home and How pages, so it starts after them.
  const { pets } = useData()
  const stamp = photoSrc(pets.filter((p) => p.photo && !p.mine).slice(7).find((p) => p.type === 2)?.photo ?? null)
  // A row of semicircular scallops along the top edge of the card's back.
  const w = 100 / SCALLOPS
  let d = `M0 12`
  for (let i = 0; i < SCALLOPS; i++) d += ` A${w / 2} 12 0 0 1 ${(i + 1) * w} 12`
  d += ` V24 H0 Z`
  return (
    <footer className="curtain">
      <div className="back">
        <svg className="back__edge" viewBox="0 0 100 24" preserveAspectRatio="none" aria-hidden="true">
          <path d={d} fill="var(--paper)" />
        </svg>
        <div className="back__card">
          <div className="back__message">
            <p className="back__signoff">Thank you for waiting with them.</p>
            <p>
              Every pet here is a real listing from PetFinder.my. A week of food and care costs about RM 23, and the
              rescuer gets every ringgit you give.
            </p>
          </div>
          {stamp ? (
            <img className="back__stamp" src={stamp} width={88} height={117} alt="" loading="lazy" />
          ) : (
            <span className="back__stamp" aria-hidden="true" />
          )}
          <nav className="back__links" aria-label="Footer">
            <Link to="/">Pets waiting for a home</Link>
            <Link to="/list">List a pet with the listing doctor</Link>
            <Link to="/how">How the model and the money work</Link>
            <a href="https://www.petfinder.my/" target="_blank" rel="noreferrer">
              PetFinder.my
            </a>
          </nav>
          <p className="back__imprint">
            Long Stay Fund · an entry for PetFinder.my AI Fur Good, 2026 · Demo: no real payments are made
          </p>
          <p className="back__imprint">
            Pet photos and listings: PetFinder.my, from the competition’s data, shown with the hosts’ permission for this
            demo only.
          </p>
        </div>
      </div>
    </footer>
  )
}
