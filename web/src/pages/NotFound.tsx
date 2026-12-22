import { Link } from 'react-router-dom'
import { usePageTitle } from '../lib/usePageTitle'

export function NotFound() {
  usePageTitle('Page not found')
  return (
    <section className="wrap page-pad">
      <h1 className="page-title">This page is not here</h1>
      <p className="lead">The link may be old or mistyped. The pets are still waiting on the home page.</p>
      <Link to="/" className="btn btn--ink">
        See the pets waiting
      </Link>
    </section>
  )
}
