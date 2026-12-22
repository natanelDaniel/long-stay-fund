import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { DAILY_COST_RM, loadModelCard, MissingFileError, type ModelCard } from '../ml'
import { useData } from '../lib/data'
import { MONTH_RM, photoSrc, WEEK_RM } from '../lib/format'
import { CalibrationChart } from '../components/CalibrationChart'
import { usePageTitle } from '../lib/usePageTitle'

const n = (x: number) => x.toLocaleString('en-MY')

// Expected funds per 1,000 active visitors a month: published benchmarks, not measurements (the writeup's
// "Expected funds" section gives the sources and the range).
const FUNDS = {
  giveRatePct: 1.6, // share of nonprofit website visitors who give (M+R Benchmarks 2026)
  avgGiftRM: 35,
  lowGifts: 8, // low end of the range: 8 gifts of RM 25
  lowRM: 200,
  highRM: 1500, // high end: 30 gifts of RM 50
  gatewayFeeRM: 1.25, // per payment on Billplz's free plan, if a shelter uses a gateway instead of DuitNow
  domainRM: 4,
}
const gifts = Math.round(10 * FUNDS.giveRatePct) // per 1,000 visitors
const raised = gifts * FUNDS.avgGiftRM
const careDays = Math.round(raised / DAILY_COST_RM / 10) * 10
// The worst case: the low end of the range, every gift through a paid gateway, plus the domain.
const reachPct = Math.floor((100 * (FUNDS.lowRM - FUNDS.domainRM - FUNDS.lowGifts * FUNDS.gatewayFeeRM)) / FUNDS.lowRM)

export function How() {
  usePageTitle('How it works')
  const { pets } = useData()
  const pics = pets.filter((p) => p.photo && !p.mine).slice(3, 7)
  const [card, setCard] = useState<ModelCard | null>(null)
  const [cardError, setCardError] = useState<'missing' | 'error' | null>(null)

  useEffect(() => {
    let alive = true
    loadModelCard()
      .then((c) => alive && setCard(c))
      .catch((e) => alive && setCardError(e instanceof MissingFileError ? 'missing' : 'error'))
    return () => {
      alive = false
    }
  }, [])

  const steps = [
    {
      title: 'You choose a pet',
      text: 'The feed ranks pets by their chance of waiting over 100 days, capped at the chance with a standard listing. Pick one, and an amount: a week, a month, or your own.',
    },
    {
      title: 'You scan the rescuer’s QR',
      text: 'Each rescuer has their own DuitNow QR. Your banking app pays them directly, the way you pay at a market stall.',
    },
    {
      title: 'The rescuer gets every ringgit',
      text: 'The money lands in the rescuer’s account at once. We never hold it, so there is no wallet, no payout delay and no fee.',
    },
    {
      title: 'The weeks fill in',
      text: 'Each week you cover fills one cell on the pet’s card, until the care goal is met or the pet goes home.',
    },
  ]

  const t = card?.trainedOn
  const m = card?.adoptionModel

  return (
    <div className="how">
      <header className="how__head wrap page-pad">
        <h1 className="page-title">How Long Stay Fund works</h1>
        <p className="lead">
          A model reads each listing and estimates how long the pet will wait. The feed puts the greatest need first, and
          donors pay rescuers directly for the days of care that wait will cost.
        </p>
      </header>

      <section className="how__model wrap" aria-labelledby="model-title">
        <div className="how__text">
          <h2 id="model-title" className="section-title">
            The model
          </h2>
          <p>
            We trained it on {t ? n(t.listings) : 'about 15,000'} listings from {t ? n(t.rescuers) : 'thousands of'}{' '}
            rescuers on PetFinder.my, Malaysia’s largest adoption site, with {t ? n(t.photos) : 'their'} photos. For each
            listing we know how fast the pet was adopted, in five groups: the same day, within a week, within a month,
            within three months, or not within 100 days.
            {card && ` ${Math.round(card.longStayShare * 100)}% of the pets were not adopted within 100 days.`}
          </p>
          <p>
            The model reads what a rescuer puts in a listing: age, breed, health, fee, the description and the main photo.
            It returns the chance of each group. From those chances we take two numbers. The chance of no adoption within
            100 days ranks the feed. The expected days in care in the first 100 days, times RM {DAILY_COST_RM.toFixed(2)} a
            day, sets each pet’s care goal.
          </p>
          <p>
            Both numbers are also worked out for the same pet with a standard listing: five photos, an 80-word
            description, a name, no fee or video, and a typical clear photo. Photos, description, name, fee and videos
            cannot change that second prediction. We use the lower of the two, so a weaker listing never earns a pet a
            bigger goal, or a higher place in the feed, than the standard listing would.
          </p>
          <p>It runs in the rescuer’s browser. Nothing typed in the listing doctor is sent to a server.</p>
        </div>
        <div className="how__figures rv" style={{ ['--d' as string]: 1 }}>
          <h3 className="block-title">How well it predicts</h3>
          <p className="muted-note">Measured on listings the model never saw in training.</p>
          {cardError && (
            <p className="muted-note">
              {cardError === 'missing'
                ? 'The figures are not in this copy of the site (public/models/model_card.json).'
                : 'The figures could not be loaded. Please refresh the page.'}
            </p>
          )}
          <dl className="figs">
            <div>
              <dt className="figs__value">
                {m ? (
                  <>
                    {Math.round(m.aucLongStay * 100)}
                    <span className="pct-sign">%</span>
                  </>
                ) : (
                  '…'
                )}
              </dt>
              <dd>
                Shown a pet that waited over 100 days and one adopted sooner, the model ranks the long-waiter higher{' '}
                {m ? `${Math.round(m.aucLongStay * 100)} times in 100` : ''} (AUC {m ? m.aucLongStay.toFixed(3) : '…'}).
              </dd>
            </div>
            <div>
              <dt className="figs__value">{m ? `${m.daysMae.toFixed(1)} days` : '…'}</dt>
              <dd>
                Typical error in expected days in care, against {m ? `${m.daysMaePrior.toFixed(1)} days` : '…'} for a guess
                that ignores the listing.
              </dd>
            </div>
            <div>
              <dt className="figs__value">{m ? m.qwk.toFixed(3) : '…'}</dt>
              <dd>Agreement with the real adoption speed on the five groups (quadratic weighted kappa: 0 is chance, 1 is perfect).</dd>
            </div>
          </dl>
        </div>
      </section>

      {card?.ablation && card.calibration && (
        <section className="how__checks wrap" aria-labelledby="checks-title">
          <div className="how__text">
            <h2 id="checks-title" className="section-title">
              How we checked it
            </h2>
            <p>
              Every number on this page comes from five-fold cross-validation grouped by rescuer: the model is always tested
              on rescuers whose listings it never saw, because most rescuers who use the site will be new to it.
            </p>
            <table className="costs rv" style={{ ['--d' as string]: 1 }}>
              <caption className="sr-only">What each input adds</caption>
              <thead>
                <tr>
                  <th scope="col">Inputs (each row adds to the one above)</th>
                  <th scope="col" className="num">
                    Kappa
                  </th>
                  <th scope="col" className="num">
                    AUC
                  </th>
                </tr>
              </thead>
              <tbody>
                {card.ablation.map((r) => (
                  <tr key={r.inputs}>
                    <th scope="row">{r.inputs.charAt(0).toUpperCase() + r.inputs.slice(1)}</th>
                    <td className="num">{r.qwk.toFixed(3)}</td>
                    <td className="num">{r.auc.toFixed(3)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="muted-note">
              Kappa: agreement with the real adoption speed on five groups. AUC: how well it ranks pets who waited 100+ days
              above pets adopted sooner (0.5 is chance).
            </p>
            <p>
              <strong>A trap we avoided.</strong> Vaccinated pets look slower to be adopted, but only because they are older.
              Among pets over a year old, 39% of vaccinated pets waited 100+ days, against 48% of unvaccinated ones. A tool
              that simply chased a better prediction would tell rescuers not to vaccinate, so the listing doctor only
              suggests changes to the listing itself, never to the pet&rsquo;s care.
            </p>
            <p>
              <strong>The browser gives the notebook&rsquo;s answers.</strong> The site runs its own port of every step. On
              120 made-up test listings, each predicted chance matches the Python model to 16 decimal places.
            </p>
          </div>
          <div className="rv" style={{ ['--d' as string]: 2 }}>
            <CalibrationChart points={card.calibration} />
            <p className="muted-note" style={{ marginTop: 12 }}>
              When the model says 60%, about 60% of those pets really waited, so the chances on each card can be taken at
              face value.
            </p>
          </div>
        </section>
      )}

      <section className="how__who wrap" aria-labelledby="who-title">
        <h2 id="who-title" className="section-title">
          Who carries the long waits
        </h2>
        <p className="lead how__who-lead">
          The same data shows where help is needed most. Long stays fall on individual rescuers, and on listings without a
          photo.
        </p>
        <dl className="split">
          <div className="rv">
            <dt>
              44<span className="pct-sign">%</span>
            </dt>
            <dd>of pets listed by a rescuer with a single listing were still waiting after 100 days.</dd>
          </div>
          <div className="rv" style={{ ['--d' as string]: 1 }}>
            <dt>
              12<span className="pct-sign">%</span>
            </dt>
            <dd>was the share for pets listed by rescuers with 100 or more listings.</dd>
          </div>
          <div className="rv" style={{ ['--d' as string]: 2 }}>
            <dt>
              62<span className="pct-sign">%</span>
            </dt>
            <dd>of pets whose listing had no photo were still waiting after 100 days.</dd>
          </div>
        </dl>
      </section>

      <section className="how__money" aria-labelledby="money-flow-title">
        <div className="wrap">
          <h2 id="money-flow-title" className="section-title">
            Where the money goes
          </h2>
          <p className="lead how__money-lead">
            A week of care is {`RM ${WEEK_RM}`} and a month is {`RM ${MONTH_RM}`}, based on what Malaysian rescuers spend
            on food, litter, vaccines and vet visits: about RM 100 a month for each animal.
          </p>
          <ol className="flow">
            {steps.map((s, i) => (
              <li key={s.title} className="flow__step rv" style={{ ['--d' as string]: i }}>
                <h3 className="flow__title">{s.title}</h3>
                <p>{s.text}</p>
                {pics[i] && <img src={photoSrc(pics[i].photo) ?? undefined} alt="" width={320} height={400} loading="lazy" className="flow__pic" />}
              </li>
            ))}
          </ol>
          <p className="muted-note how__demo-note">
            In this demo the payment is simulated, and sponsorships are saved only in your browser.
          </p>
        </div>
      </section>

      <section className="how__cost wrap" aria-labelledby="cost-title">
        <div className="how__text">
          <h2 id="cost-title" className="section-title">
            What it costs to run
          </h2>
          <p>
            The site is a set of static files, and the models run on the rescuer’s phone or laptop. A prediction costs us
            nothing on a server, so the running cost stays flat however many rescuers use it.
          </p>
          <p>
            Donors never download a model. A rescuer downloads the adoption model once (about 2.2 MB), and the photo
            model with its runtime (about 30 MB) only when they add a photo.
          </p>
          <p>
            Shelters that prefer a payment gateway pay its fee instead: RM 0 per FPX payment on toyyibPay&rsquo;s
            non-profit plan, or RM 1.25 on Billplz&rsquo;s free plan, about RM {gifts * FUNDS.gatewayFeeRM} for the{' '}
            {gifts} gifts we expect each month from 1,000 visitors.
          </p>
        </div>
        <table className="costs rv" style={{ ['--d' as string]: 1 }}>
          <caption className="sr-only">Monthly running cost for 1,000 active users</caption>
          <thead>
            <tr>
              <th scope="col">Item</th>
              <th scope="col" className="num">
                Per month, 1,000 users
              </th>
            </tr>
          </thead>
          <tbody>
            <tr>
              <th scope="row">Static hosting and bandwidth (Cloudflare Pages, no bandwidth quota)</th>
              <td className="num">RM 0</td>
            </tr>
            <tr>
              <th scope="row">Predictions (in the browser)</th>
              <td className="num">RM 0</td>
            </tr>
            <tr>
              <th scope="row">Payment fees (RM 0 by DuitNow transfer to a rescuer; a paid gateway costs more)</th>
              <td className="num">RM 0 to {gifts * FUNDS.gatewayFeeRM}</td>
            </tr>
            <tr>
              <th scope="row">Database for confirmed sponsorships (free tier: 100,000 writes a day)</th>
              <td className="num">RM 0</td>
            </tr>
            <tr>
              <th scope="row">Domain name</th>
              <td className="num">about RM 4</td>
            </tr>
          </tbody>
          <tfoot>
            <tr>
              <th scope="row">Total</th>
              <td className="num">RM 4 to 25</td>
            </tr>
          </tfoot>
        </table>
      </section>

      <section className="how__funds wrap" aria-labelledby="funds-title">
        <h2 id="funds-title" className="section-title">
          What 1,000 visitors could raise
        </h2>
        <p className="lead how__funds-lead">
          A demo cannot measure real donations, so this uses published benchmarks: {FUNDS.giveRatePct}% of visitors to
          nonprofit websites give (M+R Benchmarks 2026), and we assume an average gift of RM {FUNDS.avgGiftRM}, between a
          week and a month of care.
        </p>
        <dl className="split">
          <div className="rv">
            <dt>RM {n(raised)}</dt>
            <dd>
              a month from 1,000 active visitors: {gifts} gifts of RM {FUNDS.avgGiftRM}. Lower and higher assumptions
              give RM {n(FUNDS.lowRM)} to RM {n(FUNDS.highRM)}.
            </dd>
          </div>
          <div className="rv" style={{ ['--d' as string]: 1 }}>
            <dt>{n(careDays)}</dt>
            <dd>days of care that pays for, at RM {DAILY_COST_RM.toFixed(2)} a day.</dd>
          </div>
          <div className="rv" style={{ ['--d' as string]: 2 }}>
            <dt>
              {reachPct}
              <span className="pct-sign">%</span>
            </dt>
            <dd>or more of the money reaches the animals after running costs, even at the low end of the range.</dd>
          </div>
        </dl>
      </section>

      <section className="how__limits wrap" aria-labelledby="limits-title">
        <h2 id="limits-title" className="section-title">
          What the model cannot do
        </h2>
        <ul className="limits">
          <li>
            <strong>It repeats past tastes.</strong> It learns from who was adopted before, so it rates older and
            mixed-breed pets as slower. We use that to send them more help, never to hide them.
          </li>
          <li>
            <strong>It knows the listing, not the pet.</strong> A shy dog with a great photo may still wait. Rescuers know
            their animals; the numbers are a guide.
          </li>
          <li>
            <strong>Its tips are patterns, not promises.</strong> “Add two photos” is what helped similar listings on
            average. It may not change the wait for one particular pet.
          </li>
        </ul>
        <div className="how__actions">
          <Link to="/" className="btn btn--accent">
            See the pets waiting
          </Link>
          <Link to="/list" className="text-link">
            Try the listing doctor
          </Link>
        </div>
      </section>
    </div>
  )
}
