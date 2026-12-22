import { createContext, use, useCallback, useEffect, useMemo, useRef, useState, type FormEvent, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { DAILY_COST_RM } from '../ml'
import { useData } from '../lib/data'
import { cleanName, MONTH_RM, photoSrc, plural, possessive, rm, WEEK_RM } from '../lib/format'
import { addSponsorship, canSponsorToday, DAILY_SPONSOR_CAP, MAX_AMOUNT_RM, MIN_AMOUNT_RM } from '../lib/store'
import { DemoQr } from './DemoQr'
import { WeekCells } from './WeekCells'

type Step = 'amount' | 'pay' | 'paying' | 'done' | 'cap'

interface SponsorApi {
  /** Open the sponsor flow for a pet. With an amount, it goes straight to the payment screen. */
  open: (petId: string, amountRM?: number) => void
}

const SponsorContext = createContext<SponsorApi>({ open: () => {} })

// oxlint-disable-next-line react/only-export-components
export function useSponsor(): SponsorApi {
  return use(SponsorContext)
}

export function SponsorProvider({ children }: { children: ReactNode }) {
  const { byId } = useData()
  const ref = useRef<HTMLDialogElement>(null)
  const [petId, setPetId] = useState<string | null>(null)
  const [step, setStep] = useState<Step>('amount')
  const [choice, setChoice] = useState<'week' | 'month' | 'custom'>('week')
  const [custom, setCustom] = useState('50')
  const [paidRM, setPaidRM] = useState(0)
  const [error, setError] = useState('')

  const pet = petId ? byId.get(petId) : undefined
  const name = pet ? cleanName(pet.name) : ''

  const amount = choice === 'week' ? WEEK_RM : choice === 'month' ? MONTH_RM : Math.round(Number(custom))
  const amountValid = Number.isFinite(amount) && amount >= MIN_AMOUNT_RM && amount <= MAX_AMOUNT_RM

  const open = useCallback((id: string, preset?: number) => {
    setPetId(id)
    setError('')
    if (preset === WEEK_RM) setChoice('week')
    else if (preset === MONTH_RM) setChoice('month')
    else if (preset) {
      setChoice('custom')
      setCustom(String(preset))
    } else setChoice('week')
    setStep(!canSponsorToday() ? 'cap' : preset ? 'pay' : 'amount')
    requestAnimationFrame(() => {
      const d = ref.current
      if (d && !d.open) d.showModal()
    })
  }, [])

  const close = useCallback(() => ref.current?.close(), [])

  // Close on a click on the backdrop.
  useEffect(() => {
    const d = ref.current
    if (!d) return
    const onClick = (e: MouseEvent) => {
      if (e.target === d) d.close()
    }
    d.addEventListener('click', onClick)
    return () => d.removeEventListener('click', onClick)
  }, [])

  const toPay = (e: FormEvent) => {
    e.preventDefault()
    if (!amountValid) {
      setError(`Choose an amount between ${rm(MIN_AMOUNT_RM)} and ${rm(MAX_AMOUNT_RM)}.`)
      return
    }
    setError('')
    setStep('pay')
  }

  const pay = (e: FormEvent<HTMLFormElement>) => {
    e.preventDefault()
    if (!pet) return
    const form = new FormData(e.currentTarget)
    const trap = String(form.get('website') ?? '')
    setStep('paying')
    window.setTimeout(() => {
      if (trap) {
        // Honeypot filled: a bot. Show the same screen, record nothing.
        setPaidRM(amount)
        setStep('done')
        return
      }
      const res = addSponsorship(pet.id, amount)
      if (!res.ok) {
        if (res.reason === 'cap') setStep('cap')
        else {
          setError(`Choose an amount between ${rm(MIN_AMOUNT_RM)} and ${rm(MAX_AMOUNT_RM)}.`)
          setStep('amount')
        }
        return
      }
      setPaidRM(amount)
      setStep('done')
    }, 900)
  }

  const api = useMemo(() => ({ open }), [open])
  const days = Math.round(paidRM / DAILY_COST_RM)

  return (
    <SponsorContext value={api}>
      {children}
      <dialog ref={ref} className="sponsor" aria-labelledby="sponsor-title" onClose={() => setPetId(null)}>
        {pet && (
          <div className="sponsor__sheet" key={pet.id}>
            <header className="sponsor__head">
              {pet.photo && <img src={photoSrc(pet.photo) ?? undefined} alt="" width={64} height={64} className="sponsor__thumb" />}
              <div>
                <h2 id="sponsor-title" className="sponsor__title">
                  {step === 'done' ? 'Thank you' : `Sponsor ${name}`}
                </h2>
                <p className="sponsor__sub">
                  {pet.breed} · {pet.state}
                </p>
              </div>
              <button type="button" className="sponsor__close" onClick={close} aria-label="Close">
                <svg viewBox="0 0 20 20" width="20" height="20" aria-hidden="true">
                  <path d="M5 5l10 10M15 5L5 15" stroke="currentColor" strokeWidth="2" strokeLinecap="round" />
                </svg>
              </button>
            </header>

            {step === 'amount' && (
              <form className="sponsor__body" onSubmit={toPay}>
                <fieldset className="amounts">
                  <legend className="amounts__legend">How much would you like to give?</legend>
                  <label className="amount">
                    <input type="radio" name="amount" checked={choice === 'week'} onChange={() => setChoice('week')} />
                    <span className="amount__rm">{rm(WEEK_RM)}</span>
                    <span className="amount__what">One week of food and care</span>
                  </label>
                  <label className="amount">
                    <input type="radio" name="amount" checked={choice === 'month'} onChange={() => setChoice('month')} />
                    <span className="amount__rm">{rm(MONTH_RM)}</span>
                    <span className="amount__what">One month of food and care</span>
                  </label>
                  <label className="amount amount--custom">
                    <input type="radio" name="amount" checked={choice === 'custom'} onChange={() => setChoice('custom')} />
                    <span className="amount__rm">Other amount</span>
                    <span className="amount__field">
                      <span aria-hidden="true">RM</span>
                      <input
                        type="number"
                        inputMode="numeric"
                        min={MIN_AMOUNT_RM}
                        max={MAX_AMOUNT_RM}
                        step={1}
                        value={custom}
                        aria-label="Other amount in ringgit"
                        onFocus={() => setChoice('custom')}
                        onChange={(e) => {
                          setChoice('custom')
                          setCustom(e.target.value)
                        }}
                      />
                    </span>
                  </label>
                </fieldset>
                {amountValid && (
                  <p className="sponsor__note">
                    {rm(amount)} covers about {plural(Math.max(1, Math.round(amount / DAILY_COST_RM)), 'day')} of {possessive(name)} care.
                  </p>
                )}
                {error && (
                  <p className="sponsor__error" role="alert">
                    {error}
                  </p>
                )}
                <button type="submit" className="btn btn--accent btn--block">
                  Continue to payment
                </button>
              </form>
            )}

            {(step === 'pay' || step === 'paying') && (
              <form className="sponsor__body" onSubmit={pay}>
                <p className="demo-flag" role="note">
                  <strong>Demo:</strong> no real payment is made.
                </p>
                <div className="duitnow">
                  <div className="duitnow__qr">
                    <DemoQr seed={`${pet.id}:${amount}`} label="Sample DuitNow QR code for the demo. It cannot be scanned." />
                  </div>
                  <div className="duitnow__text">
                    <p className="duitnow__brand">DuitNow QR</p>
                    <p className="duitnow__amount">{rm(amount)}</p>
                    <p className="duitnow__payee">
                      Paid straight to the rescuer caring for {name}. Long Stay Fund never holds the money.
                    </p>
                    <button type="button" className="link-btn" onClick={() => setStep('amount')} disabled={step === 'paying'}>
                      Change amount
                    </button>
                  </div>
                </div>
                <div className="hp" aria-hidden="true">
                  <label>
                    Website
                    <input type="text" name="website" tabIndex={-1} autoComplete="off" defaultValue="" />
                  </label>
                </div>
                <button type="submit" className="btn btn--accent btn--block" disabled={step === 'paying'} aria-busy={step === 'paying'}>
                  {step === 'paying' ? 'Confirming the payment…' : 'Simulate payment'}
                </button>
                <p className="sponsor__fine">In the live version you would scan this code with your banking app.</p>
              </form>
            )}

            {step === 'done' && (
              <div className="sponsor__body sponsor__done">
                <p className="sponsor__thanks">
                  Your {rm(paidRM)} covers about {plural(Math.max(1, days), 'day')} of {possessive(name)} food and care.
                </p>
                <WeekCells raisedRM={pet.raisedRM} careGoalRM={pet.careGoalRM} size="lg" />
                <p className="sponsor__fine">Payment simulated. Nothing was charged.</p>
                <div className="sponsor__actions">
                  <button type="button" className="btn btn--ink" onClick={close}>
                    Done
                  </button>
                  <Link to={`/pet/${pet.id}`} className="btn btn--plain" onClick={close}>
                    {`See ${possessive(name)} page`}
                  </Link>
                </div>
              </div>
            )}

            {step === 'cap' && (
              <div className="sponsor__body">
                <p className="sponsor__thanks">You have been generous today.</p>
                <p className="sponsor__note">
                  This demo allows {plural(DAILY_SPONSOR_CAP, 'simulated sponsorship')} a day on each device, and you have
                  reached it. Please come back tomorrow, or share {possessive(name)} page with a friend who might help.
                </p>
                <button type="button" className="btn btn--ink btn--block" onClick={close}>
                  Close
                </button>
              </div>
            )}
          </div>
        )}
      </dialog>
    </SponsorContext>
  )
}
