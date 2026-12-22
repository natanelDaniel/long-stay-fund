import { memo, useCallback, useDeferredValue, useEffect, useId, useMemo, useRef, useState, type ChangeEvent, type ReactNode } from 'react'
import { useNavigate } from 'react-router-dom'
import { embedImage, labels, loadPredictor, MissingFileError, predict, predictorReady, whatIf, type ListingInput, type PetType, type Prediction } from '../ml'
import { Pct } from '../components/Pct'
import { BUILD_HINT, useData } from '../lib/data'
import { pct, plural, rm } from '../lib/format'
import { publishPet } from '../lib/store'
import { usePageTitle } from '../lib/usePageTitle'

const DEFAULT_BREED: Record<PetType, number> = { 1: 307, 2: 266 }
const YES_NO = ['Yes', 'No', 'Not sure'] as const
const SPEED = ['Same day', '1 to 7 days', '8 to 30 days', '31 to 90 days', 'Not within 100 days']

// Option lists are built once: re-rendering hundreds of <option>s on every keystroke made typing slow.
const YEAR_OPTIONS = Array.from({ length: 21 }, (_, y) => (
  <option key={y} value={y}>
    {y}
  </option>
))
const MONTH_OPTIONS = Array.from({ length: 12 }, (_, m) => (
  <option key={m} value={m}>
    {m}
  </option>
))

const initialInput: ListingInput = {
  type: 1,
  name: '',
  ageMonths: 3,
  breed1: DEFAULT_BREED[1],
  breed2: 0,
  gender: 2,
  color1: 1,
  color2: 0,
  color3: 0,
  maturitySize: 2,
  furLength: 1,
  vaccinated: 2,
  dewormed: 2,
  sterilized: 2,
  health: 1,
  quantity: 1,
  fee: 0,
  state: 41326,
  videoAmt: 0,
  photoAmt: 0,
  description: '',
  rescuerListings: 1,
}

interface Photo {
  file: File
  url: string
}

type EmbedState = 'none' | 'working' | 'done' | 'error'
type ModelState = 'loading' | 'ready' | 'missing' | 'error'

// The photo model is downloaded on the first photo only; later photos are read at once.
let photoModelUsed = false

export function ListPet() {
  usePageTitle('List a pet')
  // Only the breed, colour and state names are needed here, not the demo pets.
  const { labelStatus } = useData()
  // The adoption model (about 2 MB) loads only here, never on the donor pages.
  const [model, setModel] = useState<ModelState>(() => (predictorReady() ? 'ready' : 'loading'))
  const [attempt, setAttempt] = useState(0)

  useEffect(() => {
    if (predictorReady()) return
    let alive = true
    loadPredictor()
      .then(() => alive && setModel('ready'))
      .catch((e) => alive && setModel(e instanceof MissingFileError ? 'missing' : 'error'))
    return () => {
      alive = false
    }
  }, [attempt])

  if (labelStatus !== 'ready') {
    return (
      <section className="wrap page-pad">
        <h1 className="page-title">List a pet</h1>
        <p className="empty">
          {labelStatus === 'missing'
            ? `The breed, colour and state names are not in this copy of the site. ${BUILD_HINT}`
            : labelStatus === 'error'
              ? 'The page could not be loaded. Please refresh it.'
              : 'Loading…'}
        </p>
      </section>
    )
  }
  return (
    <ListingDoctor
      model={model}
      retry={() => {
        setModel('loading')
        setAttempt((n) => n + 1)
      }}
    />
  )
}

function ListingDoctor({ model, retry }: { model: ModelState; retry: () => void }) {
  const lab = labels()
  const navigate = useNavigate()
  const [input, setInput] = useState<ListingInput>(initialInput)
  const [photos, setPhotos] = useState<Photo[]>([])
  const [embedding, setEmbedding] = useState<Float32Array | null>(null)
  const [embedState, setEmbedState] = useState<EmbedState>('none')
  const [publishError, setPublishError] = useState('')
  const [publishing, setPublishing] = useState(false)
  const embedRun = useRef(0)

  const set = useCallback(
    <K extends keyof ListingInput>(key: K, value: ListingInput[K]) => setInput((s) => ({ ...s, [key]: value })),
    [],
  )

  const breeds = useMemo(() => lab.breeds.filter((b) => b.type === input.type).sort((a, b) => a.name.localeCompare(b.name)), [lab, input.type])
  const states = useMemo(() => [...lab.states].sort((a, b) => a.name.localeCompare(b.name)), [lab])
  const breedOptions = useMemo(
    () =>
      breeds.map((b) => (
        <option key={b.id} value={b.id}>
          {b.name}
        </option>
      )),
    [breeds],
  )
  const colorOptions = useMemo(
    () =>
      lab.colors.map((c) => (
        <option key={c.id} value={c.id}>
          {c.name}
        </option>
      )),
    [lab],
  )
  const stateOptions = useMemo(
    () =>
      states.map((st) => (
        <option key={st.id} value={st.id}>
          {st.name}
        </option>
      )),
    [states],
  )

  // Typing stays smooth: the model reads a deferred copy of the form.
  const deferred = useDeferredValue(input)
  const ready = model === 'ready'
  const prediction = useMemo(() => (ready ? predict(deferred, embedding) : null), [ready, deferred, embedding])
  const helps = useMemo(
    () =>
      ready
        ? whatIf(deferred, embedding)
            .filter((w) => w.deltaDays <= -0.5)
            .sort((a, b) => a.deltaDays - b.deltaDays)
        : [],
    [ready, deferred, embedding],
  )

  // Object URLs for the previews are released when a photo is removed or the page closes.
  const photosRef = useRef(photos)
  useEffect(() => {
    photosRef.current = photos
  }, [photos])
  useEffect(() => () => photosRef.current.forEach((p) => URL.revokeObjectURL(p.url)), [])

  const onType = (t: PetType) =>
    setInput((s) => (s.type === t ? s : { ...s, type: t, breed1: DEFAULT_BREED[t], breed2: 0 }))

  const onPhotos = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = [...(e.target.files ?? [])].filter((f) => f.type.startsWith('image/')).slice(0, 12)
    e.target.value = ''
    if (!files.length) return
    const next = [...photos, ...files.map((file) => ({ file, url: URL.createObjectURL(file) }))].slice(0, 12)
    setPhotos(next)
    set('photoAmt', next.length)
    if (photos.length === 0) await runEmbed(next[0].file)
  }

  const runEmbed = useCallback(async (file: File | undefined) => {
    const run = ++embedRun.current
    if (!file) {
      setEmbedding(null)
      setEmbedState('none')
      return
    }
    setEmbedState('working')
    try {
      const emb = await embedImage(file)
      photoModelUsed = true
      if (run !== embedRun.current) return
      setEmbedding(emb)
      setEmbedState('done')
    } catch {
      if (run !== embedRun.current) return
      setEmbedding(null)
      setEmbedState('error')
    }
  }, [])

  const removePhoto = (i: number) => {
    const next = photos.filter((_, j) => j !== i)
    URL.revokeObjectURL(photos[i].url)
    setPhotos(next)
    set('photoAmt', next.length)
    if (i === 0) void runEmbed(next[0]?.file)
  }

  const retryPhoto = useCallback(() => void runEmbed(photosRef.current[0]?.file), [runEmbed])

  const missing: string[] = []
  if (!input.name.trim()) missing.push('a name')
  if (!photos.length) missing.push('a photo')

  const publish = async () => {
    if (missing.length) {
      setPublishError(`Add ${missing.join(' and ')} before publishing.`)
      return
    }
    if (!ready) return
    setPublishing(true)
    setPublishError('')
    try {
      const photo = await toDataUrl(photos[0].file)
      const p = predict(input, embedding)
      const breedName = (id: number) => lab.breeds.find((b) => b.id === id)?.name ?? 'Unknown breed'
      const id = `my-${Date.now().toString(36)}`
      const ok = publishPet({
        id,
        name: input.name.trim(),
        type: input.type,
        ageMonths: input.ageMonths,
        breed: input.breed2 ? `${breedName(input.breed1)} / ${breedName(input.breed2)}` : breedName(input.breed1),
        gender: input.gender === 1 ? 'Male' : input.gender === 2 ? 'Female' : 'Group',
        state: lab.states.find((s) => s.id === input.state)?.name ?? '',
        description: input.description.trim(),
        photo,
        photoCount: input.photoAmt,
        fee: input.fee,
        vaccinated: YES_NO[input.vaccinated - 1],
        sterilized: YES_NO[input.sterilized - 1],
        quantity: input.quantity,
        pLongStay: p.pLongStay,
        expectedDays: Math.round(p.expectedDays * 10) / 10,
        careGoalRM: p.careGoalRM,
        needScore: p.needScore,
        reasons: [],
        publishedAt: Date.now(),
      })
      if (!ok) {
        setPublishError('This browser’s storage is full. Remove some data or try a smaller photo.')
        return
      }
      navigate(`/pet/${id}`)
    } catch {
      setPublishError('The photo could not be read. Please try another one.')
    } finally {
      setPublishing(false)
    }
  }

  const words = input.description.trim() ? input.description.trim().split(/\s+/).length : 0
  const petWord = input.type === 1 ? 'dog' : 'cat'

  return (
    <div className="doctor wrap page-pad">
      <header className="doctor__head">
        <h1 className="page-title">List a pet</h1>
        <p className="lead">
          Fill in the listing as you would on PetFinder.my. As you type, the panel shows how long the {petWord} is likely
          to wait for a home and what would shorten the wait.
        </p>
      </header>

      <form className="doctor__form" onSubmit={(e) => e.preventDefault()} noValidate>
        <Group title="The pet">
          <Seg label="Dog or cat" value={input.type} options={[[1, 'Dog'], [2, 'Cat']]} onChange={(v) => onType(v as PetType)} />
          <Field label="Name">
            {(id) => (
              <input id={id} type="text" value={input.name} maxLength={40} autoComplete="off" placeholder={input.type === 1 ? 'For example, Bobo' : 'For example, Oyen'} onChange={(e) => set('name', e.target.value)} />
            )}
          </Field>
          <div className="row2">
            <Field label="Age, years">
              {(id) => (
                <select id={id} value={Math.floor(input.ageMonths / 12)} onChange={(e) => set('ageMonths', Number(e.target.value) * 12 + (input.ageMonths % 12))}>
                  {YEAR_OPTIONS}
                </select>
              )}
            </Field>
            <Field label="and months">
              {(id) => (
                <select id={id} value={input.ageMonths % 12} onChange={(e) => set('ageMonths', Math.floor(input.ageMonths / 12) * 12 + Number(e.target.value))}>
                  {MONTH_OPTIONS}
                </select>
              )}
            </Field>
          </div>
          <Seg label="Sex" value={input.gender} options={[[1, 'Male'], [2, 'Female'], [3, 'A group']]} onChange={(v) => setInput((s) => ({ ...s, gender: v as ListingInput['gender'], quantity: v === 3 ? Math.max(2, s.quantity) : 1 }))} />
          {input.gender === 3 && (
            <Field label="How many pets in this listing">
              {(id) => <input id={id} type="number" min={2} max={20} value={input.quantity} onChange={(e) => set('quantity', clampInt(e.target.value, 2, 20))} />}
            </Field>
          )}
          <div className="row2">
            <Field label="Breed">
              {(id) => (
                <select id={id} value={input.breed1} onChange={(e) => set('breed1', Number(e.target.value))}>
                  {breedOptions}
                </select>
              )}
            </Field>
            <Field label="Second breed, if mixed">
              {(id) => (
                <select id={id} value={input.breed2} onChange={(e) => set('breed2', Number(e.target.value))}>
                  <option value={0}>None</option>
                  {breedOptions}
                </select>
              )}
            </Field>
          </div>
          <div className="row3">
            {(['color1', 'color2', 'color3'] as const).map((k, i) => (
              <Field key={k} label={i === 0 ? 'Main colour' : i === 1 ? 'Second colour' : 'Third colour'}>
                {(id) => (
                  <select id={id} value={input[k]} onChange={(e) => set(k, Number(e.target.value))}>
                    {i > 0 && <option value={0}>None</option>}
                    {colorOptions}
                  </select>
                )}
              </Field>
            ))}
          </div>
          <Seg label="Size when grown" value={input.maturitySize} options={[[1, 'Small'], [2, 'Medium'], [3, 'Large'], [4, 'Extra large']]} onChange={(v) => set('maturitySize', v as ListingInput['maturitySize'])} />
          <Seg label="Fur" value={input.furLength} options={[[1, 'Short'], [2, 'Medium'], [3, 'Long']]} onChange={(v) => set('furLength', v as ListingInput['furLength'])} />
        </Group>

        <Group title="Health">
          <Seg label="Vaccinated" value={input.vaccinated} options={[[1, 'Yes'], [2, 'No'], [3, 'Not sure']]} onChange={(v) => set('vaccinated', v as 1 | 2 | 3)} />
          <Seg label="Dewormed" value={input.dewormed} options={[[1, 'Yes'], [2, 'No'], [3, 'Not sure']]} onChange={(v) => set('dewormed', v as 1 | 2 | 3)} />
          <Seg label="Sterilised" value={input.sterilized} options={[[1, 'Yes'], [2, 'No'], [3, 'Not sure']]} onChange={(v) => set('sterilized', v as 1 | 2 | 3)} />
          <Seg label="Health" value={input.health} options={[[1, 'Healthy'], [2, 'Minor injury'], [3, 'Serious injury']]} onChange={(v) => set('health', v as 1 | 2 | 3)} />
        </Group>

        <Group title="The listing">
          <div className="photos">
            <p className="field__label" id="photos-label">
              Photos
            </p>
            <div className="photos__row">
              {photos.map((p, i) => (
                <figure key={p.url} className="photos__item">
                  <img src={p.url} alt={`Photo ${i + 1}${i === 0 ? ', the main photo' : ''}`} width={96} height={96} />
                  <button type="button" className="photos__remove" onClick={() => removePhoto(i)} aria-label={`Remove photo ${i + 1}`}>
                    <svg viewBox="0 0 20 20" width="14" height="14" aria-hidden="true">
                      <path d="M5 5l10 10M15 5L5 15" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
                    </svg>
                  </button>
                </figure>
              ))}
              <label className="photos__add">
                <input type="file" accept="image/*" multiple onChange={onPhotos} aria-labelledby="photos-label" />
                <span>{photos.length ? 'Add more' : 'Add photos'}</span>
              </label>
            </div>
            <p className="field__hint">The first photo is the one people see in the feed, and the one the photo checks read.</p>
          </div>
          <Field label="Description" hint={`${plural(words, 'word')}. Say what the ${petWord} is like at home, its health, and how to meet it.`}>
            {(id, hintId) => (
              <textarea id={id} rows={7} value={input.description} aria-describedby={hintId} onChange={(e) => set('description', e.target.value)} placeholder={`What is ${input.name.trim() || `this ${petWord}`} like?`} />
            )}
          </Field>
          <div className="row2">
            <Field label="State">
              {(id) => (
                <select id={id} value={input.state} onChange={(e) => set('state', Number(e.target.value))}>
                  {stateOptions}
                </select>
              )}
            </Field>
            <Field label="Adoption fee, RM">
              {(id) => <input id={id} type="number" min={0} max={3000} inputMode="numeric" value={input.fee} onChange={(e) => set('fee', clampInt(e.target.value, 0, 3000))} />}
            </Field>
          </div>
          <div className="row2">
            <Field label="Videos in the listing">
              {(id) => <input id={id} type="number" min={0} max={10} inputMode="numeric" value={input.videoAmt} onChange={(e) => set('videoAmt', clampInt(e.target.value, 0, 10))} />}
            </Field>
            <Field label="Pets you have listed, with this one">
              {(id) => <input id={id} type="number" min={1} max={500} inputMode="numeric" value={input.rescuerListings} onChange={(e) => set('rescuerListings', clampInt(e.target.value, 1, 500))} />}
            </Field>
          </div>
        </Group>
      </form>

      <aside className="doctor__panel" id="results" aria-labelledby="results-title">
        {prediction ? (
          <Results
            prediction={prediction}
            helps={helps}
            name={input.name.trim()}
            petWord={petWord}
            embedState={embedState}
            hasPhoto={photos.length > 0}
            stale={deferred !== input}
            retryPhoto={retryPhoto}
          />
        ) : (
          <div className="results">
            <h2 id="results-title" className="block-title">
              How this {petWord} is likely to do
            </h2>
            {model === 'missing' ? (
              <div className="results__wait">
                <p className="form-error" role="alert">
                  The adoption model files are not in this copy of the site (public/models), so there is no prediction.
                </p>
              </div>
            ) : model === 'error' ? (
              <div className="results__wait">
                <p className="form-error" role="alert">
                  The adoption model could not be downloaded. Check the connection and try again.
                </p>
                <button type="button" className="btn btn--plain" onClick={retry}>
                  Try again
                </button>
              </div>
            ) : (
              <p className="results__wait" role="status">
                Loading the adoption model. It is about 2 MB and loads once; you can start filling in the listing.
              </p>
            )}
          </div>
        )}
        <div className="publish">
          <button type="button" className="btn btn--accent btn--block btn--big" onClick={publish} disabled={publishing || !ready}>
            {publishing ? 'Publishing…' : 'Publish to the feed'}
          </button>
          {publishError ? (
            <p className="form-error" role="alert">
              {publishError}
            </p>
          ) : (
            missing.length > 0 && <p className="field__hint">To publish, add {missing.join(' and ')}.</p>
          )}
          <p className="field__hint">Demo: the listing is saved in this browser only.</p>
        </div>
      </aside>

      {prediction && (
        <a
          href="#results"
          className="dockbar"
          aria-label={`Wait risk ${pct(prediction.pLongStay)}, about ${Math.round(prediction.expectedDays)} days in care, care goal ${rm(prediction.careGoalRM)}. See the full results.`}
        >
          <Pct className="dockbar__pct" value={prediction.pLongStay} />
          <span className="dockbar__text">
            may wait 100+ days · about {Math.round(prediction.expectedDays)} days · {rm(prediction.careGoalRM)}
          </span>
          <span className="dockbar__go">Results</span>
        </a>
      )}
    </div>
  )
}

const Results = memo(function Results({
  prediction,
  helps,
  name,
  petWord,
  embedState,
  hasPhoto,
  stale,
  retryPhoto,
}: {
  prediction: Prediction
  helps: ReturnType<typeof whatIf>
  name: string
  petWord: string
  embedState: EmbedState
  hasPhoto: boolean
  stale: boolean
  retryPhoto: () => void
}) {
  const who = name || `this ${petWord}`
  const maxProb = Math.max(...prediction.classProbs)
  return (
    <div className={`results${stale ? ' is-stale' : ''}`}>
      <h2 id="results-title" className="block-title">
        How {who} is likely to do
      </h2>
      <div className="results__big">
        <p className="results__pct" aria-live="polite">
          <Pct value={prediction.pLongStay} />
        </p>
        <p className="results__pct-text">chance of still waiting for a home after 100 days</p>
      </div>
      <dl className="results__pair">
        <div>
          <dt>Expected days in care, in the first 100 days</dt>
          <dd>about {Math.round(prediction.expectedDays)}</dd>
        </div>
        <div>
          <dt>Care goal at RM 3.30 a day</dt>
          <dd>{rm(prediction.careGoalRM)}</dd>
        </div>
      </dl>
      {prediction.expectedDays - prediction.goalDays >= 1 && (
        <p className="results__goalnote">The care goal is capped at what this pet would get with a standard listing, so a weaker listing can’t raise it above that.</p>
      )}

      <div className="speed">
        <h3 className="speed__title">When pets with listings like this were adopted</h3>
        <ul className="speed__list">
          {prediction.classProbs.map((p, i) => (
            <li key={SPEED[i]} className={i === 4 ? 'is-long' : undefined}>
              <span className="speed__label">{SPEED[i]}</span>
              <span className="speed__bar" aria-hidden="true">
                <span style={{ width: `${(p / maxProb) * 100}%` }} />
              </span>
              <span className="speed__val">{pct(p)}</span>
            </li>
          ))}
        </ul>
      </div>

      <div className="checks">
        <h3 className="speed__title">Photo checks</h3>
        {!hasPhoto && <p className="field__hint">Add a photo and the doctor will check the main one.</p>}
        {hasPhoto && embedState === 'working' && (
          <p className="field__hint checks__working" role="status">
            {photoModelUsed
              ? 'Reading the photo…'
              : 'Reading the photo. The first time, this downloads the photo model (about 30 MB).'}
          </p>
        )}
        {hasPhoto && embedState === 'error' && (
          <div className="checks__error">
            <p className="form-error" role="alert">
              The photo could not be read, so there are no photo checks yet. The rest of the results still count the
              photo.
            </p>
            <button type="button" className="btn btn--plain btn--small" onClick={retryPhoto}>
              Try the photo again
            </button>
          </div>
        )}
        {hasPhoto && embedState === 'done' && prediction.photo && (
          <>
            <p className="checks__appeal">
              Photo appeal <strong>{Math.round(prediction.photo.appeal)}</strong> out of 100
            </p>
            <ul className="checks__list">
              {prediction.photo.checks.map((c) => (
                <li key={c.key} className={c.good ? 'is-good' : 'is-bad'}>
                  <span className="checks__mark" aria-hidden="true">
                    {c.good ? (
                      <svg viewBox="0 0 16 16" width="16" height="16">
                        <path d="M3.5 8.5l3 3 6-7" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
                      </svg>
                    ) : (
                      <svg viewBox="0 0 16 16" width="16" height="16">
                        <path d="M8 3.5v5.5M8 12.2v.3" fill="none" stroke="currentColor" strokeWidth="2.4" strokeLinecap="round" />
                      </svg>
                    )}
                  </span>
                  <span>
                    <span className="checks__label">
                      {c.label}
                      <span className="sr-only">{c.good ? ': passes' : ': could be better'}</span>
                    </span>
                    {!c.good && c.tip && <span className="checks__tip">{c.tip}</span>}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
      </div>

      <div className="helps">
        <h3 className="speed__title">What would help</h3>
        {helps.length ? (
          <ul className="helps__list">
            {helps.map((h) => (
              <li key={h.change}>
                <span className="helps__change">{h.change}</span>
                <span className="helps__gain">
                  about {plural(Math.max(1, Math.round(-h.deltaDays)), 'day')} sooner · long-stay risk {pct(h.pLongStay)}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="field__hint">
            None of the listing changes we test would shorten the wait by much. Pets like this one rely on sponsors while
            they wait.
          </p>
        )}
        <p className="caveat">These suggestions come from patterns in past PetFinder.my listings. They are not guarantees for any one pet.</p>
      </div>
    </div>
  )
})

function Group({ title, children }: { title: string; children: ReactNode }) {
  const id = useId()
  return (
    <section className="group" aria-labelledby={id}>
      <h2 id={id} className="group__title">
        {title}
      </h2>
      <div className="group__fields">{children}</div>
    </section>
  )
}

function Field({ label, hint, children }: { label: string; hint?: string; children: (id: string, hintId?: string) => ReactNode }) {
  const id = useId()
  const hintId = hint ? `${id}-hint` : undefined
  return (
    <div className="field">
      <label htmlFor={id} className="field__label">
        {label}
      </label>
      {children(id, hintId)}
      {hint && (
        <p className="field__hint" id={hintId}>
          {hint}
        </p>
      )}
    </div>
  )
}

function Seg({ label, value, options, onChange }: { label: string; value: number; options: [number, string][]; onChange: (v: number) => void }) {
  const name = useId()
  return (
    <fieldset className="field">
      <legend className="field__label">{label}</legend>
      <div className="seg seg--form">
        {options.map(([v, text]) => (
          <label key={v} className="seg__opt">
            <input type="radio" name={name} value={v} checked={value === v} onChange={() => onChange(v)} />
            <span>{text}</span>
          </label>
        ))}
      </div>
    </fieldset>
  )
}

function clampInt(raw: string, min: number, max: number): number {
  const n = Math.round(Number(raw))
  if (!Number.isFinite(n)) return min
  return Math.max(min, Math.min(max, n))
}

/** Downscale the photo so the published listing fits in localStorage. */
async function toDataUrl(file: File, maxSide = 640): Promise<string> {
  const bmp = await createImageBitmap(file)
  const scale = Math.min(1, maxSide / Math.max(bmp.width, bmp.height))
  const w = Math.round(bmp.width * scale)
  const h = Math.round(bmp.height * scale)
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')
  if (!ctx) throw new Error('no canvas')
  ctx.drawImage(bmp, 0, 0, w, h)
  bmp.close()
  return canvas.toDataURL('image/jpeg', 0.82)
}
