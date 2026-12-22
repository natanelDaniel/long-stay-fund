import { createContext, use, useEffect, useMemo, useState, type ReactNode } from 'react'
import { loadDemoPets, loadModels, MissingFileError, type DemoPet } from '../ml'
import { raisedByPet, usePublishedPets, useSponsorships } from './store'

export interface PetView extends DemoPet {
  raisedRM: number
  funded: boolean
  mine: boolean // published on this device
}

// 'missing': this copy of the site does not have the file (a clone of the public repository).
type LoadStatus = 'loading' | 'ready' | 'missing' | 'error'

interface DataState {
  labelStatus: LoadStatus // breed/colour/state names: all the listing doctor needs
  demoStatus: LoadStatus // the demo pets of the feed and pet pages
  pets: PetView[] // ranked by need
  byId: Map<string, PetView>
}

/** Follows a sentence that names the missing part: why a clone lacks it and how to get it. */
export const BUILD_HINT = 'They come from the competition data, which the rules do not allow in the source code. Build them with src/make_demo_assets.py (see the README), or open the live demo at long-stay-fund.vercel.app.'

const DataContext = createContext<DataState>({ labelStatus: 'loading', demoStatus: 'loading', pets: [], byId: new Map() })

export function DataProvider({ children }: { children: ReactNode }) {
  const [labelStatus, setLabelStatus] = useState<LoadStatus>('loading')
  const [demoStatus, setDemoStatus] = useState<LoadStatus>('loading')
  const [demo, setDemo] = useState<DemoPet[]>([])
  const published = usePublishedPets()
  const sponsorships = useSponsorships()

  // The names and the demo pets load separately: each page works with the part it needs.
  useEffect(() => {
    let alive = true
    const failed = (set: (s: LoadStatus) => void) => (e: unknown) => {
      if (alive) set(e instanceof MissingFileError ? 'missing' : 'error')
    }
    loadModels()
      .then(() => alive && setLabelStatus('ready'))
      .catch(failed(setLabelStatus))
    loadDemoPets()
      .then((pets) => {
        if (!alive) return
        setDemo(pets)
        setDemoStatus('ready')
      })
      .catch(failed(setDemoStatus))
    return () => {
      alive = false
    }
  }, [])

  const value = useMemo<DataState>(() => {
    const raised = raisedByPet(sponsorships)
    const mineIds = new Set(published.map((p) => p.id))
    const all: DemoPet[] = [...published, ...demo.filter((p) => !mineIds.has(p.id))]
    const pets: PetView[] = all.map((p) => {
      const r = raised.get(p.id) ?? 0
      return { ...p, raisedRM: r, funded: r >= p.careGoalRM, mine: mineIds.has(p.id) }
    })
    // Need first: pets whose care is not yet covered, then the highest needScore: the chance of a long stay,
    // capped at the chance for the same pet with the standard listing, so no listing ranks a pet above that.
    // (Listings saved by an older version of this page have no needScore; they fall back to pLongStay.)
    const need = (p: DemoPet) => (Number.isFinite(p.needScore) ? p.needScore : p.pLongStay)
    pets.sort((a, b) => Number(a.funded) - Number(b.funded) || need(b) - need(a) || b.pLongStay - a.pLongStay)
    return { labelStatus, demoStatus, pets, byId: new Map(pets.map((p) => [p.id, p])) }
  }, [labelStatus, demoStatus, demo, published, sponsorships])

  return <DataContext value={value}>{children}</DataContext>
}

// oxlint-disable-next-line react/only-export-components
export function useData(): DataState {
  return use(DataContext)
}
