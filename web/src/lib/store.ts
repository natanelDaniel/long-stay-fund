// Demo state kept on this device only (localStorage). No payments are made and nothing leaves the browser.
import { useSyncExternalStore } from 'react'
import type { DemoPet } from '../ml'

export interface Sponsorship {
  id: string
  petId: string
  amountRM: number
  at: number // ms since epoch
}

/** A pet published from the listing doctor. Same shape as the demo pets, plus where it came from. */
export interface PublishedPet extends DemoPet {
  publishedAt: number
}

const KEY_SPONSORSHIPS = 'lsf.sponsorships.v1'
const KEY_LISTINGS = 'lsf.listings.v1'

/** Light anti-abuse for the demo: simulated sponsorships per device per calendar day. */
export const DAILY_SPONSOR_CAP = 5
export const MIN_AMOUNT_RM = 5
export const MAX_AMOUNT_RM = 1000

type Listener = () => void
const listeners = new Set<Listener>()

function read<T>(key: string, fallback: T): T {
  try {
    const raw = localStorage.getItem(key)
    return raw ? (JSON.parse(raw) as T) : fallback
  } catch {
    return fallback
  }
}

let sponsorships: Sponsorship[] = read<Sponsorship[]>(KEY_SPONSORSHIPS, [])
let listings: PublishedPet[] = read<PublishedPet[]>(KEY_LISTINGS, [])

function emit() {
  for (const l of listeners) l()
}

function subscribe(l: Listener) {
  listeners.add(l)
  const onStorage = (e: StorageEvent) => {
    if (e.key === KEY_SPONSORSHIPS) sponsorships = read(KEY_SPONSORSHIPS, [])
    else if (e.key === KEY_LISTINGS) listings = read(KEY_LISTINGS, [])
    else return
    l()
  }
  window.addEventListener('storage', onStorage)
  return () => {
    listeners.delete(l)
    window.removeEventListener('storage', onStorage)
  }
}

function startOfToday(): number {
  const d = new Date()
  d.setHours(0, 0, 0, 0)
  return d.getTime()
}

export function sponsorshipsToday(): number {
  const t = startOfToday()
  return sponsorships.filter((s) => s.at >= t).length
}

export function canSponsorToday(): boolean {
  return sponsorshipsToday() < DAILY_SPONSOR_CAP
}

export type SponsorResult = { ok: true; sponsorship: Sponsorship } | { ok: false; reason: 'cap' | 'amount' }

export function addSponsorship(petId: string, amountRM: number): SponsorResult {
  if (!Number.isFinite(amountRM) || amountRM < MIN_AMOUNT_RM || amountRM > MAX_AMOUNT_RM) return { ok: false, reason: 'amount' }
  if (!canSponsorToday()) return { ok: false, reason: 'cap' }
  const s: Sponsorship = { id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 7)}`, petId, amountRM: Math.round(amountRM), at: Date.now() }
  sponsorships = [...sponsorships, s]
  try {
    localStorage.setItem(KEY_SPONSORSHIPS, JSON.stringify(sponsorships))
  } catch {
    /* storage full or blocked: keep the in-memory copy for this visit */
  }
  emit()
  return { ok: true, sponsorship: s }
}

export function publishPet(pet: PublishedPet): boolean {
  const next = [pet, ...listings.filter((p) => p.id !== pet.id)]
  try {
    localStorage.setItem(KEY_LISTINGS, JSON.stringify(next))
  } catch {
    return false
  }
  listings = next
  emit()
  return true
}

const getSponsorships = () => sponsorships
const getListings = () => listings

export function useSponsorships(): Sponsorship[] {
  return useSyncExternalStore(subscribe, getSponsorships, getSponsorships)
}

export function usePublishedPets(): PublishedPet[] {
  return useSyncExternalStore(subscribe, getListings, getListings)
}

/** Raised RM per pet id, from this device's simulated sponsorships. */
export function raisedByPet(list: Sponsorship[]): Map<string, number> {
  const m = new Map<string, number>()
  for (const s of list) m.set(s.petId, (m.get(s.petId) ?? 0) + s.amountRM)
  return m
}
