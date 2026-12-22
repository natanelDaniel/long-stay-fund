import { DAILY_COST_RM } from '../ml'

/** RM for one week of care, rounded to whole ringgit (7 x DAILY_COST_RM). */
export const WEEK_RM = Math.round(7 * DAILY_COST_RM)
/** RM for one month (30 days) of care. */
export const MONTH_RM = Math.round(30 * DAILY_COST_RM)

/** Some PetFinder.my text was stored as UTF-8 read as Latin-1 ("AprÃ¨s"). Undo that when it is safe. */
export function fixText(s: string): string {
  // Only text made of single bytes, some of them above ASCII, can be such a mix-up.
  const codes = [...s].map((c) => c.charCodeAt(0))
  if (!codes.some((c) => c > 0x7f) || codes.some((c) => c > 0xff)) return s
  try {
    const bytes = Uint8Array.from(codes)
    const out = new TextDecoder('utf-8', { fatal: true }).decode(bytes)
    return out
  } catch {
    return s
  }
}

/** Listing names often carry shelter codes and notes: "Rex *Sponsored* A1-000000", "Momo(Poodle Mix)". */
export function cleanName(raw: string): string {
  let s = fixText(raw || '')
  s = s.replace(/\*[^*]*\*/g, ' ')
  s = s.replace(/\([^)]*\)/g, ' ')
  s = s.replace(/\s+[A-Z]{0,2}\d[\d-]{3,}\s*$/, ' ')
  s = s.replace(/\s{2,}/g, ' ').trim()
  return s || 'No name yet'
}

export function formatAge(months: number): string {
  if (months < 1) return 'Under a month'
  if (months < 12) return `${months} ${months === 1 ? 'month' : 'months'}`
  const y = Math.floor(months / 12)
  const m = months % 12
  const ys = `${y} ${y === 1 ? 'year' : 'years'}`
  return m ? `${ys}, ${m} mo` : ys
}

export function rm(n: number): string {
  return `RM ${Math.round(n).toLocaleString('en-MY')}`
}

export function pct(p: number): string {
  return `${Math.round(p * 100)}%`
}

export function possessive(name: string): string {
  return name.endsWith('s') ? `${name}’` : `${name}’s`
}

export function petNoun(type: 1 | 2): string {
  return type === 1 ? 'dog' : 'cat'
}

/** Days of care a sum of money covers. */
export function daysCovered(raisedRM: number): number {
  return raisedRM / DAILY_COST_RM
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n.toLocaleString('en-MY')} ${n === 1 ? one : many}`
}

/** Demo pet photos are paths under public/; published pets carry a data URL. */
export function photoSrc(photo: string | null): string | null {
  if (!photo) return null
  return /^(data:|blob:|https?:|\/)/.test(photo) ? photo : `/${photo}`
}
