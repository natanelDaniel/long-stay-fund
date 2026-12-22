// Contract between the UI and the in-browser models. UI code imports only from "src/ml".
// Codes follow the PetFinder.my dataset. public/models/labels.json maps id -> name; src/make_demo_assets.py
// builds it from the competition data, so it is not in the public repository.

export type PetType = 1 | 2 // 1 dog, 2 cat

export interface ListingInput {
  type: PetType
  name: string
  ageMonths: number
  breed1: number // breed id, see labels.breeds
  breed2: number // 0 = none
  gender: 1 | 2 | 3 // 1 male, 2 female, 3 mixed (group listing)
  color1: number // color id, see labels.colors
  color2: number // 0 = none
  color3: number // 0 = none
  maturitySize: 1 | 2 | 3 | 4 // small, medium, large, extra large
  furLength: 1 | 2 | 3 // short, medium, long
  vaccinated: 1 | 2 | 3 // yes, no, not sure
  dewormed: 1 | 2 | 3 // yes, no, not sure
  sterilized: 1 | 2 | 3 // yes, no, not sure
  health: 1 | 2 | 3 // healthy, minor injury, serious injury
  quantity: number // pets in this listing
  fee: number // adoption fee, RM
  state: number // Malaysian state id, see labels.states
  videoAmt: number
  photoAmt: number
  description: string
  rescuerListings: number // pets this rescuer has listed, including this one
}

export interface PhotoCheck {
  key: string // e.g. "face", "eyes", "blur", "collage", "human", "near"
  label: string // short UI label, e.g. "Face visible"
  probability: number // model probability that the property is present (0-1)
  good: boolean // whether the photo passes this check
  tip: string // advice when it does not pass ("" when it passes)
}

export interface PhotoReport {
  appeal: number // predicted Pawpularity-style appeal score, 0-100 scale
  checks: PhotoCheck[]
}

export interface Prediction {
  classProbs: [number, number, number, number, number] // P(adopted same day, 1-7 d, 8-30 d, 31-90 d, not within 100 d)
  pLongStay: number // P(not adopted within 100 days)
  expectedDays: number // expected days in care within the first 100 days (this listing as it is)
  goalDays: number // days the care goal is based on: min(expectedDays, days for the same pet with the standard listing)
  careGoalRM: number // goalDays * DAILY_COST_RM, rounded to whole RM
  needScore: number // feed ranking score: min(pLongStay, pLongStay for the same pet with the standard listing)
  photo: PhotoReport | null // null when there is no photo
}

export interface WhatIf {
  change: string // human-readable change, e.g. "Add 2 more photos"
  pLongStay: number // P(long stay) after the change
  expectedDays: number
  deltaDays: number // expectedDays after - before (negative = shorter wait)
}

export interface Labels {
  breeds: { id: number; type: PetType; name: string }[]
  colors: { id: number; name: string }[]
  states: { id: number; name: string }[]
}

export interface DemoPet {
  id: string
  name: string
  type: PetType
  ageMonths: number
  breed: string
  gender: string
  state: string
  description: string
  photo: string | null // path under public/, e.g. "demo/photos/abc.webp"
  photoCount: number
  fee: number
  vaccinated: string
  sterilized: string
  quantity: number
  pLongStay: number
  expectedDays: number
  careGoalRM: number
  needScore: number // feed ranking score (see Prediction.needScore)
  reasons: string[] // short factors behind a long predicted wait, e.g. "Older than 1 year"
}
