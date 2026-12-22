// Public API of the in-browser models. The UI imports only from here.
//
// Loading is split so donors never wait for the model:
//   loadModels()    small: breed/colour/state names (needed by the listing form)
//   loadPredictor() large (a few MB, fetched once and cached by the browser): trees, text and
//                   photo models, and the standard listing that caps care goals. Call it on the
//                   listing page before predict()/whatIf().
//   embedImage()    loads the 24.5 MB image model on first use (rescuer photo upload only).
// The names (models/labels.json) and the demo pets (demo/) are built from the competition data by
// src/make_demo_assets.py and are not in the public repository: a clone gets MissingFileError for them.
import { prepareModels, predictWith, whatIfWith, type Models } from './predict'
import type { DemoPet, Labels, ListingInput, Prediction, WhatIf } from './types'

export * from './types'
export { embedImage } from './embed'

export const DAILY_COST_RM = 3.3 // RM per animal per day (~RM100/month, Malaysian rescue figures)

/** A data file this copy of the site does not have, as opposed to a network error. */
export class MissingFileError extends Error {
  name = 'MissingFileError'
}

let labelsCache: Labels | null = null
let models: Models | null = null
let predictorLoading: Promise<void> | null = null

const getJson = async <T,>(path: string): Promise<T> => {
  const res = await fetch(path)
  // A missing file: 404 on plain hosts, index.html with 200 from Vite dev/preview and Cloudflare Pages.
  const html = (res.headers.get('content-type') ?? '').includes('text/html')
  if (res.status === 404 || (res.ok && html)) throw new MissingFileError(`${path}: file not found`)
  if (!res.ok) throw new Error(`${path}: HTTP ${res.status}`)
  return res.json() as Promise<T>
}

export async function loadModels(): Promise<void> {
  if (!labelsCache) labelsCache = await getJson<Labels>('/models/labels.json')
}

export function labels(): Labels {
  if (!labelsCache) throw new Error('call loadModels() first')
  return labelsCache
}

export function loadPredictor(): Promise<void> {
  predictorLoading ??= Promise.all([
    getJson<Models['trees']>('/models/trees.json'),
    getJson<Models['text']>('/models/text_model.json'),
    getJson<Models['image']>('/models/image_model.json'),
    getJson<Models['heads']>('/models/photo_heads.json'),
    getJson<Models['standard']>('/models/standard_listing.json'),
  ]).then(([trees, text, image, heads, standard]) => {
    models = prepareModels({ trees, text, image, heads, standard })
  })
  predictorLoading.catch(() => (predictorLoading = null)) // allow a retry after a network error
  return predictorLoading
}

export function predictorReady(): boolean {
  return models !== null
}

function need(): Models {
  if (!models) throw new Error('call loadPredictor() first')
  return models
}

export function predict(input: ListingInput, embedding: Float32Array | null): Prediction {
  return predictWith(need(), input, embedding, DAILY_COST_RM)
}

export function whatIf(input: ListingInput, embedding: Float32Array | null): WhatIf[] {
  return whatIfWith(need(), input, embedding, DAILY_COST_RM)
}

export async function loadDemoPets(): Promise<DemoPet[]> {
  return getJson<DemoPet[]>('/demo/pets.json')
}

export interface ModelCard {
  trainedOn: { listings: number; rescuers: number; photos: number }
  adoptionModel: { qwk: number; aucLongStay: number; brierLongStay: number; brierPrior: number; daysMae: number; daysMaePrior: number }
  photoModel: { pawpularityRmse: number; pawpularityRmseMeanOnly: number; flagAuc: Record<string, number> }
  longStayShare: number
  ablation?: { inputs: string; qwk: number; auc: number }[] // each row adds inputs to the one before
  calibration?: { predicted: number; actual: number; n: number }[] // out-of-fold, P(long stay) bins
  generated: string
}

export async function loadModelCard(): Promise<ModelCard> {
  return getJson<ModelCard>('/models/model_card.json')
}
