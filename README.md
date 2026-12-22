# Long Stay Fund

Funding the pets who wait longest. An entry to the
[PetFinder.my AI Fur Good](https://www.kaggle.com/competitions/petfinder-ai-fur-good) hackathon.

**Live demo:** [long-stay-fund.vercel.app](https://long-stay-fund.vercel.app)
**Video:** to be added. <!-- TODO: YouTube URL -->
**Kaggle notebook:** [nataneldaniel/long-stay-fund](https://www.kaggle.com/code/nataneldaniel/long-stay-fund).

- **Donors** see a feed ranked by need, each pet with a care goal (expected days in care x RM 3.30
  a day, never more than the same pet would get with a standard listing) and plain-language reasons.
- **Rescuers** get a free listing doctor: predicted wait, photo checks and listing changes linked
  to shorter waits.
- **Every model runs in the browser** (onnxruntime-web + JSON), so the site is static and costs
  almost nothing to run. Payments in the demo are simulated: no money moves.

## Repository

| Path | What it is |
|---|---|
| `notebook/long_stay_fund.py` | The full pipeline (jupytext percent format): EDA, photo embeddings, photo-quality heads, grouped cross-validation, final model, export of the adoption, text, image and photo-check models the site loads, demo scoring |
| `notebook/long-stay-fund-model.ipynb` | The same code as a Kaggle notebook; `kernel-metadata.json` is for `kaggle kernels push` |
| `src/` | The same steps as standalone scripts (used during development), and `make_demo_assets.py`, which builds the demo data (see below) |
| `web/` | The site: Vite + React + TypeScript. `web/src/ml/predict.ts` is the browser port of the model, `web/src/ml/embed.ts` runs DINOv2-small in onnxruntime-web |
| `web/tools/` | Developer checks that need files built from the competition data: `predict-parity.mts` (browser vs Python, see below), the embedding checks (`embed-parity.mjs`, `embed-check.html`, reference from `make_parity_ref.py`), and `record-demo.mjs`, which records the demo video, stills and cover from a local build with the demo data (needs Chrome and ffmpeg; narration by Kokoro-82M through `tts_kokoro.py` by default, or the Windows voice with `--tts sapi`). Each file's header says how to run it |
| `results/` | `kaggle_v1/`: log and model card of the Kaggle notebook run whose model files the site uses (version 1 of the linked notebook); `local_standard_listing/`: log of the local run of the current notebook that made `standard_listing.json` (the anti-gaming cap), the demo predictions and the cap figures, with the same model files; `notebook_v5/`: an earlier Kaggle run, before the vocabulary rule; the rest: earlier development runs |
| `research/` | Sourced figures behind the care cost, fundraising and payment/hosting estimates |
| `writeup/` | The Kaggle writeup and the video script |

## Requirements

- Node 22.12 or newer, for the site.
- Python 3.11 to 3.13 (tested on 3.13), for the model: `pip install -r requirements.txt kaggle`.
- For the data: a Kaggle account that has joined the competition, and a Kaggle API token. The download
  is about 3.1 GB, and the photo embeddings take about an hour on a CPU.

## Demo data (not in this repository)

The demo shows 120 pets from the original competition's test set. Competition rule 4b does not allow
making the competition data available to non-participants, so these files are not in this repository:

- `web/public/demo/`: the demo pets (`pets.json`) and their photos
- `web/public/models/labels.json`: the breed, colour and state names the listing form offers (54 common breeds,
  7 colours, 14 states), from the competition's label files

Without them the site still runs, but it has no demo pets, and the listing doctor needs `labels.json`.
Rebuild them from the competition data (both paths are in `.gitignore`: never commit them):

```bash
kaggle competitions download -c petfinder-ai-fur-good -p data/raw   # about 3.1 GB
unzip -q data/raw/petfinder-ai-fur-good.zip -d data/extracted       # or unzip elsewhere and set PF_DATA
python notebook/long_stay_fund.py        # about an hour; writes notebook_out/, incl. demo_predictions.csv
python src/make_demo_assets.py data/extracted/petfinder-adoption-prediction web/public notebook_out/demo_predictions.csv
```

## Run the site

With the demo data in place:

```bash
cd web
npm install
npm run dev          # http://localhost:5173
npm run build        # static files in web/dist
```

The live demo is built this way, on a machine that has the demo data, and that build is uploaded to Vercel
with `web/vercel.json` (security headers, and no search-engine indexing of the competition data). It is never
deployed by a Git-connected build of this repository, which has no demo data. `web/public/_headers` holds the
same headers for Cloudflare Pages.

## Reproduce the model

Run the notebook on Kaggle (with the competition data attached) or locally as above; a local run writes
everything to `notebook_out/`. With `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4` (Kaggle's
4 cores) and the same photo embeddings, a local run gives the same boosting rounds and scores as the run
behind the site; embeddings made on another machine can differ slightly for a few photos. To put your
run's models into the site and check that the browser port gives the same predictions as Python:

```bash
cp notebook_out/models/*.json web/public/models/     # the model files from your run
cp notebook_out/predict_fixtures.json web/tools/     # synthetic listings with the Python predictions
cd web && node --experimental-strip-types tools/predict-parity.mts   # browser == Python check
```

## Validation in one line

5-fold cross-validation grouped by rescuer: QWK 0.438, long-stay AUC 0.791, long-stay Brier 0.158
(constant guess 0.202), expected-days MAE 30.0 days (best constant 35.5). Details in the notebook. <!-- metrics -->

## Licenses

- Code: MIT ([`LICENSE`](LICENSE)).
- Documentation (the README files, `writeup/`, `research/`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Image model (`web/public/models/dinov2-small-int8.onnx`, `dinov2-preprocessor.json`): DINOv2-small by Meta,
  int8 ONNX export by Xenova, Apache 2.0 ([`web/public/models/LICENSE-DINOv2`](web/public/models/LICENSE-DINOv2)).
- Trained models (the other `.json` files in `web/public/models/`): published with the competition hosts'
  permission. The text model's vocabulary keeps only terms used by at least 5 different rescuers, none that
  one rescuer wrote in 80% or more of the listings using it, and no non-ASCII terms. This leaves out names and
  sentences that only one or a few rescuers wrote; common first names that many rescuers use can remain.
- Data: not included. The PetFinder.my competition data is used under the competition rules; the live demo
  and the video show a limited sample of it with the hosts' permission, credited to PetFinder.my. No live
  PetFinder.my data is used or scraped.
