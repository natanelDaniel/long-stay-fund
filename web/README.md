# Long Stay Fund: the site

The site of Long Stay Fund, an entry to the PetFinder.my AI Fur Good hackathon (see [../README.md](../README.md)).
Donors see the pets most likely to wait 100+ days for a home first, and fund their care; rescuers get a listing
doctor that predicts the wait while they type. Vite + React + TypeScript, built to static files: every model runs
in the browser, so there is no server. Payments in the demo are simulated.

## Commands

Node 22.12 or newer.

```bash
npm install
npm run dev       # http://localhost:5173
npm run build     # type check (tsc -b), then static files in dist/
npm run preview   # serves dist/
npm run lint      # oxlint
```

## Code

- `src/pages/`: the feed (`Feed.tsx`), a pet's page (`PetPage.tsx`), the listing doctor (`ListPet.tsx`) and How it
  works (`How.tsx`).
- `src/lib/data.tsx` loads the demo pets and the label names and ranks the feed; `src/lib/store.ts` keeps
  sponsorships and published listings in this browser (localStorage).
- `src/ml/`: the models, behind one API (`index.ts`).
  - `predict.ts`: the browser port of the adoption-wait model (trees, text model, photo heads).
  - `embed.ts`: DINOv2-small (int8 ONNX) in onnxruntime-web, for the photo checks.
  - `types.ts`: the types shared by the UI and the models.
- `public/models/`: the model files the site loads. `../notebook/long_stay_fund.py` writes the trained models
  (`trees.json`, `text_model.json`, `image_model.json`, `photo_heads.json`, `model_card.json`);
  `dinov2-small-int8.onnx` and `dinov2-preprocessor.json` are DINOv2-small, Xenova's int8 ONNX export (Apache 2.0,
  see `LICENSE-DINOv2`). `labels.json` is not in the repository (see below).
- `tools/`: developer checks (browser against Python) and the demo-video recorder. Most of them need files made
  from the competition data, which are not in the repository; the header of each file says how to run it.

## Data that is not in this repository

`public/demo/` (the demo pets and their photos) and `public/models/labels.json` (breed, colour and state names)
come from the competition data, which the competition rules do not allow in the source code. Build them from the
repository root with `src/make_demo_assets.py` (see [../README.md](../README.md)). Without them the site still
runs, and each page says what is missing: the feed and the pet pages need `public/demo/`, the listing doctor needs
`labels.json`.
