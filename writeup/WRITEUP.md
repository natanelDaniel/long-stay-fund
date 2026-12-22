# Long Stay Fund: funding the pets who wait longest

## The problem

Some pets are adopted within a week; others wait for months, and every month costs their rescuer
food, vet visits and space. In 14,993 real PetFinder.my listings, **28% of pets were not adopted
within 100 days**. A generic "Donate" button helps them least: donors give to animals they can see,
and the pets who wait longest are the ones nobody clicks on.

The burden falls hardest on individual rescuers. Pets from someone with a single listing waited
over 100 days **44%** of the time, against **12%** for rescuers with more than 100 listings;
listings without a photo, **62%**.

## What we built

**Long Stay Fund** ([live demo](https://long-stay-fund.vercel.app)) turns one prediction, *how long will this pet wait?*, into
funding and help:

1. **A feed ranked by need.** Donors see the pets most likely to wait longest first. Each pet has a
   **care goal**: its expected days in care (within the first 100 days) times the daily cost of care,
   RM 3.30 (about RM 100 a month, from Malaysian rescue figures). Donors sponsor a week (RM 23),
   a month (RM 99) or any amount. Each pet page says in plain words why the wait may be long
   ("Older pets wait longer (3 years old)", "Listed by an individual rescuer").
2. **A free listing doctor for rescuers.** A rescuer enters the pet's details, description and
   photo. The site predicts the wait, checks the photo (face visible, eyes, close framing, no
   collage, no text, one pet) and shows which listing changes are linked to shorter waits, in days.
3. **No inference bill.** Every model runs in the visitor's browser: a 24.5 MB int8 ONNX image
   model (onnxruntime-web) and 2.2 MB of JSON. The site is static, so costs do not grow with traffic. <!-- metrics -->

## Who pays, and how money reaches rescuers

- **Donors pay** for a specific pet's care.
- **The money never passes through us.** An individual rescuer receives it on their own DuitNow QR;
  person-to-person transfers under RM 5,000 are free in Malaysia. Shelters can use non-profit
  rails: toyyibPay's non-profit plan charges RM 0 per FPX payment, major banks waive the 0.25%
  DuitNow QR merchant fee for small merchants, and Touch 'n Go exempts approved NGOs from its 0.5%
  fee from 2027.
- **PetFinder.my's role:** verifying rescuers through its existing accounts (Malaysia has no
  specific law on online fundraising, so verification is the main fraud defence) and featuring
  the feed on its site.
- **Simulated in the demo:** the payment (a demo DuitNow QR screen; no money moves), the rescuer's
  confirmation of each gift, and sponsorship totals (kept in the browser).

**Safeguards against abuse**

- **No reward for a worse listing.** Because the goal grows with the expected wait, a rescuer could
  try to raise it with fewer photos, a poor photo or a high fee. So the goal and the feed ranking
  use the *lower* of two predictions: the listing as it is, and the same pet with a well-presented
  listing (4+ photos, 80+ words, a name, no fee, a clear photo). Who the pet is (age, size, health,
  looks) still counts; how it was listed does not. This lowers 72% of goals, by 8% on average. <!-- metrics -->
- **Confirmed gifts only** (production design): a gift counts toward a goal once the rescuer
  confirms it arrived, so fake "I paid" clicks and bots cannot fill a progress bar, and a full goal
  closes, so no pet is over-funded. The demo already limits each device to 5 simulated gifts a day
  and ignores forms that fill a hidden field only bots see.

## The model and how we validated it

All numbers are out of fold from **5-fold cross-validation grouped by rescuer**: no rescuer's pets
are in both training and validation, because the site will mostly meet new rescuers. The attached
Kaggle Notebook runs everything and exports the site's adoption, text, image and photo-check models.

<!-- metrics -->

| Inputs | QWK | Long-stay AUC |
|---|---|---|
| Age + type only | 0.232 | 0.646 |
| All listing fields | 0.380 | 0.747 |
| + rescuer's listing count | 0.394 | 0.770 |
| + description text | 0.398 | 0.770 |
| + photo embedding | 0.433 | 0.787 |
| + photo-quality checks (final) | **0.438** | **0.791** |

- **Final model:** one LightGBM model over the five adoption-speed classes, whose probabilities give
  the long-stay chance and the expected days. Long-stay Brier score 0.158 (constant guess: 0.202);
  expected-days error 30.0 days (best single guess: 35.5); calibration close to the diagonal. <!-- metrics -->
- **Text:** a TF-IDF ridge score of the description. To keep personal details out of the published
  model, its vocabulary keeps only terms used by at least 5 different rescuers,
  none that one rescuer wrote in 80% or more of the listings using it, and no non-ASCII terms.
- **Photos:** DINOv2-small (Apache 2.0) embeddings, plus small heads trained on the 9,912
  Pawpularity photos that predict 12 photo traits (AUC 0.84-0.98) and an appeal score (RMSE 17.8
  vs 20.6 for the mean). <!-- metrics -->
- **Only advice the data supports.** We check only photo traits linked to long stays in our 14,652
  training photos, both overall and among pets up to 3 months old: face visible (-4.1 points of
  long-stay rate), eyes (-3.1), close framing (-5.7), collage (+8.2), text on the photo (+10.9),
  several pets (+2.3). Blur, occlusion and people in the photo showed no consistent link, so they are not checked. <!-- metrics -->
- **A trap we avoided.** Vaccinated pets look slower to be adopted only because they are older;
  among pets over a year old they wait less (39% vs 48% long stays). A naive "what would improve
  the prediction" tool would tell rescuers not to vaccinate. Ours only suggests changes to the
  listing itself, and calls them patterns, not guarantees.
- **Browser equals notebook.** A TypeScript port of every step (tokenizer, TF-IDF, ridge models,
  photo heads, LightGBM trees with their missing-value and category rules) matches the Python model
  on 120 synthetic listings to 1e-16 in every class probability. <!-- metrics -->
- **Weak spots:** listings with no photo (long-stay AUC 0.72), and rescuers at both ends: a single
  listing (0.74) or more than 100 (0.76). <!-- metrics -->

## Running cost per 1,000 active users

| Item | Monthly cost |
|---|---|
| Model inference | RM 0: runs on the visitor's device |
| Hosting | RM 0: Cloudflare Pages serves static files with no bandwidth quota; our largest file (23.3 MiB) fits its 25 MiB limit |
| Bandwidth | about 0.7 MB per donor visit (no model); about 30 MB once per rescuer device for the photo model and its runtime, then cached |
| Payments | RM 0 by direct DuitNow or toyyibPay's non-profit plan; at most about RM 20 by a paid gateway (Billplz FPX, 16 gifts x RM 1.25) |
| Confirmed-gift records | RM 0 within Cloudflare D1's free tier (100,000 writes a day) |
| Domain | about RM 4 |

Total: **RM 4 to 25 a month**, and it barely moves with traffic, because no request reaches a server
we pay for. (The demo runs on Vercel's free plan, which is for non-commercial use; for production we
recommend Cloudflare.)

## Expected funds

We cannot measure donations offline, so the estimate uses published benchmarks with the
assumptions in view:

- **1.6%** of nonprofit website visitors donate (M+R Benchmarks 2026, US); we test 0.8-3%.
- **Average gift RM 35**: between a week and a month of sponsorship, far below M+R's US$139 online
  gift, since Malaysians typically give RM 200-500 to charity (Charity in Malaysia 2026).
- Per **1,000 active visitors a month: 16 gifts x RM 35 = about RM 560**, or about 170 pet-days of
  care. Range: RM 200 (8 x RM 25) to RM 1,500 (30 x RM 50). After running costs, at least 93% of
  the money raised reaches the animals in every case.
- **Not counted:** monthly sponsors (27% of online revenue in M+R; 71% still give after a year), and
  shorter stays from better listings. For the worst-listed quarter of pets, the model links a
  well-presented listing with about 8.5 fewer days in care (3.1 on average): an association in
  past data, not a promise. <!-- metrics -->

**The test we would run with PetFinder.my:** half of visitors see the need-ranked feed with care
goals, half see today's donation flow. Main measure: donations per 1,000 visitors; also the share
reaching pets who wait 100+ days, and whether checked listings are adopted sooner.

## Limitations

- The data stops at 100 days, so expected days are capped at 100.
- The listing advice reflects associations in past listings, not causes.
- The demo uses the original competition's test listings; no live PetFinder.my data is used or
  scraped.

Pet photos and listings in the demo and video: PetFinder.my (competition data), shown with the
hosts' permission.

Links: [Kaggle notebook](https://www.kaggle.com/code/nataneldaniel/long-stay-fund),
[code](https://github.com/natanelDaniel/long-stay-fund), [live demo](https://long-stay-fund.vercel.app), video [TODO: YouTube URL].
