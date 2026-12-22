# Demo video script (3:00 max, about 430 words of narration)

Recording: `web/tools/record-demo.mjs` drives a local build of the site in headless Chrome at 1280x720
and burns in the captions. The narration is Kokoro-82M (Apache 2.0), voice af_heart, made offline by
the same script (through `web/tools/tts_kokoro.py`) from the quoted lines below; [pet] and [age] are
filled in from the top pet of the feed. The end card credits PetFinder.my for the pet photos and
listings, shown with the hosts' permission.

## 1. Hook (0:00-0:18)

Screen: the feed, scrolling slowly over pet cards with their "days in care" goals.

> In PetFinder.my's past listings, more than one in four pets was still waiting for a home after
> one hundred days. Every one of those days costs their rescuer food, vet care and space.
> Long Stay Fund raises money for exactly those pets.

## 2. The donor (0:18-0:55)

Screen: feed sorted by need, open the top pet, show the reasons and the care goal, choose
"Sponsor a week", the simulated DuitNow QR, the thank-you and the updated progress.

> Donors see a feed ranked by need. A model trained on fifteen thousand real listings predicts how
> long each pet will wait, and the pets in greatest need come first. Each pet has a care
> goal: its expected days in care, times three ringgit thirty a day. The page explains in plain
> words why this pet may wait: [pet] is [age] old and listed by an individual rescuer. A donor
> sponsors a week for twenty-three ringgit. In this demo the payment is simulated. In real use, the
> money goes straight to the rescuer's own DuitNow account, with no fee.

## 3. The rescuer (0:55-1:40)

Screen: "List a pet", fill in the form with an adoption fee of RM 100, add a photo, the model loads,
the prediction, the photo checks, the suggested changes in days, then waive the fee: the wait drops
and the care goal stays the same.

> Rescuers get a free listing doctor. They enter the pet's details and a photo. Everything runs
> inside the browser: a small image model looks at the photo, and the same model predicts the wait
> and sets the care goal. The photo checks use only traits that were linked to longer waits in past
> listings, such as a collage, text on the photo, or a face that is hard to see. Then the site shows
> which changes to the listing go with shorter waits, in days. Waiving the fee shortens the wait, but
> the care goal stays the same: to prevent abuse, it is capped at what the same pet would get with a
> standard listing, so a worse listing can never earn a bigger goal than that.

## 4. The model (1:40-2:25)

Screen: the "How it works" page: grouped validation, the ablation table, the calibration chart,
the vaccination example, the parity check.

<!-- metrics -->

> We validated the model with five-fold cross-validation grouped by rescuer, so it is always
> tested on rescuers it has never seen. Every input adds accuracy, and the final model reaches a
> quadratic weighted kappa of 0.44 and a long-stay AUC of 0.79, with good calibration. We also
> avoided a trap. Vaccinated pets look slower to be adopted, but only because they are older. A
> naive tool would tell rescuers not to vaccinate, so ours only suggests changes to the listing
> itself. And the browser gives the same predictions as the notebook, to sixteen decimal places.

## 5. Money and cost (2:25-2:50)

Screen: the running-cost table, then "What 1,000 visitors could raise" on the "How it works" page.

> Because nothing runs on a server, the site costs between four and twenty-five ringgit a month
> per thousand active users. Using published fundraising benchmarks, a thousand visitors would
> give about five hundred and sixty ringgit, or about one hundred and seventy days of care, and at
> least ninety-three percent of it reaches the animals.

## 6. Close (2:50-3:00)

Screen: the feed again, then the end card with the links and the PetFinder.my photo credit.

> Long Stay Fund: help for the pets who wait longest. The live demo, the code and the notebook are
> linked below.
