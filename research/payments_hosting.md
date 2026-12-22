# Payments, hosting and backend costs (Malaysia), gathered 2026-12-21

BNM, PayNet and TNG help pages refuse automated fetches; their figures come from Malaysian news sites.

## Payments

- **DuitNow QR merchant fee (MDR):** PayNet names 0.25%; major banks waive it for micro and small
  businesses; payers pay nothing extra ([RinggitPlus 2023-09-28](https://ringgitplus.com/en/blog/personal-finance-news/paynet-clarifies-recent-issues-surrounding-duitnow-qr-fees.html),
  [The Star 2023-09-30](https://www.thestar.com.my/business/business-news/2023/09/30/bnm-micro-small-businesses-to-continue-enjoying-zero-cost-transactions-via-duitnow-qr-payments)).
  CIMB charges 0% on static DuitNow QR ([Lowyat 2026-12-18](https://www.lowyat.net/2026/411889/tng-digital-clarifies-mdr-charge/)). No national 2026 rate list found.
- **Person-to-person transfers:** free below RM5,000 for individuals and SMEs since 2018-07-01
  ([Lowyat](https://www.lowyat.net/2017/149945/bank-negara-waive-instant-transfer-fee-amounts-less-rm5000-july-2018/)).
- **TNG eWallet merchants:** 0.5% MDR from 2027-01-01, refunded for months with QR takings <= RM4,000;
  approved NGOs exempt (apply via Merchant Support); P2P unaffected; individual traders sign up with NRIC
  ([RinggitPlus 2026-12-14](https://ringgitplus.com/en/blog/e-wallet/touch-n-go-ewallet-merchants-to-pay-0-5-fee-from-2027-not-customers.html),
  [TNG](https://h5-web.tngdigital.com.my/merchant/be-a-merchant)).
- **Stripe Malaysia:** cards 3% + RM1, FPX 3% + RM1, GrabPay 3%; no nonprofit rate; FPX needs a business
  registration number; settles in up to 5 business days ([pricing](https://stripe.com/en-my/pricing), [FPX docs](https://docs.stripe.com/payments/fpx)).
- **Billplz:** FPX RM1.25 (Basic, free) / RM0.75 (Standard, RM999/yr); e-wallets incl. DuitNow QR 1.5%; cards 1.8%/1.5%;
  no NGO rate; needs SSM/ROS registration ([pricing](https://main.billplz.com/pricing)). Plan mapping inferred.
- **toyyibPay:** "Santai" plan FPX RM0.00, "Only for Non-Profit Organizations", settles in 10 business days;
  Standard RM1.00 (1-4 days); DuitNow QR "1.00% or RM 1.00" ([pricing](https://www.toyyibpay.com/pricing-plans/)).
  Personal bank account without SSM reportedly accepted (EasyStore help, unconfirmed by toyyibPay).
- **senangPay:** RM199-349/yr; FPX RM1 or 1.5%, e-wallets RM0.65 or 1.5% (higher of); no NGO rate; SSM required.
- **iPay88 (NTT DATA ADAPTIS):** no public pricing.

## Individuals collecting donations

- A rescuer can receive on a personal DuitNow QR; P2P transfers under RM5,000 are free. No BNM/PayNet cap on
  money received found; payer banks set sending limits. eKYC TNG wallet: RM20,000 balance, RM9,999 per
  transaction, RM120,000 a month ([RinggitPlus](https://ringgitplus.com/en/e-wallet/Touch-n-Go-eWallet.html)).
- Caution: street/house-to-house collection needs a police permit (House to House and Street Collections Act 1947);
  no specific law for online fundraising, police act under Penal Code s.420 (cheating)
  ([FMT 2024-12-09](https://www.freemalaysiatoday.com/category/nation/2024/12/09/cops-blame-fraudulent-fundraising-online-to-lack-of-specific-laws)).

## Static hosting

- **Cloudflare Pages / Workers static assets:** static requests free and unlimited; free plan 20,000 files and
  **25 MiB per file** ([limits](https://developers.cloudflare.com/pages/platform/limits/)). The image model is
  24,451,943 bytes = 23.3 MiB, under the limit. Safest free option (no published bandwidth quota).
- **Vercel Hobby:** 100 GB transfer + 1M CDN requests a month, then the team can be paused for 30 days; terms limit
  Hobby to "personal or non-commercial use" (updated 2026-10-19); donation use unclear ([hobby](https://vercel.com/docs/plans/hobby)).
- **Netlify Free:** 300 credits/month hard limit; bandwidth 20 credits/GB (so at most 15 GB).
- **GitHub Pages:** 1 GB site, soft 100 GB/month; not for sites "primarily directed at... facilitating commercial transactions".

## Small backend (if sponsorship totals were stored server-side)

- **Cloudflare D1 free:** 5M rows read + 100k rows written a day, 5 GB total, 500 MB per database; Workers 100k requests/day.
- **Cloudflare KV free:** 100k reads + 1,000 writes a day (1,000 writes caps daily sponsorship records).
- **Supabase free:** 500 MB database, 5 GB egress, unlimited API requests; projects pause after 1 week idle.
