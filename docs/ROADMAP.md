# Roadmap

**Goal:** replicate the full SSPA Swiss Derivative Map (2025 edition), then the OTC exotics outside it (Bermudans, TARFs, accumulators), then Credit Linked Notes.

## Principles

1. **Three traded atoms:** `Cash`, `Forward`, `Option`. A new atom is added only if no combination of traded instruments gives the payoff.
2. **Characteristics, not product types.** An atom is run over a time series; its characteristics (barriers today; later averaging, strike setting, exercise rights) decide what it does.
3. **The desk builds products as lists of legs** (quantity, atom). A product has no rules of its own. The autocall, for example, is an up-and-out barrier on every leg.
4. **One view for all products:** the series unfolds; the payoff profile docked to the chart shows what the product pays if the price moved to a level now and stayed there.

## Phase 0: skeleton (done)

- Atoms `Cash`, `Forward`, `Option`; `Barrier` (up/down, in/out, daily or on given dates).
- `Product` as a list of legs; `Desk` builds vanilla, digital (tight call spread), Barrier Reverse Convertible, autocallable Conditional Coupon BRC.
- `Player`: play/pause, slider, keyboard; price chart, docked payoff profile, payoff history, event log.
- Tests: put-call parity, knock-in + knock-out = vanilla, digital, every autocall path.

## Extensions the map needs

Each extension is one characteristic or one engine piece. The phases below say which product needs which.

| # | Extension | What it adds |
|---|---|---|
| E1 | **Settle at hit** | A knock-out leg pays on the hit date instead of maturity (knock-out warrant expiry, mini-future residual value, rebate paid at hit). A rebate paid at maturity needs nothing new: it is a `Cash` leg with a knock-in barrier. |
| E2 | **Level schedules** | Strike or barrier changes with the date (mini-future financing level, step-down autocall trigger). |
| E3 | **Derived series** | A leg observes a function of the series instead of the series: running average (Asian), running max/min (lookback, lock-in), worst/best performance, basket, accumulated payoff of its own legs (TARF target), missed coupons (memory coupon), realised variance, leverage index, swap rate. This is the largest extension; most exotics only need it. |
| E4 | **Strike setting** | Strike fixed from the series at a later date or over a window (forward start, cliquet, look-back strike). |
| E5 | **Several underlyings** | Market data as a table of series; currencies; quanto and physical delivery as labels on the payout. |
| E6 | **Exercise rights** | Holder (Bermudan, American) or issuer (softcall) chooses. On one path this needs a policy: a fixed rule, the hindsight optimum as an upper bound, or Longstaff-Schwartz (needs E7). |
| E7 | **Monte Carlo engine** | Many paths: scenario view (paths coloured by payoff, payoff histogram), exercise policies. |
| E8 | **Credit events** | A default series (0 until default, then 1). Default is then a knock-out barrier on it; recovery is a `Cash` leg knocked in by it. |
| E9 | **Pricing** | Value instead of payoff, Greeks. Last, and separate from everything above. |

## Phase 1: single underlying, SSPA investment and leverage products

| SSPA | Product | Legs | Needs |
|---|---|---|---|
| 1100 | Capital Protection Note with Participation | Cash(protection) + p × call | done |
| 1130 | Capital Protection Note with Barrier | Cash + p × up-and-out call + rebate | done (rebate at maturity) |
| 1135 | Capital Protection Note with Twin Win | Cash + up-and-out call + down-and-out put + rebates | done |
| 1140 | Capital Protection Note with Coupon | Cash + coupons depending on performance | E3/E4 |
| 1200 | Discount Certificate | Forward(0) − call(cap) | done |
| 1210 | Barrier Discount Certificate | Cash(cap) − down-and-in put | done |
| 1220 | Reverse Convertible | Cash(N + coupon) − N/K × put | done |
| 1230 | Barrier Reverse Convertible | Cash − N/K × down-and-in put | **built** |
| 1255 | Conditional Coupon Reverse Convertible | autocall legs, put without knock-in | done |
| 1260 | Conditional Coupon Barrier Reverse Convertible | autocall legs (digitals + knock-outs) + down-and-in put | **built** |
| 1300 | Tracker Certificate | Forward(0) | done |
| 1310 | Outperformance Certificate | Forward(0) + (p − 1) × call | done |
| 1320 | Bonus Certificate | Forward(0) + down-and-out put(bonus level) | done |
| 1330 | Bonus Outperformance Certificate | Forward(0) + (p − 1) × call + down-and-out put | done |
| 1340 | Twin Win Certificate | Forward(0) + 2 × down-and-out put | done |
| 2100 | Warrant | option | **built** |
| 2110 | Spread Warrant | call spread | done |
| 2200 | Warrant with Knock-Out | option with daily knock-out | E1 for expiry timing |
| 2210 | Mini-Future | forward with financing-level schedule, stop-loss knock-out, residual value at hit | E1 + E2 |
| 2300 | Constant Leverage Certificate | Forward(0) on a leverage-index series | E3 |

"done" means the atoms and barriers already cover it; only the desk builder is missing.

**SSPA additional features:** autocallable, conditional coupon, capped participation, European barrier (barrier dates = final fixing), invers (negative quantity), participation and partial capital protection are covered. Asian, lock-in and variable coupon need E3; look-back needs E4; worst-of, quanto and physical delivery need E5; softcallable needs E6.

## Phase 2: derived series and several underlyings (E3, E4, E5)

Asian, lookback, lock-in, memory coupons, worst-of BRC and worst-of autocallables (the most common Swiss products), constant leverage, cliquets and forward starts.

## Phase 3: OTC exotics

| Product | Legs | Needs |
|---|---|---|
| TARF | per fixing: long call + short g × put at K; all legs knock out on the series "accumulated gain" at the target; target settlement (full, exact, none) caps the last fixing | E3 |
| Pivot TARF, accumulator, decumulator | daily forwards with knock-out and gearing below the strike | E3 |
| Range accrual | strip of daily double digitals (call spreads) | done |
| Double no-touch | cash with two knock-out barriers | done |
| Variance / volatility swap | forward on realised variance | E3 |
| Caps, floors, interest rate swaps | options / forwards on a rate fixing series | E5 |
| Swaptions | option on a swap-rate series | E3 + E5 |

## Phase 4: exercise rights and Monte Carlo (E6, E7)

Bermudan and American options, Bermudan swaptions, softcallable notes, callable range accruals; scenario view.

## Phase 5: credit (E8)

Credit Linked Notes (SSPA 1400) and products with additional credit risk (1410 to 1430): the existing legs, all knocked out by the default series, plus a recovery leg.

## Phase 6: pricing (E9)

## Visual backlog

- Several underlyings: normalised performances on one chart, the worst-of highlighted.
- Scenario view (E7) next to the player.
- Grey out barriers of legs that are already dead (after an autocall the knock-in no longer matters).
- Speed control; export of a run to GIF/MP4.

## Known limits of the skeleton

- Payoffs are undiscounted and all dates must be on the series grid.
- The digital pays part of its amount inside the one-tick band below its strike, while the autocall knock-out sits at the strike: the usual question of which side of the strike to place the spread.
- One underlying only.

Source: [SSPA Swiss Derivative Map 2025](https://www.six-structured-products.com/arcmsdownload/e543551679ac2d6cfe0e8281c309a4e1/CONTENT.pdf/en_sspaswissmap_2025.pdf).
