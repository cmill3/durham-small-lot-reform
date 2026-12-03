# Arlington small-lot (EHC) forecast: key takeaways, concerns and assumptions

A review of all outputs (Steps 1–4 and the Durham backtest) to support the policy memo. Numbers come from the notebooks in this folder: `arlington_baseline`, `arlington_feasibility`, `arlington_forecast`, `durham_backtest`. Prices are nominal unless marked **2026 $**.

---

## 1. Key takeaways

### The status quo: one large, expensive house per teardown
- Arlington builds **~115–220 new single-family houses a year**, and **85–99% have been teardowns since 2019**.
- New houses are big: a median of **4,100 above-grade sq ft in 2025**. Even the 10th percentile is ~2,800 sq ft, and **only 4 new houses since 2010** were ≤ 1,300 sq ft.
- The median first sale rose from **$1.3M (2010) to $2.8M (2025)**. **Every** 2022–25 first sale needed more than 120% of AMI, and the typical buyer needed **~430% of AMI**.
- Builders are paying for **land**: it's **80–86%** of the value of the house each teardown replaces. That's the economic case for splitting lots.

### Capacity isn't the constraint; economics is
- **21,728** single-family lots are eligible after excluding Resource Protection Areas, local historic districts and easements, recent houses and recent teardowns.
- **20,004** can physically split at a 2,000 sq ft minimum lot (~26,800 net new homes in theory), or **15,658** at 3,000 sq ft.
- The minimum lot size matters much less than whether a split makes money.

### Splitting can beat one large house, by building *less*
- The pro forma reproduces today's market: lots it rates most profitable were the ones actually torn down in 2020–25 (**AUC 0.78**).
- On the median lot, 2–3 houses of 1,200 sq ft bring in about as much revenue as one ~3,000 sq ft house plus basement, at far lower construction cost, leaving more for the land.
- **Under central assumptions, a teardown split wins on ~46% of splittable lots**, mostly *lower*-value lots where one large house doesn't pay today. **The range across plausible costs and prices is ~0% to ~85%.**

### Keeping the bungalow and adding a cottage is the most robust option
- Using real building outlines and street centerlines, a cottage fits beside or behind the existing house on **~3,340 regular lots (~3,630 cottages)**, plus up to ~2,900 irregular lots that need a survey.
- That includes **~760 lots with houses ≤ 1,300 sq ft**, where the typical owner gain is **~$400k** and the owner keeps the house.
- It pays on nearly every lot where it fits, in every scenario except the most pessimistic. Under higher-cost scenarios it's the leading plan where teardown splits fail.

### Forecast, 2026–2035
| Scenario | Small-format homes | Net new homes | Added assessed value by 2035 | Added tax/yr by 2035 |
|---|---|---|---|---|
| Low (Durham's 10% pace, pessimistic cost and price) | ~130 | ~130 | ~$110M | ~$1.2M |
| **Central (Arlington EHO's 20% pace)** | **~550** | **~390** | **~$390M** | **~$4.1M** |
| Backtest-adjusted (no small-lot price discount, 25%) | ~710 | ~465 | ~$560M | ~$5.9M |
| High: economic potential (builders follow the money) | ~10,400 | ~6,450 | ~$7.8B | ~$82M |

- Central means **~40–50 small homes a year** once phased in, alongside ~90 large houses a year that would still be built.
- The homes concentrate in the large-lot North Arlington tracts. The busiest tract gets ~40–55 over ten years.

### Prices: a cheaper entry point, not moderate-income housing (2026 $)
| Home | Median price | Income needed (6.6% rate, 10% down) | % of AMI |
|---|---|---|---|
| New small house, central | ~$1.10M | ~$320k | ~198% |
| New small house, backtest-adjusted | ~$1.25M | ~$365k | ~223% |
| New cottage (house kept) | ~$1.09M | ~$320k | ~195% |
| New large house (status quo) | ~$2.40M | ~$700k | ~429% |

- Across price scenarios and 5.5–7.5% mortgage rates, a new small house costs **$0.93–1.25M** and needs **150–240% of AMI**.
- **None** come within 120% of AMI (~$670k in 2026) without subsidy.
- The reform **roughly halves the income needed** to buy a newly built Arlington house.

### The Durham backtest says the central case is, if anything, conservative
- **Prices:** the method under-predicted Durham's new small houses by **~23%** (with actual market growth supplied). It was on target in 2020, but new small houses then earned a premium. Durham townhouses showed **no** discount (0.98).
- **Volume:** the central 20% rule predicted **245** small houses for 2020–25. Durham built **328**, so the rule was **~25% low**. Durham also ramped up faster, plateauing in year 3.
- **Location:** splittable-lot counts per tract predicted where small houses went (**rank correlation 0.74**).

### Supporting evidence from the Durham analysis (`../durham_small_homes.ipynb`)
- **Neighbors' property values:** no detectable effect within 500 ft of new small homes (+1.1%, 95% range −2.2% to +4.5%).
- **Tax base:** small-lot homes produced ~3.5× the value per acre of existing houses around them.
- **Neighborhood incomes:** small houses were affordable at moderate *regional* incomes, but not to the median household in the tracts where they were built.

---

## 2. Concerns (most important first)

1. **Small-house cost and price drive everything.**
   - The share of lots where a split wins swings from ~0% to ~85% on these two numbers. Arlington has almost no new ~1,200 sq ft detached houses to price from, and its two cost sources disagree: $186/sq ft revealed by real teardowns vs. $374/sq ft from the 2022 consultant study.
   - *Fix:* builder interviews on small infill costs, and sale prices of the first EHO units and any small new detached houses.

2. **The adoption rate is borrowed, not observed.**
   - Central adoption comes from **EHO**, a different policy (2–6 units per lot) whose uptake was suppressed by a year of court-ordered voiding. Durham's comparison flatters Arlington, because Durham's eligible zones already had infill builders, while Arlington's builders are organized around one-large-house teardowns.
   - The gap between central (~390 net) and economic potential (~6,450) is mostly this assumption.

3. **Affordability framing.**
   - The honest message is "much cheaper new homes," not "affordable housing." At ~200% of AMI the buyers are households earning ~$300k+.
   - The memo should present dollar incomes alongside %AMI, because Arlington's AMI ($163,900) is high.

4. **Where the homes go.**
   - The forecast puts most small homes in **North Arlington's large-lot, higher-income tracts**. That's good for spreading growth, but those are also the neighborhoods most likely to resist.
   - About a third of splittable lots sit in **National Register districts**, which many residents may assume are protected. They aren't. Exempting them would cut the potential by ~a third.

5. **Price model extrapolation.**
   - Few Arlington sales have lots under 4,000 sq ft. The small-lot discount is calibrated on townhouses (−25%), but Durham found no such discount and a post-2020 premium.
   - Prices could be higher than central, which means more homes and less affordability.

6. **Costs and rules not modeled.**
   - Not included: Arlington's tree canopy and stormwater requirements, land-disturbance permits, utility upgrades, subdivision approval time, lot coverage limits, and parking.
   - Each would raise small-lot costs or cut the number of lots. The pro forma has a flat $50k subdivision cost and $35k site cost per house.

7. **Geometry approximations.**
   - Building outlines are roof outlines, with a 1 ft eave allowance.
   - Frontage comes from street centerlines for 88% of lots and the parcel rectangle for the rest.
   - ~2,900 irregular lots are excluded from the cottage economics.
   - Cottages can't combine beside and behind layouts on one lot.

8. **No market feedback.**
   - Lots are treated independently. The model doesn't include builder or crew capacity, neighborhood saturation, or any price drop if many small homes hit the market at once.
   - That's minor at ~50 a year, but it matters for the "economic potential" case.

9. **Placeholders and unverified inputs.**
   - 2026 AMI (FY2025's $163,900 is used).
   - 2026 mortgage rate (6.6%, the 2025 average).
   - Arlington's CY2026 tax rate ($1.053, from secondary sources).
   - City of Durham's tax rate in the Durham analysis (from secondary sources).

10. **The neighbor-effect evidence is from Durham.** The planned Arlington repeat-sales test (Step 6) hasn't been run yet.

11. **Privacy.** Example lots are real private homes. Keep addresses out of anything published, as the notebooks do.

---

## 3. Assumptions

| Area | Assumption | Source / basis | Sensitivity |
|---|---|---|---|
| **Policy** | Durham UDO 7.1.2C small-lot rule: lots ≥ 2,000 sq ft (2,500/3,000 tested), ≥ 25 ft wide, houses ≤ 1,200 above-grade heated sq ft, ≤ 800 sq ft footprint, ≤ 3 lots per parcel; flag lots allowed | Durham ordinance | Minimum lot changes capacity ~20%, feasibility little |
| | EHO not available (studied separately) | Scope decision | EHO would compete for the same lots |
| **Eligibility** | Single-family detached in R-5 to R-20; excludes RPA, local historic districts, historic easements, houses built 2000+, 2010+ new houses | County GIS / DREA | Excluding National Register districts too would remove ~1/3 |
| **Size** | Small house = ≤ 1,300 above-grade finished sq ft (Arlington), ≤ 1,300 heated (Durham) | Matches the code's 1,200 cap plus measurement slack | Durham analysis note |
| **Prices** | Hedonic model on 2020–25 sales (R² 0.88). Small-lot discount central −13% (range 0 to −25%, townhouse-calibrated). 2026 level = 2025 average × 1.021 | DREA sales, MLS-free | Biggest driver with costs. Durham backtest suggests no discount |
| **Costs** | Hard cost: revealed $186/sq ft (central), midpoint $280, consultant $374. +11% per sq ft for small houses. Soft 15% of hard; demolition $40k; site $35k per house; subdivision $50k; basement at 60% of cost; no per-sq-ft fees | Arlington teardowns; 2022 consultant study; Durham permits | Biggest driver with prices |
| **Builder** | 15% margin on revenue; purchase price = assessment × 1.065 | 2024–25 sale/assessment ratio | Moderate |
| **Status-quo house** | Size from lot size (2015–25 new houses); basement = 36% of above-grade | Arlington permits | Moderate |
| **Keep + cottage** | House stays; kept lot value via the price model's lot elasticity (~1% per 10% of lot); 6% resale cost if sold; no basement under cottages | Price model | Lot elasticity may understate yard value |
| **Redevelopment rate** | Logit on 2019 margin → 2020–25 teardowns, annualized, capped at 3%/yr (2% low, 4% high) | Arlington teardowns (AUC 0.78) | Cap limits the high case |
| **Adoption** | New plans take 20% of builder redevelopments (central), 10% (low), full response (high), 25% (backtest-adjusted); 2–4 year ramp | Arlington EHO pace; Durham share; backtest | Main driver of volume |
| **Owners** | Owner take-up 0.1% / 0.3% / 1% a year on lots where keep + cottage pays | Arlington ADU pace (~10–17 permits a year) | Moderate (~120–840 cottages) |
| **Affordability** | 30% of gross income on housing; 30-yr fixed; 10% down; 0.5% PMI; 0.99%/1.053% tax; 0.4% insurance; HUD 4-person AMI | Standard underwriting; HUD | Rate ±1 pt ≈ ±15–20 pts of AMI |
| **Tax base** | Assessed ≈ sale price ÷ 1.065; CY2026 $1.053 per $100 | DREA; county rate | Linear |
| **Durham backtest** | Fit on 2015–19 data only; eligible zones RU-5, RU-5(2), RU-M, RS-M, RS-8 | Durham permits and parcels | See limits in notebook |

---

## 4. What would change the conclusions

- **Small houses cost much more to build than Arlington's revealed $186/sq ft** (closer to the consultant's $300+): teardown splits mostly stop paying, and the forecast falls toward the low case. Keep + cottage survives.
- **Small houses sell at or above the undiscounted model, as in Durham:** more homes (backtest-adjusted ~465 net), at ~$1.25M.
- **Builders adopt faster than EHO did**, as Durham's did: volume moves up from central. The economic-potential case shows the ceiling.
- **Arlington's tree, stormwater and approval requirements add significant cost or time** per split: lower uptake than modeled.
- **Mortgage rates fall to ~5.5%:** the income needed drops ~10–15%, but small homes still need ~150–180% of AMI.
