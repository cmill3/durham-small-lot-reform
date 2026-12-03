# What if Arlington adopted Durham's small-lot reform? Forecast plan

**Question:** If Arlington adopted a version of Durham's **Expanding Housing Choices (EHC) small-lot option**, meaning houses of ≤ 1,200 heated sq ft on lots as small as about 2,000 sq ft, what would it produce over **2026–2035**? How many homes, at what sizes and prices, affordable to which income bands, with how much value and tax per acre, and with what effect on neighbors?

**Scope decisions (settled):**
- **Policy:** EHC's small-lot / small-house option, adapted to Arlington's zoning. Arlington's **EHO (missing middle) is out of scope** and analyzed separately. Durham's duplex piece overlaps EHO and is excluded. ADUs are already legal in Arlington, so they're part of the baseline, not the reform.
- **Horizon:** 10 years, 2026–2035.
- **Affordability:** HUD 4-person AMI for the Washington–Arlington–Alexandria HMFA, with bands ≤60%, 60–80%, 80–100%, 100–120% and >120%. Same method as Durham Part 6.
- **Costs:** both published sources and local builder input (section 4).
- **Deliverable:** a **policy memo in a casual article format**: one central forecast with a plain-language range, about 8–10 charts sized for a single column, and the technical detail in a companion notebook.

---

## 1. The Arlington starting point (what's different from Durham)

| | Durham (before EHC) | Arlington today | What it means for the forecast |
|---|---|---|---|
| New single-family construction | ~1,000–1,200 houses a year, much of it on open land | **~150–200 a year**, almost all teardowns (permit data 2015–25) | The reform changes *what replaces a teardown*. It doesn't open new land. |
| Typical new house | ~2,400 heated sq ft | **~3,700 finished sq ft** (2015–25 median, stable) | Arlington's gap between new and existing homes is much larger, so the small-lot option is a sharper alternative. |
| Lot sizes | Many lots 5,000–10,000 sq ft | R-5 to R-20 zones: minimum lots of 5,000–20,000 sq ft. Many R-6 lots (6,000 sq ft) can't split into two 2,000+ sq ft lots with enough frontage. | **Lot geometry** (width, frontage, depth) is the binding constraint. The capacity step is essential. |
| Land cost | Low to moderate | Very high: land is often most of a teardown's value | Splitting expensive land is very valuable *if* small houses sell for enough per sq ft. The pro forma decides. |
| Builder-declared cost | $123/sq ft (larger houses), $137 (small houses), 2022–25 permits | $142 per finished sq ft (2025 permits) | Declared costs understate true costs, so they're used as a floor and a trend index (section 4). |

---

## 2. Approach

The forecast follows four steps: **capacity → feasibility → uptake → outcomes**. It's validated by running the same pipeline on Durham before 2019 and checking whether it predicts what Durham actually built.

### Step 0: Reuse the Durham code
Split `durham_small_homes.py` into city-neutral pieces (affordability, value per acre, Census, spillovers, chart style) plus one data adapter per city. Durham's notebook must reproduce its current numbers after the change. Arlington then gets every Durham chart for free.

### Step 1: Arlington baseline, 2010–2025
From files already in `ARL_MCM/data/`: `Permit.txt`, `SalesHistory.txt` (full sale history), `ImprovementDwelling/Interior.txt` and assessments.
- New houses per year, size distribution, first-sale prices, value and tax per acre (Durham sections 2–5 and 14–23, Part 7)
- **What teardowns replace:** size, age and value of the demolished house vs. the new one. This is the "status quo" each small-lot split would compete with.
- AMI-band affordability of new homes today (Durham Part 6), at DC-metro AMI
- Context: block-group income, density, Metro and bus access, and walkability (already built by `mcm_build_location.py`)

### Step 2: Capacity (where a small-lot split is physically possible)
Translate Durham's rules (UDO 7.1.2C) into an Arlington draft ordinance and test every single-detached parcel in R-5 to R-20:
- Can it split into 2+ lots of ≥ 2,000 sq ft, ≥ 25 ft wide, with street frontage, keeping setbacks (Durham: 8 ft street, 5 ft side, 15 ft rear)?
- Each new house: ≤ 1,200 above-grade heated sq ft, ≤ 800 sq ft footprint, ≤ 2 stories / 32 ft.
- **Exclusions:** Resource Protection Areas, local historic districts, very steep lots, parcels with houses built after ~2000, and corner/flag cases flagged for review.
- **Sensitivity:** minimum lot of 2,000 vs. 2,500 vs. 3,000 sq ft. Arlington may want a stricter version.

**Output:** a map and count of parcels that could split, and the maximum number of homes. This is a ceiling, not a forecast.

### Step 3: Feasibility (where a split makes money)
For each eligible parcel, compare what a builder could get from:
- **Status quo:** tear down and build one large house (predicted price from an Arlington hedonic model of new-home first sales by size, neighborhood and Metro distance), minus costs.
- **Small-lot option:** tear down and build 2–3 small houses (predicted price per sq ft for ~1,100–1,200 sq ft new houses), minus costs, including subdivision, utility and stormwater costs.

The parcel "converts" when the small-lot option beats the status quo by a hurdle margin. Arlington evidence for the margin: 15 of 47 EHO permit holders reverted to single detached.

**The key unknown is small-house prices in Arlington.** There are few new ~1,200 sq ft detached houses to learn from. Estimate them from:
1. Arlington sales of small *existing* detached houses and newer townhouses (price per sq ft by size and location)
2. Durham's small-house price premium per sq ft over larger houses ($279 vs. $220 per heated sq ft), applied as a ratio
3. The first completed EHO units' sale prices (county report, Bright MLS)

### Step 4: Uptake (how many actually get built each year)
Three estimates, reported as a central forecast and a range:

| Estimate | How | Role in the memo |
|---|---|---|
| **Feasibility × turnover** | Feasible parcels × each parcel's yearly chance of being torn down (from 2010–25 teardown history, by lot size, house age and land share of value) | Central forecast, and *where* |
| **Durham transfer** | Durham's ramp (small houses went from ~3% to ~12% of new houses over 3 years) applied to Arlington's teardown flow, adjusted for each split producing 2–3 homes | Cross-check from a real program |
| **Low case** | Slower ramp (as with EHO's early years), higher costs, higher rates | Bottom of the range |

### Step 5: Outcomes (the article's main charts)
For the central forecast and range, 2026–2035:
1. **Homes added:** small houses per year and cumulative, compared with the status-quo path (one large house per teardown)
2. **Sizes:** the new-home size distribution with and without the reform (Durham sections 4–5)
3. **Prices and who can afford them:** the share of new homes affordable at 60–80%, 80–100% and 100–120% of AMI, with and without the reform (Durham Part 6). Uses DC-metro 4-person AMI and three mortgage-rate paths (about 5.5%, 6.5%, 7.5%).
4. **Value and tax per acre:** small-lot homes vs. the large houses they'd replace and the existing homes around them, plus **added county tax revenue** at Arlington's rate (Durham Part 7)
5. **Where:** a map of forecast homes over density, income and Metro access (Durham 9b)
6. **Neighbors' home values:** Durham's estimate (+1.1%, 95% range −2.2% to +4.5%) as the expected effect, plus an Arlington check (Step 6)

### Step 6: Arlington test of neighbor effects
Arlington's full sales history allows a stronger test than Durham's: **repeat sales**, the change in price of the *same* house sold before and after new construction nearby. Use the McMansion teardowns as the treatment ("does a big new house next door change your home's value?"), plus the few existing small infill houses and EHO completions. This gives the memo a local answer to "will this hurt my property value?"

### Step 7: Validation (what makes the forecast credible)
- **Durham backtest:** run Steps 2–4 using only Durham data through 2019 and compare with what Durham actually built in 2020–25 (~110 small houses a year, concentrated in central tracts). Report how close it gets. This goes in the memo as one sentence and one small chart.
- **Sensitivity:** which assumptions move the forecast most (likely small-house price per sq ft, construction cost, minimum lot size, mortgage rate). Shown as a simple "what matters most" chart.

---

## 3. Data to gather

| Need | Source | Status |
|---|---|---|
| Permits, sales history, dwellings, assessments, parcels | `ARL_MCM/data/`, `data/ARL_Assessment.txt` | **Have** |
| ACS block groups, Metro and bus, walkability | `mcm_build_location.py` outputs | **Have** |
| Zoning districts, RPA, historic districts, parcel frontage/dimensions | Arlington GIS open data | Download |
| HUD AMI FY2015–2025, Washington–Arlington–Alexandria HMFA | huduser.gov (same scraper as Durham) | Scripted |
| Arlington real-estate tax rate, 2025–26 and history | Arlington County budget / Department of Real Estate Assessments | Look up |
| EHO completions and sale prices (for small-unit price evidence only) | County EHO annual data report and project spreadsheets | Download |
| Mortgage rate history and paths | Freddie Mac PMMS (have through 2025) | Have |

## 4. Construction costs: published and local

| Source | Figure | Use |
|---|---|---|
| **Arlington Missing Middle consultant analysis (Apr 2022)**, costs from Hummer Construction Resources | **$250–400 per sq ft** by built form and finish, plus **$40–50 per sq ft** in development charges and park cash-in-lieu | **Primary** cost range, inflated to 2026 |
| **ULI Washington Missing Middle financial team report (Sep 2020)** | Development costs and affordability for DC-area missing-middle types | Cross-check, soft costs, margins |
| **NAHB Cost of Constructing a Home 2024** | ~$162 per sq ft construction-only (national) | National floor; not Arlington-specific |
| **Arlington permit-declared costs** (`PermitCostEstimateAmt`) | ~$142 per finished sq ft (2025), up from ~$110 in 2015–19 | **Local floor and trend index** (declared costs understate true cost) |
| **Durham permit-declared costs** | Small houses ~11% more per sq ft than larger houses ($137 vs. $123) | Small-house cost premium |
| **Local builder input** | 3–5 short interviews with Arlington infill builders (EHO permit holders and active teardown builders are on public permit records) asking for cost per sq ft for a ~1,200 sq ft house on a 2,500 sq ft lot, site work, and margin | **Reality check** on the primary range. You'd do the outreach; I can draft the questions. |

## 5. Deliverables
1. **Article-style policy memo** (~1,500–2,000 words, casual tone) with 8–10 vertically stacked, single-column charts and a short "how we did this" box. Draft outline:
   - *Arlington tears down ~175 houses a year and replaces each with one ~3,700 sq ft house*
   - *Durham tried something different. Here's what happened* (2–3 Durham charts)
   - *What it would look like here* (capacity map, forecast homes)
   - *Who could afford them* (AMI bands)
   - *What it does for the tax base* (value per acre)
   - *Would it hurt neighbors?* (Durham estimate plus the Arlington repeat-sales check)
   - *What would have to be true* (key assumptions, range)
2. **Companion notebook** (`arlington_ehc_forecast.ipynb`) with every step, chart and table
3. **`outputs/arlington_*.csv`** and a one-page methods note (assumptions, sources, Durham backtest result)

## 6. Risks to flag in the memo
- **Small-house prices are the biggest unknown.** Arlington has few comparables, so the memo should say so and show the range.
- **Lot geometry may limit uptake.** Many Arlington lots may be too narrow to split. If capacity comes back small, the memo's story becomes "the rules would need to look like X to matter."
- **Rates and costs:** at 2023–25 rates, Durham showed buying power at 100% of AMI swings by about $40–50k.
- **EHO interaction:** both policies target the same teardown parcels. This forecast assumes EHO isn't available, to isolate the EHC effect. Note this, and coordinate with the separate EHO analysis.
- **Arlington's AMI is much higher than Durham's**, so "affordable at 80–100% AMI" means a much larger dollar income. State the dollar figures alongside the percentages.
