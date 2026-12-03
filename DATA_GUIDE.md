# Data guide: Durham's minimum lot size reform

This guide lists each number and chart in the article and shows where it comes from. All analysis code is in the [durham-small-lot-reform](https://github.com/cmill3/durham-small-lot-reform) repo:

- `helpers/durham_small_homes.py` loads the data, defines each group of homes, and calculates the results.
- `durham_small_homes.ipynb` makes every chart and table. Section numbers below (§) refer to the notebook's headings.

You can rerun everything with `jupyter nbconvert --to notebook --execute durham_small_homes.ipynb`. The chart images are saved to `outputs/maps/` and the tables to `outputs/*.csv`.

## Definitions used throughout

| Term | Definition | In the code |
|---|---|---|
| **Small house** | A new single-family house with 1,300 heated sq ft or less, using the county's recorded heated area. The small-lot option caps houses at 1,200 above-grade heated sq ft (UDO 7.1.2C.3.a). County records for small-lot houses staff tagged as EHC run slightly higher (median 1,212 sq ft; 93% are at or under 1,300), so 1,300 is the cutoff that captures this housing type. For permits not yet matched to a built home, permit floor area under 1,500 sq ft is used instead. It agrees with the heated-area rule 98% of the time. | `SMALL_HOUSE_HEATED_SQFT`, `SMALL_HOUSE_PERMIT_SQFT` |
| **Small lot** | A lot under 5,000 sq ft, using the lot area on the permit. | `SMALL_LOT_SQFT` |
| **EHC home** in the article | A small house on a small lot. This is the combination that only became legal under the EHC reform. | `sf.small_house & sf.small_lot` |
| **Periods** | Grouped by the year the permit was issued: **Baseline** 2015–19, **Ramp-up** 2020–21, **Post-reform** 2022–25. The reform took effect October 1, 2019. | `PERIODS`, `REFORM_DATE` |
| **First sale** | A market sale within one year of the certificate of occupancy (CO). This is almost always the builder selling to the first owner. | `FIRST_SALE_DAYS`, `load_permit_sales()` |

### Why the number of homes differs between charts

Each chart uses the subset of homes that has the data it needs:

| n | Which homes | Used for |
|---|---|---|
| **336** | Small-house permits on small lots, 2022–25 | Starting count |
| **310** | The 336 that could be mapped; 26 permits have no usable location | Density, income, jobs and transit maps |
| **183** | First market sales of new small houses, 2022–25 (any lot size) | Price, price per sq ft and AMI charts |
| **171** | Completed small houses on small lots, permitted since Oct 2019, whose parcel the county now records as a single-family home | Value per acre |

## Numbers in the article

### Changes in production

| Article statement | Value | Source |
|---|---|---|
| Raleigh 7, Chapel Hill 1, Durham 129 homes (2019–25) | Aaron Lubeck's raw counts. His post doesn't adjust for population; a per-person comparison has to be calculated separately | [Lubeck, "The math on Durham's small-lot reform"](https://www.aaronlubeck.com/p/the-math-on-durhams-small-lot-reform). Durham's count is checked against county records below |
| "a distinct trend change in the raw number of small homes and duplexes" | Small-house permits rose from **34 a year** (2015–19) to **111 a year** (2022–25), 3.3× as many. Duplex units rose from **7 a year to 81**, and ADUs from **3 to 48**. Over the same years, total single-family permits *fell* from 1,155 to 939 a year | §1 Period comparison and §2 (`yearly_summary`, `period_summary`); `outputs/period_summary.csv` |
| "their share of the market rises sharply" | Small houses went from **2.9% to 11.9%** of new single-family permits. Houses on lots under 5,000 sq ft went from 8.5% to 25.1% | §1, §3 |
| (supporting) Small houses are actually being built | Completed small houses rose from 32 a year to 90 a year. About 90% of 2022–24 small-house permits have reached a CO | §10, §13 (`completion_summary`, `cohort_completion`) |

**How Lubeck's count compares with ours.** Lubeck counted homes listed on Zillow as sold, built 2019 or later, of 1,250 sq ft or less on lots under 5,000 sq ft. Applying the same filters to county records gives 134, close to his 129. Our larger counts come from also including homes that are permitted, under construction or not yet sold.

### Location and price

| Article statement | Value | Source |
|---|---|---|
| "built in the densest part of Durham … where density already exists" | **65%** of post-reform EHC homes are in census tracts denser than the county's median tract, compared with **14%** of all new single-family houses. The median EHC home's tract has 3,574 people per sq mi; the county's median tract has 2,552 | §9b map (`load_tracts`, ACS 2020–24) |
| Income map: "not always in the city's highest-income areas, but … not exclusively in the lowest" | The median EHC home is in a tract with a median household income of **$57k**; the county's median tract is $80k. **82%** are in tracts below the county median, 43% in the lowest fifth of tracts, and 17% in the top two-fifths | §9d map, left (`load_tracts`) |
| Jobs map: "incredibly well placed" | The tract measure on the map is about average: the median EHC home's tract has **294 jobs per 1,000 residents**, against 318 for the county's median tract. Travel times support the claim. The median EHC home reaches **about 47,000 jobs within 45 minutes** by bus and walking, against **about 1,200** for other new houses permitted in 2022–25. EHC homes are also a median **1.7 miles from downtown**, with **90%** within 3 miles, compared with 17% of all new single-family houses | §9d map, right (`load_tract_jobs`, LEHD LODES 2024); travel times in `durham_access_model.ipynb` §1 (`helpers/durham_access.py`, r5py) |
| "Every new EHC home I could identify is within a 1/2 mile of the bus network" | **100%** of the 310 mapped post-reform EHC homes are within ½ mile of a GoDurham or GoTriangle stop, and **73%** are within ¼ mile. **48%** are within ½ mile of a route that runs every 15 minutes (GoDurham routes 3, 4 and 5). This compares with **33%** of all new single-family houses permitted in 2022–25 | §9c map (`load_all_transit`, `transit_distance`). Distances are straight lines. Along the street network, **95%** are within a 10-minute walk of a stop (median 4 minutes), against 17% of other new houses (`durham_access_model.ipynb` §1) |
| "sales prices on the extremely affordable side of the Single-Family Home market" | The median first-sale price of a new small house was below the **10th-percentile** price of all new single-family houses every year from 2014 to 2025. In 2025 it was **$350k** for small houses; the 10th percentile was $419k and the median $528k | §20 (`price_trends`); `outputs/price_trends_by_year.csv` |
| "a quarter of these new homes fall below [80% AMI]" | **26%** (48 of 183) of 2022–25 first sales of new small houses were affordable at or below 80% of AMI, and **64%** at 80–120% of AMI. For larger new houses the figures are 0.7% and 28% | §30 (`affordability`); `outputs/first_sales_by_ami_band.csv` |

**How affordability is calculated.** AMI is HUD's median family income for the Durham–Chapel Hill metro area, matched to the year of sale. A home counts as affordable at an income level if monthly housing costs are 30% of gross income or less. Housing costs include principal and interest, mortgage insurance, property tax (0.99% a year) and homeowners insurance (0.4% a year). The calculation assumes a 30-year fixed mortgage at that year's average Freddie Mac rate and a 10% down payment. All assumptions are listed under `AFFORD_*` in `helpers/durham_small_homes.py`.

### Fiscal and builder impact

| Article statement | Value | Source |
|---|---|---|
| "nearly 40% more … than traditionally sized new homes" | Median assessed value per acre: **$4.97M** for EHC homes vs. **$3.50M** for other post-reform new houses, which is **42% more**. Property tax per acre at 2025–26 city plus county rates: **$49.3k vs. $34.6k** | §34 (`value_per_acre`); `outputs/value_per_acre.csv` |
| "3.5× as much as any existing homes" | **3.5×** existing houses in the *same neighborhoods* ($1.41M per acre). **3.9×** existing houses countywide ($1.28M per acre) | §34 |
| (supporting) Land use | 12.9 EHC homes per acre vs. 3.5 for other new houses. The median EHC lot is 0.07 acres | §34 |
| "a higher $/sqft than any other building type" | Median first-sale price per heated sq ft, 2022–25: **$279** for small houses, **$220** for larger houses, **$211** for townhouses | §17 |

## Data sources

| Data | Source | Used for |
|---|---|---|
| Building permits | City of Durham open data, `All_Building_Permits.geojson` | Permits, sizes, lots, completion dates (CO) |
| Parcels and sales | Durham County parcel layer (2025 revaluation). Holds the most recent sale for each parcel; when the price is missing, it is estimated from the deed tax stamps ($500 of price per $1 of tax) | Prices, assessed values, heated area, value per acre |
| Census tracts | ACS 5-year estimates for 2020–24 (population, land area, median household income); tract boundaries from Census TIGERweb | Density and income maps |
| Jobs | US Census LEHD LODES 8, NC workplace file, 2024 (all jobs) | Jobs map |
| Transit | GTFS schedule feeds: GoDurham (Nov 2026) and GoTriangle (Aug 2026), including each agency's route colors. A typical weekday was used to count trips per hour between 7 am and 7 pm | Transit map |
| Income limits | HUD median family income, Durham–Chapel Hill metro area, FY2015–25 | AMI bands |
| Mortgage rates | Freddie Mac 30-year fixed rate, annual averages | AMI bands |
| Tax rates | Durham County $0.5542 and City of Durham $0.4371 per $100 of assessed value (2025–26) | Tax per acre |

## Limitations

- **Value per acre** uses assessed value, not market value. The county still records 73 parcels with completed EHC homes as vacant lots, so they are left out (see the count table above).
- **Sales:** the parcel layer has only each parcel's most recent sale. A new home that has already been resold drops out of the first-sale counts.
- **Transit:** the maps use straight-line distance to the nearest stop. Walking along streets is about 1.23 times as far (`durham_access_model.ipynb` §1).
- **Neighborhood effects:** the article doesn't cover them. Notebook sections 24–28 test whether new small homes changed nearby home values and find no measurable effect (+1.1%, 95% confidence interval −2.2% to +4.5%).
