# Small homes on small lots: Durham's lot-size reform, and what it would do in Arlington

In 2019 Durham, NC let houses of up to 1,200 sq ft be built on lots as small as 2,000 sq ft (Expanding Housing Choices, EHC). This repo measures what that produced, using permit, parcel, sales, Census, jobs and transit data. It then uses Durham's results to forecast what the same rule would do in Arlington, VA.

The analysis supports a two-part article series. Every number in the Durham article is traced to code in [`DATA_GUIDE.md`](DATA_GUIDE.md).

## Findings

**Durham (2022–25 vs. the 2015–19 baseline)**
- Small-house permits rose from 34 to 111 a year, from 2.9% to 11.9% of new single-family houses, while total single-family permits fell.
- New small houses sold for less than the 10th-percentile new house every year. 26% were affordable at or below 80% of the area median income (AMI), and 64% at 80–120%.
- On a median value-per-acre basis, they hold 42% more assessed value per acre than other new houses and 3.5× the existing homes around them.
- By real travel times (r5py over OpenStreetMap and the GoDurham/GoTriangle timetables), the median post-reform small house on a small lot reaches about 47,000 jobs within 45 minutes and is a 4-minute walk from a stop. Other new houses from the same years reach about 1,200 jobs and are 34 minutes from a stop.
- Where it gets built: a hexagon-level model, scored with spatial cross-validation, finds zoning (RU-5/RU-M and RS-8/RS-10), urban zoning next door and closeness to downtown dominate. Random cross-validation would overstate skill: out-of-sample deviance explained of 33% instead of 24% for the regression, and 24% instead of 11% for gradient boosting. Development stays clustered beyond what pre-reform conditions explain.
- No measurable effect on nearby existing-home prices (+1.1%, 95% CI −2.2% to +4.5%).

**Arlington forecast (2026–35):** about 550 small-format homes and 390 net new homes in the central scenario. The 2,000 sq ft minimum lot is rarely what limits a split; whether it pays is. See [`arlington_analysis/FINDINGS.md`](arlington_analysis/FINDINGS.md).

## Methods worth a look

| Method | Where |
|---|---|
| Permit → parcel spatial join; reconciling city permit and county assessor records | `helpers/durham_small_homes.py` (`load_permit_sales`, `load_permit_parcels`) |
| Stacked ring difference-in-differences for spillovers onto nearby home prices | `helpers/durham_small_homes.py` (`ring_stack`, `ring_did`); notebook §24–28 |
| Multimodal travel times (OSM + two GTFS feeds) with r5py; jobs reachable in 30/45 min | `helpers/durham_access.py`; `durham_access_model.ipynb` §1 |
| H3 hexagon development model: negative binomial and gradient boosting, **spatial cross-validation**, Moran's I and LISA | `helpers/durham_devmodel.py`; `durham_access_model.ipynb` §2 |
| Lot-splitting capacity from parcel geometry, building outlines and street frontage | `arlington_analysis/capacity.py` |
| Residual land value pro forma, validated against actual teardowns (AUC 0.78) | `arlington_analysis/proforma.py` |
| Backtest: the Arlington forecast method run on pre-2020 Durham data | `arlington_analysis/durham_backtest.py` |

## Repo layout

```
durham_small_homes.ipynb     Part 1: production, location, prices, affordability, value per acre, spillovers (§1–35)
durham_access_model.ipynb    Part 2: accessibility and the development model
helpers/                     Python modules the Durham notebooks import
  durham_small_homes.py        data pipeline: permits, parcels, sales, Census, transit, AMI, value per acre, spillovers
  durham_access.py             r5py travel-time access to jobs and transit
  durham_devmodel.py           hexagon model of where small-lot development happens
  chart_style.py               shared palette and matplotlib settings
DATA_GUIDE.md                Every number in the Durham article, traced to code
arlington_analysis/          Arlington capacity, pro forma, forecast and Durham backtest (own README)
docs/                        Arlington forecast plan
scripts/fetch_data.py        Download raw inputs (data/README.md lists sources and checksums)
scripts/run_notebooks.py     Execute notebooks with the project's interpreter
tests/                       Unit tests for definitions, affordability math, spatial statistics
outputs/                     Charts and summary tables (property-level files are not committed)
```

## Rebuild

Requires Python 3.12, Java 21 (for r5py) and osmium-tool. On macOS: `brew install python@3.12 openjdk@21 osmium-tool`.

```bash
make setup                          # .venv + pinned packages (requirements.txt)
make data                           # downloads what it can; lists the two portal exports to fetch by hand
export CENSUS_API_KEY=...           # free key from api.census.gov; only needed on the first run
make all                            # routing, model, every notebook, tests
```

Each step caches its results in `cache/`, so later runs take minutes. `make clean-cache` forces a full rebuild from raw data. The first r5py run builds the transport network, which takes a few minutes.

Raw data isn't committed. [`data/README.md`](data/README.md) lists each file, its source, the version used and its checksum. Transit schedules and OpenStreetMap change over time, so a fresh download gives slightly different travel times. The checksums identify the versions behind the published numbers.

## Data and privacy

All inputs are public records or open data. Outputs that list individual properties are excluded from the repo by `.gitignore`. Charts and committed tables show aggregates only.

## License

Code is released under the [MIT License](LICENSE). The underlying data belongs to its publishers (see [`data/README.md`](data/README.md)).
