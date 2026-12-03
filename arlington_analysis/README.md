# Arlington small-lot (EHC) forecast

Code for adapting Durham's Expanding Housing Choices small-lot option to Arlington, VA.
Plan: [`../docs/arlington_reform_forecast_plan.md`](../docs/arlington_reform_forecast_plan.md).

## Files
| File | What it does |
|---|---|
| `reform_core.py` | City-neutral pieces: affordability math and AMI bands, HUD AMI scraper, ACS/TIGERweb tracts, value-per-acre summary, shared chart style |
| `arlington_data.py` | Cached loaders for the Arlington DREA extracts (properties, assessment history, permits, sales history, dwellings), parcels, Metro stations, tracts |
| `arlington_baseline.py` | Step 1, the 2010–2025 baseline: new houses per year, sizes, teardowns, first-sale prices, AMI affordability, value per acre. `python arlington_baseline.py` writes `outputs/*.csv` |
| `capacity.py` | Step 2: which single-family lots could physically split under a Durham-style rule (2,000 / 2,500 / 3,000 sq ft minimum lots, 25 ft width, ≤ 3 lots); where the existing house sits on each lot (`house_positions()`, from county building outlines) and whether a cottage fits beside or behind it (`keep_and_add_capacity()`) |
| `proforma.py` | Step 3: hedonic price model, townhouse-calibrated small-lot discount, revealed vs. consultant construction costs, residual land value for one large house vs. 2–3 small houses vs. keeping the house + 1–2 cottages on every splittable lot, teardown validation. `python proforma.py` writes `outputs/feasibility_*.csv` |
| `forecast.py` | Step 4: yearly redevelopment probability (logit on 2020–25 teardowns, capped at the observed ~3%/yr), adoption calibrated to Arlington EHO / Durham pace, owner-built cottages, 2026–35 homes by scenario, prices in 2026 dollars, income/%AMI needed, added tax base. `python forecast.py` writes `outputs/forecast_*.csv` |
| `lot_costs.py` | Per-lot cost breakdown in 2026 $: acquisition vs. demolition, construction, soft, site, subdivision and builder margin for one large house, tear down + 3 new homes, and keep the bungalow + 2 cottages (builder or owner); all-in cost per home and break-even price per new home. `python lot_costs.py` writes `outputs/lot_costs_*.csv` |
| `maps.py` | Maps of splittable lots (1,750 sq ft minimum lot) and of those within a 0.5 mi **walk** of Metrorail or a 0.25 mi walk of a **frequent** bus stop (≤15-min average weekday headway, 7am–7pm, from WMATA and ART GTFS in `data/arlington/GTFS_*.zip`; walk network from the cached OpenStreetMap data in `data/arlington/arlington_walk_network_osm.json`). `python maps.py` writes `outputs/maps/*.png` and `outputs/splittable_lots_transit.csv` |
| `durham_backtest.py` | Step 7: runs the price method, adoption rules, ramp and location logic in Durham with pre-2020 data and scores them against 2020–25 (`scorecard()`) |
| `arlington_baseline.ipynb` | Charts A1–A8 for Steps 1–2 |
| `arlington_feasibility.ipynb` | Charts F1–F13 for Step 3 |
| `arlington_forecast.ipynb` | Charts U1–U7 for Step 4 |
| `durham_backtest.ipynb` | Charts BT1–BT4 for Step 7 |
| `arlington_lot_costs.ipynb` | Charts L1–L3 and tables: cost per lot and per home by plan |
| `FINDINGS.md` | Key takeaways, concerns and assumptions across all steps |

Inputs are read from `../data/arlington/` (see `../data/README.md`). Building outlines (`data/arlington/ARL_Building_Footprints_Residential.geojson`) come from the county's [Building Height Polygons](https://gisdata-arlgis.opendata.arcgis.com/datasets/building-height-polygons) open-data layer, residential pieces only; `arlington_data.download_footprints()` re-fetches them. Street centerlines (`data/arlington/ARL_Street_Centerlines.geojson`) come from the county's [Street Network](https://gisdata-arlgis.opendata.arcgis.com/maps/60a94359efa14e0abe12156f48b1b825/about) layer (`download_streets()`); `capacity.lot_frontage()` uses them to measure each lot's true street frontage, street direction and corner lots. Historic layers come from the county's Historic Sites service (`download_historic()`): local historic districts and historic easements are **excluded** (design review / recorded restrictions); National Register districts are **flagged, not excluded** (`national_register_district`), because listing doesn't restrict private building. Caches go to `cache/`; delete it or pass `refresh=True` after updating an extract. The Census key comes from `CENSUS_API_KEY` (or a file named by `CENSUS_KEY_FILE`).

## Settings to confirm
- `arlington_baseline.TAX_RATE`: CY2026 real estate rate, $1.053 per $100 (from secondary sources)
- `arlington_baseline.HUD_AMI`: Washington–Arlington–Alexandria HMFA 4-person MFI, FY2015–25 (from huduser.gov)
- `capacity.RECENT_BUILD_YEAR`, `MIN_WIDTH_FT`, `POLE_WIDTH_FT`: rule assumptions
- `forecast.MORTGAGE_RATE_2026` (6.6%, 2025 average carried forward) and `forecast.AMI_2026` (FY2025 $163,900 until HUD posts FY2026)
- `forecast.SCENARIOS`: adoption targets (10% / 20% / full), owner take-up, ramp, hazard cap
- `capacity.EXCLUDE_NATIONAL_REGISTER` (default False) / `run_proforma(exclude_national_register=True)`: sensitivity that drops National Register districts (~1/3 of splittable lots)

## Next steps
1. **Irregular lots:** ~2,900 are flagged "needs survey" for keep-and-add.
2. **Narrow Step 3's two key unknowns:** builder interviews on small infill construction costs; sale prices of first EHO units / small new detached houses.
4. **Narrow the price/cost uncertainty:** builder interviews; first EHO and small-house sales.
