# Raw data

Nothing in this folder is committed except this file. `python scripts/fetch_data.py` downloads every input that has a stable public URL and lists where to get the rest. Run `python scripts/fetch_data.py --check` to see what's present.

The code looks for the files below in `data/`. Set the `DURHAM_REFORM_DATA` environment variable to use another folder.

## Durham

| File | Source | Version used | md5 |
|---|---|---|---|
| `durham/All_Building_Permits.geojson` | City of Durham open data, "All Building Permits" ([portal](https://live-durhamnc.opendata.arcgis.com)) | exported 2026-10-05; permits through 2026-08-28 | `afa09394d14bb71f370e6e25458680d0` |
| `durham/Parcels*.geojson` | Durham County parcels ([portal](https://live-durhamnc.opendata.arcgis.com/datasets/DurhamNC::parcels/about)). Any file name starting with `Parcels` works | exported 2026-10-05 (2025 revaluation) | `316510d88fd92c7758b68c66996efe89` |
| `GTFS_GoDurham.zip` | [GoDurham GTFS](https://godurham.rideralerts.com/InfoPoint/GTFS-Zip.ashx) | feed 20261102 (service 2026-11-02 to 2027-01-31) | `0195c35675cdc4acb0d0cadae5725492` |
| `GTFS_GoTriangle.zip` | [GoTriangle GTFS](https://gotriangle.tripsparkhost.com/gtfs/Realtime/google_transit.zip) | "2026-08 service V1" (2026-08-02 to 2027-02-13) | `c54dd7d847f37d28242902167146ecf0` |
| `LODES_nc_wac_S000_JT00_2024.csv.gz` | [LEHD LODES 8](https://lehd.ces.census.gov/data/lodes/LODES8/nc/wac/), NC workplace area characteristics, all jobs, 2024 | 2024 | `03f46f2f5f9675e0d8f73a9792d6bd5b` |
| `osm/north-carolina-latest.osm.pbf` | [Geofabrik](https://download.geofabrik.de/north-america/us/north-carolina.html) OpenStreetMap extract | 2026-12-02 | `5762b9819a5bc625bf009194b96cb616` |
| `osm/triangle.osm.pbf` | Made by `helpers.durham_access.clip_osm()` with osmium-tool | — | — |

The code also downloads these on first run and caches them in `cache/`:
- ACS 2020–24 tract population, land area and median household income (Census API; needs a free key in `CENSUS_API_KEY`).
- Tract boundaries and 2020 Census block points (TIGERweb).

HUD income limits, Freddie Mac mortgage rates and the 2025–26 tax rates are written into `helpers/durham_small_homes.py` as constants, with their sources.

## Arlington (`arlington_analysis/` only)

| File | Source |
|---|---|
| `arlington/ARL_Property.txt`, `ARL_Assessment.txt`, `Permit.txt`, `SalesHistory.txt`, `ImprovementDwelling.txt`, `ImprovementInterior.txt` | Arlington County Department of Real Estate Assessments open-data extracts (pipe-delimited) |
| `arlington/ARL_Parcels.geojson` | Arlington County GIS open data, parcels |
| `arlington/ARL_Building_Footprints_Residential.geojson` | County "Building Height Polygons", residential pieces only; `arlington_data.download_footprints()` |
| `arlington/ARL_Street_Centerlines.geojson` | County "Street Network"; `arlington_data.download_streets()` |
| `arlington/ARL_Local_Historic_Districts.geojson`, `ARL_National_Register_Historic_Districts.geojson`, `ARL_Historic_Easements.geojson` | County "Historic Sites" service; `arlington_data.download_historic()` |
| `arlington/Metro_Stations.geojson`, `Metro_Bus_Stops.geojson`, `GTFS_WMATA_Bus.zip` | WMATA open data |
| `arlington/GTFS_ART.zip` | [Arlington Transit GTFS](https://www.arlingtontransit.com/shared/content/gtfs/art/google_transit.zip) |
| `arlington/arlington_bus_stops.geojson` | OpenStreetMap bus stops in Arlington (Overpass) |
| `arlington/arlington_walk_network_osm.json` | OpenStreetMap walk network for Arlington (cached Overpass response, read with OSMnx) |
