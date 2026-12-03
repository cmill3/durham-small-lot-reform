"""
Download the raw inputs into data/ (see data/README.md for the full manifest).

    python scripts/fetch_data.py            # fetch anything missing
    python scripts/fetch_data.py --check    # list what's present / missing, download nothing

Files with a stable public URL are downloaded here. The Durham permit and parcel layers
and the Arlington county extracts come from ArcGIS open-data portals whose export links
are generated on request, so the script prints where to get them instead.

Transit schedules and the OSM extract change over time. The versions used for the
published results are pinned by checksum in data/README.md; a fresh download will give
slightly different travel times.
"""
import argparse
import hashlib
import shutil
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

AUTO = {
    "GTFS_GoDurham.zip": "https://godurham.rideralerts.com/InfoPoint/GTFS-Zip.ashx",
    "GTFS_GoTriangle.zip": "https://gotriangle.tripsparkhost.com/gtfs/Realtime/google_transit.zip",
    "LODES_nc_wac_S000_JT00_2024.csv.gz": "https://lehd.ces.census.gov/data/lodes/LODES8/nc/wac/nc_wac_S000_JT00_2024.csv.gz",
    "osm/north-carolina-latest.osm.pbf": "https://download.geofabrik.de/north-america/us/north-carolina-latest.osm.pbf",
}
MANUAL = {
    "durham/All_Building_Permits.geojson":
        "City of Durham open data, 'All Building Permits' layer -> Download -> GeoJSON "
        "(https://live-durhamnc.opendata.arcgis.com)",
    "durham/Parcels.geojson":
        "Durham County parcels -> Download -> GeoJSON "
        "(https://live-durhamnc.opendata.arcgis.com/datasets/DurhamNC::parcels/about). "
        "Any file name starting with 'Parcels' works.",
    "arlington/*":
        "Arlington analysis only: county property, assessment, permit, sales and dwelling extracts "
        "and GIS layers. See data/README.md (Arlington section) for each file and its source.",
}
# Census ACS tracts and 2020 block points are fetched by the code itself (TIGERweb / Census API)
# on first run and cached; ACS needs a free key in the CENSUS_API_KEY environment variable.


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def download(url, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=120, headers={"User-Agent": "durham-reform-analysis"}) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            shutil.copyfileobj(r.raw, f)
    tmp.rename(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report status only")
    args = ap.parse_args()
    missing_manual = False
    for name, url in AUTO.items():
        dest = DATA / name
        if dest.exists():
            print(f"ok       {name}  (md5 {md5(dest)})")
        elif args.check:
            print(f"missing  {name}  <- {url}")
        else:
            print(f"fetching {name} ...", flush=True)
            download(url, dest)
            print(f"         done (md5 {md5(dest)})")
    for name, how in MANUAL.items():
        present = any(DATA.glob(name)) if "*" in name else (DATA / name).exists() or \
            any((DATA / Path(name).parent).glob(Path(name).stem.split(".")[0] + "*"))
        print(f"{'ok' if present else 'MANUAL':8} {name}" + ("" if present else f"\n         {how}"))
        missing_manual |= not present and not name.startswith("arlington")
    if missing_manual:
        sys.exit("\nDownload the MANUAL files above, then re-run.")


if __name__ == "__main__":
    main()
