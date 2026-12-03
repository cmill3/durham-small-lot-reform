"""
Transit and walking access to jobs for new Durham houses (r5py / R5)
====================================================================
Replaces the straight-line stop distances and tract jobs-per-resident figures with
network travel times:

  * walk_to_stop_min   minutes on foot along the OSM street network to the nearest
                       GoDurham / GoTriangle stop (missing = no stop within a 45-minute walk)
  * jobs_30 / jobs_45  jobs (LEHD LODES 2024 workplace counts, all jobs) reachable by
                       walking + transit within 30 / 45 minutes, leaving between 7 and
                       8 am on a weekday (median over the departure window, so a home
                       isn't penalised for one unlucky departure minute)
  * jobs_walk_30       jobs reachable on foot alone within 30 minutes

Resolution: jobs are aggregated to H3 resolution-8 cells (~0.7 sq km), placed at the
job-weighted centre of each cell; houses are routed from the centre of their H3
resolution-10 cell (~65 m across), so houses in the same cell share a value. Routing every
house to every block would build a 100M+ row matrix for no meaningful gain in accuracy.

Network: OpenStreetMap (Geofabrik North Carolina extract, clipped to the Triangle with
osmium) + the GoDurham and GoTriangle GTFS feeds already used in durham_small_homes.
Jobs: LODES WAC blocks in Durham, Wake, Orange and Chatham counties, placed at the
Census 2020 block internal point (TIGERweb).

Limitation: GoRaleigh, GoCary and Chapel Hill Transit are not in the network, so jobs in
Raleigh and Chapel Hill count only where GoTriangle + walking reach them. Durham origins
are what matter here, so this understates access a little, equally for every group.

Requires Java 21 (openjdk@21) and r5py; see README.

    python -m helpers.durham_access          # builds cache/access.parquet
"""
import os
import subprocess
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import h3
import requests

from helpers import durham_small_homes as dsh

BASE = Path(__file__).resolve().parents[1]   # repo root
OSM_STATE = dsh.DATA / "osm" / "north-carolina-latest.osm.pbf"
OSM_CLIP = dsh.DATA / "osm" / "triangle.osm.pbf"
TRIANGLE_BBOX = (-79.35, 35.55, -78.45, 36.30)        # Durham, Orange, Chatham (north), Wake (west)
JOB_COUNTIES = {"063": "Durham", "183": "Wake", "135": "Orange", "037": "Chatham"}
BLOCKS_CACHE = dsh.CACHE / "blocks_2020_triangle.parquet"
ACCESS_CACHE = dsh.CACHE / "access.parquet"
TIGERWEB_BLOCKS = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
                   "tigerWMS_Census2020/MapServer/10/query")
DEPARTURE = pd.Timestamp(f"{dsh.TRANSIT_SERVICE_DATE[:4]}-{dsh.TRANSIT_SERVICE_DATE[4:6]}-"
                         f"{dsh.TRANSIT_SERVICE_DATE[6:]} 07:00")
JOB_RES, ORIGIN_RES = 8, 10
DEPARTURE_WINDOW_MIN = 60
MAX_TRIP_MIN = 60
WALK_SPEED_KMH = 4.8
JAVA_HOME_21 = "/opt/homebrew/opt/openjdk@21/libexec/openjdk.jdk/Contents/Home"


# =============================================================================
# INPUTS
# =============================================================================
def clip_osm(refresh=False):
    """Clip the statewide OSM extract to the Triangle (osmium-tool)."""
    if OSM_CLIP.exists() and not refresh:
        return OSM_CLIP
    w, s, e, n = TRIANGLE_BBOX
    subprocess.run(["osmium", "extract", "--bbox", f"{w},{s},{e},{n}", "--strategy", "complete_ways",
                    "--overwrite", "-o", str(OSM_CLIP), str(OSM_STATE)], check=True)
    return OSM_CLIP


def load_blocks(refresh=False):
    """Census 2020 block internal points for the job counties (TIGERweb, paged)."""
    if BLOCKS_CACHE.exists() and not refresh:
        return gpd.read_parquet(BLOCKS_CACHE)
    rows = []
    for county in JOB_COUNTIES:
        offset = 0
        while True:
            r = requests.get(TIGERWEB_BLOCKS, params={
                "where": f"STATE='{dsh.STATE_FIPS}' AND COUNTY='{county}'",
                "outFields": "GEOID,INTPTLAT,INTPTLON", "returnGeometry": "false",
                "f": "json", "resultOffset": offset, "resultRecordCount": 5000}, timeout=120)
            r.raise_for_status()
            feats = r.json().get("features", [])
            rows += [f["attributes"] for f in feats]
            if len(feats) < 5000:
                break
            offset += len(feats)
    b = pd.DataFrame(rows).drop_duplicates("GEOID")
    b = gpd.GeoDataFrame(b[["GEOID"]], geometry=gpd.points_from_xy(b.INTPTLON.astype(float),
                                                                    b.INTPTLAT.astype(float)), crs=4326)
    BLOCKS_CACHE.parent.mkdir(exist_ok=True)
    b.to_parquet(BLOCKS_CACHE)
    return b


def load_job_points(res=JOB_RES):
    """LODES 2024 jobs by workplace block, summed to H3 cells at the job-weighted centre."""
    w = pd.read_csv(dsh.LODES_FILE, usecols=["w_geocode", "C000"], dtype={"w_geocode": str})
    w = w[w.w_geocode.str[:5].isin([dsh.STATE_FIPS + c for c in JOB_COUNTIES])]
    b = load_blocks().merge(w.rename(columns={"w_geocode": "GEOID", "C000": "jobs"}), on="GEOID")
    b = b[b.jobs > 0].assign(lon=lambda d: d.geometry.x, lat=lambda d: d.geometry.y)
    b["id"] = [h3.latlng_to_cell(y, x, res) for y, x in zip(b.lat, b.lon)]
    g = b.assign(wx=b.lon * b.jobs, wy=b.lat * b.jobs).groupby("id")[["wx", "wy", "jobs"]].sum()
    return gpd.GeoDataFrame({"id": g.index, "jobs": g.jobs.values},
                            geometry=gpd.points_from_xy(g.wx / g.jobs, g.wy / g.jobs), crs=4326)


def cell_points(cells):
    """GeoDataFrame of H3 cell centres with the cell as id."""
    cells = list(dict.fromkeys(cells))
    ll = [h3.cell_to_latlng(c) for c in cells]
    return gpd.GeoDataFrame({"id": cells}, geometry=gpd.points_from_xy([b for _, b in ll], [a for a, _ in ll]),
                            crs=4326)


def load_origins():
    """New single-family houses 2015-25 with coordinates, one point per permit."""
    new = dsh.load_new_residential()
    sf = new[(new.BLD_Type == "Single Family House") & new.year.between(2015, dsh.LAST_YEAR) & new.lon.notna()]
    o = gpd.GeoDataFrame(sf[["PermitNum", "period", "small_house", "small_lot"]].reset_index(drop=True),
                         geometry=gpd.points_from_xy(sf.lon, sf.lat), crs=4326)
    o["cell"] = [h3.latlng_to_cell(y, x, ORIGIN_RES) for y, x in zip(sf.lat, sf.lon)]
    return o.drop_duplicates("PermitNum")


# =============================================================================
# ROUTING
# =============================================================================
def _java21_home():
    """Java 21 home: R5PY_JAVA_HOME, else Homebrew's openjdk@21, else macOS java_home if it is 21.

    (`java_home -v 21` falls back to another JDK when 21 isn't registered with macOS.)
    """
    if os.environ.get("R5PY_JAVA_HOME"):
        return os.environ["R5PY_JAVA_HOME"]
    if Path(JAVA_HOME_21).exists():
        return JAVA_HOME_21
    try:
        out = subprocess.run(["/usr/libexec/java_home", "-v", "21"], capture_output=True, text=True, check=True)
        home = out.stdout.strip()
        return home if "21" in Path(home).parts[-4] or "jdk-21" in home else None
    except (OSError, subprocess.CalledProcessError, IndexError):
        return None


def _r5():
    home = _java21_home()          # R5 needs Java 21 even if another JDK is the default
    if home:
        os.environ["JAVA_HOME"] = home
    import r5py
    return r5py


def clean_gtfs(path):
    """Copy of a GTFS zip without empty tables (R5 rejects a table with a header and no rows)."""
    import zipfile
    # distinct file name: r5py caches feeds by base name, so reusing the raw name would load the raw feed
    out = dsh.CACHE / "gtfs_clean" / f"{Path(path).stem}_clean.zip"
    if out.exists() and out.stat().st_mtime >= Path(path).stat().st_mtime:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as src, zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as dst:
        for name in src.namelist():
            data = src.read(name)
            if name.endswith(".txt") and len(data.decode("utf-8-sig").strip().splitlines()) < 2:
                continue
            dst.writestr(name, data)
    return out


_NETWORK = None


def build_network():
    """R5 transport network (built once per session; r5py also caches it on disk)."""
    global _NETWORK
    if _NETWORK is None:
        r5py = _r5()
        feeds = [str(clean_gtfs(p)) for p in (dsh.GTFS_GODURHAM, dsh.GTFS_FILE)]
        _NETWORK = r5py.TransportNetwork(str(clip_osm()), feeds)
    return _NETWORK


def jobs_reachable(network, origins, jobs, modes, cutoffs, label):
    """Jobs reachable within each cutoff (minutes) from each origin."""
    r5py = _r5()
    ttm = r5py.TravelTimeMatrix(
        network, origins=origins[["id", "geometry"]], destinations=jobs[["id", "geometry"]],
        transport_modes=modes, departure=DEPARTURE.to_pydatetime(),
        departure_time_window=pd.Timedelta(minutes=DEPARTURE_WINDOW_MIN),
        max_time=pd.Timedelta(minutes=MAX_TRIP_MIN), speed_walking=WALK_SPEED_KMH,
    )
    ttm = ttm.dropna(subset=["travel_time"]).merge(jobs[["id", "jobs"]], left_on="to_id", right_on="id")
    out = pd.DataFrame(index=origins.id)
    for c in cutoffs:
        out[f"jobs_{label}_{c}"] = ttm[ttm.travel_time <= c].groupby("from_id").jobs.sum()
    return out.fillna(0)


def walk_to_stop(network, origins):
    """Walking minutes along the street network to the nearest transit stop."""
    r5py = _r5()
    _, stops = dsh.load_all_transit()
    stops = stops.drop_duplicates("stop_id").reset_index(drop=True)
    stops = gpd.GeoDataFrame({"id": stops.agency + ":" + stops.stop_id.astype(str)},
                             geometry=stops.geometry, crs=stops.crs).to_crs(4326)
    ttm = r5py.TravelTimeMatrix(network, origins=origins[["id", "geometry"]], destinations=stops,
                                transport_modes=[r5py.TransportMode.WALK], speed_walking=WALK_SPEED_KMH,
                                max_time=pd.Timedelta(minutes=45))
    return ttm.groupby("from_id").travel_time.min().rename("walk_to_stop_min")


def access_for_points(points, walk_jobs=True):
    """All access measures for origin points (GeoDataFrame with `id`), indexed by id."""
    r5py = _r5()
    net, jobs = build_network(), load_job_points()
    parts = [jobs_reachable(net, points, jobs, [r5py.TransportMode.TRANSIT, r5py.TransportMode.WALK],
                            (30, 45), "transit")]
    if walk_jobs:
        parts.append(jobs_reachable(net, points, jobs, [r5py.TransportMode.WALK], (30,), "walk"))
    parts.append(walk_to_stop(net, points))
    return parts[0].join(parts[1:])


def build_access(refresh=False):
    """Per-house access measures (one row per permit); cached because routing takes a while."""
    if ACCESS_CACHE.exists() and not refresh:
        return pd.read_parquet(ACCESS_CACHE)
    origins = load_origins()
    m = access_for_points(cell_points(origins.cell))
    a = origins.drop(columns="geometry").merge(m, left_on="cell", right_index=True, how="left")
    a.to_parquet(ACCESS_CACHE)
    return a


def access_summary(a):
    """Median access by group: post-reform small houses on small lots vs. other new houses."""
    a = a.copy()
    a["group"] = np.select(
        [a.small_house & a.small_lot & a.period.eq("Post-reform 2022-25"),
         a.period.eq("Post-reform 2022-25")],
        ["Small houses on small lots, 2022-25", "Other new houses, 2022-25"], default=None)
    a.loc[a.period.eq("Baseline 2015-19"), "group"] = "All new houses, 2015-19"
    cols = ["walk_to_stop_min", "jobs_transit_30", "jobs_transit_45", "jobs_walk_30"]
    a["walk_to_stop_min"] = a.walk_to_stop_min.fillna(np.inf)   # no stop within a 45-min walk
    g = a.dropna(subset=["group"]).groupby("group")
    s = g[cols].median()
    s.insert(0, "houses", g.size())
    s["% walk to stop <= 10 min"] = g.walk_to_stop_min.apply(lambda x: (x <= 10).mean() * 100)
    s["% no stop within 45 min walk"] = g.walk_to_stop_min.apply(lambda x: np.isinf(x).mean() * 100)
    return s


if __name__ == "__main__":
    a = build_access(refresh=True)
    print(access_summary(a).round(1).to_string())
