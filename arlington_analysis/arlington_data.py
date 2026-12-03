"""
Arlington County, VA — data loaders
===================================
Reads the county Real Estate Assessment (DREA) extracts already in the repo
and returns tidy, cached tables keyed by RealEstatePropertyCode (RPC, the
8-character parcel id).

Sources
  data/arlington/ARL_Property.txt          one row per property: class, lot size, zoning, RPA flag, coordinates
  data/arlington/ARL_Assessment.txt        assessment history (land / improvement / total by year)
  data/arlington/ARL_Parcels.geojson       parcel polygons (RPCMSTR)
  data/arlington/Metro_Stations.geojson    Metrorail stations
  data/arlington/Permit.txt            building permits 2010-2026 (RNEW = new residential)
  data/arlington/SalesHistory.txt      every recorded sale with DREA sale-type codes
  data/arlington/ImprovementDwelling.txt / ImprovementInterior.txt  dwelling and floor-by-floor area

Definitions
  * Market sale: SalesTypeCode blank (arm's-length) or "G" (new construction).
    All other codes are gifts, corrections, multi-parcel, foreclosure, etc.
  * Above-grade finished area: finished area on numbered floors plus finished
    attic ("A"), excluding basement ("B") and lower level ("L"). This matches
    the "above grade heated square footage" in Durham's small-lot rule.
  * New single-family house: an RNEW/New permit on a property that is now a
    511 single-family detached, whose dwelling was built within a few years
    of the permit.
  * Teardown: the property had a building (improvement value > 0) in the
    assessment year before the permit.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("DURHAM_REFORM_DATA", HERE.parent / "data"))   # see data/README.md
REPO_DATA = DATA / "arlington"
MCM_DATA = DATA / "arlington"
CACHE = HERE / "cache"

PROPERTY_FILE = REPO_DATA / "ARL_Property.txt"
ASSESSMENT_FILE = REPO_DATA / "ARL_Assessment.txt"
PARCELS_FILE = REPO_DATA / "ARL_Parcels.geojson"
METRO_FILE = REPO_DATA / "Metro_Stations.geojson"
# County "Building Height Polygons" (Open_Data/od_Building_Height_Polygons), residential only, EPSG:2283.
# Buildings are split into pieces by roof height; pieces are merged per lot in capacity.house_positions().
FOOTPRINTS_FILE = REPO_DATA / "ARL_Building_Footprints_Residential.geojson"
FOOTPRINTS_URL = "https://arlgis.arlingtonva.us/arcgis/rest/services/Open_Data/od_Building_Height_Polygons/FeatureServer/0/query"
# County "Historic Sites" service (Open_Data/od_Historic_Sites): layer 2 = local historic districts
# (regulatory: HALRB design review), layer 3 = National Register districts (honorific: no limits on
# private building), layer 1 = historic preservation easements (by RPC).
HISTORIC_URL = "https://arlgis.arlingtonva.us/arcgis/rest/services/Open_Data/od_Historic_Sites/FeatureServer"
LOCAL_HISTORIC_FILE = REPO_DATA / "ARL_Local_Historic_Districts.geojson"
NATIONAL_REGISTER_FILE = REPO_DATA / "ARL_National_Register_Historic_Districts.geojson"
HISTORIC_EASEMENT_FILE = REPO_DATA / "ARL_Historic_Easements.geojson"
# County "Street Network" (Open_Data/od_Street_Network), named-street centerlines, EPSG:2283.
STREETS_FILE = REPO_DATA / "ARL_Street_Centerlines.geojson"
STREETS_URL = "https://arlgis.arlingtonva.us/arcgis/rest/services/Open_Data/od_Street_Network/FeatureServer/0/query"
PERMIT_FILE = MCM_DATA / "Permit.txt"
SALES_FILE = MCM_DATA / "SalesHistory.txt"
DWELLING_FILE = MCM_DATA / "ImprovementDwelling.txt"
INTERIOR_FILE = MCM_DATA / "ImprovementInterior.txt"
CENSUS_KEY_FALLBACK = os.environ.get("CENSUS_KEY_FILE")   # optional file holding the key

CRS_FEET = 2283                            # Virginia North State Plane, US feet
SFD_CLASS = "511"
NEW_RES_PERMIT_CODES = {"RNEW", "New", "NEW"}
MARKET_SALE_CODES = {"", "G"}
ABOVE_GRADE_EXCLUDE_FLOORS = {"B", "L"}
SINGLE_FAMILY_ZONES = ["R-5", "R-6", "R-8", "R-10", "R-20"]
SQFT_PER_ACRE = 43_560
FIRST_YEAR, LAST_YEAR = 2010, 2025

RPC = "RealEstatePropertyCode"


def _read(path, **kw):
    return pd.read_csv(path, sep="|", low_memory=False, dtype={RPC: str}, **kw)


def _cached(name, build, refresh=False):
    path = CACHE / f"{name}.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    df = build()
    CACHE.mkdir(exist_ok=True)
    df.to_pickle(path)
    return df


# =============================================================================
# PROPERTIES, ASSESSMENTS, DWELLINGS
# =============================================================================
def load_properties(refresh=False):
    """One row per property with class, zoning, lot size, RPA flag and coordinates."""
    def build():
        cols = [RPC, "PropertyClassTypeCode", "PropertyClassTypeDsc", "LotSizeQty", "ZoningDescListText",
                "NeighborhoodNbr", "PropertyYearBuilt", "ResourceProtectionAreaInd", "LatitudeCrd",
                "LongitudeCrd", "StatePlaneXCrd", "StatePlaneYCrd", "PropertyStreetNbrNameText",
                "GrossFloorAreaSquareFeetQty"]
        p = _read(PROPERTY_FILE, usecols=lambda c: c in cols)
        p = p.rename(columns={"LatitudeCrd": "lat", "LongitudeCrd": "lon", "LotSizeQty": "lot_sqft",
                              "ZoningDescListText": "zoning", "PropertyClassTypeDsc": "class_dsc",
                              "ResourceProtectionAreaInd": "rpa", "NeighborhoodNbr": "neighborhood",
                              "PropertyYearBuilt": "year_built", "PropertyStreetNbrNameText": "address"})
        p["class_code"] = p["class_dsc"].str[:3]
        p["acres"] = p["lot_sqft"] / SQFT_PER_ACRE
        p["sf_zone"] = p["zoning"].where(p["zoning"].isin(SINGLE_FAMILY_ZONES))
        return p.drop_duplicates(RPC).reset_index(drop=True)
    return _cached("properties", build, refresh)


def load_assessment_history(refresh=False):
    """Annual (January) assessment by property and year: land, improvement, total."""
    def build():
        a = _read(ASSESSMENT_FILE, usecols=[RPC, "AssessmentDate", "AssessmentChangeReasonTypeDsc",
                                            "ImprovementValueAmt", "LandValueAmt", "TotalValueAmt"])
        a["year"] = pd.to_datetime(a["AssessmentDate"], errors="coerce").dt.year
        # several records a year (annual, permit, review...): keep the latest one per year
        a = a.sort_values("AssessmentDate").drop_duplicates([RPC, "year"], keep="last")
        return a.rename(columns={"ImprovementValueAmt": "improvement", "LandValueAmt": "land",
                                 "TotalValueAmt": "total"})[[RPC, "year", "land", "improvement", "total"]]
    return _cached("assessment_history", build, refresh)


def load_current_assessment(refresh=False):
    """Latest assessment year per property."""
    a = load_assessment_history(refresh)
    latest = a.sort_values("year").drop_duplicates(RPC, keep="last")
    return latest.rename(columns={"year": "assessment_year", "land": "assessed_land",
                                  "improvement": "assessed_improvement", "total": "assessed_total"})


def load_dwellings(refresh=False):
    """Per property: above-grade finished sq ft, first-floor footprint, basement finished sq ft,
    year built, dwelling count."""
    path = CACHE / "dwellings.pkl"
    if path.exists() and not refresh and "footprint_sqft" not in pd.read_pickle(path).columns:
        refresh = True                     # older cache without footprints
    def build():
        fi = _read(INTERIOR_FILE)
        fi["floor"] = fi["FloorNbr"].astype(str)
        above = fi[~fi["floor"].isin(ABOVE_GRADE_EXCLUDE_FLOORS)]
        area = above.groupby(RPC)["FinishedAreaSquareFeetQty"].sum().rename("above_grade_sqft")
        beds = fi.groupby(RPC)["BedroomCnt"].sum().rename("bedrooms")
        # first-floor base area of every dwelling on the lot ~ building footprint
        footprint = fi[fi["floor"].eq("1.0")].groupby(RPC)["BaseAreaSquareFeetQty"].sum().rename("footprint_sqft")
        d = _read(DWELLING_FILE)
        d["dwelling_year_built"] = pd.to_numeric(d["DwellingYearBuiltDate"], errors="coerce")
        g = d.groupby(RPC)
        out = pd.DataFrame({
            "dwelling_year_built": g["dwelling_year_built"].max(),
            "dwellings": g.size(),
            "basement_finished_sqft": g["BasementFinishedRecRoomSquareFeetQty"].sum(),
            "dwelling_type": g["DwellingTypeDsc"].first(),
        }).join(area, how="left").join(beds, how="left").join(footprint, how="left")
        return out.reset_index()
    return _cached("dwellings", build, refresh)


# =============================================================================
# SALES
# =============================================================================
def load_sales(refresh=False):
    """All recorded sales with a market-sale flag."""
    def build():
        s = _read(SALES_FILE, usecols=[RPC, "SalesTypeCode", "SalesTypeDsc", "SaleAmt", "SaleDate", "DeedBookNbr", "DeedPageNbr"])
        s["sale_date"] = pd.to_datetime(s["SaleDate"], errors="coerce")
        s["sale_year"] = s["sale_date"].dt.year
        s["code"] = s["SalesTypeCode"].fillna("").astype(str).str.strip()
        s["market_sale"] = s["code"].isin(MARKET_SALE_CODES) & s["SaleAmt"].gt(50_000)
        s["new_construction_sale"] = s["code"].eq("G")
        return s.drop(columns=["SaleDate"]).rename(columns={"SaleAmt": "sale_price"})
    return _cached("sales", build, refresh)


# =============================================================================
# NEW SINGLE-FAMILY HOUSES
# =============================================================================
def load_new_houses(refresh=False):
    """New single-family detached houses built 2010+, with size, lot, teardown flag and first sale."""
    def build():
        pm = _read(PERMIT_FILE)
        pm = pm[pm["PermitCode"].isin(NEW_RES_PERMIT_CODES)].copy()
        pm["permit_date"] = pd.to_datetime(pm["PermitActivationDate"], errors="coerce")
        pm["completion_date"] = pd.to_datetime(pm["PermitCompletionDate"], errors="coerce")
        pm["permit_year"] = pm["permit_date"].dt.year
        pm = pm[pm["permit_year"].between(FIRST_YEAR - 1, LAST_YEAR + 1)]
        # first new-construction permit per property (re-issued permits share an RPC)
        pm = pm.sort_values("permit_date").drop_duplicates(RPC, keep="first")

        props = load_properties()
        dw = load_dwellings()
        n = (pm[[RPC, "PermitNbr", "permit_date", "permit_year", "completion_date", "PermitCostEstimateAmt"]]
             .merge(props, on=RPC, how="inner").merge(dw, on=RPC, how="left"))
        n = n[n["class_code"].eq(SFD_CLASS)]
        # the current dwelling must be the one this permit built
        n = n[n["dwelling_year_built"].between(n["permit_year"] - 1, n["permit_year"] + 4)].copy()
        n["build_year"] = n["dwelling_year_built"].astype(int)
        n = n[n["build_year"].between(FIRST_YEAR, LAST_YEAR)]

        # what stood there before: assessment in the year of the permit (January, pre-construction)
        hist = load_assessment_history()
        prior = n[[RPC, "permit_year"]].merge(hist, left_on=[RPC, "permit_year"], right_on=[RPC, "year"], how="left")
        n["prior_improvement"] = prior["improvement"].values
        n["prior_land"] = prior["land"].values
        n["teardown"] = n["prior_improvement"].fillna(0).gt(0)

        cur = load_current_assessment()
        n = n.merge(cur[[RPC, "assessment_year", "assessed_land", "assessed_improvement", "assessed_total"]], on=RPC, how="left")

        # first market sale after construction (within 2 years of the build year)
        s = load_sales()
        s = s[s["market_sale"]][[RPC, "sale_date", "sale_year", "sale_price", "new_construction_sale"]]
        f = n[[RPC, "build_year", "permit_date"]].merge(s, on=RPC)
        f = f[(f["sale_date"] >= f["permit_date"]) & (f["sale_year"] <= f["build_year"] + 2)]
        f = f.sort_values("sale_date").drop_duplicates(RPC, keep="first")
        n = n.merge(f[[RPC, "sale_date", "sale_year", "sale_price", "new_construction_sale"]], on=RPC, how="left")
        n = n.rename(columns={"sale_date": "first_sale_date", "sale_year": "first_sale_year",
                              "sale_price": "first_sale_price"})
        n["new_construction_sale"] = n["new_construction_sale"].astype("boolean").fillna(False).astype(bool)
        n["first_sale_ppsf"] = n["first_sale_price"] / n["above_grade_sqft"]
        n["declared_cost_psf"] = n["PermitCostEstimateAmt"] / n["above_grade_sqft"]
        return n.reset_index(drop=True)
    return _cached("new_houses", build, refresh)


# =============================================================================
# EXISTING HOUSES
# =============================================================================
def load_existing_houses(refresh=False):
    """Current single-family detached houses with size, lot and current assessment (all ages)."""
    def build():
        p = load_properties()
        p = p[p["class_code"].eq(SFD_CLASS)]
        p = p.merge(load_dwellings(), on=RPC, how="left").merge(
            load_current_assessment()[[RPC, "assessed_land", "assessed_improvement", "assessed_total"]],
            on=RPC, how="left")
        p["land_share"] = p["assessed_land"] / p["assessed_total"]
        return p.reset_index(drop=True)
    return _cached("existing_houses", build, refresh)


def existing_house_sales(first_year=2010, last_year=LAST_YEAR, refresh=False):
    """Market resales of single-family houses (excludes the first sale of a new build)."""
    s = load_sales(refresh)
    s = s[s["market_sale"] & ~s["new_construction_sale"] & s["sale_year"].between(first_year, last_year)]
    h = load_existing_houses(refresh)[[RPC, "above_grade_sqft", "lot_sqft", "sf_zone", "neighborhood",
                                       "dwelling_year_built", "lat", "lon"]]
    d = s.merge(h, on=RPC)
    new = load_new_houses(refresh)[[RPC, "permit_date"]]
    d = d.merge(new, on=RPC, how="left")
    d = d[d["permit_date"].isna() | (d["sale_date"] > d["permit_date"] + pd.Timedelta(days=730))]
    d["price_per_sqft"] = d["sale_price"] / d["above_grade_sqft"]
    return d.drop(columns="permit_date").reset_index(drop=True)


# =============================================================================
# GEOMETRY
# =============================================================================
def load_parcels(refresh=False):
    """Parcel polygons (EPSG:2283, feet) keyed by RPC."""
    import geopandas as gpd

    path = CACHE / "parcels.parquet"
    if path.exists() and not refresh:
        return gpd.read_parquet(path)
    g = gpd.read_file(PARCELS_FILE, engine="pyogrio", columns=["RPCMSTR"])
    g = g.rename(columns={"RPCMSTR": RPC}).to_crs(CRS_FEET)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].drop_duplicates(RPC)
    CACHE.mkdir(exist_ok=True)
    g.to_parquet(path)
    return g


def _download_layer(url, where, fields, path):
    """Page through an ArcGIS FeatureServer layer and save it as GeoJSON in EPSG:2283."""
    import json, time, urllib.parse, urllib.request
    feats, offset = [], 0
    while True:
        q = urllib.parse.urlencode({"where": where, "outFields": fields, "outSR": "2283", "f": "geojson",
                                    "resultOffset": offset, "resultRecordCount": 2000, "orderByFields": "OBJECTID"})
        for attempt in range(3):
            try:
                page = json.load(urllib.request.urlopen(f"{url}?{q}", timeout=120))
                break
            except Exception:
                time.sleep(3)
        feats += page.get("features", [])
        if len(page.get("features", [])) < 2000:
            break
        offset += 2000
    json.dump({"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": "EPSG:2283"}},
               "features": feats}, open(path, "w"))
    return len(feats)


def download_footprints(path=FOOTPRINTS_FILE):
    """Fetch residential building polygons from the county open-data service (~97k features)."""
    return _download_layer(FOOTPRINTS_URL, "TYPE='Residential'", "OBJECTID,TYPE,Est_Building_Height_ft", path)


def download_streets(path=STREETS_FILE):
    """Fetch street centerlines from the county open-data service (~8k segments)."""
    return _download_layer(STREETS_URL, "1=1", "OBJECTID,STNAME,STCLASS,MAJORROAD", path)


def download_historic():
    """Fetch local historic districts, National Register districts and historic easements."""
    for layer, path in [(2, LOCAL_HISTORIC_FILE), (3, NATIONAL_REGISTER_FILE), (1, HISTORIC_EASEMENT_FILE)]:
        _download_layer(f"{HISTORIC_URL}/{layer}/query", "1=1", "*", path)


def load_historic():
    """(local districts, National Register districts, set of easement RPCs), polygons in EPSG:2283."""
    import geopandas as gpd
    if not (LOCAL_HISTORIC_FILE.exists() and NATIONAL_REGISTER_FILE.exists() and HISTORIC_EASEMENT_FILE.exists()):
        download_historic()
    local = gpd.read_file(LOCAL_HISTORIC_FILE).set_crs(CRS_FEET, allow_override=True)
    national = gpd.read_file(NATIONAL_REGISTER_FILE).set_crs(CRS_FEET, allow_override=True)
    national = national[national["DESIGNATED"].fillna("") != "Withdrawn"]
    easements = gpd.read_file(HISTORIC_EASEMENT_FILE)
    rpcs = set(easements["RPC"].astype(str).str.strip().str.zfill(8))
    return local, national, rpcs


def load_streets(refresh=False):
    """Street centerlines (EPSG:2283, feet)."""
    import geopandas as gpd
    path = CACHE / "streets.parquet"
    if path.exists() and not refresh:
        return gpd.read_parquet(path)
    if not STREETS_FILE.exists():
        download_streets()
    g = gpd.read_file(STREETS_FILE, engine="pyogrio").set_crs(CRS_FEET, allow_override=True)
    g = g[g.geometry.notna() & ~g.geometry.is_empty].explode(index_parts=False).reset_index(drop=True)
    CACHE.mkdir(exist_ok=True)
    g.to_parquet(path)
    return g


def load_footprints(refresh=False):
    """Residential building polygons (EPSG:2283, feet)."""
    import geopandas as gpd
    path = CACHE / "footprints.parquet"
    if path.exists() and not refresh:
        return gpd.read_parquet(path)
    if not FOOTPRINTS_FILE.exists():
        download_footprints()
    g = gpd.read_file(FOOTPRINTS_FILE, engine="pyogrio")
    g = g.set_crs(CRS_FEET, allow_override=True)
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    CACHE.mkdir(exist_ok=True)
    g.to_parquet(path)
    return g


def load_metro_stations():
    import geopandas as gpd
    return gpd.read_file(METRO_FILE).to_crs(CRS_FEET)


def add_metro_distance(df, x="StatePlaneXCrd", y="StatePlaneYCrd"):
    """Distance in miles from each property to the nearest Metrorail station."""
    from scipy.spatial import cKDTree
    st = load_metro_stations()
    tree = cKDTree(np.c_[st.geometry.x, st.geometry.y])
    ok = df[x].notna() & df[y].notna()
    dist = pd.Series(np.nan, index=df.index)
    dist[ok] = tree.query(df.loc[ok, [x, y]].values)[0] / 5280
    return df.assign(metro_miles=dist)


# =============================================================================
# CENSUS
# =============================================================================
STATE_FIPS, COUNTY_FIPS = "51", "013"


def load_tracts(refresh=False):
    """Arlington census tracts with ACS 2020-24 population density and median household income."""
    import reform_core as core

    path = CACHE / "tracts.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    t = core.fetch_tracts(STATE_FIPS, COUNTY_FIPS, core.census_key(CENSUS_KEY_FALLBACK))
    CACHE.mkdir(exist_ok=True)
    t.to_pickle(path)
    return t
