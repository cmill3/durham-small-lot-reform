"""
Durham small-home construction — building permit pipeline
==========================================================
Loads Durham's All_Building_Permits.geojson, keeps new residential
construction, and flags "small-format" homes so the 2015-2019 baseline can be
compared against what was permitted after the Expanding Housing Choices (EHC)
reform took effect on 2019-10-01.

Small-format definitions (all configurable below):
  * small house      new single-family house with <= SMALL_HOUSE_HEATED_SQFT
                     heated sq ft (county HEATED_AREA). Durham's small-lot
                     option (UDO 7.1.2C.3.a) caps houses at 1,200 above-grade
                     heated sq ft, but county records for EHC-tagged small-lot
                     houses run a little higher (median 1,212, 93% <= 1,300),
                     so 1,300 is used to capture the code's housing type.
                     Heated area exists only for built homes matched to a
                     parcel; other permits (not yet built, unmatched, or not
                     the latest building on the parcel) fall back to permit
                     floor area < SMALL_HOUSE_PERMIT_SQFT, the permit cutoff
                     that best reproduces the heated-area rule (98% agreement
                     on completed houses). `size_source` records which applied.
  * small lot        new single-family house on a lot under SMALL_LOT_SQFT
  * ADU              BLD_Type == "Accessory Dwelling"
  * duplex units     BLD_Type == "Duplex" (summed DWELLING_UNITS, some permits
                     are filed one per unit)
  * EHC tagged       PROJECT_TYPE mentions "EHC" (staff tag, inconsistent —
                     mostly 2020-2024, so use it as a cross-check only)

Completions:
  A permit counts as completed when it has a CO_SIGNOFF_DATE (status
  "CO Issued" or "Cond. CO Issued"). Two views are produced:
  * by completion year   homes finished each calendar year (CO year). Final
                         for any year before the extract date.
  * by issue-year cohort share of each year's permits that reached a CO.
                         Recent cohorts are still under construction, so
                         they are flagged as censored.
  Voided permits are excluded throughout: ~94% of voided single-family
  permits have another, non-void permit on the same parcel (re-filings), so
  they are duplicates rather than abandoned homes.

Sale prices (Durham County parcel layer, data/durham/Parcels*.geojson):
  * Permits are matched to parcels spatially (permit point within parcel
    polygon). The permit PIN15 field mixes several formats and often holds the
    pre-subdivision parent parcel, so it is only used as a cross-check (~92%
    agreement; disagreements are re-platted lots where the spatial match wins).
  * The parcel layer holds only the MOST RECENT sale. Price is PKG_SALE_PRICE;
    when that is blank, deed revenue stamps x $500 (NC excise tax rate) are
    used with DEED_DATE. Deeds covering several parcels are dropped because
    their price is for the whole package.
  * A "new-home sale" is a sale on/after the CO date. A "first sale" is one
    within FIRST_SALE_DAYS of the CO — almost always builder to first owner.
    Later sales are resales and reflect the market at that later date.
  * HEATED_AREA (county) is ~80% of the permit's SQFT_FLOOR, which includes
    garages/porches, so sizes and price per sq ft use heated area.

Spillovers onto existing homes (does new small-format housing lower the value
of the existing houses around it?):
  * Treatment: completed small-format homes (small houses, ADUs,
    duplexes) permitted after the reform, grouped into clusters of homes within
    CLUSTER_FT of each other. A cluster's event date is its first CO.
  * Outcome: the latest sale of existing single-family homes (parcels with no
    new-construction permit since 2008).
  * Ring difference-in-differences (stacked by cluster): sales within INNER_FT
    of a cluster vs. sales INNER_FT-OUTER_FT away, before vs. after the event,
    within +/- WINDOW_YEARS. Cluster x ring and cluster x period fixed effects,
    sale-quarter fixed effects, log heated area and log lot size; standard
    errors clustered by parcel (a sale can sit near several clusters).
  * Neighborhood view: hedonic yearly comparison of existing-home prices in
    county valuation neighborhoods (VCS) with many small-format homes vs. the
    rest of the county.

Census context (ACS 5-year, tract level): population, land area -> density,
and median household income. Needs a free Census API key in CENSUS_API_KEY (or a
file named by CENSUS_KEY_FILE) on first run; results are cached. Boundaries come
from TIGERweb.

Affordability by AMI band:
  * AMI = HUD median family income for the Durham-Chapel Hill HUD Metro FMR
    Area (4-person), by fiscal year (HUD_AMI). Sales in year Y use FY Y.
  * Max affordable price for a household earning X% of AMI: housing cost
    (principal, interest, PMI, property tax, insurance) <= 30% of gross income,
    30-year fixed at that year's Freddie Mac PMMS annual average rate, with
    the down payment / PMI / tax / insurance assumptions in AFFORD_*.
  * Each new home's first-sale price is placed in the lowest band whose
    income can afford it: <=60%, 60-80%, 80-100%, 100-120%, >120% of AMI.

Value per acre (VPA): assessed value (TOTAL_PROP_VALUE, 2025 revaluation)
divided by parcel acres, and property tax per acre at the 2025-26 rates, for
new small houses on small lots vs. standard single-family homes.

Usage:
  python -m helpers.durham_small_homes            # writes permit + completion CSVs to ./outputs/
  python -m helpers.durham_small_homes --refresh  # rebuild the cached permit table

In a notebook:
  from helpers import durham_small_homes as dsh
  new = dsh.load_new_residential()
  yearly = dsh.yearly_summary(new)
  completed = dsh.completion_summary(new)
  sales = dsh.load_permit_sales()      # one row per completed home, with parcel + sale
  stack = dsh.ring_stack()             # existing-home sales around small-home clusters
  dsh.ring_did(stack)
  tracts = dsh.load_tracts()           # ACS population density + median income
  afford = dsh.affordability(sales)    # AMI band for each first sale
  vpa = dsh.value_per_acre()           # assessed value / tax per acre by home type
"""
import argparse
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# CONFIG
# =============================================================================
BASE = Path(__file__).resolve().parents[1]   # repo root
DATA = Path(os.environ.get("DURHAM_REFORM_DATA", BASE / "data"))   # raw inputs; see data/README.md
PERMITS_GEOJSON = DATA / "durham" / "All_Building_Permits.geojson"
CACHE = BASE / "cache"
OUTPUTS = BASE / "outputs"
NEW_RES_CACHE = CACHE / "new_residential.pkl"
PERMIT_PARCEL_CACHE = CACHE / "permit_parcels.pkl"
PARCEL_POINTS_CACHE = CACHE / "parcel_points.pkl"
TRACTS_CACHE = CACHE / "tracts.pkl"

REFORM_DATE = pd.Timestamp("2019-10-01", tz="UTC")  # EHC effective date
FIRST_YEAR, LAST_YEAR = 2010, 2025  # 2026 is a partial year in the extract

SMALL_HOUSE_HEATED_SQFT = 1300   # county heated area; see module docstring
SMALL_HOUSE_PERMIT_SQFT = 1500   # permit-area fallback calibrated to the heated rule
SMALL_LABEL = "Small houses (≤1,300 sq ft)"
LARGE_LABEL = "Larger houses"
SMALL_LOT_SQFT = 5000

# Comparison windows (calendar years of ISSUE_DATE, inclusive).
# Q4 2019 is technically post-reform but is kept in the baseline so the window
# matches the 2015-2019 framing; very few EHC permits were issued that quarter.
PERIODS = {
    "Baseline 2015-19": (2015, 2019),
    "Ramp-up 2020-21": (2020, 2021),
    "Post-reform 2022-25": (2022, 2025),
}

RESIDENTIAL_TYPES = [
    "Single Family House",
    "Townhouse",
    "Duplex",
    "Accessory Dwelling",
    "3-4 Residential Units",
    "Modular Unit",
]
EXCLUDED_STATUS = ["Void", "Disapproved"]

# A cohort is "censored" when fewer than this many days have passed between
# the end of its issue year and the extract date (95% of new single-family
# houses reach a CO within ~14 months; ADUs/duplexes take longer).
COMPLETION_HORIZON_DAYS = 730

# Sales
FIRST_SALE_DAYS = 365         # sale within a year of CO = first (builder) sale
SALE_BEFORE_CO_GRACE_DAYS = 30
MIN_SALE_PRICE = 50_000       # below this is a nominal / non-market transfer
PRICE_PER_SQFT_RANGE = (50, 1500)
STAMP_DOLLARS = 500           # NC excise tax: $1 per $500 of consideration
SALE_GROUPS = [SMALL_LABEL, LARGE_LABEL, "Townhouses", "Duplexes"]
PARCEL_FIELDS = [
    "PIN", "PIN_EXT", "LOCATION_ADDR", "LAND_CLASS", "ZONING", "NEIGHBORHOOD",
    "HEATED_AREA", "CALCULATED_ACRES", "TOTAL_LAND_VALUE_ASSESSED",
    "TOTAL_BLDG_VALUE_ASSESSED", "TOTAL_PROP_VALUE", "PKG_SALE_PRICE",
    "PKG_SALE_DATE", "REVENUE_STAMPS", "DEED_DATE", "DEED_BOOK", "DEED_PAGE",
    "PROPERTY_OWNER",
]

# Spillovers
CRS_FEET = 2264               # NC State Plane, US feet
CLUSTER_FT = 500              # small-format homes this close form one cluster
INNER_FT, OUTER_FT = 500, 1500
WINDOW_YEARS = 3
EXISTING_HOME_CLASS = "RES/ 1-FAMILY"
HIGH_EXPOSURE_MIN_HOMES = 10  # VCS neighborhoods with >= this many post-reform small-format homes

# Census
ACS_YEAR = 2024               # ACS 5-year end year (2020-2024)
STATE_FIPS, COUNTY_FIPS = "37", "063"
TIGERWEB_TRACTS = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
                   "tigerWMS_ACS2024/MapServer/8/query")
SQFT_PER_SQMI = 27_878_400
SQM_PER_SQMI = 2_589_988.11

# Affordability. HUD median family income, Durham-Chapel Hill HUD Metro FMR Area,
# from HUD's Income Limits Documentation System summaries (huduser.gov, FY2015-FY2025).
HUD_AMI = {2015: 67_400, 2016: 74_900, 2017: 73_300, 2018: 80_600, 2019: 84_800,
           2020: 90_900, 2021: 86_400, 2022: 95_500, 2023: 116_200, 2024: 105_900,
           2025: 126_200}
# Freddie Mac PMMS 30-year fixed, calendar-year averages (%).
MORTGAGE_RATE = {2014: 4.17, 2015: 3.85, 2016: 3.65, 2017: 3.99, 2018: 4.54, 2019: 3.94,
                 2020: 3.11, 2021: 2.96, 2022: 5.34, 2023: 6.81, 2024: 6.72, 2025: 6.60}
AFFORD_SHARE_OF_INCOME = 0.30
AFFORD_DOWN_PAYMENT = 0.10
AFFORD_PMI = 0.005            # annual, on the loan, when down payment < 20%
AFFORD_TAX_RATE = 0.0099      # annual, of price (2025-26 city + county, $0.9913 per $100)
AFFORD_INSURANCE = 0.004      # annual, of price
AMI_BANDS = [0.6, 0.8, 1.0, 1.2]
AMI_BAND_LABELS = ["≤60% AMI", "60–80% AMI", "80–100% AMI", "100–120% AMI", ">120% AMI"]

# Value per acre. 2025-26 rates per $100 of assessed value.
COUNTY_TAX_RATE = 0.5542      # NC Dept. of Revenue county rate table
CITY_TAX_RATE = 0.4371        # City of Durham FY2025-26 adopted budget


# =============================================================================
# LOAD
# =============================================================================
def _read_geojson(path=PERMITS_GEOJSON):
    """Flatten the permit FeatureCollection into a DataFrame with lon/lat."""
    with open(path) as f:
        features = json.load(f)["features"]
    rows = []
    for feat in features:
        props = feat["properties"]
        geom = feat.get("geometry") or {}
        coords = geom.get("coordinates") if geom.get("type") == "Point" else None
        props["lon"], props["lat"] = coords if coords else (np.nan, np.nan)
        rows.append(props)
    return pd.DataFrame(rows)


def load_permits():
    """All permits, with parsed dates. Not cached — use load_new_residential."""
    df = _read_geojson()
    for col in ["ISSUE_DATE", "CO_SIGNOFF_DATE"]:
        df[col] = pd.to_datetime(df[col], errors="coerce", utc=True)
    return df


def load_new_residential(refresh=False):
    """New residential construction permits that were issued (not void),
    with completion fields and the small-house flag."""
    new = add_completion_fields(_load_new_residential_base(refresh))
    return add_size_fields(new, refresh=refresh)


def _load_new_residential_base(refresh=False):
    """Permit-only table (no parcel data), cached."""
    if NEW_RES_CACHE.exists() and not refresh:
        return pd.read_pickle(NEW_RES_CACHE)

    df = load_permits()
    new = df[
        (df["BLDB_ACTIVITY_1"] == "New")
        & df["BLD_Type"].isin(RESIDENTIAL_TYPES)
        & ~df["PmtStatus"].isin(EXCLUDED_STATUS)
        & df["ISSUE_DATE"].notna()
    ].copy()

    new["year"] = new["ISSUE_DATE"].dt.year
    new["post_reform"] = new["ISSUE_DATE"] >= REFORM_DATE
    new["units"] = new["DWELLING_UNITS"].fillna(1).clip(lower=1)
    new["period"] = assign_period(new["year"])

    is_sf = new["BLD_Type"] == "Single Family House"
    new["small_lot"] = is_sf & (new["SQFT_LAND"] < SMALL_LOT_SQFT)
    new["ehc_tag"] = new["PROJECT_TYPE"].str.contains("EHC", case=False, na=False)

    keep = [
        "PermitNum", "PIN15", "ISSUE_DATE", "CO_SIGNOFF_DATE", "year", "period",
        "post_reform", "BLD_Type", "PmtStatus", "PROJECT_TYPE", "DESCRIPTION",
        "SQFT_FLOOR", "SQFT_LAND", "DWELLING_UNITS", "units", "BLD_Cost",
        "small_lot", "ehc_tag", "lon", "lat",
    ]
    new = new[keep].reset_index(drop=True)

    CACHE.mkdir(exist_ok=True)
    new.to_pickle(NEW_RES_CACHE)
    return new


def add_size_fields(new, refresh=False):
    """Attach county heated area and the small-house flag (see module docstring)."""
    new = new.drop(columns=["small_house", "heated_sqft", "size_source"], errors="ignore")
    try:
        parcels = load_permit_parcels(refresh=refresh)[["PermitNum", "PIN", "HEATED_AREA"]]
    except FileNotFoundError:
        parcels = pd.DataFrame(columns=["PermitNum", "PIN", "HEATED_AREA"])
    d = new.merge(parcels.rename(columns={"PIN": "_pin"}), on="PermitNum", how="left")
    # The parcel's heated area describes its latest building, so it is trusted only
    # for the latest completed permit of that building type on the parcel.
    done = d[d["completed"] & d["_pin"].notna()].sort_values("CO_SIGNOFF_DATE")
    latest = ~done.duplicated(["_pin", "BLD_Type"], keep="last")
    reliable = pd.Series(False, index=d.index)
    reliable[done.index[latest]] = True
    reliable &= d["HEATED_AREA"].gt(0)

    d["heated_sqft"] = d["HEATED_AREA"].where(reliable)
    is_sf = d["BLD_Type"] == "Single Family House"
    by_heated = d["heated_sqft"] <= SMALL_HOUSE_HEATED_SQFT
    by_permit = d["SQFT_FLOOR"] < SMALL_HOUSE_PERMIT_SQFT
    d["small_house"] = is_sf & np.where(reliable, by_heated, by_permit)
    d["size_source"] = np.where(reliable, "county heated area", "permit floor area")
    d = d.drop(columns=["_pin", "HEATED_AREA"])
    # home_group depends on small_house
    d["home_group"] = _home_group(d)
    return d


def find_parcels_file():
    files = sorted((DATA / "durham").glob("Parcels*.geojson"))
    if not files:
        raise FileNotFoundError(f"No Parcels*.geojson in {DATA / 'durham'} — see data/README.md")
    return files[-1]


def _parse_esri_dates(col):
    """The GeoJSON export writes dates as RFC-1123 strings ('Tue, 05 Jun 2018 00:01:00 GMT')."""
    return pd.to_datetime(col, format="%a, %d %b %Y %H:%M:%S GMT", utc=True, errors="coerce")


def load_permit_parcels(refresh=False):
    """Spatially join every new residential permit to the parcel it sits in.

    Slow (reads ~460 MB of polygons), so the result is cached. Returns one row
    per permit (PermitNum) with the parcel attributes in PARCEL_FIELDS plus
    `deed_parcels` (how many parcels share the parcel's latest deed).
    """
    if PERMIT_PARCEL_CACHE.exists() and not refresh:
        return pd.read_pickle(PERMIT_PARCEL_CACHE)
    import geopandas as gpd

    parcels = gpd.read_file(find_parcels_file(), engine="pyogrio", columns=PARCEL_FIELDS)
    parcels = parcels[parcels.geometry.notna()]
    for col in ["PKG_SALE_DATE", "DEED_DATE"]:
        parcels[col] = _parse_esri_dates(parcels[col])
    deed = parcels["DEED_BOOK"].fillna("") + "/" + parcels["DEED_PAGE"].fillna("")
    parcels["deed_parcels"] = deed.map(deed.value_counts()).where(deed != "/", 1)

    new = _load_new_residential_base()       # permits only; refreshed by load_new_residential
    pts = new[new["lon"].notna()][["PermitNum", "lon", "lat"]]
    pts = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts["lon"], pts["lat"]), crs=4326)
    joined = gpd.sjoin(pts, parcels.to_crs(4326), how="left", predicate="within")
    # A point on a shared edge can hit two parcels; prefer the base (non-condo) record.
    joined = joined.sort_values("PIN_EXT").drop_duplicates("PermitNum")
    out = pd.DataFrame(joined.drop(columns=["geometry", "index_right", "lon", "lat"]))

    CACHE.mkdir(exist_ok=True)
    out.to_pickle(PERMIT_PARCEL_CACHE)
    return out


def load_permit_sales(refresh=False):
    """Completed new homes joined to their parcel's most recent sale.

    One row per parcel: when several completed permits sit on one parcel
    (teardown/rebuild, duplex filed per unit) the latest-completed one is kept,
    since the parcel's sale and heated area describe the latest building.
    """
    new = load_new_residential(refresh=refresh)
    parcels = load_permit_parcels(refresh=refresh)
    d = new.merge(parcels, on="PermitNum", how="left")
    d = d[d["completed"] & d["PIN"].notna()]
    d["sale_group"] = np.select(
        [d["small_house"], d["BLD_Type"].eq("Single Family House"),
         d["BLD_Type"].eq("Townhouse"), d["BLD_Type"].eq("Duplex")],
        SALE_GROUPS, default="Other",
    )
    d = d[d["sale_group"] != "Other"]   # ADUs share a parcel (and sale) with the main house
    d = d.sort_values("CO_SIGNOFF_DATE").drop_duplicates("PIN", keep="last")

    d = add_sale_columns(d)
    d["days_co_to_sale"] = (d["sale_date"] - d["CO_SIGNOFF_DATE"]).dt.days
    d["valid_sale"] = d["market_sale"] & d["days_co_to_sale"].ge(-SALE_BEFORE_CO_GRACE_DAYS)
    d["first_sale"] = d["valid_sale"] & d["days_co_to_sale"].le(FIRST_SALE_DAYS)
    d["assessed_per_sqft"] = d["TOTAL_PROP_VALUE"] / d["HEATED_AREA"]
    return d.reset_index(drop=True)


def add_sale_columns(d):
    """Latest sale price/date (recorded price, else deed stamps) and a market-sale flag."""
    d = d.copy()
    has_pkg = d["PKG_SALE_PRICE"].gt(0)
    d["sale_price"] = d["PKG_SALE_PRICE"].where(has_pkg, d["REVENUE_STAMPS"] * STAMP_DOLLARS)
    d["sale_date"] = d["PKG_SALE_DATE"].where(has_pkg, d["DEED_DATE"])
    d["sale_source"] = np.where(has_pkg, "sale record", np.where(d["sale_price"] > 0, "deed stamps", None))
    d["sale_year"] = d["sale_date"].dt.year.astype("Int64")
    d["price_per_sqft"] = d["sale_price"] / d["HEATED_AREA"]
    lo, hi = PRICE_PER_SQFT_RANGE
    d["market_sale"] = (
        d["sale_price"].ge(MIN_SALE_PRICE)
        & d["deed_parcels"].eq(1)
        & d["price_per_sqft"].between(lo, hi)
    )
    return d


def sales_coverage(sales):
    """How many completed homes end up with a usable price, by group."""
    g = sales.groupby("sale_group")
    out = pd.DataFrame({
        "completed_homes": g.size(),
        "any_recorded_sale": g["sale_price"].apply(lambda x: x.gt(0).sum()),
        "valid_sale_after_co": g["valid_sale"].sum(),
        "first_sale": g["first_sale"].sum(),
    }).reindex(SALE_GROUPS)
    out["pct_first_sale"] = 100 * out["first_sale"] / out["completed_homes"]
    return out


def sale_price_summary(sales, by="sale_year", first_only=True):
    """Median price, price/sq ft and heated area by group and `by` column."""
    d = sales[sales["first_sale"] if first_only else sales["valid_sale"]]
    g = d.groupby([by, "sale_group"])
    out = pd.DataFrame({
        "sales": g.size(),
        "median_price": g["sale_price"].median(),
        "median_price_per_sqft": g["price_per_sqft"].median(),
        "median_heated_sqft": g["HEATED_AREA"].median(),
    })
    out.loc[out.index.get_level_values("sale_group") == "Duplexes", "median_price_per_unit"] = (
        g["sale_price"].median() / 2
    )
    return out


def price_trends(first=2014, last=LAST_YEAR, refresh=False):
    """Yearly sale-price distribution for new and existing single-family houses.

    New houses: first sales (within FIRST_SALE_DAYS of CO). Existing houses:
    latest market sale of parcels with no new-construction permit since 2008.
    `rel_*` columns express new-house prices as a multiple of that year's
    median existing-home price, which removes market-wide inflation.
    """
    sales = load_permit_sales(refresh=refresh)
    ex = existing_home_sales(refresh=refresh)
    ex = ex[ex["sale_year"].between(first, last)]
    new = sales[sales["first_sale"] & sales["BLD_Type"].eq("Single Family House")
                & sales["sale_year"].between(first, last)].copy()
    ex_med = ex.groupby("sale_year")["sale_price"].median()
    new["rel_to_existing"] = new["sale_price"] / new["sale_year"].map(ex_med)

    g, gx = new.groupby("sale_year"), ex.groupby("sale_year")
    big_x = ex[ex["HEATED_AREA"] > SMALL_HOUSE_HEATED_SQFT].groupby("sale_year")["sale_price"]
    small_x = ex[ex["HEATED_AREA"] <= SMALL_HOUSE_HEATED_SQFT].groupby("sale_year")["sale_price"]
    out = pd.DataFrame({
        "new_sf_sales": g.size(),
        "new_sf_p10": g["sale_price"].quantile(0.10),
        "new_sf_p25": g["sale_price"].quantile(0.25),
        "new_sf_median": g["sale_price"].median(),
        "new_small_median": new[new["small_house"]].groupby("sale_year")["sale_price"].median(),
        "new_large_median": new[~new["small_house"]].groupby("sale_year")["sale_price"].median(),
        "existing_sales": gx.size(),
        "existing_median": ex_med,
        "existing_large_median": big_x.median(),
        "existing_small_median": small_x.median(),
        "rel_new_median": g["rel_to_existing"].median(),
        "new_below_existing_median": g["rel_to_existing"].apply(lambda r: (r < 1).sum()),
        "small_below_existing_median": new[new["small_house"]].groupby("sale_year")["rel_to_existing"].apply(lambda r: (r < 1).sum()),
    })
    out["pct_new_below_existing_median"] = 100 * out["new_below_existing_median"] / out["new_sf_sales"]
    out = out.fillna({"small_below_existing_median": 0})
    out.index.name = "sale_year"
    return out, new, ex


# =============================================================================
# SPILLOVERS ONTO EXISTING HOMES
# =============================================================================
def load_parcel_points(refresh=False):
    """Every parcel as a point (x/y in feet) with its latest sale. Cached."""
    if PARCEL_POINTS_CACHE.exists() and not refresh:
        p = pd.read_pickle(PARCEL_POINTS_CACHE)
        if "CITY" in p.columns:            # older caches lack CITY; rebuild them
            return p
    import geopandas as gpd

    g = gpd.read_file(find_parcels_file(), engine="pyogrio", columns=PARCEL_FIELDS + ["VCS", "CITY"])
    g = g[g.geometry.notna()].to_crs(CRS_FEET)
    pts = g.geometry.representative_point()
    p = pd.DataFrame(g.drop(columns="geometry"))
    p["x"], p["y"] = pts.x.values, pts.y.values
    for col in ["PKG_SALE_DATE", "DEED_DATE"]:
        p[col] = _parse_esri_dates(p[col])
    deed = p["DEED_BOOK"].fillna("") + "/" + p["DEED_PAGE"].fillna("")
    p["deed_parcels"] = deed.map(deed.value_counts()).where(deed != "/", 1)
    p = add_sale_columns(p)

    CACHE.mkdir(exist_ok=True)
    p.to_pickle(PARCEL_POINTS_CACHE)
    return p


def existing_home_sales(first_year=2014, refresh=False):
    """Market sales of existing single-family houses (no new-construction permit since 2008)."""
    p = load_parcel_points(refresh=refresh)
    new_build_pins = set(load_permit_parcels(refresh=refresh)["PIN"].dropna())
    ex = p[
        p["LAND_CLASS"].eq(EXISTING_HOME_CLASS)
        & ~p["PIN"].isin(new_build_pins)
        & p["market_sale"]
        & p["HEATED_AREA"].gt(0)
        & p["sale_date"].dt.year.ge(first_year)
    ].copy()
    ex["log_price"] = np.log(ex["sale_price"])
    ex["log_heated"] = np.log(ex["HEATED_AREA"])
    ex["log_acres"] = np.log(ex["CALCULATED_ACRES"].clip(lower=0.01))
    ex["sale_qtr"] = ex["sale_date"].dt.year.astype(str) + "Q" + ex["sale_date"].dt.quarter.astype(str)
    return ex.reset_index(drop=True)


def small_home_clusters(radius_ft=CLUSTER_FT, refresh=False):
    """Post-reform completed small-format homes, grouped into spatial clusters.

    Returns (homes, clusters): homes has x/y and a `cluster` id; clusters has
    the first CO date, home count and mix for each cluster.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    new = load_new_residential(refresh=refresh).merge(
        load_permit_parcels(refresh=refresh)[["PermitNum", "PIN"]], on="PermitNum")
    homes = new[
        new["completed"]
        & new["ISSUE_DATE"].ge(REFORM_DATE)
        & (new["small_house"] | new["BLD_Type"].isin(["Accessory Dwelling", "Duplex"]))
    ]
    pts = load_parcel_points(refresh=refresh)[["PIN", "x", "y", "VCS"]].drop_duplicates("PIN")
    homes = homes.merge(pts, on="PIN").reset_index(drop=True)

    pairs = cKDTree(homes[["x", "y"]].values).query_pairs(radius_ft, output_type="ndarray")
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(homes),) * 2)
    homes["cluster"] = connected_components(adj, directed=False)[1]

    clusters = homes.groupby("cluster").agg(
        event_date=("CO_SIGNOFF_DATE", "min"), homes=("PIN", "size"),
        small_houses=("small_house", "sum"),
        adus=("BLD_Type", lambda b: b.eq("Accessory Dwelling").sum()),
        duplexes=("BLD_Type", lambda b: b.eq("Duplex").sum()),
        x=("x", "mean"), y=("y", "mean"),
    )
    return homes, clusters


def ring_stack(inner_ft=INNER_FT, outer_ft=OUTER_FT, window_years=WINDOW_YEARS,
               event_types=None, refresh=False):
    """Stacked panel: one row per (cluster, existing-home sale within outer_ft and the window).

    event_types: optional subset of {"small_house", "adu", "duplex"} — keep only
    clusters containing those kinds of homes.
    """
    from scipy.spatial import cKDTree

    ex = existing_home_sales(refresh=refresh)
    homes, clusters = small_home_clusters(refresh=refresh)
    if event_types:
        keep = pd.Series(False, index=clusters.index)
        for kind, col in [("small_house", "small_houses"), ("adu", "adus"), ("duplex", "duplexes")]:
            if kind in event_types:
                keep |= clusters[col] > 0
        clusters = clusters[keep]
        homes = homes[homes["cluster"].isin(clusters.index)]

    tree = cKDTree(ex[["x", "y"]].values)
    rows = []
    for cid, grp in homes.groupby("cluster"):
        near = sorted(set().union(*tree.query_ball_point(grp[["x", "y"]].values, outer_ft)))
        if not near:
            continue
        dist, _ = cKDTree(grp[["x", "y"]].values).query(ex[["x", "y"]].values[near])
        rows.append(pd.DataFrame({"cluster": cid, "row": near, "dist_ft": dist}))
    st = pd.concat(rows, ignore_index=True)
    st = st.join(ex, on="row").drop(columns="row")
    st = st.join(clusters["event_date"], on="cluster")
    st["years_from_event"] = (st["sale_date"] - st["event_date"]).dt.days / 365.25
    st = st[st["years_from_event"].between(-window_years, window_years)].copy()
    st["inner"] = (st["dist_ft"] <= inner_ft).astype(int)
    st["post"] = (st["years_from_event"] >= 0).astype(int)
    st["event_year"] = np.floor(st["years_from_event"]).clip(-window_years, window_years - 1).astype(int)
    st["cl"] = st["cluster"].astype(str)
    return st.reset_index(drop=True)


def _pct(b):
    return 100 * (np.exp(b) - 1)


def ring_did(st, controls=True):
    """Inner-ring x post effect on log price. Returns % effect, 95% CI, p and counts."""
    import statsmodels.formula.api as smf

    rhs = "inner:post + C(cl):inner + C(cl):post + C(cl) + C(sale_qtr)"
    if controls:
        rhs += " + log_heated + log_acres"
    m = smf.ols(f"log_price ~ {rhs}", st).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(st["PIN"])[0]})
    b, se = m.params["inner:post"], m.bse["inner:post"]
    return {
        "effect_pct": _pct(b), "ci_low_pct": _pct(b - 1.96 * se), "ci_high_pct": _pct(b + 1.96 * se),
        "p_value": m.pvalues["inner:post"], "obs": len(st), "sales": st["PIN"].nunique(),
        "inner_sales": st.loc[st["inner"] == 1, "PIN"].nunique(), "clusters": st["cluster"].nunique(),
    }


def ring_event_study(st, ref_year=-1):
    """Inner-vs-outer price gap by year relative to the event (ref_year = 0 by construction)."""
    import statsmodels.formula.api as smf

    st = st.copy()
    years = sorted(y for y in st["event_year"].unique() if y != ref_year)
    names = {y: f"inner_y{y + 10}" for y in years}       # keep names formula-safe
    for y, name in names.items():
        st[name] = ((st["event_year"] == y) & (st["inner"] == 1)).astype(int)
    rhs = " + ".join(names.values()) + " + C(cl):inner + C(cl):C(event_year) + C(sale_qtr) + log_heated + log_acres"
    m = smf.ols(f"log_price ~ {rhs}", st).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(st["PIN"])[0]})
    out = pd.DataFrame({
        "event_year": years,
        "effect_pct": [_pct(m.params[names[y]]) for y in years],
        "ci_low_pct": [_pct(m.params[names[y]] - 1.96 * m.bse[names[y]]) for y in years],
        "ci_high_pct": [_pct(m.params[names[y]] + 1.96 * m.bse[names[y]]) for y in years],
        "inner_sales": [((st["event_year"] == y) & (st["inner"] == 1)).sum() for y in years],
    })
    ref = pd.DataFrame({"event_year": [ref_year], "effect_pct": [0.0], "ci_low_pct": [0.0],
                        "ci_high_pct": [0.0],
                        "inner_sales": [((st["event_year"] == ref_year) & (st["inner"] == 1)).sum()]})
    return pd.concat([out, ref]).sort_values("event_year").reset_index(drop=True)


def ring_robustness(refresh=False):
    """The ring estimate under alternative samples and definitions."""
    base = ring_stack(refresh=refresh)
    specs = {
        "Main: all existing houses, 0-500 vs 500-1,500 ft": base,
        "Existing houses over 1,300 heated sq ft only": base[base["HEATED_AREA"] > SMALL_HOUSE_HEATED_SQFT],
        "Existing houses 1,300 heated sq ft or less only": base[base["HEATED_AREA"] <= SMALL_HOUSE_HEATED_SQFT],
        "Tighter inner ring: 0-300 vs 500-1,500 ft":
            ring_stack(inner_ft=300).query("dist_ft <= 300 or dist_ft > @INNER_FT"),
        "Wider rings: 0-750 vs 750-2,000 ft": ring_stack(inner_ft=750, outer_ft=2000),
        "Clusters containing small houses": ring_stack(event_types={"small_house"}),
        "Clusters containing ADUs or duplexes": ring_stack(event_types={"adu", "duplex"}),
    }
    rows = {name: ring_did(st) for name, st in specs.items()}
    rows["Main, no house-size or lot controls"] = ring_did(base, controls=False)
    return pd.DataFrame(rows).T


def neighborhood_exposure(min_homes=HIGH_EXPOSURE_MIN_HOMES, refresh=False):
    """Post-reform small-format homes per VCS neighborhood, and the high-exposure set."""
    homes, _ = small_home_clusters(refresh=refresh)
    counts = homes["VCS"].value_counts()
    return counts, set(counts[counts >= min_homes].index)


def neighborhood_event_study(min_homes=HIGH_EXPOSURE_MIN_HOMES, years=(2015, LAST_YEAR),
                             ref_year=2019, refresh=False):
    """Existing-home price gap, high-exposure VCS neighborhoods vs. the rest, by sale year.

    Hedonic: neighborhood and sale-quarter fixed effects, log heated area and
    log lot size; standard errors clustered by neighborhood.
    """
    import statsmodels.formula.api as smf

    _, high = neighborhood_exposure(min_homes, refresh=refresh)
    ex = existing_home_sales(refresh=refresh)
    ex = ex[ex["sale_year"].between(*years)].copy()
    ex["high"] = ex["VCS"].isin(high).astype(int)
    yrs = [y for y in range(years[0], years[1] + 1) if y != ref_year]
    for y in yrs:
        ex[f"high_{y}"] = ((ex["sale_year"] == y) & (ex["high"] == 1)).astype(int)
    rhs = " + ".join(f"high_{y}" for y in yrs) + " + C(VCS) + C(sale_qtr) + log_heated + log_acres"
    m = smf.ols(f"log_price ~ {rhs}", ex).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(ex["VCS"])[0]})
    out = pd.DataFrame({
        "sale_year": yrs,
        "gap_pct": [_pct(m.params[f"high_{y}"]) for y in yrs],
        "ci_low_pct": [_pct(m.params[f"high_{y}"] - 1.96 * m.bse[f"high_{y}"]) for y in yrs],
        "ci_high_pct": [_pct(m.params[f"high_{y}"] + 1.96 * m.bse[f"high_{y}"]) for y in yrs],
    })
    out = pd.concat([out, pd.DataFrame({"sale_year": [ref_year], "gap_pct": [0.0],
                                        "ci_low_pct": [0.0], "ci_high_pct": [0.0]})])
    counts = ex.groupby(["sale_year", "high"]).size().unstack()
    out = out.set_index("sale_year").sort_index()
    out["sales_high"], out["sales_other"] = counts[1], counts[0]
    return out, ex


# =============================================================================
# CENSUS CONTEXT: POPULATION DENSITY AND MEDIAN INCOME
# =============================================================================
def _census_key():
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        fallback = Path(os.environ.get("CENSUS_KEY_FILE", "/nonexistent"))
        m = fallback.exists() and re.search(r'CENSUS_API_KEY",\s*"([^"]+)"', fallback.read_text())
        key = m.group(1) if m else None
    if not key:
        raise RuntimeError("Set CENSUS_API_KEY to fetch ACS data")
    return key


def load_tracts(refresh=False):
    """Durham County census tracts with ACS population, density and median household income."""
    if TRACTS_CACHE.exists() and not refresh:
        return pd.read_pickle(TRACTS_CACHE)
    import urllib.parse
    import urllib.request
    import geopandas as gpd

    q = urllib.parse.urlencode({
        "get": "B01003_001E,B19013_001E", "for": "tract:*",
        "in": f"state:{STATE_FIPS} county:{COUNTY_FIPS}", "key": _census_key()})
    rows = json.load(urllib.request.urlopen(
        f"https://api.census.gov/data/{ACS_YEAR}/acs/acs5?{q}", timeout=60))
    acs = pd.DataFrame(rows[1:], columns=rows[0])
    acs["GEOID"] = acs["state"] + acs["county"] + acs["tract"]
    acs["population"] = pd.to_numeric(acs["B01003_001E"])
    acs["median_hh_income"] = pd.to_numeric(acs["B19013_001E"]).where(lambda v: v > 0)

    q = urllib.parse.urlencode({
        "where": f"STATE='{STATE_FIPS}' AND COUNTY='{COUNTY_FIPS}'",
        "outFields": "GEOID,AREALAND,NAME", "outSR": "4326", "f": "geojson"})
    geo = json.load(urllib.request.urlopen(f"{TIGERWEB_TRACTS}?{q}", timeout=120))
    tracts = gpd.GeoDataFrame.from_features(geo["features"], crs=4326)
    tracts = tracts.merge(acs[["GEOID", "population", "median_hh_income"]], on="GEOID", how="left")
    tracts["land_sqmi"] = tracts["AREALAND"] / SQM_PER_SQMI
    tracts["density_per_sqmi"] = tracts["population"] / tracts["land_sqmi"]

    CACHE.mkdir(exist_ok=True)
    tracts.to_pickle(TRACTS_CACHE)
    return tracts


def attach_tract(df, lon="lon", lat="lat", refresh=False):
    """Add GEOID, density and median household income of the tract each point falls in."""
    import geopandas as gpd

    tracts = load_tracts(refresh=refresh)
    pts = gpd.GeoDataFrame(df[[lon, lat]], geometry=gpd.points_from_xy(df[lon], df[lat]), crs=4326)
    j = gpd.sjoin(pts, tracts[["GEOID", "density_per_sqmi", "median_hh_income", "geometry"]],
                  how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return df.join(j[["GEOID", "density_per_sqmi", "median_hh_income"]])


# =============================================================================
# TRANSIT (GoTriangle regional network) AND JOBS (LEHD LODES)
# =============================================================================
REPO_DATA = DATA
GTFS_FILE = REPO_DATA / "GTFS_GoTriangle.zip"          # GoTriangle regional routes, Aug 2026 service
GTFS_GODURHAM = REPO_DATA / "GTFS_GoDurham.zip"        # GoDurham local routes, Nov 2026 - Jan 2027 service
LODES_FILE = REPO_DATA / "LODES_nc_wac_S000_JT00_2024.csv.gz"   # jobs by workplace block, 2024
TRANSIT_SERVICE_DATE = "20261118"   # a Wednesday inside both feeds' service windows
FREQ_WINDOW = (7, 19)               # weekday hours used for headways
FREQUENT_HEADWAY_MIN = 15
TRANSIT_RADII_MI = (0.25, 0.5)


def _gtfs(name, path=GTFS_FILE, **kw):
    import zipfile
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(z.open(name), dtype=str, **kw)


def load_transit(date=TRANSIT_SERVICE_DATE, path=GTFS_FILE, agency="GoTriangle"):
    """(routes, stops) GeoDataFrames in EPSG:4326 for one GTFS feed. Routes carry the agency's official
    route_color, trips/hr and average headway on `date`."""
    _g = lambda name, **kw: _gtfs(name, path=path, **kw)
    import geopandas as gpd
    from shapely.geometry import LineString

    dow = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][pd.Timestamp(date).dayofweek]
    cal = _g("calendar.txt")
    active = set(cal[(cal[dow] == "1") & (cal.start_date <= date) & (cal.end_date >= date)].service_id)
    cd = _g("calendar_dates.txt")
    cd = cd[cd.date == date]
    active = (active | set(cd[cd.exception_type == "1"].service_id)) - set(cd[cd.exception_type == "2"].service_id)
    trips = _g("trips.txt")
    trips = trips[trips.service_id.isin(active)]
    if "direction_id" not in trips:
        trips["direction_id"] = "0"
    trips["direction_id"] = trips.direction_id.fillna("0")
    st = _g("stop_times.txt", usecols=["trip_id", "stop_id", "stop_sequence", "departure_time"])
    st = st[st.trip_id.isin(trips.trip_id)]
    first = st.assign(seq=st.stop_sequence.astype(int)).sort_values("seq").drop_duplicates("trip_id")
    hour = pd.to_numeric(first.departure_time.str.split(":").str[0])
    in_win = set(first[(hour >= FREQ_WINDOW[0]) & (hour < FREQ_WINDOW[1])].trip_id)
    hours = FREQ_WINDOW[1] - FREQ_WINDOW[0]
    t = trips.assign(in_window=trips.trip_id.isin(in_win))
    # trips per hour in the busier direction
    per_dir = t[t.in_window].groupby(["route_id", t.get("direction_id", pd.Series("0", index=t.index))]).size()
    tph = (per_dir.groupby(level=0).max() / hours).rename("trips_per_hour")

    routes = _g("routes.txt")
    shapes = _g("shapes.txt")
    shapes["seq"] = shapes.shape_pt_sequence.astype(int)
    lines = {sid: LineString(g.sort_values("seq")[["shape_pt_lon", "shape_pt_lat"]].astype(float).values)
             for sid, g in shapes.groupby("shape_id")}
    # one shape per route and direction: the one used by the most trips
    main = t.groupby(["route_id", "shape_id"]).size().reset_index(name="n").sort_values("n", ascending=False)
    main = main.drop_duplicates("route_id", keep="first") if "direction_id" not in t else \
        t.groupby(["route_id", "direction_id", "shape_id"]).size().reset_index(name="n") \
         .sort_values("n", ascending=False).drop_duplicates(["route_id", "direction_id"])
    main["geometry"] = main.shape_id.map(lines)
    cols = ["route_id", "route_short_name", "route_long_name"] + (["route_color"] if "route_color" in routes else [])
    r = gpd.GeoDataFrame(main.merge(routes[cols], on="route_id"), geometry="geometry", crs=4326)
    r["route_color"] = "#" + r.get("route_color", pd.Series("8a8984", index=r.index)).fillna("8a8984").str.lstrip("#")
    r["agency"] = agency
    r["trips_per_hour"] = r.route_id.map(tph).fillna(0)
    r["headway_min"] = 60 / r.trips_per_hour.replace(0, np.nan)
    r["frequent"] = r.headway_min.round() <= FREQUENT_HEADWAY_MIN

    stops = _g("stops.txt")
    served = set(st.stop_id)
    stops = stops[stops.stop_id.isin(served)]
    s = gpd.GeoDataFrame(stops, geometry=gpd.points_from_xy(stops.stop_lon.astype(float), stops.stop_lat.astype(float)),
                         crs=4326)
    route_of_stop = st.merge(trips[["trip_id", "route_id"]], on="trip_id").groupby("stop_id").route_id.agg(set)
    s["routes"] = s.stop_id.map(route_of_stop)
    s["agency"] = agency
    s["frequent"] = s.routes.map(lambda rs: bool(rs) and any(x in set(r[r.frequent].route_id) for x in rs))
    return r, s


def load_all_transit(date=TRANSIT_SERVICE_DATE):
    """GoDurham local + GoTriangle regional routes and stops combined."""
    parts = [load_transit(date, GTFS_GODURHAM, "GoDurham"), load_transit(date, GTFS_FILE, "GoTriangle")]
    return (pd.concat([p[0] for p in parts], ignore_index=True).pipe(lambda d: d.set_crs(4326, allow_override=True)),
            pd.concat([p[1] for p in parts], ignore_index=True).pipe(lambda d: d.set_crs(4326, allow_override=True)))


def transit_distance(df, stops, lon="lon", lat="lat"):
    """Straight-line miles from each point to the nearest stop (all) and nearest frequent-route stop."""
    from scipy.spatial import cKDTree
    import geopandas as gpd
    pts = gpd.GeoSeries(gpd.points_from_xy(df[lon], df[lat]), crs=4326).to_crs(CRS_FEET)
    sp = stops.to_crs(CRS_FEET)
    xy = np.c_[pts.x, pts.y]
    out = pd.DataFrame(index=df.index)
    out["stop_mi"] = cKDTree(np.c_[sp.geometry.x, sp.geometry.y]).query(xy)[0] / 5280
    f = sp[sp.frequent]
    out["frequent_stop_mi"] = cKDTree(np.c_[f.geometry.x, f.geometry.y]).query(xy)[0] / 5280 if len(f) else np.inf
    return out


def load_tract_jobs(path=LODES_FILE):
    """Jobs located in each Durham County tract (LODES WAC, all jobs) and jobs per 1,000 residents."""
    w = pd.read_csv(path, usecols=["w_geocode", "C000"], dtype={"w_geocode": str})
    w = w[w.w_geocode.str.startswith(STATE_FIPS + COUNTY_FIPS)]
    jobs = w.groupby(w.w_geocode.str[:11]).C000.sum().rename("jobs")
    t = load_tracts()
    t = t.assign(jobs=t.GEOID.map(jobs).fillna(0))
    t["jobs_per_1000"] = t.jobs / t.population.replace(0, np.nan) * 1000
    return t


# =============================================================================
# AFFORDABILITY BY AMI BAND
# =============================================================================
def max_affordable_price(income, year):
    """Highest price a household with `income` can buy in `year` under the AFFORD_* rules."""
    rate = MORTGAGE_RATE[min(max(year, min(MORTGAGE_RATE)), max(MORTGAGE_RATE))] / 100 / 12
    n = 360
    payment_per_loan_dollar = rate / (1 - (1 + rate) ** -n)
    loan_share = 1 - AFFORD_DOWN_PAYMENT
    pmi = AFFORD_PMI if AFFORD_DOWN_PAYMENT < 0.20 else 0
    monthly_cost_per_price_dollar = (
        loan_share * (payment_per_loan_dollar + pmi / 12)
        + (AFFORD_TAX_RATE + AFFORD_INSURANCE) / 12
    )
    return AFFORD_SHARE_OF_INCOME * income / 12 / monthly_cost_per_price_dollar


def ami_for_year(year):
    return HUD_AMI[min(max(year, min(HUD_AMI)), max(HUD_AMI))]


def ami_price_thresholds(years=range(2015, LAST_YEAR + 1)):
    """Max affordable price at each AMI band, by year."""
    rows = []
    for y in years:
        ami = ami_for_year(y)
        row = {"year": y, "ami": ami, "mortgage_rate": MORTGAGE_RATE.get(y)}
        for b in AMI_BANDS:
            row[f"max_price_{int(b * 100)}pct"] = max_affordable_price(b * ami, y)
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def affordability(sales=None, refresh=False):
    """First sales of new homes with the AMI band whose income can afford them.

    Also attaches the tract's median household income and whether the home is
    affordable to that tract's median household.
    """
    sales = load_permit_sales(refresh=refresh) if sales is None else sales
    d = sales[sales["first_sale"] & sales["sale_group"].isin(SALE_GROUPS[:3])
              & sales["sale_year"].between(min(HUD_AMI), LAST_YEAR)].copy()
    d["sale_year"] = d["sale_year"].astype(int)
    th = ami_price_thresholds(sorted(d["sale_year"].unique()))
    cuts = th[[f"max_price_{int(b * 100)}pct" for b in AMI_BANDS]]
    idx = [int(np.searchsorted(cuts.loc[y].values, p)) for y, p in zip(d["sale_year"], d["sale_price"])]
    d["ami_band"] = pd.Categorical([AMI_BAND_LABELS[i] for i in idx], AMI_BAND_LABELS, ordered=True)
    d["income_needed"] = [p / max_affordable_price(1, y) for y, p in zip(d["sale_year"], d["sale_price"])]
    d["pct_ami_needed"] = 100 * d["income_needed"] / d["sale_year"].map(ami_for_year)
    d = attach_tract(d, refresh=refresh)
    d["affordable_to_tract_median"] = d["income_needed"] <= d["median_hh_income"]
    return d


# =============================================================================
# VALUE PER ACRE
# =============================================================================
def value_per_acre(refresh=False):
    """Assessed value and property tax per acre for single-family parcels, by home type.

    Groups:
      * New small houses on small lots: post-reform small houses on lots < SMALL_LOT_SQFT
      * New standard houses: post-reform larger houses
      * Existing houses, same neighborhoods: existing 1-family parcels in VCS
        neighborhoods that contain a new small-lot house
      * Existing houses, countywide
    """
    p = load_parcel_points(refresh=refresh)
    new = load_new_residential(refresh=refresh).merge(
        load_permit_parcels(refresh=refresh)[["PermitNum", "PIN"]], on="PermitNum")
    built = new[new["completed"] & new["BLD_Type"].eq("Single Family House")
                & new["ISSUE_DATE"].ge(REFORM_DATE)]
    small_lot_pins = set(built.loc[built["small_house"] & built["small_lot"], "PIN"])
    standard_pins = set(built.loc[~built["small_house"], "PIN"]) - small_lot_pins
    all_new_pins = set(load_permit_parcels(refresh=refresh)["PIN"].dropna())

    sf = p[p["LAND_CLASS"].eq(EXISTING_HOME_CLASS) & p["CALCULATED_ACRES"].gt(0)
           & p["TOTAL_PROP_VALUE"].gt(0)].drop_duplicates("PIN").copy()
    sf["in_city"] = sf["CITY"].eq("DURHAM")
    sf["tax_rate"] = (COUNTY_TAX_RATE + np.where(sf["in_city"], CITY_TAX_RATE, 0)) / 100
    sf["value_per_acre"] = sf["TOTAL_PROP_VALUE"] / sf["CALCULATED_ACRES"]
    sf["tax"] = sf["TOTAL_PROP_VALUE"] * sf["tax_rate"]
    sf["tax_per_acre"] = sf["tax"] / sf["CALCULATED_ACRES"]

    small_vcs = set(sf.loc[sf["PIN"].isin(small_lot_pins), "VCS"])
    groups = {
        "New small houses on small lots": sf["PIN"].isin(small_lot_pins),
        "New standard houses (post-reform)": sf["PIN"].isin(standard_pins),
        "Existing houses, same neighborhoods": ~sf["PIN"].isin(all_new_pins) & sf["VCS"].isin(small_vcs),
        "Existing houses, countywide": ~sf["PIN"].isin(all_new_pins),
    }
    parcels = pd.concat([sf[m].assign(vpa_group=name) for name, m in groups.items()], ignore_index=True)

    g = parcels.groupby("vpa_group", sort=False)
    summary = pd.DataFrame({
        "parcels": g.size(),
        "median_acres": g["CALCULATED_ACRES"].median(),
        "median_value": g["TOTAL_PROP_VALUE"].median(),
        "median_value_per_acre": g["value_per_acre"].median(),
        "aggregate_value_per_acre": g["TOTAL_PROP_VALUE"].sum() / g["CALCULATED_ACRES"].sum(),
        "median_tax": g["tax"].median(),
        "median_tax_per_acre": g["tax_per_acre"].median(),
        "aggregate_tax_per_acre": g["tax"].sum() / g["CALCULATED_ACRES"].sum(),
        "homes_per_acre": g.size() / g["CALCULATED_ACRES"].sum(),
    }).reindex(list(groups))
    return summary, parcels


def add_completion_fields(new):
    """Derive CO year and time-to-CO. Kept out of the cache so it never goes stale."""
    new = new.copy()
    new["completed"] = new["CO_SIGNOFF_DATE"].notna()
    new["co_year"] = new["CO_SIGNOFF_DATE"].dt.year.astype("Int64")
    new["days_to_co"] = (new["CO_SIGNOFF_DATE"] - new["ISSUE_DATE"]).dt.days
    return new


def _home_group(d):
    return np.select(
        [d["small_house"], d["BLD_Type"].eq("Single Family House"),
         d["BLD_Type"].eq("Accessory Dwelling"), d["BLD_Type"].eq("Duplex")],
        [SMALL_LABEL, LARGE_LABEL, "ADUs", "Duplexes"],
        default="Other",
    )


def data_as_of(new):
    """Latest date recorded in the extract (issue or CO)."""
    return max(new["ISSUE_DATE"].max(), new["CO_SIGNOFF_DATE"].max())


def assign_period(years):
    out = pd.Series(pd.NA, index=years.index, dtype="object")
    for name, (lo, hi) in PERIODS.items():
        out[years.between(lo, hi)] = name
    return out


# =============================================================================
# SUMMARIES
# =============================================================================
def yearly_summary(new, first=FIRST_YEAR, last=LAST_YEAR):
    """One row per year: single-family size/lot mix plus ADU and duplex counts."""
    new = new[new["year"].between(first, last)]
    sf = new[new["BLD_Type"] == "Single Family House"]
    g = sf.groupby("year")

    out = pd.DataFrame({
        "sf_permits": g.size(),
        "sf_small_house": g["small_house"].sum(),
        "sf_small_lot": g["small_lot"].sum(),
        "sf_lot_reported": g["SQFT_LAND"].count(),
        "sf_heated_p10": g["heated_sqft"].quantile(0.10),
        "sf_heated_p25": g["heated_sqft"].quantile(0.25),
        "sf_heated_median": g["heated_sqft"].median(),
        "sf_lot_median": g["SQFT_LAND"].median(),
    })
    out["pct_small_house"] = 100 * out["sf_small_house"] / out["sf_permits"]
    out["pct_small_lot"] = 100 * out["sf_small_lot"] / out["sf_lot_reported"]

    by_type = new.groupby(["year", "BLD_Type"])
    out["adu_permits"] = by_type.size().unstack().get("Accessory Dwelling")
    out["duplex_units"] = by_type["units"].sum().unstack().get("Duplex")
    out["townhouse_permits"] = by_type.size().unstack().get("Townhouse")
    out["townhouse_heated_median"] = (
        new[new["BLD_Type"] == "Townhouse"].groupby("year")["heated_sqft"].median()
    )
    out["ehc_tagged"] = new.groupby("year")["ehc_tag"].sum()

    out = out.reindex(range(first, last + 1)).fillna(
        {"adu_permits": 0, "duplex_units": 0, "townhouse_permits": 0, "ehc_tagged": 0}
    )
    # Small-format units: small houses + ADUs + duplex units
    out["small_format_units"] = out["sf_small_house"] + out["adu_permits"] + out["duplex_units"]
    return out


def completion_summary(new, first=FIRST_YEAR, last=LAST_YEAR):
    """One row per completion (CO) year — the completions analogue of yearly_summary."""
    done = new[new["completed"] & new["co_year"].between(first, last)]
    sf = done[done["BLD_Type"] == "Single Family House"]
    g = sf.groupby("co_year")

    out = pd.DataFrame({
        "sf_completed": g.size(),
        "sf_small_house_completed": g["small_house"].sum(),
        "sf_small_lot_completed": g["small_lot"].sum(),
        "sf_lot_reported": g["SQFT_LAND"].count(),
        "sf_heated_p10": g["heated_sqft"].quantile(0.10),
        "sf_heated_median": g["heated_sqft"].median(),
    })
    out["pct_small_house"] = 100 * out["sf_small_house_completed"] / out["sf_completed"]
    out["pct_small_lot"] = 100 * out["sf_small_lot_completed"] / out["sf_lot_reported"]

    by_type = done.groupby(["co_year", "BLD_Type"])
    out["adu_completed"] = by_type.size().unstack().get("Accessory Dwelling")
    out["duplex_units_completed"] = by_type["units"].sum().unstack().get("Duplex")

    out = out.reindex(range(first, last + 1)).fillna(
        {"adu_completed": 0, "duplex_units_completed": 0}
    )
    out["small_format_completed"] = (
        out["sf_small_house_completed"] + out["adu_completed"] + out["duplex_units_completed"]
    )
    out.index.name = "co_year"
    return out


def cohort_completion(new, first=FIRST_YEAR, last=LAST_YEAR, horizon=COMPLETION_HORIZON_DAYS):
    """Share of each issue-year cohort that reached a CO, by home group."""
    as_of = data_as_of(new)
    d = new[new["year"].between(first, last) & new["home_group"].ne("Other")]
    g = d.groupby(["year", "home_group"])
    out = pd.DataFrame({
        "permits": g.size(),
        "completed": g["completed"].sum(),
        "median_days_to_co": g["days_to_co"].median(),
    })
    within = d["days_to_co"].le(365)
    out["completed_within_1yr"] = within.groupby([d["year"], d["home_group"]]).sum()
    out["pct_completed"] = 100 * out["completed"] / out["permits"]
    out["pct_within_1yr"] = 100 * out["completed_within_1yr"] / out["permits"]
    year_end = pd.to_datetime(out.index.get_level_values("year").astype(str) + "-12-31", utc=True)
    out["censored"] = (as_of - year_end).days < horizon
    return out


def period_summary(yearly, cols=None):
    """Average annual values for each comparison window."""
    cols = cols or [
        "sf_permits", "sf_small_house", "pct_small_house", "pct_small_lot",
        "sf_heated_p10", "sf_heated_median", "adu_permits", "duplex_units",
        "small_format_units", "townhouse_heated_median",
    ]
    rows = {}
    for name, (lo, hi) in PERIODS.items():
        rows[name] = yearly.loc[lo:hi, cols].mean()
    out = pd.DataFrame(rows).T
    base, post = list(PERIODS)[0], list(PERIODS)[-1]
    out.loc["Change (post vs baseline)"] = out.loc[post] - out.loc[base]
    return out.round(1)


COMPLETION_PERIOD_COLS = [
    "sf_completed", "sf_small_house_completed", "pct_small_house", "pct_small_lot",
    "sf_heated_p10", "sf_heated_median", "adu_completed", "duplex_units_completed",
    "small_format_completed",
]


# =============================================================================
# CLI
# =============================================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--refresh", action="store_true", help="rebuild the permit cache")
    args = parser.parse_args()

    new = load_new_residential(refresh=args.refresh)
    yearly = yearly_summary(new)
    periods = period_summary(yearly)
    completed = completion_summary(new)
    completed_periods = period_summary(completed, cols=COMPLETION_PERIOD_COLS)
    cohorts = cohort_completion(new)
    try:
        sales = load_permit_sales(refresh=args.refresh)
    except FileNotFoundError as e:
        print(f"Skipping sale prices: {e}")
        sales = None

    OUTPUTS.mkdir(exist_ok=True)
    yearly.round(1).to_csv(OUTPUTS / "yearly_summary.csv")
    periods.to_csv(OUTPUTS / "period_summary.csv")
    completed.round(1).to_csv(OUTPUTS / "completions_by_co_year.csv")
    completed_periods.to_csv(OUTPUTS / "completions_period_summary.csv")
    cohorts.round(1).to_csv(OUTPUTS / "completion_rate_by_cohort.csv")
    if sales is not None:
        sales_coverage(sales).to_csv(OUTPUTS / "sales_coverage.csv")
        sale_price_summary(sales).round(0).to_csv(OUTPUTS / "first_sale_prices_by_year.csv")
        sales.drop(columns=["DESCRIPTION", "PROPERTY_OWNER"]).to_csv(OUTPUTS / "completed_homes_with_sales.csv", index=False)

    pd.set_option("display.width", 200)
    print(f"{len(new):,} new residential permits loaded")
    print("\nPermits issued (by issue year):")
    print(periods.to_string())
    print(f"\nCompletions (by CO year, data as of {data_as_of(new):%Y-%m-%d}):")
    print(completed_periods.to_string())
    if sales is not None:
        price_trends()[0].round(2).to_csv(OUTPUTS / "price_trends_by_year.csv")
        ami_price_thresholds().round(0).to_csv(OUTPUTS / "ami_price_thresholds.csv")
        afford = affordability(sales)
        pd.crosstab(afford["sale_year"], [afford["sale_group"], afford["ami_band"]]).to_csv(
            OUTPUTS / "first_sales_by_ami_band.csv")
        value_per_acre()[0].round(2).to_csv(OUTPUTS / "value_per_acre.csv")
        robust = ring_robustness()
        robust.round(3).to_csv(OUTPUTS / "spillover_ring_estimates.csv")
        ring_event_study(ring_stack()).round(2).to_csv(OUTPUTS / "spillover_event_study.csv", index=False)
        neighborhood_event_study()[0].round(2).to_csv(OUTPUTS / "spillover_neighborhood_gap.csv")
        print("\nSpillover onto existing homes (inner ring x post, % price effect):")
        print(robust[["effect_pct", "ci_low_pct", "ci_high_pct", "p_value", "inner_sales"]].round(2).to_string())
        print("\nSale-price coverage (completed homes):")
        print(sales_coverage(sales).round(1).to_string())
    print(f"\nWrote CSVs to {OUTPUTS}")


if __name__ == "__main__":
    main()
