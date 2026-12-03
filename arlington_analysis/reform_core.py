"""
City-neutral building blocks for the small-home reform analyses
================================================================
Shared by the Arlington forecast (and, later, the Durham pipeline):

  * affordability   max affordable price at an income, AMI-band classification
  * HUD AMI         scrape HUD's Income Limits Documentation System summaries
  * Census          ACS 5-year tract population / income + TIGERweb boundaries
  * value per acre  assessed value and tax per acre summaries
  * chart style     the palette and matplotlib settings used in the Durham notebook

Nothing here knows about a particular city; callers pass tables and parameters.
"""
import html
import json
import os
import re
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


# =============================================================================
# AFFORDABILITY
# =============================================================================
@dataclass
class AffordabilityParams:
    """Underwriting assumptions for 'what price can a household afford'."""
    share_of_income: float = 0.30   # housing cost cap, share of gross income
    down_payment: float = 0.10
    pmi: float = 0.005              # annual, on the loan, when down payment < 20%
    tax_rate: float = 0.0099        # annual, share of price
    insurance: float = 0.004        # annual, share of price
    term_months: int = 360
    bands: list = field(default_factory=lambda: [0.6, 0.8, 1.0, 1.2])

    @property
    def band_labels(self):
        cuts = [int(b * 100) for b in self.bands]
        labels = [f"≤{cuts[0]}% AMI"]
        labels += [f"{a}–{b}% AMI" for a, b in zip(cuts[:-1], cuts[1:])]
        labels.append(f">{cuts[-1]}% AMI")
        return labels


def _lookup(table, year):
    """Value for `year`, clamped to the table's range."""
    return table[min(max(year, min(table)), max(table))]


def max_affordable_price(income, rate_pct, params):
    """Highest price a household with `income` can buy at a mortgage rate of `rate_pct`."""
    r = rate_pct / 100 / 12
    payment_per_loan_dollar = r / (1 - (1 + r) ** -params.term_months)
    loan_share = 1 - params.down_payment
    pmi = params.pmi if params.down_payment < 0.20 else 0
    monthly_cost_per_price_dollar = (
        loan_share * (payment_per_loan_dollar + pmi / 12)
        + (params.tax_rate + params.insurance) / 12
    )
    return params.share_of_income * income / 12 / monthly_cost_per_price_dollar


def ami_price_thresholds(ami_by_year, rate_by_year, params, years):
    """Max affordable price at each AMI band, by year."""
    rows = []
    for y in years:
        ami, rate = _lookup(ami_by_year, y), _lookup(rate_by_year, y)
        row = {"year": y, "ami": ami, "mortgage_rate": rate}
        for b in params.bands:
            row[f"max_price_{int(b * 100)}pct"] = max_affordable_price(b * ami, rate, params)
        rows.append(row)
    return pd.DataFrame(rows).set_index("year")


def classify_ami_band(prices, years, ami_by_year, rate_by_year, params):
    """Lowest AMI band whose income affords each price, plus income and %AMI needed."""
    prices, years = pd.Series(prices).reset_index(drop=True), pd.Series(years).astype(int).reset_index(drop=True)
    th = ami_price_thresholds(ami_by_year, rate_by_year, params, sorted(years.unique()))
    cols = [f"max_price_{int(b * 100)}pct" for b in params.bands]
    idx = [int(np.searchsorted(th.loc[y, cols].values, p)) for y, p in zip(years, prices)]
    labels = params.band_labels
    out = pd.DataFrame({
        "ami_band": pd.Categorical([labels[i] for i in idx], labels, ordered=True),
        "income_needed": [p / max_affordable_price(1, _lookup(rate_by_year, y), params)
                          for y, p in zip(years, prices)],
    })
    out["pct_ami_needed"] = 100 * out["income_needed"] / years.map(lambda y: _lookup(ami_by_year, y))
    return out


# =============================================================================
# HUD AREA MEDIAN INCOME
# =============================================================================
HUD_SUMMARY_URL = ("https://www.huduser.gov/portal/datasets/il/il{y}/{y}summary.odn?"
                   "inputname={code}*{name}&selection_type=hmfa&year={y}")
_BROWSER_UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 14_0) AppleWebKit/537.36 Chrome/124 Safari/537.36"


def fetch_hud_ami(area_code, area_name, years):
    """4-person median family income for a HUD Metro FMR Area, by fiscal year.

    area_code e.g. "METRO47900M47900"; area_name as HUD spells it, e.g.
    "Washington-Arlington-Alexandria, DC-VA-MD HUD Metro FMR Area".
    Years HUD hasn't posted are skipped.
    """
    out = {}
    for y in years:
        url = HUD_SUMMARY_URL.format(y=y, code=area_code, name=urllib.parse.quote_plus(area_name))
        req = urllib.request.Request(url, headers={"User-Agent": _BROWSER_UA})
        try:
            raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
        except Exception:
            continue
        text = html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", raw)))
        short = area_name.split(",")[0]
        m = re.search(re.escape(short) + r"[^$]{0,80}\$\s?([\d,]+)\s+Very Low", text)
        if m:
            out[y] = int(m.group(1).replace(",", ""))
    return out


# =============================================================================
# CENSUS
# =============================================================================
TIGERWEB_TRACTS = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
                   "tigerWMS_ACS{year}/MapServer/8/query")
SQM_PER_SQMI = 2_589_988.11


def census_key(fallback_file=None):
    """CENSUS_API_KEY env var, else a key assigned in `fallback_file` (never printed)."""
    key = os.environ.get("CENSUS_API_KEY")
    if not key and fallback_file and Path(fallback_file).exists():
        m = re.search(r'CENSUS_API_KEY",\s*"([^"]+)"', Path(fallback_file).read_text())
        key = m.group(1) if m else None
    if not key:
        raise RuntimeError("Set CENSUS_API_KEY to fetch ACS data")
    return key


def fetch_tracts(state_fips, county_fips, key, acs_year=2024):
    """Tracts with ACS population, median household income, land area and density."""
    import geopandas as gpd

    q = urllib.parse.urlencode({
        "get": "B01003_001E,B19013_001E", "for": "tract:*",
        "in": f"state:{state_fips} county:{county_fips}", "key": key})
    rows = json.load(urllib.request.urlopen(
        f"https://api.census.gov/data/{acs_year}/acs/acs5?{q}", timeout=60))
    acs = pd.DataFrame(rows[1:], columns=rows[0])
    acs["GEOID"] = acs["state"] + acs["county"] + acs["tract"]
    acs["population"] = pd.to_numeric(acs["B01003_001E"])
    acs["median_hh_income"] = pd.to_numeric(acs["B19013_001E"]).where(lambda v: v > 0)

    q = urllib.parse.urlencode({
        "where": f"STATE='{state_fips}' AND COUNTY='{county_fips}'",
        "outFields": "GEOID,AREALAND,NAME", "outSR": "4326", "f": "geojson"})
    geo = json.load(urllib.request.urlopen(TIGERWEB_TRACTS.format(year=acs_year) + "?" + q, timeout=120))
    tracts = gpd.GeoDataFrame.from_features(geo["features"], crs=4326)
    tracts = tracts.merge(acs[["GEOID", "population", "median_hh_income"]], on="GEOID", how="left")
    tracts["land_sqmi"] = tracts["AREALAND"] / SQM_PER_SQMI
    tracts["density_per_sqmi"] = tracts["population"] / tracts["land_sqmi"]
    return tracts


def attach_tract(df, tracts, lon="lon", lat="lat"):
    """Add GEOID, density and median household income of the tract each point falls in."""
    import geopandas as gpd

    pts = gpd.GeoDataFrame(df[[lon, lat]], geometry=gpd.points_from_xy(df[lon], df[lat]), crs=4326)
    j = gpd.sjoin(pts, tracts[["GEOID", "density_per_sqmi", "median_hh_income", "geometry"]],
                  how="left", predicate="within")
    j = j[~j.index.duplicated()]
    return df.join(j[["GEOID", "density_per_sqmi", "median_hh_income"]])


# =============================================================================
# VALUE PER ACRE
# =============================================================================
def value_per_acre_summary(parcels, group_col, value_col="assessed_total", acres_col="acres",
                           tax_rate=None, order=None):
    """Median and aggregate value / tax per acre by group. tax_rate is per $1 of value."""
    d = parcels[parcels[acres_col].gt(0) & parcels[value_col].gt(0)].copy()
    d["value_per_acre"] = d[value_col] / d[acres_col]
    g = d.groupby(group_col, sort=False)
    out = pd.DataFrame({
        "parcels": g.size(),
        "median_acres": g[acres_col].median(),
        "median_value": g[value_col].median(),
        "median_value_per_acre": g["value_per_acre"].median(),
        "aggregate_value_per_acre": g[value_col].sum() / g[acres_col].sum(),
        "homes_per_acre": g.size() / g[acres_col].sum(),
    })
    if tax_rate is not None:
        out["median_tax"] = out["median_value"] * tax_rate
        out["median_tax_per_acre"] = out["median_value_per_acre"] * tax_rate
        out["aggregate_tax_per_acre"] = out["aggregate_value_per_acre"] * tax_rate
    return out.reindex(order) if order else out, d


# =============================================================================
# CHART STYLE (matches the Durham notebook)
# =============================================================================
PALETTE = {
    "surface": "#fcfcfb", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#8a8984", "grid": "#e6e5e1",
    "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "red": "#e34948",
    "baseline_gray": "#a3a29c", "light_gray": "#d5d4cf", "band": "#f0efec",
    # sequential blue (100 -> 650), for ordinal/sequential encodings
    "blue_ramp": ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#104281"],
}


def apply_style():
    """Set matplotlib rcParams to the shared house style; returns PALETTE."""
    import matplotlib.pyplot as plt

    P = PALETTE
    plt.rcParams.update({
        "figure.facecolor": P["surface"], "axes.facecolor": P["surface"], "savefig.facecolor": P["surface"],
        "figure.dpi": 110, "savefig.dpi": 200, "figure.figsize": (9, 5),
        "font.size": 11, "axes.titlesize": 14, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.titlepad": 26, "text.color": P["ink"], "axes.labelcolor": P["ink2"],
        "xtick.color": P["ink2"], "ytick.color": P["ink2"], "axes.edgecolor": P["grid"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": P["grid"], "grid.linewidth": 0.8,
        "axes.axisbelow": True, "xtick.major.size": 0, "ytick.major.size": 0,
        "lines.linewidth": 2, "legend.frameon": False,
    })
    return P


def subtitle(ax, text):
    ax.text(0, 1.02, text, transform=ax.transAxes, color=PALETTE["ink2"], fontsize=10.5, va="bottom")


def end_labels(ax, ends, gap, x):
    """Label line ends at x, nudging labels at least `gap` apart. ends = [[value, y, text], ...]."""
    ends = sorted(ends)
    for i in range(1, len(ends)):
        ends[i][1] = max(ends[i][1], ends[i - 1][1] + gap)
    for _, y, text in ends:
        ax.text(x, y, text, va="center", fontsize=9.5, color=PALETTE["ink2"])
