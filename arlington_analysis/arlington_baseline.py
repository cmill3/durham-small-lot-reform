"""
Arlington baseline, 2010-2025 (forecast plan, Step 1)
=====================================================
What Arlington builds today, without a small-lot option:

  * new_house_summary()        new single-family houses per year: count, teardown share,
                               above-grade size percentiles, lot size, first-sale prices
  * teardown_comparison()      what each teardown replaced vs. what was built
  * existing_small_house_prices()  price per sq ft of existing small houses, by size band,
                               the main evidence for what a new small house could sell for
  * affordability_table()      AMI band of each new house's first sale (DC-metro AMI)
  * value_per_acre()           assessed value and tax per acre: new houses vs. existing

Usage:
  python arlington_baseline.py            # writes CSVs to ./outputs/
  python arlington_baseline.py --refresh  # rebuild caches from the raw extracts
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import arlington_data as A
import reform_core as core

OUTPUTS = Path(__file__).resolve().parent / "outputs"

# --- Settings --------------------------------------------------------------
SMALL_HOUSE_SQFT = 1300           # above-grade finished; same cutoff as the Durham analysis
TAX_RATE = 0.01053                # CY2026 real estate rate, $1.053 per $100 (verify before publishing)

# HUD median family income, Washington-Arlington-Alexandria DC-VA-MD HUD Metro FMR Area
# (4-person), from HUD's Income Limits Documentation System summaries, FY2015-FY2025.
HUD_AMI = {2015: 109_200, 2016: 108_600, 2017: 110_300, 2018: 117_200, 2019: 121_300,
           2020: 126_000, 2021: 129_000, 2022: 142_300, 2023: 152_100, 2024: 154_700,
           2025: 163_900}
HUD_AREA = ("METRO47900M47900", "Washington-Arlington-Alexandria, DC-VA-MD HUD Metro FMR Area")

# Freddie Mac PMMS 30-year fixed, calendar-year averages (%)
MORTGAGE_RATE = {2010: 4.69, 2011: 4.45, 2012: 3.66, 2013: 3.98, 2014: 4.17, 2015: 3.85,
                 2016: 3.65, 2017: 3.99, 2018: 4.54, 2019: 3.94, 2020: 3.11, 2021: 2.96,
                 2022: 5.34, 2023: 6.81, 2024: 6.72, 2025: 6.60}

AFFORD = core.AffordabilityParams(tax_rate=TAX_RATE)

PERIODS = {"2010-14": (2010, 2014), "2015-19": (2015, 2019), "2020-25": (2020, 2025)}


def assign_period(years):
    out = pd.Series(pd.NA, index=years.index, dtype="object")
    for name, (lo, hi) in PERIODS.items():
        out[years.between(lo, hi)] = name
    return out


# =============================================================================
# NEW CONSTRUCTION
# =============================================================================
def new_house_summary(refresh=False):
    n = A.load_new_houses(refresh)
    g = n.groupby("build_year")
    out = pd.DataFrame({
        "new_houses": g.size(),
        "teardown_share": 100 * g["teardown"].mean(),
        "sqft_p10": g["above_grade_sqft"].quantile(0.10),
        "sqft_p25": g["above_grade_sqft"].quantile(0.25),
        "sqft_median": g["above_grade_sqft"].median(),
        "small_houses": g["above_grade_sqft"].apply(lambda s: (s <= SMALL_HOUSE_SQFT).sum()),
        "lot_median": g["lot_sqft"].median(),
        "first_sales": g["first_sale_price"].count(),
        "first_sale_median": g["first_sale_price"].median(),
        "first_sale_p25": g["first_sale_price"].quantile(0.25),
        "first_sale_ppsf_median": g["first_sale_ppsf"].median(),
        "declared_cost_psf_median": g["declared_cost_psf"].median(),
    })
    out.index.name = "build_year"
    return out


def teardown_comparison(refresh=False):
    """For teardowns: the replaced house (assessed value in the permit year) vs. the new one."""
    n = A.load_new_houses(refresh)
    t = n[n["teardown"]].copy()
    t["prior_total"] = t["prior_land"] + t["prior_improvement"]
    t["prior_land_share"] = t["prior_land"] / t["prior_total"]
    g = t.groupby("build_year")
    return pd.DataFrame({
        "teardowns": g.size(),
        "replaced_assessed_total": g["prior_total"].median(),
        "replaced_land_share": 100 * g["prior_land_share"].median(),
        "new_first_sale_median": g["first_sale_price"].median(),
        "new_sqft_median": g["above_grade_sqft"].median(),
    })


# =============================================================================
# PRICE EVIDENCE FOR SMALL HOUSES
# =============================================================================
SIZE_BANDS = [0, 1000, 1300, 1600, 2000, 2500, 3500, 6000]


def existing_small_house_prices(first_year=2020, last_year=A.LAST_YEAR, refresh=False):
    """Median resale price and price per above-grade sq ft by size band (single-family zones)."""
    s = A.existing_house_sales(first_year, last_year, refresh)
    s = s[s["sf_zone"].notna() & s["above_grade_sqft"].between(400, 6000)]
    s["size_band"] = pd.cut(s["above_grade_sqft"], SIZE_BANDS, right=True)
    g = s.groupby("size_band", observed=True)
    return pd.DataFrame({
        "sales": g.size(),
        "median_price": g["sale_price"].median(),
        "median_price_per_sqft": g["price_per_sqft"].median(),
        "median_lot_sqft": g["lot_sqft"].median(),
        "median_year_built": g["dwelling_year_built"].median(),
    }), s


# =============================================================================
# AFFORDABILITY
# =============================================================================
def affordability_table(refresh=False):
    """New houses' first sales with the AMI band that can afford them."""
    n = A.load_new_houses(refresh)
    d = n[n["first_sale_price"].notna() & n["first_sale_year"].between(min(HUD_AMI), A.LAST_YEAR)].copy()
    d["first_sale_year"] = d["first_sale_year"].astype(int)
    bands = core.classify_ami_band(d["first_sale_price"], d["first_sale_year"], HUD_AMI, MORTGAGE_RATE, AFFORD)
    return pd.concat([d.reset_index(drop=True), bands], axis=1)


def ami_thresholds(years=range(2015, A.LAST_YEAR + 1)):
    return core.ami_price_thresholds(HUD_AMI, MORTGAGE_RATE, AFFORD, years)


# =============================================================================
# VALUE PER ACRE
# =============================================================================
VPA_GROUPS = ["New houses (built 2020-25)", "Existing houses, same neighborhoods", "Existing houses, all"]


def value_per_acre(refresh=False):
    ex = A.load_existing_houses(refresh)
    ex = ex[ex["sf_zone"].notna()]
    new = A.load_new_houses(refresh)
    recent = set(new.loc[new["build_year"].between(2020, 2025), A.RPC])
    any_new = set(new[A.RPC])
    nbhd = set(ex.loc[ex[A.RPC].isin(recent), "neighborhood"])
    parts = [
        ex[ex[A.RPC].isin(recent)].assign(vpa_group=VPA_GROUPS[0]),
        ex[~ex[A.RPC].isin(any_new) & ex["neighborhood"].isin(nbhd)].assign(vpa_group=VPA_GROUPS[1]),
        ex[~ex[A.RPC].isin(any_new)].assign(vpa_group=VPA_GROUPS[2]),
    ]
    parcels = pd.concat(parts, ignore_index=True)
    return core.value_per_acre_summary(parcels, "vpa_group", tax_rate=TAX_RATE, order=VPA_GROUPS)


# =============================================================================
# CLI
# =============================================================================
def main():
    ap = argparse.ArgumentParser(description="Arlington baseline tables")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()
    OUTPUTS.mkdir(exist_ok=True)
    summary = new_house_summary(args.refresh)
    summary.round(1).to_csv(OUTPUTS / "new_houses_by_year.csv")
    teardown_comparison().round(1).to_csv(OUTPUTS / "teardowns_by_year.csv")
    existing_small_house_prices()[0].round(1).to_csv(OUTPUTS / "existing_house_prices_by_size.csv")
    ami_thresholds().round(0).to_csv(OUTPUTS / "ami_price_thresholds.csv")
    af = affordability_table()
    pd.crosstab(af["first_sale_year"], af["ami_band"]).to_csv(OUTPUTS / "new_house_first_sales_by_ami_band.csv")
    value_per_acre()[0].round(2).to_csv(OUTPUTS / "value_per_acre.csv")
    pd.set_option("display.width", 200)
    print(summary.round(0).to_string())
    print(f"\nWrote CSVs to {OUTPUTS}")


if __name__ == "__main__":
    main()
