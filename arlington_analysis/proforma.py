"""
Small-lot feasibility pro forma (forecast plan, Step 3)
=======================================================
For every lot that could physically split (capacity.py), compare what a
builder could pay for the land under two plans:

  * status quo   tear down and build ONE new house sized like Arlington's recent
                 new houses on that lot size
  * small lot    tear down, subdivide into k lots (k = 2 or 3 from capacity.py) and
                 build k new houses of SMALL_HOUSE_SQFT above-grade (Durham cap)
  * keep + add   keep the existing house on a smaller lot and build 1-2 new cottages
                 of SMALL_HOUSE_SQFT beside or behind it (capacity.keep_and_add_capacity).
                 No demolition. The kept house is valued at its purchase price adjusted
                 for the smaller lot with the price model's lot elasticity
                 (value x (kept lot / lot) ^ beta_lot), less RESALE_COST if sold.

Residual land value (RLV) = sales revenue - construction - fees - soft costs
                            - demolition - site work - (subdivision) - builder margin

A plan "pencils" when its RLV covers the cost of buying the property
(assessed value x SALE_TO_ASSESSMENT). A split "wins" when its RLV beats the
status quo's.

Prices come from a hedonic model fitted on 2020-25 single-family market sales
(existing resales + new-house first sales):
    log(price) ~ log(above-grade sqft) + log(lot sqft) + log1p(finished basement)
                 + age category (new / 3-10 / 11-30 / 31-60 / 60+)
                 + DREA neighborhood + sale quarter
The model has almost no lots under 4,000 sq ft, so small-lot prices are
calibrated against new fee-simple townhouses (the closest product Arlington
actually builds on 1,300-2,500 sq ft lots): SMALL_LOT_DISCOUNT scenarios run from
"no discount" (model as fitted) to "townhouse discount" (the median ratio of
actual new-townhouse prices to what the model predicts for them).

Construction costs, three scenarios (COST_SCENARIOS):
  * revealed    backed out of Arlington's own 2023-25 teardowns: the hard cost per
                sq ft that lets a builder pay what the old house was worth, sell
                the new one at its actual first-sale price, and still earn the
                target margin (revealed_cost_psf()). Matches builders' permit-
                declared costs (~$140/sq ft) closely, so it is the central case.
  * midpoint    halfway between revealed and consultant
  * consultant  Arlington Missing Middle consultant analysis (Apr 2022, Hummer
                Construction Resources): $250-400/sq ft, midpoint $325, inflated to
                2026 by COST_INFLATION_2022_26. That study priced missing-middle
                buildings, not spec single-family houses, so it is the high case.
The consultant study's per-sq-ft development charges are not applied: by-right
single-family lots in Arlington don't pay them (fees_psf = 0; set it to test).
Durham's permit data shows small houses cost ~11% more per sq ft to build,
applied as small_house_cost_premium.
"""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

import arlington_data as A
import capacity as cap   # not `C`: patsy formulas use C() for categoricals

SMALL_HOUSE_SQFT = 1200
PRICE_QUARTER = "2025Q4"            # price everything at the latest quarter in the sales data
SALE_TO_ASSESSMENT = 1.065          # median 2024-25 resale price / 2025 assessment
RESALE_COST = 0.06                  # commission + transfer costs when the kept house is resold

# Shared-drive layout (capacity.split_capacity(shared_drive=True)): lots front-to-back on a private drive
SHARED_DRIVE_COST_PER_FT = 250      # ~$145/ft for a 12 ft paved drive + ~$100/ft to extend water, sewer, power
SHARED_DRIVE_FIXED = 0              # easement / legal: none, by-right under the reform (was ~$10k)
REAR_HOUSE_SPRINKLER = 8_000        # per house without street frontage (instead of a 20 ft fire lane)
REAR_LOT_DISCOUNT = 0.05            # lots with no street frontage sell for ~5% less
COST_INFLATION_2022_26 = 1.15       # construction cost growth since the 2022 consultant estimates


@dataclass
class CostParams:
    hard_cost_psf: float = 160                               # replaced by revealed_cost_psf() in cost_scenarios()
    fees_psf: float = 0                                      # per-sq-ft development charges (none for by-right lots)
    basement_cost_share: float = 0.60                        # finished basement sq ft costs 60% of above-grade
    soft_cost_share: float = 0.15                            # design, permits, financing, carry; share of hard cost
    demolition: float = 40_000
    site_work_per_house: float = 35_000                      # utilities, driveway, stormwater per house
    subdivision_cost: float = 50_000                         # survey, plat, engineering, legal per split
    small_house_cost_premium: float = 0.11                   # per sq ft, from Durham permit-declared costs
    margin: float = 0.15                                     # builder profit, share of revenue
    small_house_basement_sqft: float = 0                     # finished basement under each small house


CONSULTANT_COST_PSF = 325 * COST_INFLATION_2022_26          # $250-400 midpoint, 2026 dollars


def revealed_cost_psf(years=(2023, 2025), cost=None):
    """Hard cost per sq ft implied by actual teardowns (median), given the other CostParams.

    For each teardown: (first-sale price x (1 - margin) - acquisition - demolition - site work)
    / (1 + soft cost share) / (above-grade + basement share x finished basement).
    Acquisition = the replaced property's assessed value x SALE_TO_ASSESSMENT.
    """
    cost = cost or CostParams()
    n = A.load_new_houses()
    t = n[n["teardown"] & n["build_year"].between(*years) & n["first_sale_price"].notna()]
    acq = (t["prior_land"] + t["prior_improvement"]) * SALE_TO_ASSESSMENT
    eq_sqft = t["above_grade_sqft"] + cost.basement_cost_share * t["basement_finished_sqft"].fillna(0)
    net = t["first_sale_price"] * (1 - cost.margin) - acq - cost.demolition - cost.site_work_per_house
    implied = net / (1 + cost.soft_cost_share) / eq_sqft - cost.fees_psf
    return float(implied.median()), len(t)


def cost_scenarios():
    revealed, _ = revealed_cost_psf()
    return {
        "revealed": CostParams(hard_cost_psf=revealed),
        "midpoint": CostParams(hard_cost_psf=(revealed + CONSULTANT_COST_PSF) / 2),
        "consultant": CostParams(hard_cost_psf=CONSULTANT_COST_PSF),
    }
PRICE_SCENARIOS = ["no discount", "central", "townhouse discount"]


# =============================================================================
# PRICE MODEL
# =============================================================================
AGE_BINS = [-1, 2, 10, 30, 60, 200]
AGE_LABELS = ["new", "3-10", "11-30", "31-60", "60+"]


def hedonic_sales(first_year=2020, last_year=A.LAST_YEAR):
    """Single-family market sales used to fit the price model."""
    ex = A.existing_house_sales(first_year, last_year)
    ex = ex[ex["sf_zone"].notna()].copy()
    ex["age"] = ex["sale_year"] - ex["dwelling_year_built"]
    ex = ex.merge(A.load_dwellings()[[A.RPC, "basement_finished_sqft"]], on=A.RPC, how="left")
    nw = A.load_new_houses()
    nw = nw[nw["first_sale_price"].notna() & nw["first_sale_year"].between(first_year, last_year)]
    nw = pd.DataFrame({A.RPC: nw[A.RPC], "sale_price": nw["first_sale_price"], "sale_date": nw["first_sale_date"],
                       "above_grade_sqft": nw["above_grade_sqft"], "lot_sqft": nw["lot_sqft"],
                       "neighborhood": nw["neighborhood"], "age": 0,
                       "basement_finished_sqft": nw["basement_finished_sqft"]})
    cols = [A.RPC, "sale_price", "sale_date", "above_grade_sqft", "lot_sqft", "neighborhood", "age",
            "basement_finished_sqft"]
    d = pd.concat([ex[cols], nw[cols]], ignore_index=True)
    d = d[d["age"].between(0, 120) & d["above_grade_sqft"].between(500, 8000)
          & d["lot_sqft"].gt(1000) & d["sale_price"].gt(100_000)].copy()
    return _model_frame(d)


def _model_frame(d):
    d = d.copy()
    d["age_cat"] = pd.cut(d["age"], AGE_BINS, labels=AGE_LABELS).astype(str)
    d["log_price"] = np.log(d["sale_price"]) if "sale_price" in d else np.nan
    d["log_sqft"] = np.log(d["above_grade_sqft"])
    d["log_lot"] = np.log(d["lot_sqft"])
    d["log_bsmt"] = np.log1p(d["basement_finished_sqft"].fillna(0))
    d["nbhd"] = d["neighborhood"].astype(str)
    if "sale_date" in d:
        d["qtr"] = d["sale_date"].dt.year.astype(str) + "Q" + d["sale_date"].dt.quarter.astype(str)
    return d


def fit_price_model():
    import statsmodels.formula.api as smf
    d = hedonic_sales()
    m = smf.ols('log_price ~ log_sqft + log_lot + log_bsmt + C(age_cat, Treatment("60+")) + C(nbhd) + C(qtr)',
                d).fit(cov_type="HC1")
    m._fit_nbhds = set(d["nbhd"])
    m._fit_quarters = set(d["qtr"])
    return m


def predict_price(model, sqft, lot, nbhd, basement=0, age_cat="new", qtr=PRICE_QUARTER):
    """Predicted sale price (smearing-corrected) for vectors of house/lot/neighborhood."""
    n = max(len(np.atleast_1d(v)) for v in (sqft, lot, nbhd, basement))
    x = pd.DataFrame({
        "log_sqft": np.log(np.broadcast_to(sqft, n).astype(float)),
        "log_lot": np.log(np.broadcast_to(lot, n).astype(float)),
        "log_bsmt": np.log1p(np.broadcast_to(basement, n).astype(float)),
        "age_cat": age_cat, "qtr": qtr,
        "nbhd": pd.Series(np.broadcast_to(nbhd, n)).astype(str).values,
    })
    known = x["nbhd"].isin(model._fit_nbhds)
    x.loc[~known, "nbhd"] = _modal_nbhd(model)          # rare: neighborhoods with no 2020-25 sales
    smear = np.mean(np.exp(model.resid))
    return np.exp(model.predict(x)).values * smear


def _modal_nbhd(model):
    fe = {k.split("[T.")[1].rstrip("]"): v for k, v in model.params.items() if k.startswith("C(nbhd)")}
    med = np.median(list(fe.values()))
    return min(fe, key=lambda k: abs(fe[k] - med))


def townhouse_discount(model):
    """Median ratio of new fee-simple townhouse first-sale prices to the detached-house model's prediction."""
    p = A.load_properties()
    th = p[p["class_code"].eq("512")].merge(A.load_dwellings(), on=A.RPC)
    th = th[th["dwelling_year_built"].ge(2015) & th["above_grade_sqft"].gt(500) & th["lot_sqft"].gt(500)]
    s = A.load_sales()
    s = s[s["market_sale"] & s["sale_year"].between(2020, A.LAST_YEAR)].merge(
        th[[A.RPC, "above_grade_sqft", "lot_sqft", "neighborhood", "dwelling_year_built", "basement_finished_sqft"]], on=A.RPC)
    s = s[s["sale_year"] <= s["dwelling_year_built"] + 2].sort_values("sale_date").drop_duplicates(A.RPC)
    pred = predict_price(model, s["above_grade_sqft"].values, s["lot_sqft"].values, s["neighborhood"].values,
                         s["basement_finished_sqft"].fillna(0).values)
    ratio = s["sale_price"].values / pred
    return float(np.median(ratio)), len(s), s.assign(predicted=pred, ratio=ratio)


# =============================================================================
# STATUS-QUO PRODUCT
# =============================================================================
def status_quo_house_model():
    """New-house size as a function of lot size (log-log fit on 2015-25 new houses)."""
    n = A.load_new_houses()
    n = n[n["build_year"].between(2015, A.LAST_YEAR) & n["lot_sqft"].between(3000, 30000)
          & n["above_grade_sqft"].between(1500, 8000)]
    slope, intercept = np.polyfit(np.log(n["lot_sqft"]), np.log(n["above_grade_sqft"]), 1)
    basement_ratio = float((n["basement_finished_sqft"].fillna(0) / n["above_grade_sqft"]).median())
    return {"slope": slope, "intercept": intercept, "basement_ratio": basement_ratio}


def status_quo_size(lot, sq):
    above = np.exp(sq["intercept"] + sq["slope"] * np.log(lot))
    above = np.clip(above, 2000, 6500)
    return above, above * sq["basement_ratio"]


# =============================================================================
# PRO FORMA
# =============================================================================
def _costs(above, basement, houses, cost, small=False, split=False, demolish=True):
    psf = cost.hard_cost_psf * (1 + cost.small_house_cost_premium if small else 1)
    hard = houses * psf * (above + cost.basement_cost_share * basement)
    fees = houses * cost.fees_psf * (above + basement)
    soft = cost.soft_cost_share * hard
    other = (cost.demolition if demolish else 0) + cost.site_work_per_house * houses \
        + (cost.subdivision_cost if split else 0)
    return hard + fees + soft + other


def run_proforma(min_lot=cap.MIN_LOT_SQFT, cost=None, small_lot_discount=1.0, max_lots=cap.MAX_LOTS,
                 model=None, sq=None, exclude_national_register=False, shared_drive=False,
                 drive_ft=cap.SHARED_DRIVE_FT):
    """Parcel-level pro forma for every lot that could split.

    shared_drive=True also allows lots front-to-back on a private drive; those projects
    pay for the drive, an easement and sprinklers in the rear houses, and their rear
    houses sell at REAR_LOT_DISCOUNT below a street-facing small house.
    """
    cost = cost or cost_scenarios()["revealed"]
    model = model or fit_price_model()
    sq = sq or status_quo_house_model()
    e = cap.eligible_parcels()
    e = e[e["exclusion"].eq("")]
    d = e.join(cap.split_capacity(e, min_lot=min_lot, shared_drive=shared_drive, drive_ft=drive_ft))
    if exclude_national_register:
        d = d[d["national_register_district"].isna()]
    d = d[d["lots"] >= 2].copy()
    d["lots"] = d["lots"].clip(upper=max_lots)
    lot = d["lot_area"].values

    # status quo: one large new house
    sq_above, sq_bsmt = status_quo_size(lot, sq)
    d["sq_sqft"] = sq_above
    d["sq_revenue"] = predict_price(model, sq_above, lot, d["neighborhood"].values, sq_bsmt)
    d["sq_cost"] = _costs(sq_above, sq_bsmt, 1, cost)
    d["sq_rlv"] = d["sq_revenue"] * (1 - cost.margin) - d["sq_cost"]

    # small lot: k houses of SMALL_HOUSE_SQFT on lot / k
    k = d["lots"].values
    unit_price = predict_price(model, SMALL_HOUSE_SQFT, lot / k, d["neighborhood"].values,
                               cost.small_house_basement_sqft) * small_lot_discount
    d["small_unit_price"] = unit_price
    on_drive = (d["layout"] == "shared drive").values
    rear = np.where(on_drive, k - 1, 0)                         # houses with no street frontage
    d["split_revenue"] = unit_price * (k - rear * REAR_LOT_DISCOUNT)
    drive_len = d["depth_ft"].values * (k - 1) / k
    d["shared_drive_cost"] = np.where(on_drive, SHARED_DRIVE_COST_PER_FT * drive_len + SHARED_DRIVE_FIXED
                                      + REAR_HOUSE_SPRINKLER * rear, 0.0)
    d["split_cost"] = _costs(SMALL_HOUSE_SQFT, cost.small_house_basement_sqft, k, cost, small=True, split=True) \
        + d["shared_drive_cost"]
    d["split_rlv"] = d["split_revenue"] * (1 - cost.margin) - d["split_cost"]

    d["acquisition"] = d["assessed_total"] * SALE_TO_ASSESSMENT

    # keep the existing house, add 1-2 cottages
    keep = cap.keep_and_add_capacity(d, min_lot=min_lot)
    d = d.join(keep)
    n_new = d["keep_new_cottages"].values
    beta_lot = model.params["log_lot"]
    d["kept_house_value"] = np.where(n_new > 0, d["acquisition"] * (d["kept_lot_sqft"] / d["lot_area"]) ** beta_lot, np.nan)
    cottage_price = np.where(n_new > 0, predict_price(model, SMALL_HOUSE_SQFT, d["cottage_lot_sqft"].fillna(min_lot).clip(lower=min_lot).values,
                                                      d["neighborhood"].values, cost.small_house_basement_sqft) * small_lot_discount, np.nan)
    d["cottage_price"] = cottage_price
    d["keep_cost"] = np.where(n_new > 0, _costs(SMALL_HOUSE_SQFT, cost.small_house_basement_sqft, n_new, cost,
                                                small=True, split=True, demolish=False), np.nan)
    d["keep_rlv"] = d["kept_house_value"] * (1 - RESALE_COST) + n_new * d["cottage_price"] * (1 - cost.margin) - d["keep_cost"]
    # an owner who keeps living in the house skips the resale cost
    d["owner_gain"] = d["kept_house_value"] + n_new * d["cottage_price"] * (1 - cost.margin) - d["keep_cost"] - d["acquisition"]

    d["sq_pencils"] = d["sq_rlv"] >= d["acquisition"]
    d["split_pencils"] = d["split_rlv"] >= d["acquisition"]
    d["keep_pencils"] = d["keep_rlv"].fillna(-np.inf) >= d["acquisition"]
    d["split_wins"] = d["split_pencils"] & (d["split_rlv"] > d["sq_rlv"])
    d["outcome"] = np.select(
        [d["split_wins"] & ~d["sq_pencils"], d["split_wins"], d["sq_pencils"]],
        ["split unlocks redevelopment", "split beats status quo", "status quo wins"],
        default="neither pencils")
    # best of all three plans, among those that pencil
    rlv = np.c_[np.where(d["sq_pencils"], d["sq_rlv"], -np.inf),
                np.where(d["split_pencils"], d["split_rlv"], -np.inf),
                np.where(d["keep_pencils"], d["keep_rlv"], -np.inf)]
    best = np.argmax(rlv, axis=1)
    none = np.isneginf(rlv.max(axis=1))
    d["best_plan"] = np.where(none, "nothing pencils",
                              np.array(["one large house", "tear down + small houses", "keep house + cottage(s)"])[best])
    return d


def scenario_grid(min_lots=(2000, 2500, 3000), shared_drive=False):
    """Outcome shares across cost x price x minimum-lot scenarios."""
    model, sq = fit_price_model(), status_quo_house_model()
    td, _, _ = townhouse_discount(model)
    discounts = {"no discount": 1.0, "central": (1 + td) / 2, "townhouse discount": td}
    rows = []
    for min_lot in min_lots:
        for cname, cost in cost_scenarios().items():
            for pname, disc in discounts.items():
                d = run_proforma(min_lot, cost, disc, model=model, sq=sq, shared_drive=shared_drive)
                plans = d["best_plan"].value_counts()
                rows.append({
                    "min_lot_sqft": min_lot, "costs": cname, "prices": pname, "discount": disc,
                    "splittable": len(d),
                    "best_one_large_house": int(plans.get("one large house", 0)),
                    "best_tear_down_small_houses": int(plans.get("tear down + small houses", 0)),
                    "best_keep_house_add_cottages": int(plans.get("keep house + cottage(s)", 0)),
                    "best_nothing": int(plans.get("nothing pencils", 0)),
                    "keep_fits": int((d["keep_new_cottages"] > 0).sum()),
                    "keep_pencils": int(d["keep_pencils"].sum()),
                    "sq_pencils": int(d["sq_pencils"].sum()),
                    "split_pencils": int(d["split_pencils"].sum()),
                    "split_wins": int(d["split_wins"].sum()),
                    "split_unlocks": int((d["outcome"] == "split unlocks redevelopment").sum()),
                    "median_small_price": float(d["small_unit_price"].median()),
                })
    return pd.DataFrame(rows), discounts


# =============================================================================
# VALIDATION
# =============================================================================
def validate_status_quo(model=None, sq=None, cost=None):
    """Does the status-quo margin predict which lots were actually torn down in 2020-25?

    Every R-5 to R-20 single-family lot standing in 2019 is priced at 2025 prices;
    acquisition uses the 2019 assessment grown by the median 2019-25 assessed-value
    growth. Returns the AUC of (status-quo RLV - acquisition) / acquisition for
    predicting a 2020-25 teardown, plus the scored table.
    """
    from sklearn.metrics import roc_auc_score

    cost = cost or cost_scenarios()["revealed"]
    model = model or fit_price_model()
    sq = sq or status_quo_house_model()
    p = A.load_properties()
    p = p[p["class_code"].eq(A.SFD_CLASS) & p["sf_zone"].notna() & p["lot_sqft"].gt(2000)]
    h = A.load_assessment_history()
    h19 = h[h["year"].eq(2019) & h["improvement"].gt(0)][[A.RPC, "total"]]
    h25 = h[h["year"].eq(2025)][[A.RPC, "total"]]
    g = h19.merge(h25, on=A.RPC, suffixes=("_19", "_25"))
    growth = float((g["total_25"] / g["total_19"]).median())
    d = p.merge(h19, on=A.RPC)
    new = A.load_new_houses()
    torn = set(new.loc[new["teardown"] & new["build_year"].between(2020, 2025), A.RPC])
    d["torn_down"] = d[A.RPC].isin(torn)
    lot = d["lot_sqft"].values
    above, bsmt = status_quo_size(lot, sq)
    revenue = predict_price(model, above, lot, d["neighborhood"].values, bsmt)
    rlv = revenue * (1 - cost.margin) - _costs(above, bsmt, 1, cost)
    acq = d["total"].values * growth * SALE_TO_ASSESSMENT
    d["sq_margin"] = (rlv - acq) / acq
    auc = roc_auc_score(d["torn_down"], d["sq_margin"])
    return auc, growth, d


# =============================================================================
# CLI
# =============================================================================
def main():
    from pathlib import Path
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    model, sq = fit_price_model(), status_quo_house_model()
    td, n_th, _ = townhouse_discount(model)
    grid, discounts = scenario_grid()
    grid.round(3).to_csv(out / "feasibility_scenarios.csv", index=False)
    central = run_proforma(cost=cost_scenarios()["revealed"], small_lot_discount=discounts["central"], model=model, sq=sq)
    keep = [A.RPC, "address", "sf_zone", "neighborhood", "lot_area", "frontage_ft", "depth_ft", "lots", "layout",
            "assessed_total", "acquisition", "sq_sqft", "sq_revenue", "sq_rlv", "small_unit_price",
            "split_revenue", "split_rlv", "outcome", "above_grade_sqft", "footprint_sqft", "keep_layout",
            "keep_new_cottages", "kept_house_value", "cottage_price", "keep_rlv", "owner_gain", "best_plan",
            "lat", "lon"]
    central[keep].round(0).to_csv(out / "feasibility_parcels_central.csv", index=False)
    auc, _, _ = validate_status_quo(model, sq)
    rc, n_rc = revealed_cost_psf()
    print(f"Price model R² {model.rsquared:.3f} · townhouse discount {td:.3f} (n={n_th}) · "
          f"revealed cost ${rc:,.0f}/sq ft (n={n_rc}) · teardown validation AUC {auc:.3f}")
    print(central["outcome"].value_counts().to_string())
    print(central["best_plan"].value_counts().to_string())
    print(f"Wrote feasibility_scenarios.csv and feasibility_parcels_central.csv to {out}")


if __name__ == "__main__":
    main()
