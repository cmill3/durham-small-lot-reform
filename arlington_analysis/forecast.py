"""
Uptake forecast, 2026-2035 (forecast plan, Step 4)
===================================================
Turns Step 3's lot-by-lot feasibility into expected homes built per year, with
and without a Durham-style small-lot option, and prices the result in 2026 dollars.

How a lot gets redeveloped
  * Builders (teardowns): each lot's yearly chance of redevelopment depends on its
    best margin = (residual land value - purchase cost) / purchase cost. The curve
    is a logit fitted on Arlington's real 2020-25 teardowns (proforma.validate_status_quo,
    AUC ~0.78), converted to an annual rate and CAPPED at the highest rate Arlington
    actually shows (~2-3%/yr for the most profitable lots); the logit alone would
    extrapolate far above anything observed.
      - status quo: margin of one large house
      - reform: margin of the best builder plan (one large house, tear down + 2-3 small
        houses, or buy + keep the house + add cottages). New options phase in over a
        RAMP (Durham's small-house share took ~3 years to plateau).
  * Owners (keep the house + cottage): homeowners who subdivide and build or sell a
    cottage lot without selling their house. Arlington's only comparable owner-led
    option, ADUs, runs at ~10-17 permits a year; owner take-up per eligible lot is a
    scenario parameter (OWNER_RATE), from the ADU pace (low) upward.
  Expected counts: each year a lot survives (isn't redeveloped) with probability
  1 - hazard, so the same lot isn't counted twice.

How much of the economic pull turns into building (ADOPTION)
  Builders don't switch business models just because the math works: Arlington's own
  EHO drew ~31 zoning permits a year (47 in ~18 active months, Jul 2023-Dec 2025), about
  20% of the ~145 teardowns a year, and Durham's small houses settled at ~12% of new
  single-family construction. So each scenario sets either a fixed adoption share of the
  extra redevelopment pull, or a target share of redevelopments that take a new plan
  (calibrate_adoption solves for the adoption that hits it).

Scenarios (SCENARIOS) bundle small-house cost and price, adoption, ramp, hazard cap and
owner take-up into:
  * low      Durham's ~10% conversion, midpoint costs, townhouse-level prices, slow ramp
  * central  Arlington EHO's ~20% conversion, revealed costs, central prices
  * high     "economic potential": builders follow the money fully (adoption = 1)
The status-quo margin always uses revealed costs (what the hazard was fitted on); the
cost scenarios apply to the new small-house plans, whose cost is the real unknown.

Cross-checks
  * Durham transfer: Durham's small-house share of new single-family construction
    (2.9% before -> 11.9% in 2022-25) applied to Arlington's teardown flow.
  * The status-quo forecast should reproduce Arlington's recent teardown pace.

Prices in 2026 dollars
  Step 3 prices sit at 2025 Q4 (a seasonal low). PRICE_2026_FACTOR moves them to
  the 2026 level: the 2025 average quarter effect (relative to Q4) times one year of
  growth at the 2024 -> 2025 change in average quarter effects. Affordability uses
  HUD FY2025 AMI (FY2026 not yet posted) and MORTGAGE_RATE_2026.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import arlington_baseline as B
import proforma as F
import reform_core as core

YEARS = list(range(2026, 2036))
MORTGAGE_RATE_2026 = 6.60            # % - 2025 Freddie Mac average carried forward; edit as 2026 data arrives
AMI_2026 = B.HUD_AMI[max(B.HUD_AMI)]  # FY2025 $163,900 until HUD posts FY2026


@dataclass
class Scenario:
    cost: str = "revealed"                   # proforma.cost_scenarios() key, for the new small-house plans
    price: str = "central"                   # small-house price scenario (discount on the price model)
    ramp: list = field(default_factory=lambda: [0.25, 0.5, 0.75, 1.0])   # phase-in of the reform effect, by year
    hazard_cap: float = 0.03                 # max annual redevelopment rate for any lot
    owner_rate: float = 0.003                # annual owner take-up on lots where keep + cottage pays
    adoption: float = None                   # share of the extra pull that materializes (None = calibrate)
    target_conversion: float = 0.20          # share of builder redevelopments taking a new plan, at full ramp
    min_lot: int = 2000
    shared_drive: bool = False                 # allow lots front-to-back on a private drive


SCENARIOS = {
    "low": Scenario(cost="midpoint", price="townhouse discount", ramp=[0.25, 0.5, 0.75, 1.0], hazard_cap=0.03,
                    owner_rate=0.001, target_conversion=0.10),
    "central": Scenario(),
    "high": Scenario(cost="revealed", price="no discount", ramp=[0.5, 1.0], hazard_cap=0.04, owner_rate=0.01,
                     adoption=1.0),
}
# Durham backtest (durham_backtest.py): new small houses sold ~23% ABOVE what the pre-2020 model
# predicted, and Durham built ~25% more than the 20% conversion rule implies. This case applies
# those findings: no small-lot price discount and 25% conversion.
SCENARIOS["backtest-adjusted"] = Scenario(price="no discount", target_conversion=0.25)
EHO_PERMITS_PER_YEAR = 47 / 1.5             # Jul 2023-Sep 2024 + Oct-Dec 2025 active months (county report)

PLANS = ["one large house", "tear down + small houses", "keep house + cottage(s)"]


# =============================================================================
# REDEVELOPMENT HAZARD
# =============================================================================
def fit_hazard(model=None, sq=None):
    """Logit of 2020-25 teardown on the 2019 status-quo margin; returns (params, years, table)."""
    import statsmodels.api as sm
    _, _, v = F.validate_status_quo(model, sq)
    x = v["sq_margin"].clip(-1, 1)
    lg = sm.Logit(v["torn_down"].astype(int), sm.add_constant(x.rename("margin"))).fit(disp=0)
    return lg.params, 6, v


def annual_hazard(margin, params, years=6, cap=0.03):
    """Annual redevelopment probability for a margin (clipped to the fitted range), capped."""
    z = params["const"] + params["margin"] * np.clip(margin, -1, 1)
    p_window = 1 / (1 + np.exp(-z))
    return np.minimum(1 - (1 - p_window) ** (1 / years), cap)


# =============================================================================
# PRICES IN 2026 DOLLARS
# =============================================================================
def price_2026_factor(model):
    """Multiplier from 2025 Q4 model prices to the expected 2026 price level."""
    fe = {k.split("[T.")[1].rstrip("]"): v for k, v in model.params.items() if k.startswith("C(qtr)")}
    fe = pd.Series(fe)
    y24 = fe[fe.index.str.startswith("2024")].mean()
    y25 = fe[fe.index.str.startswith("2025")].mean()
    growth = np.exp(y25 - y24) - 1
    level_2025 = np.exp(y25 - fe[F.PRICE_QUARTER])      # 2025 average vs. the Q4 seasonal low
    return float(level_2025 * (1 + growth)), float(growth)


# =============================================================================
# FORECAST
# =============================================================================
def lot_table(scn, model=None, sq=None):
    """Step 3 pro forma under a scenario, with each plan's margin and the units it yields."""
    model = model or F.fit_price_model()
    sq = sq or F.status_quo_house_model()
    td, _, _ = F.townhouse_discount(model)
    discount = {"no discount": 1.0, "central": (1 + td) / 2, "townhouse discount": td}[scn.price]
    costs = F.cost_scenarios()
    d = F.run_proforma(min_lot=scn.min_lot, cost=costs[scn.cost], small_lot_discount=discount, model=model, sq=sq,
                       shared_drive=scn.shared_drive)
    if scn.cost != "revealed":                           # status quo always at the costs the hazard was fitted on
        ref = F.run_proforma(min_lot=scn.min_lot, cost=costs["revealed"], small_lot_discount=discount, model=model, sq=sq,
                             shared_drive=scn.shared_drive)
        d["sq_rlv"] = ref["sq_rlv"].values
    acq = d["acquisition"]
    d["m_sq"] = d["sq_rlv"] / acq - 1
    d["m_split"] = d["split_rlv"] / acq - 1
    d["m_keep"] = (d["keep_rlv"] / acq - 1).fillna(-np.inf)
    builder = np.c_[d["m_sq"], d["m_split"], d["m_keep"]]
    d["builder_plan"] = np.array(PLANS)[builder.argmax(axis=1)]
    d["m_best"] = builder.max(axis=1)
    d["units_if_plan"] = np.select([d["builder_plan"].eq(PLANS[1]), d["builder_plan"].eq(PLANS[2])],
                                   [d["lots"], 1 + d["keep_new_cottages"]], default=1)
    d["owner_eligible"] = d["keep_pencils"] & (d["keep_new_cottages"] > 0)
    return d


def calibrate_adoption(scn, params, d, year_index=None):
    """Adoption share at which new plans take scn.target_conversion of builder redevelopments at full ramp."""
    h0 = annual_hazard(d["m_sq"].values, params, cap=scn.hazard_cap)
    extra = np.clip(annual_hazard(d["m_best"].values, params, cap=scn.hazard_cap) - h0, 0, None)
    extra = np.where(d["builder_plan"].values != PLANS[0], extra, 0)
    t = scn.target_conversion
    a = t * h0.sum() / max((1 - t) * extra.sum(), 1e-9)       # new / (old + new) = t at first-year survival
    return float(min(a, 1.0))


def run_forecast(scn, params=None, model=None, sq=None, d=None):
    """Expected redevelopments and homes per year, reform vs. status quo."""
    if params is None:
        params, _, _ = fit_hazard(model, sq)
    d = lot_table(scn, model, sq) if d is None else d
    adoption = scn.adoption if scn.adoption is not None else calibrate_adoption(scn, params, d)
    h0 = annual_hazard(d["m_sq"].values, params, cap=scn.hazard_cap)
    h_best = annual_hazard(d["m_best"].values, params, cap=scn.hazard_cap)
    owner = np.where(d["owner_eligible"].values, scn.owner_rate, 0.0)
    plan = d["builder_plan"].values
    k = d["lots"].values
    n_cot = d["keep_new_cottages"].values

    alive_sq = np.ones(len(d))
    alive_ref = np.ones(len(d))
    cum = {k: np.zeros(len(d)) for k in ["large", "split", "keep_builder", "keep_owner", "sq_large"]}
    rows = []
    for i, year in enumerate(YEARS):
        r = scn.ramp[min(i, len(scn.ramp) - 1)] * adoption
        r_owner = scn.ramp[min(i, len(scn.ramp) - 1)]
        # status quo
        sq_events = alive_sq * h0
        alive_sq -= sq_events
        # reform: builders choose the best plan; the extra pull of new plans phases in
        h_builder = h0 + r * np.clip(h_best - h0, 0, None)
        h_owner = r_owner * owner
        h_total = 1 - (1 - h_builder) * (1 - h_owner)
        events = alive_ref * h_total
        builder_share = np.where(h_total > 0, h_builder / np.maximum(h_total, 1e-12), 0)
        b_events, o_events = events * builder_share, events * (1 - builder_share)
        alive_ref -= events
        # builder events take the best plan only once the reform effect is in (else one large house)
        new_plan_share = np.where(h_builder > 0, r * np.clip(h_best - h0, 0, None) / np.maximum(h_builder, 1e-12), 0)
        is_new = plan != PLANS[0]
        b_large = b_events * np.where(is_new, 1 - new_plan_share, 1)
        b_new = b_events * np.where(is_new, new_plan_share, 0)
        cum["large"] += b_large
        cum["split"] += b_new * (plan == PLANS[1])
        cum["keep_builder"] += b_new * (plan == PLANS[2])
        cum["keep_owner"] += o_events
        cum["sq_large"] += sq_events
        split_lots = (b_new * (plan == PLANS[1])).sum()
        keep_lots_builder = (b_new * (plan == PLANS[2])).sum()
        keep_lots_owner = o_events.sum()
        rows.append({
            "year": year,
            "status_quo_redevelopments": sq_events.sum(),
            "status_quo_new_houses": sq_events.sum(),
            "large_house_redevelopments": b_large.sum(),
            "split_lots": split_lots,
            "split_homes": (b_new * (plan == PLANS[1]) * k).sum(),
            "keep_lots_builder": keep_lots_builder,
            "keep_lots_owner": keep_lots_owner,
            "cottages": ((b_new * (plan == PLANS[2])) + o_events) @ n_cot,
        })
    out = pd.DataFrame(rows).set_index("year")
    out["new_homes_reform"] = out["large_house_redevelopments"] + out["split_homes"] + out["cottages"]
    out["homes_demolished_reform"] = out["large_house_redevelopments"] + out["split_lots"]
    out["net_new_homes_reform"] = out["new_homes_reform"] - out["homes_demolished_reform"]
    out["net_new_homes_status_quo"] = 0.0          # one house replaces one house
    out["small_format_homes"] = out["split_homes"] + out["cottages"]
    out["small_format_share_of_new_homes"] = 100 * out["small_format_homes"] / out["new_homes_reform"]
    out["builder_conversion_share"] = 100 * (out["split_lots"] + out["keep_lots_builder"]) / (
        out["large_house_redevelopments"] + out["split_lots"] + out["keep_lots_builder"])
    out.attrs["adoption"] = adoption
    d = d.copy()
    for k, v in cum.items():
        d[f"exp_{k}"] = v                       # expected redevelopments of each kind, 2026-35
    return out, d


def scenario_forecasts(model=None, sq=None):
    model = model or F.fit_price_model()
    sq = sq or F.status_quo_house_model()
    params, _, _ = fit_hazard(model, sq)
    results = {name: run_forecast(scn, params, model, sq) for name, scn in SCENARIOS.items()}
    return results, params


def durham_transfer(status_quo_redevelopments, homes_per_split=2.3,
                    shares=(0.050, 0.067, 0.141, 0.126, 0.104, 0.106)):
    """Small-format homes if Arlington's redevelopment flow converted at Durham's post-reform pace.

    shares: Durham small-house share of new single-family permits in years 1-6 after EHC (2020-25).
    """
    s = list(shares) + [shares[-1]] * (len(YEARS) - len(shares))
    flow = np.asarray(status_quo_redevelopments)
    lots = flow * np.array(s[:len(flow)])
    return pd.DataFrame({"converted_lots": lots, "small_format_homes": lots * homes_per_split,
                         "net_new_homes": lots * (homes_per_split - 1)}, index=YEARS)


# =============================================================================
# PRICES OF THE FORECAST HOMES (2026 dollars)
# =============================================================================
AFFORD_2026 = core.AffordabilityParams(tax_rate=B.TAX_RATE)


def forecast_prices(scn, model=None, sq=None, d=None, weights=None):
    """Price distribution of each kind of home the reform would produce, in 2026 dollars.

    If d comes from run_forecast (has exp_* columns), lots are weighted by how many of each
    kind of home the forecast expects there in 2026-35; otherwise every lot counts once.
    """
    model = model or F.fit_price_model()
    factor, growth = price_2026_factor(model)
    d = lot_table(scn, model, sq) if d is None else d
    rows = []
    has_w = "exp_split" in d
    keep_w = (d["exp_keep_builder"] + d["exp_keep_owner"]) if has_w else None
    groups = {
        "New small house (tear down + 2–3)": (d["builder_plan"].eq(PLANS[1]), d["small_unit_price"], 1200,
                                              d["exp_split"] * d["lots"] if has_w else None),
        "New cottage (house kept)": (d["owner_eligible"], d["cottage_price"], 1200,
                                     keep_w * d["keep_new_cottages"] if has_w else None),
        "Kept house on its smaller lot": (d["owner_eligible"], d["kept_house_value"], d["above_grade_sqft"],
                                          keep_w if has_w else None),
        "New large house (status quo)": (d["m_sq"] > -0.2 if not has_w else d["exp_sq_large"] > 0, d["sq_revenue"],
                                         d["sq_sqft"], d["exp_sq_large"] if has_w else None),
    }
    th = core.ami_price_thresholds({2026: AMI_2026}, {2026: MORTGAGE_RATE_2026}, AFFORD_2026, [2026]).loc[2026]
    for name, (mask, price, sqft, wts) in groups.items():
        p = (price[mask] * factor).dropna()
        sq_ft = (sqft[mask] if hasattr(sqft, "__len__") else pd.Series(sqft, index=p.index)).reindex(p.index)
        w = wts.reindex(p.index).fillna(0) if wts is not None else pd.Series(1.0, index=p.index)
        if w.sum() == 0 or p.empty:
            continue
        def wq(q):
            o = np.argsort(p.values); cw = np.cumsum(w.values[o]) / w.values.sum()
            return float(p.values[o][np.searchsorted(cw, q)])
        income = p / core.max_affordable_price(1, MORTGAGE_RATE_2026, AFFORD_2026)
        rows.append({
            "home": name, "lots": int(mask.sum()), "expected_homes_2026_35": float(w.sum()) if wts is not None else np.nan,
            "p25": wq(0.25), "median": wq(0.5), "p75": wq(0.75),
            "median_per_sqft": float(np.nanmedian(p / sq_ft)),
            "median_income_needed": wq(0.5) / core.max_affordable_price(1, MORTGAGE_RATE_2026, AFFORD_2026),
            "median_pct_ami": 100 * wq(0.5) / core.max_affordable_price(1, MORTGAGE_RATE_2026, AFFORD_2026) / AMI_2026,
            "share_affordable_120pct_ami": float(100 * np.average(p <= th["max_price_120pct"], weights=w)),
        })
    return pd.DataFrame(rows).set_index("home"), th, factor, growth


def price_scenarios_2026(model=None, sq=None, rates=(5.5, MORTGAGE_RATE_2026, 7.5)):
    """Median 2026-dollar price of a new 1,200 sq ft small house and cottage under each price
    scenario, and the household income / %AMI it needs at several mortgage rates."""
    model = model or F.fit_price_model()
    factor, _ = price_2026_factor(model)
    rows = []
    for price in ["no discount", "central", "townhouse discount"]:
        d = lot_table(Scenario(price=price), model, sq)
        for name, col, mask in [("New small house (tear down + 2–3)", "small_unit_price", d["lots"] >= 2),
                                ("New cottage (house kept)", "cottage_price", d["owner_eligible"])]:
            med = float(d.loc[mask, col].median() * factor)
            row = {"price scenario": price, "home": name, "median_price_2026": med}
            for r in rates:
                inc = med / core.max_affordable_price(1, r, AFFORD_2026)
                row[f"income_needed_at_{r:g}%"] = inc
                row[f"pct_ami_at_{r:g}%"] = 100 * inc / AMI_2026
            rows.append(row)
    return pd.DataFrame(rows)


def tax_base_2035(fc_d, model=None):
    """Added assessed value (2026 dollars) and annual county tax from the forecast's homes by 2035,
    reform minus status quo. Assessed value ~ sale price / SALE_TO_ASSESSMENT."""
    model = model or F.fit_price_model()
    factor, _ = price_2026_factor(model)
    d = fc_d
    to_assessed = factor / F.SALE_TO_ASSESSMENT
    old_value = d["assessed_total"]
    large = d["sq_revenue"] * to_assessed
    split = d["split_revenue"] * to_assessed
    keep = (d["kept_house_value"] + d["keep_new_cottages"] * d["cottage_price"]).fillna(0) * to_assessed
    reform = ((large - old_value) * d["exp_large"] + (split - old_value) * d["exp_split"]
              + (keep - old_value) * (d["exp_keep_builder"] + d["exp_keep_owner"])).sum()
    status_quo = ((large - old_value) * d["exp_sq_large"]).sum()
    added = reform - status_quo
    return {"added_assessed_value": float(added), "added_annual_tax": float(added * B.TAX_RATE),
            "reform_value_change": float(reform), "status_quo_value_change": float(status_quo)}


# =============================================================================
# CLI
# =============================================================================
def main():
    from pathlib import Path
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    model, sq = F.fit_price_model(), F.status_quo_house_model()
    results, params = scenario_forecasts(model, sq)
    summary = {}
    for name, (fc, d) in results.items():
        fc.round(1).to_csv(out / f"forecast_{name}.csv")
        summary[name] = fc[["split_homes", "cottages", "small_format_homes", "net_new_homes_reform",
                            "status_quo_new_houses"]].sum()
    summary = pd.DataFrame(summary).T.round(0)
    summary.to_csv(out / "forecast_summary_2026_35.csv")
    prices, th, factor, growth = forecast_prices(SCENARIOS["central"], model, sq, results["central"][1])
    prices.round(0).to_csv(out / "forecast_prices_2026_dollars.csv")
    price_scenarios_2026(model, sq).round(0).to_csv(out / "small_house_prices_2026_by_scenario.csv", index=False)
    pd.DataFrame({n: tax_base_2035(d, model) for n, (_, d) in results.items()}).T.round(0).to_csv(out / "forecast_tax_base_2035.csv")
    pd.set_option("display.width", 200)
    print("2026-2035 totals by scenario:\n", summary.to_string())
    print(f"\nPrices in 2026 dollars (factor {factor:.3f}, growth {growth:.1%}):\n", prices.round(0).to_string())


if __name__ == "__main__":
    main()
