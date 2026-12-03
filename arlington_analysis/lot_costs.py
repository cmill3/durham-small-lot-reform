"""
Per-lot cost breakdown: McMansion vs. 3 new homes vs. keep the bungalow + 2 cottages
====================================================================================
Splits each plan's cost into ACQUISITION (buying the existing property) and the
costs of building on it, all in 2026 dollars, so plans can be compared lot by lot
and per home.

Plans (same lot):
  * mcmansion     buy, demolish, build ONE new house sized like Arlington's recent new
                  houses for that lot size (status quo)
  * three_homes   buy, demolish, subdivide into 3 lots, build three 1,200 sq ft houses
  * keep_plus_two buy, keep the existing house on a smaller lot, subdivide, build two
                  1,200 sq ft cottages beside it (no demolition)
  * owner_plus_two  the same, by an owner who already lives there: no purchase, no resale

Cost items (from proforma.CostParams, revealed-cost scenario unless stated):
  acquisition    2025 assessment x SALE_TO_ASSESSMENT x (1 + market growth to 2026)
  demolition     flat, per teardown
  construction   hard cost/sq ft x (above-grade + basement share x finished basement);
                 small houses +11%/sq ft
  soft           share of hard cost (design, permits, financing, carry)
  site           per house (utilities, driveway, stormwater)
  subdivision    per split (survey, plat, engineering, legal)
  builder margin share of sale revenue (the builder's profit; zero for the owner case)
Development costs are inflated from the 2023-25 cost basis to 2026 by COST_TO_2026.

Geometry: three_homes needs a lot that splits into 3 legal lots (capacity.split_capacity);
keep_plus_two needs room for two 25 ft cottage lots beside the house
(capacity.keep_and_add_capacity), which only wide lots have.
"""
import numpy as np
import pandas as pd

import capacity as cap
import forecast as FC
import proforma as F
import reform_core as core

COST_TO_2026 = 1.045        # construction costs, 2023-25 basis -> 2026 (~3%/yr; edit)
PLANS = ["mcmansion", "three_homes", "keep_plus_two", "owner_plus_two"]
PLAN_LABELS = {"mcmansion": "One large house (McMansion)", "three_homes": "Tear down + 3 new homes",
               "keep_plus_two": "Keep bungalow + 2 new (builder buys)",
               "owner_plus_two": "Keep bungalow + 2 new (owner, no purchase)"}
ITEMS = ["acquisition", "demolition", "construction", "soft", "site", "subdivision", "shared_drive", "builder_margin"]


def lot_cost_table(cost_name="revealed", price="central", model=None, sq=None, min_lot=cap.MIN_LOT_SQFT,
                   shared_drive=False):
    """One row per (lot, plan) with every cost item, revenue and per-home figures, 2026 dollars."""
    model = model or F.fit_price_model()
    sq = sq or F.status_quo_house_model()
    td, _, _ = F.townhouse_discount(model)
    disc = {"no discount": 1.0, "central": (1 + td) / 2, "townhouse discount": td}[price]
    c = F.cost_scenarios()[cost_name]
    price_factor, growth = FC.price_2026_factor(model)
    d = F.run_proforma(min_lot=min_lot, cost=c, small_lot_discount=disc, model=model, sq=sq, shared_drive=shared_drive)
    lot = d["lot_area"].values
    nb = d["neighborhood"].values
    acq = d["assessed_total"].values * F.SALE_TO_ASSESSMENT * (1 + growth)
    k = cap.MAX_LOTS                                                        # 3
    hard_psf, small_psf = c.hard_cost_psf * COST_TO_2026, c.hard_cost_psf * (1 + c.small_house_cost_premium) * COST_TO_2026
    fixed = COST_TO_2026

    rows = []
    # one large house
    above, bsmt = F.status_quo_size(lot, sq)
    rev = F.predict_price(model, above, lot, nb, bsmt) * price_factor
    hard = hard_psf * (above + c.basement_cost_share * bsmt)
    rows.append(pd.DataFrame({
        "plan": "mcmansion", "homes": 1, "new_homes": 1, "kept_house_value": 0.0, "revenue": rev,
        "acquisition": acq, "demolition": c.demolition * fixed, "construction": hard,
        "soft": c.soft_cost_share * hard, "site": c.site_work_per_house * fixed, "subdivision": 0.0,
        "builder_margin": c.margin * rev, "house_sqft": above}))
    # tear down + 3
    unit = F.predict_price(model, F.SMALL_HOUSE_SQFT, lot / k, nb) * disc * price_factor
    hard3 = k * small_psf * F.SMALL_HOUSE_SQFT
    on_drive = (d["layout"] == "shared drive").values & (d["lots"].values >= 3)
    rev3 = unit * (k - np.where(on_drive, k - 1, 0) * F.REAR_LOT_DISCOUNT)
    drive3 = np.where(on_drive, (F.SHARED_DRIVE_COST_PER_FT * d["depth_ft"].values * (k - 1) / k
                                 + F.SHARED_DRIVE_FIXED + F.REAR_HOUSE_SPRINKLER * (k - 1)) * fixed, 0.0)
    rows.append(pd.DataFrame({
        "plan": "three_homes", "homes": k, "new_homes": k, "kept_house_value": 0.0, "revenue": rev3,
        "acquisition": acq, "demolition": c.demolition * fixed, "construction": hard3,
        "soft": c.soft_cost_share * hard3, "site": k * c.site_work_per_house * fixed,
        "subdivision": c.subdivision_cost * fixed, "shared_drive": drive3, "builder_margin": c.margin * rev3,
        "layout": d["layout"].values, "house_sqft": F.SMALL_HOUSE_SQFT}))
    # keep + 2 (builder buys and resells the kept house) and owner version
    beta = model.params["log_lot"]
    kept_value = acq * (d["kept_lot_sqft"].values / lot) ** beta
    cot = F.predict_price(model, F.SMALL_HOUSE_SQFT, np.nan_to_num(d["cottage_lot_sqft"].values, nan=2000).clip(2000),
                          nb) * disc * price_factor
    hard2 = 2 * small_psf * F.SMALL_HOUSE_SQFT
    for plan, buys in [("keep_plus_two", True), ("owner_plus_two", False)]:
        rows.append(pd.DataFrame({
            "plan": plan, "homes": 3, "new_homes": 2,
            "kept_house_value": kept_value * ((1 - F.RESALE_COST) if buys else 1),
            "revenue": cot * 2, "acquisition": acq if buys else 0.0, "demolition": 0.0, "construction": hard2,
            "soft": c.soft_cost_share * hard2, "site": 2 * c.site_work_per_house * fixed,
            "subdivision": c.subdivision_cost * fixed, "builder_margin": c.margin * cot * 2,
            "house_sqft": F.SMALL_HOUSE_SQFT}))
    out = []
    for r in rows:
        r = r.copy()
        r.index = d.index
        r[cap.A.RPC] = d[cap.A.RPC].values
        r["lot_area"] = lot
        r["fits"] = {"mcmansion": np.ones(len(d), bool), "three_homes": d["lots"].values >= 3}.get(
            r["plan"].iat[0], d["keep_new_cottages"].values >= 2)
        out.append(r)
    t = pd.concat(out, ignore_index=True)
    t["shared_drive"] = t["shared_drive"].fillna(0.0) if "shared_drive" in t else 0.0
    t["development_cost"] = t[["demolition", "construction", "soft", "site", "subdivision", "shared_drive"]].sum(axis=1)
    t["total_cost"] = t["acquisition"] + t["development_cost"] + t["builder_margin"]
    t["all_in_cost_per_home"] = t["total_cost"] / t["homes"]
    t["acquisition_per_home"] = t["acquisition"] / t["homes"]
    # what each NEW home must sell for to cover all costs plus the builder margin:
    #  * builder plans: purchase + development, less what the kept house resells for
    #  * owner: development + the value the owner's house loses on its smaller lot
    owner = t["plan"].eq("owner_plus_two")
    value_lost = np.where(owner, np.tile(acq, 1)[np.arange(len(t)) % len(d)] - t["kept_house_value"], 0)
    t["owner_house_value_lost"] = value_lost
    net_cost = np.where(owner, t["development_cost"] + value_lost,
                        t["acquisition"] + t["development_cost"] - t["kept_house_value"])
    t["break_even_price_per_new_home"] = net_cost / t["new_homes"] / (1 - c.margin)
    t["predicted_price_per_new_home"] = t["revenue"] / t["new_homes"]
    t["profit_after_margin"] = t["revenue"] + t["kept_house_value"] - t["total_cost"]
    return t


def matched_summary(t):
    """Median of each item on lots where ALL plans fit (apples to apples)."""
    ok = t[t["fits"]].groupby(cap.A.RPC)["plan"].nunique()
    lots = ok[ok == len(PLANS)].index
    m = t[t[cap.A.RPC].isin(lots)]
    cols = ITEMS + ["development_cost", "total_cost", "homes", "new_homes", "kept_house_value", "revenue",
                    "all_in_cost_per_home", "acquisition_per_home", "break_even_price_per_new_home",
                    "predicted_price_per_new_home", "profit_after_margin", "lot_area"]
    s = m.groupby("plan")[cols].median().reindex(PLANS)
    s.attrs["lots"] = len(lots)
    return s


def own_pool_summary(t):
    """Median of each item on each plan's own set of lots where it fits."""
    cols = ITEMS + ["development_cost", "total_cost", "homes", "kept_house_value", "revenue",
                    "all_in_cost_per_home", "acquisition_per_home", "break_even_price_per_new_home",
                    "predicted_price_per_new_home", "lot_area"]
    g = t[t["fits"]].groupby("plan")
    s = g[cols].median().reindex(PLANS)
    s["lots"] = g.size().reindex(PLANS)
    return s


def income_needed(price):
    return price / core.max_affordable_price(1, FC.MORTGAGE_RATE_2026, FC.AFFORD_2026)


def cost_scenario_comparison(model=None, sq=None):
    """Matched-lot medians under each construction-cost scenario."""
    model = model or F.fit_price_model()
    sq = sq or F.status_quo_house_model()
    rows = []
    for cname in ["revealed", "midpoint", "consultant"]:
        s = matched_summary(lot_cost_table(cname, model=model, sq=sq))
        for plan in PLANS:
            r = s.loc[plan]
            rows.append({"cost scenario": cname, "plan": PLAN_LABELS[plan], "development_cost": r.development_cost,
                         "total_cost": r.total_cost, "all_in_cost_per_home": r.all_in_cost_per_home,
                         "break_even_price_per_new_home": r.break_even_price_per_new_home,
                         "predicted_price_per_new_home": r.predicted_price_per_new_home})
    return pd.DataFrame(rows)


def main():
    from pathlib import Path
    out = Path(__file__).resolve().parent / "outputs"
    out.mkdir(exist_ok=True)
    t = lot_cost_table()
    ms, op = matched_summary(t), own_pool_summary(t)
    ms.round(0).to_csv(out / "lot_costs_matched_lots.csv")
    op.round(0).to_csv(out / "lot_costs_own_pools.csv")
    pd.set_option("display.width", 220)
    print(f"Matched lots (all plans fit): {ms.attrs['lots']}")
    print(ms[ITEMS + ["total_cost", "all_in_cost_per_home", "break_even_price_per_new_home", "predicted_price_per_new_home"]].round(-3).T.to_string())


if __name__ == "__main__":
    main()
