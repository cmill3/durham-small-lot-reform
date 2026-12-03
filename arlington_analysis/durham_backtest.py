"""
Durham backtest (forecast plan, Step 7)
=======================================
Would the Arlington pipeline, run in Durham with only pre-2020 information, have
predicted what Durham's EHC small-lot option actually produced in 2020-25?

Durham's data can't support an exact replay: the parcel layer shows today's lots (post-
split), has no year built, and keeps only each parcel's latest sale. So the backtest
tests the pieces of the forecast that carry the most weight:

  B1 Price   fit the hedonic model on 2015-19 Durham sales only, calibrate the small-lot
             discount on pre-2020 Durham townhouses (exactly as for Arlington), and predict
             the actual 2020-25 first-sale prices of small houses on small lots.
               * "real-time": market growth extrapolated from the 2015-19 trend (what a
                 2019 analyst would have had to assume)
               * "market known": actual market growth from an existing-home price index,
                 isolating the model's own error
  B2 Volume  apply the Arlington scenario rules (conversion share of builder redevelopments)
             to Durham's pre-2020 infill flow in the EHC-eligible zones and compare with the
             small houses actually permitted there in 2020-25.
  B3 Ramp    Durham's actual year-by-year phase-in vs. the forecast's assumed ramp.
  B4 Where   do pre-2020 neighborhood traits that drive the pro forma (land value per sq ft,
             lot sizes, prior infill) rank the tracts where small houses actually went?

Eligible zones = Durham's urban-tier residential districts where the small-lot option
applies (ELIGIBLE_ZONES).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))           # durham_small_homes lives one folder up
import durham_small_homes as D                  # noqa: E402

ELIGIBLE_ZONES = ["RU-5", "RU-5(2)", "RU-M", "RS-M", "RS-8"]
FIT_YEARS = (2015, 2019)
TEST_YEARS = (2020, 2025)
SQFT_PER_ACRE = 43_560


# =============================================================================
# DATA
# =============================================================================
def durham_sales():
    """Durham single-family market sales (latest sale per parcel) with size, lot, area and 'new' flag."""
    p = D.load_parcel_points()
    p = p[p["LAND_CLASS"].eq("RES/ 1-FAMILY") & p["market_sale"] & p["HEATED_AREA"].between(500, 8000)].copy()
    p["lot_sqft"] = p["CALCULATED_ACRES"] * SQFT_PER_ACRE
    p = p[p["lot_sqft"].between(1000, 200_000)]
    # new houses: the parcel's latest sale is its first sale after a new single-family CO
    sales = D.load_permit_sales()
    first = sales[sales["first_sale"] & sales["BLD_Type"].eq("Single Family House")][["PIN", "sale_date"]]
    first = first.rename(columns={"sale_date": "first_sale_date"})
    p = p.merge(first, on="PIN", how="left")
    p["new"] = p["first_sale_date"].notna() & (p["first_sale_date"] == p["sale_date"])
    # drop parcels rebuilt after their sale (today's heated area isn't what sold)
    built = D.load_new_residential().merge(D.load_permit_parcels()[["PermitNum", "PIN"]], on="PermitNum")
    built = built[built["completed"]].groupby("PIN")["CO_SIGNOFF_DATE"].max()
    p["last_co"] = p["PIN"].map(built)
    p = p[p["new"] | p["last_co"].isna() | (p["last_co"] < p["sale_date"])]
    p["qtr"] = p["sale_date"].dt.year.astype(str) + "Q" + p["sale_date"].dt.quarter.astype(str)
    p["log_price"] = np.log(p["sale_price"])
    p["log_sqft"] = np.log(p["HEATED_AREA"])
    p["log_lot"] = np.log(p["lot_sqft"])
    p["nbhd"] = p["VCS"].astype(str)
    return p


def fit_price_model(sales, years=FIT_YEARS, exclude_new=False):
    import statsmodels.formula.api as smf
    d = sales[sales["sale_year"].between(*years)]
    if exclude_new:
        d = d[~d["new"]]
    m = smf.ols("log_price ~ log_sqft + log_lot + new + C(nbhd) + C(qtr)", d).fit(cov_type="HC1")
    m._nbhds = set(d["nbhd"])
    return m


def predict(model, sqft, lot, nbhd, qtr, new=True):
    x = pd.DataFrame({"log_sqft": np.log(np.asarray(sqft, float)), "log_lot": np.log(np.asarray(lot, float)),
                      "nbhd": pd.Series(nbhd).astype(str).values, "qtr": qtr, "new": new})
    fe = {k.split("[T.")[1].rstrip("]"): v for k, v in model.params.items() if k.startswith("C(nbhd)")}
    modal = min(fe, key=lambda k: abs(fe[k] - np.median(list(fe.values()))))
    x.loc[~x["nbhd"].isin(model._nbhds), "nbhd"] = modal
    smear = np.mean(np.exp(model.resid))
    return np.exp(model.predict(x)).values * smear


def quarter_index(model):
    fe = {k.split("[T.")[1].rstrip("]"): v for k, v in model.params.items() if k.startswith("C(qtr)")}
    return pd.Series(fe).sort_index()


def _with_vcs(df):
    vcs = D.load_parcel_points().drop_duplicates("PIN").set_index("PIN")["VCS"]
    return df.assign(VCS=df["PIN"].map(vcs))


# =============================================================================
# B1 PRICE
# =============================================================================
def townhouse_discount(model, sales_tbl, years=FIT_YEARS):
    """Median actual / predicted for pre-2020 new townhouse first sales (detached model)."""
    s = D.load_permit_sales()
    th = _with_vcs(s[s["first_sale"] & s["sale_group"].eq("Townhouses") & s["sale_year"].between(*years)].copy())
    th = th[th["HEATED_AREA"].gt(500) & th["CALCULATED_ACRES"].gt(0)]
    th["lot"] = th["CALCULATED_ACRES"] * SQFT_PER_ACRE
    q = th["sale_date"].dt.year.astype(str) + "Q" + th["sale_date"].dt.quarter.astype(str)
    pred = predict(model, th["HEATED_AREA"], th["lot"], th["VCS"], q.values)
    return float(np.median(th["sale_price"].values / pred)), len(th)


def price_backtest():
    """Predicted vs. actual first-sale prices of small houses on small lots, 2020-25."""
    sales_tbl = durham_sales()
    m_pre = fit_price_model(sales_tbl, FIT_YEARS)
    td, n_th = townhouse_discount(m_pre, sales_tbl)
    discounts = {"no discount": 1.0, "central": (1 + td) / 2, "townhouse discount": td}

    # market index: existing-home sales only (so small houses don't price themselves), 2015-25
    m_all = fit_price_model(sales_tbl, (FIT_YEARS[0], TEST_YEARS[1]), exclude_new=True)
    idx_all = quarter_index(m_all)
    idx_pre = quarter_index(m_pre)
    last_q = f"{FIT_YEARS[1]}Q4"
    # 2015-19 trend, per year, from annual means of the pre-period quarter effects
    ann = idx_pre.groupby(idx_pre.index.str[:4]).mean()
    trend = float(np.polyfit(ann.index.astype(int), ann.values, 1)[0])

    s = D.load_permit_sales()
    t = _with_vcs(s[s["first_sale"] & s["sale_group"].eq(D.SMALL_LABEL) & s["sale_year"].between(*TEST_YEARS)].copy())
    t = t[t["small_lot"] & t["HEATED_AREA"].gt(400) & t["CALCULATED_ACRES"].gt(0)]
    t["lot"] = t["CALCULATED_ACRES"] * SQFT_PER_ACRE
    t["qtr"] = t["sale_date"].dt.year.astype(str) + "Q" + t["sale_date"].dt.quarter.astype(str)
    base = predict(m_pre, t["HEATED_AREA"], t["lot"], t["VCS"], last_q)          # 2019 Q4 level
    years_ahead = (t["sale_date"] - pd.Timestamp(f"{FIT_YEARS[1]}-11-15", tz="UTC")).dt.days / 365.25
    t["growth_realtime"] = np.exp(trend * years_ahead)
    known = idx_all.reindex(t["qtr"]).values - idx_all.get(last_q, np.nan)
    t["growth_known"] = np.exp(known)
    rows = []
    for name, disc in discounts.items():
        for g in ["realtime", "known"]:
            pred = base * disc * t[f"growth_{g}"].values
            err = pred / t["sale_price"].values - 1
            rows.append({"price scenario": name, "market growth": "real-time (2015–19 trend)" if g == "realtime" else "known",
                         "median_error_pct": 100 * np.median(err),
                         "median_abs_error_pct": 100 * np.median(np.abs(err)),
                         "within_15pct": 100 * np.mean(np.abs(err) <= 0.15),
                         "median_predicted": float(np.median(pred)), "median_actual": float(t["sale_price"].median())})
            t[f"pred_{name}_{g}"] = pred
    return pd.DataFrame(rows), t, {"townhouse_discount": td, "townhouse_n": n_th, "trend_per_year": trend,
                                    "discounts": discounts, "fit_sales": int(m_pre.nobs), "r2": m_pre.rsquared}


# =============================================================================
# B2 VOLUME, B3 RAMP
# =============================================================================
def actual_small_homes():
    """Small houses on small lots permitted in the eligible zones, by permit year."""
    new = D.load_new_residential().merge(D.load_permit_parcels()[["PermitNum", "ZONING"]], on="PermitNum", how="left")
    e = new[new["ZONING"].isin(ELIGIBLE_ZONES)]
    sf = e[e["BLD_Type"].eq("Single Family House")]
    sf = sf.assign(small_small=sf["small_house"] & sf["small_lot"])
    g = sf.groupby("year")
    return pd.DataFrame({"new_sf_houses": g.size(), "small_houses_small_lots": g["small_small"].sum()}).loc[2010:TEST_YEARS[1]]


def volume_backtest(ramp=(0.25, 0.5, 0.75, 1.0), homes_per_split=2.3):
    """Scenario rules (conversion share of builder redevelopments) applied to Durham's 2014-19 infill flow."""
    act = actual_small_homes()
    pre_flow = act.loc[2014:2019, "new_sf_houses"].mean()
    pre_small = act.loc[2014:2019, "small_houses_small_lots"].mean()     # already-small builds before EHC
    years = list(range(TEST_YEARS[0], TEST_YEARS[1] + 1))
    r = np.array([ramp[min(i, len(ramp) - 1)] for i in range(len(years))])
    out = pd.DataFrame(index=years)
    out["actual"] = act.reindex(years)["small_houses_small_lots"].values
    for name, share in [("low (10%)", 0.10), ("central (20%)", 0.20), ("Durham-like (12%)", 0.12)]:
        out[name] = pre_small + r * share * pre_flow * homes_per_split
    out.attrs.update(pre_flow=pre_flow, pre_small=pre_small)
    return out


# =============================================================================
# B4 WHERE
# =============================================================================
def location_backtest():
    """Rank tracts by pre-2020 traits the pro forma rewards and compare with where small houses went."""
    from scipy.stats import spearmanr
    p = D.load_parcel_points()
    tracts = D.load_tracts()
    sf = p[p["LAND_CLASS"].eq("RES/ 1-FAMILY") & p["ZONING"].isin(ELIGIBLE_ZONES)].copy()
    sf["lot_sqft"] = sf["CALCULATED_ACRES"] * SQFT_PER_ACRE
    import geopandas as gpd
    pts = gpd.GeoDataFrame(sf, geometry=gpd.points_from_xy(sf["x"], sf["y"]), crs=D.CRS_FEET).to_crs(4326)
    j = gpd.sjoin(pts, tracts[["GEOID", "geometry"]], predicate="within")
    # pre-2020 sales only for land value per sq ft
    sales_tbl = durham_sales()
    pre = sales_tbl[sales_tbl["sale_year"].between(*FIT_YEARS) & ~sales_tbl["new"]]
    pre_ppsf = pre.groupby("PIN")["sale_price"].first() / pre.groupby("PIN")["lot_sqft"].first()
    j["pre_price_per_lot_sqft"] = j["PIN"].map(pre_ppsf)
    g = j.groupby("GEOID")
    feat = pd.DataFrame({
        "eligible_lots": g.size(),
        "splittable_lots": g["lot_sqft"].apply(lambda s: (s >= 4000).sum()),
        "pre_price_per_lot_sqft": g["pre_price_per_lot_sqft"].median(),
    })
    new = D.load_new_residential().merge(D.load_permit_parcels()[["PermitNum", "ZONING"]], on="PermitNum", how="left")
    pre_infill = new[new["BLD_Type"].eq("Single Family House") & new["year"].between(2014, 2019)
                     & new["ZONING"].isin(ELIGIBLE_ZONES) & new["lon"].notna()]
    post = new[new["small_house"] & new["small_lot"] & new["year"].between(*TEST_YEARS)
               & new["ZONING"].isin(ELIGIBLE_ZONES) & new["lon"].notna()]
    for name, df in [("pre_infill_2014_19", pre_infill), ("actual_small_2020_25", post)]:
        pts2 = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df["lon"], df["lat"]), crs=4326)
        feat[name] = gpd.sjoin(pts2, tracts[["GEOID", "geometry"]], predicate="within").groupby("GEOID").size()
    feat = feat.fillna(0)
    feat = feat[feat["eligible_lots"] >= 50]
    # pro forma-style score: splittable lots x land value (splits pay most where land is dear)
    feat["score"] = feat["splittable_lots"] * feat["pre_price_per_lot_sqft"].fillna(feat["pre_price_per_lot_sqft"].median())
    rho = {c: spearmanr(feat[c], feat["actual_small_2020_25"]).correlation
           for c in ["score", "splittable_lots", "pre_price_per_lot_sqft", "pre_infill_2014_19"]}
    top = feat.nlargest(10, "score").index
    share_top = feat.loc[top, "actual_small_2020_25"].sum() / feat["actual_small_2020_25"].sum()
    return feat, rho, share_top


def price_diagnostics(t=None):
    """Why the price backtest misses: error by sale year, and the same test on existing small houses."""
    if t is None:
        _, t, _ = price_backtest()
    t = t.copy()
    t["err"] = t["pred_central_known"] / t["sale_price"] - 1
    by_year = t.groupby("sale_year")["err"].median()
    s = durham_sales()
    m = fit_price_model(s)
    idx = quarter_index(fit_price_model(s, (FIT_YEARS[0], TEST_YEARS[1]), exclude_new=True))
    post = s[s["sale_year"].between(*TEST_YEARS) & ~s["new"] & s["HEATED_AREA"].le(1300)]
    base = predict(m, post["HEATED_AREA"], post["lot_sqft"], post["nbhd"], f"{FIT_YEARS[1]}Q4", new=False)
    g = np.exp(idx.reindex(post["qtr"]).values - idx[f"{FIT_YEARS[1]}Q4"])
    existing_err = float(np.nanmedian(base * g / post["sale_price"].values - 1))
    return by_year, existing_err, len(post)


def scorecard():
    """One-table summary of the backtest."""
    pr, t, info = price_backtest()
    vol = volume_backtest()
    _, rho, share_top = location_backtest()
    by_year, existing_err, n_ex = price_diagnostics(t)
    c = pr[(pr["price scenario"] == "central") & (pr["market growth"] == "known")].iloc[0]
    rt = pr[(pr["price scenario"] == "central") & (pr["market growth"].str.startswith("real"))].iloc[0]
    rows = [
        ("Price: new small houses, market growth known", f"{c.median_error_pct:+.0f}% median error (predicted ${c.median_predicted/1e3:,.0f}k vs. actual ${c.median_actual/1e3:,.0f}k)"),
        ("Price: same, real-time growth (2015–19 trend)", f"{rt.median_error_pct:+.0f}% median error"),
        ("Price: existing small houses, market known", f"{100 * existing_err:+.0f}% (n={n_ex:,})"),
        ("Price: 2020 vs. 2021–25 small-house error", f"{100 * by_year.get(2020, np.nan):+.0f}% in 2020, {100 * by_year.loc[2021:].median():+.0f}% after"),
        ("Townhouse discount measured pre-2020", f"{info['townhouse_discount']:.2f} (n={info['townhouse_n']:,}), i.e. no discount"),
        ("Volume: central rule (20%) vs. actual, 2020–25", f"{vol['central (20%)'].sum():,.0f} predicted vs. {vol['actual'].sum():,.0f} actual ({100 * (vol['central (20%)'].sum() / vol['actual'].sum() - 1):+.0f}%)"),
        ("Volume: low rule (10%)", f"{vol['low (10%)'].sum():,.0f} predicted ({100 * (vol['low (10%)'].sum() / vol['actual'].sum() - 1):+.0f}%)"),
        ("Ramp: year actual pace plateaued", "year 3 (2022) vs. year 4 assumed"),
        ("Where: rank correlation, splittable lots vs. actual by tract", f"{rho['splittable_lots']:.2f}"),
        ("Where: top-10 tracts by pro forma score, share of actual", f"{100 * share_top:.0f}%"),
    ]
    return pd.DataFrame(rows, columns=["test", "result"]).set_index("test")
