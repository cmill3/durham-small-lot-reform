"""
Where does small-lot development happen? A hexagon-level model for Durham
=========================================================================
Unit of analysis: H3 resolution-9 hexagons (about 0.1 sq km, ~175 m edge) inside the City
of Durham that hold at least MIN_HOMES existing single-family homes. Parcels can't be the
unit because the small-lot option works by splitting lots: the parcel that gets developed
disappears from today's parcel layer and is replaced by its children.

Outcome: post-reform (permit issued Oct 2019-2025) small houses on small lots in the hex
(durham_small_homes definitions).

Features describe the existing housing stock and location, built from parcels that have
had no new-construction permit since 2008 ("existing homes"), so they reflect what was
there before the reform rather than what the reform produced:

  lot size           median lot, share of lots >= 4,000 sq ft (splittable into two
                     2,000 sq ft lots), share >= 10,000 sq ft
  land price         median assessed land value per sq ft (2025 revaluation)
  teardown pressure  median improvement-to-land value ratio (low = building is worth
                     little relative to the land)
  zoning             share of existing homes zoned urban residential (RU-5, RU-5(2), RU-M),
                     RS-M, RS-8/RS-10, RS-20/RR
  location           miles to downtown; transit + walk jobs reachable in 45 minutes and
                     walk minutes to the nearest stop (durham_access, r5py)
  neighbourhood      tract median household income and population density (ACS 2020-24)
  momentum           small-format permits in the hex in 2015-19 (before the reform)
  neighbours         the same momentum and urban-zoning share in the six surrounding hexes
                     (spatially lagged X), since builders work across hexagon edges

Walk minutes to a stop are capped at 45 (hexes with no stop within a 45-minute walk get 45).

Models
  * Negative binomial GLM (statsmodels): incidence-rate ratios per 1 SD of each feature.
  * Gradient boosting (scikit-learn HistGradientBoostingRegressor, Poisson loss).
  * Both are scored with spatial cross-validation: folds are H3 resolution-7 parents
    (~5 sq km), so a model is never tested on hexes next to ones it trained on. Ordinary
    random K-fold is reported alongside to show how much it would overstate skill.
  * Moran's I (H3 first-ring neighbours, 999 permutations) on the outcome and on each
    model's out-of-fold residuals; local Moran (LISA) clusters for the map.

Caveats: the 2025 land values and the 2020-24 ACS partly postdate the reform, so they can
reflect development as well as attract it; the model describes association, not cause.

    python -m helpers.durham_devmodel
"""
from pathlib import Path

import geopandas as gpd
import h3
import numpy as np
import pandas as pd
from shapely.geometry import Polygon

from helpers import durham_access as acc
from helpers import durham_small_homes as dsh

H3_RES = 9
CV_RES = 7
MIN_HOMES = 10
DOWNTOWN = (35.9960, -78.9018)        # CCB Plaza, Durham
SEED = 0
HEX_CACHE = dsh.CACHE / "dev_hexes.parquet"
HEX_ACCESS_CACHE = dsh.CACHE / "hex_access.parquet"
OUT = dsh.OUTPUTS / "model"

ZONE_GROUPS = {"zone_urban": ["RU-5", "RU-5(2)", "RU-M"], "zone_rsm": ["RS-M"],
               "zone_rs8_10": ["RS-8", "RS-10"], "zone_rs20_rr": ["RS-20", "RR"]}
FEATURES = ["median_lot_sqft", "share_lot_4k", "share_lot_10k", "land_value_psf", "il_ratio",
            "zone_urban", "zone_rsm", "zone_rs8_10", "zone_rs20_rr", "miles_downtown",
            "jobs_transit_45", "walk_to_stop_min", "median_hh_income", "density_per_sqmi",
            "prior_small_format", "prior_small_format_ring1", "zone_urban_ring1"]
LABELS = {"median_lot_sqft": "Median lot size", "share_lot_4k": "Share of lots ≥ 4,000 sq ft",
          "share_lot_10k": "Share of lots ≥ 10,000 sq ft", "land_value_psf": "Land value per sq ft",
          "il_ratio": "Building-to-land value ratio", "zone_urban": "Zoned RU-5 / RU-M",
          "zone_rsm": "Zoned RS-M", "zone_rs8_10": "Zoned RS-8 / RS-10", "zone_rs20_rr": "Zoned RS-20 / RR",
          "miles_downtown": "Miles to downtown", "jobs_transit_45": "Jobs within 45 min by transit",
          "walk_to_stop_min": "Walk minutes to a stop", "median_hh_income": "Tract median income",
          "density_per_sqmi": "Tract population density", "prior_small_format": "Small-format permits 2015–19",
          "prior_small_format_ring1": "Small-format permits 2015–19, neighbouring hexes",
          "zone_urban_ring1": "Zoned RU-5 / RU-M, neighbouring hexes"}


# =============================================================================
# HEXAGON TABLE
# =============================================================================
def _cells(lat, lon, res=H3_RES):
    return [h3.latlng_to_cell(a, b, res) for a, b in zip(lat, lon)]


def existing_homes():
    """Single-family parcels in the city with no new-construction permit since 2008."""
    p = dsh.load_parcel_points()
    new_pins = set(dsh.load_permit_parcels()["PIN"].dropna())
    e = p[p.LAND_CLASS.eq(dsh.EXISTING_HOME_CLASS) & p.CITY.eq("DURHAM") & p.CALCULATED_ACRES.gt(0)
          & p.TOTAL_LAND_VALUE_ASSESSED.gt(0) & ~p.PIN.isin(new_pins)].drop_duplicates("PIN").copy()
    pts = gpd.GeoSeries(gpd.points_from_xy(e.x, e.y), crs=dsh.CRS_FEET).to_crs(4326)
    e["lon"], e["lat"] = pts.x.values, pts.y.values
    e["lot_sqft"] = e.CALCULATED_ACRES * 43_560
    e["land_psf"] = e.TOTAL_LAND_VALUE_ASSESSED / e.lot_sqft
    e["il"] = e.TOTAL_BLDG_VALUE_ASSESSED / e.TOTAL_LAND_VALUE_ASSESSED
    e["hex"] = _cells(e.lat, e.lon)
    return e


def hex_polygons(cells):
    return gpd.GeoSeries([Polygon([(b, a) for a, b in h3.cell_to_boundary(c)]) for c in cells], crs=4326)


def hex_access(hexes, refresh=False):
    """Transit/walk access from each hex centre (cached)."""
    if HEX_ACCESS_CACHE.exists() and not refresh:
        return pd.read_parquet(HEX_ACCESS_CACHE)
    a = acc.access_for_points(acc.cell_points(hexes), walk_jobs=False).rename_axis("hex").reset_index()
    a.to_parquet(HEX_ACCESS_CACHE)
    return a


def build_hexes(refresh=False):
    if HEX_CACHE.exists() and not refresh:
        return gpd.read_parquet(HEX_CACHE)
    e = existing_homes()
    g = e.groupby("hex")
    h = pd.DataFrame({
        "existing_homes": g.size(),
        "median_lot_sqft": g.lot_sqft.median(),
        "share_lot_4k": g.lot_sqft.apply(lambda x: (x >= 4_000).mean()),
        "share_lot_10k": g.lot_sqft.apply(lambda x: (x >= 10_000).mean()),
        "land_value_psf": g.land_psf.median(),
        "il_ratio": g.il.median(),
    })
    for col, zones in ZONE_GROUPS.items():
        h[col] = g.ZONING.apply(lambda z: z.isin(zones).mean())
    h = h[h.existing_homes >= MIN_HOMES]

    # outcome and pre-reform momentum
    new = dsh.load_new_residential()
    new = new[new.lon.notna()].copy()
    new["hex"] = _cells(new.lat, new.lon)
    sf = new[new.BLD_Type.eq("Single Family House")]
    post = sf[sf.ISSUE_DATE.ge(dsh.REFORM_DATE) & sf.year.le(dsh.LAST_YEAR) & sf.small_house & sf.small_lot]
    h["small_lot_houses"] = post.hex.value_counts().reindex(h.index, fill_value=0)
    pre = new[new.year.between(2015, 2018) | (new.year.eq(2019) & new.ISSUE_DATE.lt(dsh.REFORM_DATE))]
    pre_sf = (pre.BLD_Type.eq("Single Family House") & pre.small_house) | pre.BLD_Type.isin(["Accessory Dwelling", "Duplex"])
    prior = pre[pre_sf].hex.value_counts()
    h["prior_small_format"] = prior.reindex(h.index, fill_value=0)
    ring = {c: [n for n in h3.grid_disk(c, 1) if n != c] for c in h.index}
    h["prior_small_format_ring1"] = [sum(prior.get(n, 0) for n in ring[c]) for c in h.index]
    urban = h.zone_urban
    h["zone_urban_ring1"] = [np.mean([urban[n] for n in ring[c] if n in urban.index] or [np.nan]) for c in h.index]

    # location
    centres = pd.DataFrame([h3.cell_to_latlng(c) for c in h.index], index=h.index, columns=["lat", "lon"])
    h = h.join(centres)
    pts = gpd.GeoSeries(gpd.points_from_xy(h.lon, h.lat), crs=4326).to_crs(dsh.CRS_FEET)
    dt = gpd.GeoSeries(gpd.points_from_xy([DOWNTOWN[1]], [DOWNTOWN[0]]), crs=4326).to_crs(dsh.CRS_FEET).iloc[0]
    h["miles_downtown"] = pts.distance(dt).values / 5280
    h = h.join(hex_access(h.index).set_index("hex")[["jobs_transit_30", "jobs_transit_45", "walk_to_stop_min"]])
    h["walk_to_stop_min"] = h.walk_to_stop_min.fillna(45).clip(upper=45)
    tr = dsh.attach_tract(h.reset_index().rename(columns={"index": "hex"}))
    h = h.join(tr.set_index("hex")[["GEOID", "median_hh_income", "density_per_sqmi"]])
    h["cv_group"] = [h3.cell_to_parent(c, CV_RES) for c in h.index]
    h = gpd.GeoDataFrame(h.rename_axis("hex").reset_index(), geometry=hex_polygons(h.index).values, crs=4326)
    h.to_parquet(HEX_CACHE)
    return h


# =============================================================================
# SPATIAL STATISTICS
# =============================================================================
def neighbours(hexes):
    """Row-standardised first-ring H3 neighbour lists (indices into `hexes`)."""
    idx = {c: i for i, c in enumerate(hexes)}
    return [[idx[n] for n in h3.grid_disk(c, 1) if n != c and n in idx] for c in hexes]


def _lag(z, nb):
    return np.array([z[n].mean() if n else 0.0 for n in nb])


def morans_i(x, nb, permutations=999, seed=SEED):
    """Global Moran's I with a permutation p-value (row-standardised weights)."""
    z = np.asarray(x, float) - np.mean(x)
    keep = np.array([len(n) > 0 for n in nb])
    def stat(v):
        return (v[keep] * _lag(v, nb)[keep]).sum() / (v ** 2).sum()
    i = stat(z)
    rng = np.random.default_rng(seed)
    sims = np.array([stat(rng.permutation(z)) for _ in range(permutations)])
    p = (1 + (np.abs(sims - sims.mean()) >= abs(i - sims.mean())).sum()) / (permutations + 1)
    return i, p


def local_morans(x, nb, permutations=999, seed=SEED, alpha=0.05):
    """LISA quadrant labels (HH/LL/HL/LH) where significant by conditional permutation."""
    z = (np.asarray(x, float) - np.mean(x)) / np.std(x)
    lag = _lag(z, nb)
    li = z * lag
    rng = np.random.default_rng(seed)
    n = len(z)
    p = np.ones(n)
    for i in range(n):
        k = len(nb[i])
        if k == 0:
            continue
        others = np.delete(np.arange(n), i)
        sims = z[i] * np.array([z[rng.choice(others, k, replace=False)].mean() for _ in range(permutations)])
        p[i] = (1 + (np.abs(sims) >= abs(li[i])).sum()) / (permutations + 1)
    quad = np.select([(z > 0) & (lag > 0), (z < 0) & (lag < 0), (z > 0) & (lag < 0), (z < 0) & (lag > 0)],
                     ["High-High", "Low-Low", "High-Low", "Low-High"], "")
    return np.where(p < alpha, quad, "Not significant")


# =============================================================================
# MODELS
# =============================================================================
def design(h):
    X = h[FEATURES].astype(float)
    X = X.fillna(X.median())
    return X, h.small_lot_houses.astype(float).values


def fit_negbin(h):
    """Negative binomial GLM on standardised features; returns IRR table and fitted model."""
    import statsmodels.api as sm
    X, y = design(h)
    Z = (X - X.mean()) / X.std()
    m = sm.NegativeBinomial(y, sm.add_constant(Z)).fit(disp=0, maxiter=500)
    ci = m.conf_int()
    t = pd.DataFrame({"irr_per_sd": np.exp(m.params), "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
                      "p": m.pvalues}).drop(["const", "alpha"])
    t.index = [LABELS[c] for c in t.index]
    return t.sort_values("irr_per_sd"), m


def _negbin_predict(Xtr, ytr, Xte):
    import statsmodels.api as sm
    mu, sd = Xtr.mean(), Xtr.std().replace(0, 1)
    m = sm.NegativeBinomial(ytr, sm.add_constant((Xtr - mu) / sd)).fit(disp=0, maxiter=500)
    return m.predict(sm.add_constant((Xte - mu) / sd, has_constant="add"))


def _gbm():
    from sklearn.ensemble import HistGradientBoostingRegressor
    return HistGradientBoostingRegressor(loss="poisson", learning_rate=0.05, max_iter=300, max_leaf_nodes=15,
                                         min_samples_leaf=30, l2_regularization=1.0, random_state=SEED)


def cross_validate(h, n_splits=5):
    """Out-of-fold predictions for both models under spatial and random folds."""
    from sklearn.model_selection import GroupKFold, KFold
    X, y = design(h)
    splits = {"spatial (H3 res-7 blocks)": list(GroupKFold(n_splits).split(X, y, h.cv_group)),
              "random": list(KFold(n_splits, shuffle=True, random_state=SEED).split(X))}
    preds = {}
    for sname, folds in splits.items():
        for mname in ("Negative binomial", "Gradient boosting"):
            p = np.zeros(len(y))
            for tr, te in folds:
                if mname == "Negative binomial":
                    p[te] = _negbin_predict(X.iloc[tr], y[tr], X.iloc[te])
                else:
                    p[te] = _gbm().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            preds[(sname, mname)] = p
    return preds, y


def score(preds, y):
    from scipy.stats import spearmanr
    from sklearn.metrics import d2_tweedie_score
    rows = []
    for (sname, mname), p in preds.items():
        top = np.argsort(-p)[: int(np.ceil(0.1 * len(p)))]
        rows.append({"folds": sname, "model": mname,
                     "deviance explained (D²)": d2_tweedie_score(y, np.clip(p, 1e-9, None), power=1),
                     "rank correlation": spearmanr(y, p).statistic,
                     "% of houses in top-10% hexes": 100 * y[top].sum() / y.sum()})
    return pd.DataFrame(rows)


def gbm_importance(h, n_repeats=20):
    """Permutation importance (Poisson deviance) of the gradient boosting model, spatial folds."""
    from sklearn.inspection import permutation_importance
    from sklearn.model_selection import GroupKFold
    X, y = design(h)
    out = []
    for tr, te in GroupKFold(5).split(X, y, h.cv_group):
        m = _gbm().fit(X.iloc[tr], y[tr])
        r = permutation_importance(m, X.iloc[te], y[te], n_repeats=n_repeats, random_state=SEED,
                                   scoring="neg_mean_poisson_deviance")
        out.append(r.importances_mean)
    imp = pd.Series(np.mean(out, axis=0), index=[LABELS[c] for c in FEATURES])
    return imp.sort_values()


def run(refresh=False):
    OUT.mkdir(parents=True, exist_ok=True)
    h = build_hexes(refresh=refresh)
    nb = neighbours(list(h.hex))
    irr, _ = fit_negbin(h)
    preds, y = cross_validate(h)
    scores = score(preds, y)
    h["pred_gbm"] = preds[("spatial (H3 res-7 blocks)", "Gradient boosting")]
    h["pred_nb"] = preds[("spatial (H3 res-7 blocks)", "Negative binomial")]
    moran = pd.DataFrame([
        ("Small-lot houses per hex", *morans_i(y, nb)),
        ("Negative binomial residuals (spatial CV)", *morans_i(y - h.pred_nb, nb)),
        ("Gradient boosting residuals (spatial CV)", *morans_i(y - h.pred_gbm, nb)),
    ], columns=["series", "morans_i", "p_value"])
    h["lisa"] = local_morans(y, nb)
    irr.round(3).to_csv(OUT / "negbin_irr.csv")
    scores.round(3).to_csv(OUT / "cv_scores.csv", index=False)
    moran.round(4).to_csv(OUT / "morans_i.csv", index=False)
    return h, irr, scores, moran


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    h, irr, scores, moran = run(refresh=True)
    print(f"{len(h):,} hexes, {int(h.small_lot_houses.sum()):,} small-lot houses")
    print(irr.round(3).to_string()); print(scores.round(3).to_string(index=False)); print(moran.round(4).to_string(index=False))
