"""
Small-lot capacity in Arlington (forecast plan, Step 2)
=======================================================
Which single-family lots could be split under a Durham-style small-lot rule,
and how many small houses they could hold. This is a physical ceiling, not a
forecast; feasibility (Step 3) decides which splits make money.

Rule being tested (Durham UDO 7.1.2C, adapted):
  * new lots >= MIN_LOT_SQFT (2,000 in Durham; 2,500 and 3,000 tested too), >= MIN_WIDTH_FT wide
  * each new house <= 1,200 above-grade heated sq ft, <= 800 sq ft footprint (not needed
    to count lots; used later for pricing)
  * at most MAX_LOTS lots from one parcel

Lot geometry: street frontage is measured against the county's street
centerlines (lot_frontage(): lot edges within 60 ft of, and within 30 degrees of
parallel to, a residential or arterial street). That gives true frontage length,
the street direction, and corner lots. Lots with no matched street (~12%) fall
back to the parcel's minimum rotated rectangle, short side = frontage. Irregular
shapes are flagged by a low fill ratio and left to manual review.

Two split layouts:
  * side_by_side   frontage >= k * MIN_WIDTH_FT and area >= k * MIN_LOT_SQFT
  * flag_lot       a front lot plus one rear lot reached by a POLE_WIDTH_FT access strip
                   (Durham also eased flag lots under EHC): depth must fit two lots

Eligible parcels: single-family detached (class 511) in R-5 to R-20, not in a
Resource Protection Area, not in a local historic district or under a historic
easement, house built before RECENT_BUILD_YEAR (newer houses are unlikely to be
torn down), and not one of the 2010+ new houses. National Register districts are
flagged (national_register_district) but not excluded: listing doesn't limit
private building. Set EXCLUDE_NATIONAL_REGISTER = True to test excluding them.
"""
import numpy as np
import pandas as pd

import arlington_data as A

MIN_LOT_OPTIONS = [2000, 2500, 3000]
SHARED_DRIVE_FT = 12           # common access drive width (20 ft = typical fire-apparatus lane)
MIN_TANDEM_LOT_WIDTH_FT = 20   # lot width across the parcel, beside a shared drive
MIN_LOT_SQFT = 2000
MIN_WIDTH_FT = 25
MAX_LOTS = 3
POLE_WIDTH_FT = 12
RECENT_BUILD_YEAR = 2000
MIN_FILL_RATIO = 0.80          # parcel area / bounding-rectangle area; below this = irregular
EXCLUDE_NATIONAL_REGISTER = False


def parcel_geometry(refresh=False):
    """Area, frontage (short side) and depth (long side) of every parcel, in feet."""
    path = A.CACHE / "parcel_geometry.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    g = A.load_parcels(refresh)
    rect = g.geometry.minimum_rotated_rectangle()
    coords = rect.get_coordinates(index_parts=False)
    # side lengths of each rectangle from consecutive vertices
    xy = coords.groupby(level=0).head(3)
    first = xy.groupby(level=0).nth(0)
    second = xy.groupby(level=0).nth(1)
    third = xy.groupby(level=0).nth(2)
    a = np.hypot(second.x.values - first.x.values, second.y.values - first.y.values)
    b = np.hypot(third.x.values - second.x.values, third.y.values - second.y.values)
    out = pd.DataFrame({
        A.RPC: g[A.RPC].values,
        "gis_area_sqft": g.geometry.area.values,
        "frontage_ft": np.minimum(a, b),
        "depth_ft": np.maximum(a, b),
    })
    out["fill_ratio"] = out["gis_area_sqft"] / (out["frontage_ft"] * out["depth_ft"])
    out.to_pickle(path)
    return out


def historic_flags(refresh=False):
    """Per RPC: local historic district, National Register district, historic easement."""
    import geopandas as gpd

    path = A.CACHE / "historic_flags.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    parcels = A.load_parcels(refresh)
    pts = gpd.GeoDataFrame(parcels[[A.RPC]], geometry=parcels.geometry.representative_point(), crs=parcels.crs)
    local, national, easement_rpcs = A.load_historic()
    lj = gpd.sjoin(pts, local[["DISTRICT", "geometry"]], predicate="within").drop_duplicates(A.RPC)
    nj = gpd.sjoin(pts, national[["DISTRICT", "geometry"]], predicate="within").drop_duplicates(A.RPC)
    out = pd.DataFrame({A.RPC: parcels[A.RPC]})
    out["local_historic_district"] = out[A.RPC].map(lj.set_index(A.RPC)["DISTRICT"].str.strip())
    out["national_register_district"] = out[A.RPC].map(nj.set_index(A.RPC)["DISTRICT"].str.strip())
    out["historic_easement"] = out[A.RPC].isin(easement_rpcs)
    out.to_pickle(path)
    return out


def eligible_parcels(refresh=False, exclude_national_register=None):
    """Single-family parcels that a small-lot rule could apply to, with geometry and value."""
    exclude_nr = EXCLUDE_NATIONAL_REGISTER if exclude_national_register is None else exclude_national_register
    ex = A.load_existing_houses(refresh)
    new_rpcs = set(A.load_new_houses(refresh)[A.RPC])
    geo = parcel_geometry(refresh)
    d = ex.merge(geo, on=A.RPC, how="left")
    fr = lot_frontage(refresh)
    d = d.merge(fr[[A.RPC, "street_frontage_ft", "side_street_frontage_ft", "corner_lot", "side_street_at",
                    "frame_width_ft", "frame_depth_ft", "frame_fill"]], on=A.RPC, how="left")
    measured = d["street_frontage_ft"].notna()
    d["frontage_source"] = np.where(measured, "street centerline", "parcel rectangle")
    d["rect_frontage_ft"], d["rect_depth_ft"] = d["frontage_ft"], d["depth_ft"]
    d["frontage_ft"] = d["street_frontage_ft"].where(measured, d["frontage_ft"])
    d["depth_ft"] = d["frame_depth_ft"].where(measured, d["depth_ft"])
    d["fill_ratio"] = d["frame_fill"].where(measured, d["fill_ratio"])
    d["corner_lot"] = d["corner_lot"].astype("boolean").fillna(False).astype(bool)
    d["lot_area"] = d["lot_sqft"].where(d["lot_sqft"] > 0, d["gis_area_sqft"])
    d = d.merge(historic_flags(refresh), on=A.RPC, how="left")
    d["exclusion"] = np.select(
        [d["sf_zone"].isna(), d["rpa"].fillna(False).astype(bool),
         d["local_historic_district"].notna() | d["historic_easement"].astype("boolean").fillna(False).astype(bool),
         exclude_nr & d["national_register_district"].notna(),
         d["frontage_ft"].isna(), d[A.RPC].isin(new_rpcs), d["dwelling_year_built"].ge(RECENT_BUILD_YEAR)],
        ["not R-5 to R-20", "Resource Protection Area", "local historic district",
         "National Register district", "no parcel geometry", "new house since 2010", f"house built {RECENT_BUILD_YEAR}+"],
        default="",
    )
    d["irregular"] = d["fill_ratio"] < MIN_FILL_RATIO
    return d


def split_capacity(d, min_lot=MIN_LOT_SQFT, min_width=MIN_WIDTH_FT, max_lots=MAX_LOTS,
                   shared_drive=False, drive_ft=SHARED_DRIVE_FT):
    """Lots each parcel could become under side-by-side, flag-lot and (optionally) shared-drive layouts.

    shared_drive: lots arranged front-to-back along a private drive of drive_ft down one
    side (a common access easement), so lots don't each need street frontage. Each lot is
    (frontage - drive) wide (>= MIN_TANDEM_LOT_WIDTH_FT), >= min_width long along the drive,
    and >= min_lot after the drive's land is set aside.
    """
    by_area = np.floor(d["lot_area"] / min_lot)
    by_frontage = np.floor(d["frontage_ft"] / min_width)
    side = np.minimum(np.minimum(by_area, by_frontage), max_lots)
    # flag lot: front lot plus a rear lot; the pole takes POLE_WIDTH_FT off the front lot's width
    front_depth = min_lot / np.maximum(d["frontage_ft"] - POLE_WIDTH_FT, 1)
    rear_depth = min_lot / d["frontage_ft"]
    fits_flag = (d["depth_ft"] >= front_depth + rear_depth) & (d["frontage_ft"] - POLE_WIDTH_FT >= min_width) \
        & (d["lot_area"] >= 2 * min_lot)
    flag = np.where(fits_flag, 2, 1)
    if shared_drive:
        lot_w = d["frontage_ft"] - drive_ft
        share = (d["lot_area"] / (d["frontage_ft"] * d["depth_ft"])).clip(upper=1)   # parcel area / rectangle
        tandem = np.zeros(len(d))
        for k in range(2, max_lots + 1):
            # drive serves every lot but the front one; it runs (k-1)/k of the depth
            drive_area = drive_ft * d["depth_ft"] * (k - 1) / k
            per_lot = (d["lot_area"] - drive_area * share) / k
            seg = d["depth_ft"] / k
            ok = (lot_w >= MIN_TANDEM_LOT_WIDTH_FT) & (per_lot >= min_lot) & (seg >= min_width)
            tandem = np.where(ok, k, tandem)
        tandem = np.maximum(tandem, 1)
    else:
        tandem = np.ones(len(d))
    lots = np.maximum(np.maximum(side, flag), tandem).clip(lower=1)
    layout = np.select([lots < 2, side >= np.maximum(flag, tandem), flag >= tandem],
                       ["no split", "side by side", "flag lot"], default="shared drive")
    return pd.DataFrame({
        "lots_side_by_side": side.clip(lower=1).astype(int),
        "lots_flag": flag.astype(int),
        "lots_shared_drive": np.asarray(tandem).astype(int),
        "lots": lots.astype(int),
        "layout": layout,
    }, index=d.index)


def capacity_scenarios(refresh=False):
    """Parcels that could split and the small houses they could hold, for each minimum lot size."""
    d = eligible_parcels(refresh)
    ok = d["exclusion"].eq("")
    rows, detail = [], {}
    for min_lot in MIN_LOT_OPTIONS:
        cap = split_capacity(d[ok], min_lot=min_lot)
        splittable = cap["lots"] >= 2
        regular = splittable & ~d.loc[ok, "irregular"]
        rows.append({
            "min_lot_sqft": min_lot,
            "eligible_parcels": int(ok.sum()),
            "splittable_parcels": int(splittable.sum()),
            "splittable_regular_shape": int(regular.sum()),
            "small_houses_possible": int(cap.loc[splittable, "lots"].sum()),
            "net_new_homes": int((cap.loc[splittable, "lots"] - 1).sum()),
            "side_by_side": int((cap["layout"] == "side by side").sum()),
            "flag_lot": int((cap["layout"] == "flag lot").sum()),
        })
        detail[min_lot] = d[ok].join(cap)
    return pd.DataFrame(rows).set_index("min_lot_sqft"), detail, d


# =============================================================================
# STREET FRONTAGE (county street centerlines)
# =============================================================================
FRONTAGE_STREET_CLASSES = [0, 21, 25, 31, 35, 50]   # excludes freeways (10), ramps (60), alleys (65), federal roads (90)
FRONTAGE_MAX_DIST_FT = 60      # lot line to street centerline: half a right-of-way plus slack
FRONTAGE_MAX_ANGLE_DEG = 30    # a lot edge must run roughly parallel to the street
CORNER_MIN_FT = 40             # second street frontage at least this long = corner lot


def lot_frontage(refresh=False):
    """Street-facing edges of each single-family lot, measured against street centerlines.

    Returns per RPC: primary street and its frontage length, side-street frontage (corner
    lots), the unit vector along the primary frontage (ux, uy) and a unit vector pointing
    from the street into the lot (vx, vy), plus which end of the frontage the side street
    is on (side_street_at: "start" / "end" along u).
    """
    import shapely

    path = A.CACHE / "lot_frontage.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    parcels = A.load_parcels(refresh)
    sfd = set(A.load_properties()[lambda p: p["class_code"].eq(A.SFD_CLASS)][A.RPC])
    parcels = parcels[parcels[A.RPC].isin(sfd)].reset_index(drop=True)
    streets = A.load_streets(refresh)
    streets = streets[streets["STCLASS"].isin(FRONTAGE_STREET_CLASSES)].reset_index(drop=True)

    # every exterior edge of every lot
    rings = shapely.get_exterior_ring(shapely.get_parts(parcels.geometry.values, return_index=True)[0])
    owner = shapely.get_parts(parcels.geometry.values, return_index=True)[1]
    coords, ring_idx = shapely.get_coordinates(rings, return_index=True)
    same = ring_idx[1:] == ring_idx[:-1]
    a, b, seg_owner = coords[:-1][same], coords[1:][same], owner[ring_idx[:-1][same]]
    seg = b - a
    length = np.hypot(seg[:, 0], seg[:, 1])
    keep = length >= 8
    a, b, seg, length, seg_owner = a[keep], b[keep], seg[keep], length[keep], seg_owner[keep]
    mid = shapely.points((a + b) / 2)

    tree = shapely.STRtree(streets.geometry.values)
    (seg_i, st_i), dist = tree.query_nearest(mid, max_distance=FRONTAGE_MAX_DIST_FT, return_distance=True)
    seg_i, first = np.unique(seg_i, return_index=True)          # one nearest street per edge
    st_i, dist = st_i[first], dist[first]
    lines = streets.geometry.values[st_i]
    at = shapely.line_locate_point(lines, mid[seg_i])
    p1 = shapely.get_coordinates(shapely.line_interpolate_point(lines, np.maximum(at - 5, 0)))
    p2 = shapely.get_coordinates(shapely.line_interpolate_point(lines, at + 5))
    sdir = p2 - p1
    sdir /= np.maximum(np.hypot(sdir[:, 0], sdir[:, 1]), 1e-9)[:, None]
    edir = seg[seg_i] / length[seg_i][:, None]
    cos = np.abs((sdir * edir).sum(axis=1))
    facing = cos >= np.cos(np.radians(FRONTAGE_MAX_ANGLE_DEG))

    f = pd.DataFrame({"parcel": seg_owner[seg_i][facing], "street": streets["STNAME"].values[st_i][facing],
                      "length": length[seg_i][facing], "ex": edir[facing][:, 0], "ey": edir[facing][:, 1],
                      "mx": ((a + b) / 2)[seg_i][facing][:, 0], "my": ((a + b) / 2)[seg_i][facing][:, 1]})
    rows = []
    centroids = shapely.get_coordinates(shapely.centroid(parcels.geometry.values))
    for pid, grp in f.groupby("parcel"):
        by_street = grp.groupby("street")["length"].sum().sort_values(ascending=False)
        primary = by_street.index[0]
        pg = grp[grp["street"] == primary]
        # length-weighted direction, with edge directions aligned to the first edge
        e = pg[["ex", "ey"]].values
        e = e * np.sign(e @ e[0])[:, None]
        u = (e * pg["length"].values[:, None]).sum(axis=0)
        u /= np.linalg.norm(u)
        m = (pg[["mx", "my"]].values * pg["length"].values[:, None]).sum(axis=0) / pg["length"].sum()
        v = np.array([-u[1], u[0]])
        if (centroids[pid] - m) @ v < 0:                         # v points from the street into the lot
            v = -v
        pc = shapely.get_coordinates(parcels.geometry.values[pid])
        pu, pv = pc @ u, pc @ v
        frame_w, frame_d = pu.max() - pu.min(), pv.max() - pv.min()
        side_len = by_street.iloc[1] if len(by_street) > 1 else 0.0
        side_at = None
        if side_len >= CORNER_MIN_FT:
            sg = grp[grp["street"] == by_street.index[1]]
            side_mid = (sg[["mx", "my"]].values * sg["length"].values[:, None]).sum(axis=0) / sg["length"].sum()
            side_at = "end" if (side_mid - m) @ u > 0 else "start"
        rows.append({A.RPC: parcels[A.RPC].iat[pid], "primary_street": primary,
                     "street_frontage_ft": by_street.iloc[0], "side_street_frontage_ft": side_len,
                     "corner_lot": side_len >= CORNER_MIN_FT, "side_street_at": side_at,
                     "ux": u[0], "uy": u[1], "vx": v[0], "vy": v[1],
                     "frame_width_ft": frame_w, "frame_depth_ft": frame_d,
                     "frame_fill": parcels.geometry.values[pid].area / (frame_w * frame_d)})
    out = pd.DataFrame(rows)
    out.to_pickle(path)
    return out


# =============================================================================
# KEEP THE EXISTING HOUSE, ADD COTTAGE(S)
# =============================================================================
FRONT_SETBACK_FT = 25          # assumed distance from street to the existing house
SIDE_SETBACK_FT = 5            # Durham small-lot side yard
REAR_YARD_FT = 15              # Durham small-lot rear yard, kept behind the existing house
MIN_COTTAGE_LOT_DEPTH_FT = 45  # rear lot deep enough for a ~25 ft deep cottage plus yards
MAX_NEW_COTTAGES = 2
EAVE_FT = 1.0                  # county outlines trace roof edges; walls sit ~1 ft inside


def house_positions(refresh=False):
    """Where the main house sits on each single-family lot, from county building polygons.

    Building pieces (split by roof height) are clipped to the parcel and merged; the
    largest merged shape is the main house, everything else is accessory (garages,
    sheds; assumed removable). The house is measured in the frame of the parcel's
    minimum rotated rectangle: u runs across the frontage (short side), v along the
    depth. The street is taken to be the end of the lot the house sits closer to.
    Returns per RPC: house_x0/x1 (across frontage, ft from one side), house_y0/y1 (ft
    from the street), main/accessory footprint sq ft, rectangle width/depth.
    """
    import geopandas as gpd
    import shapely

    path = A.CACHE / "house_positions.pkl"
    if path.exists() and not refresh:
        return pd.read_pickle(path)
    parcels = A.load_parcels(refresh)
    sfd = set(A.load_properties()[lambda p: p["class_code"].eq(A.SFD_CLASS)][A.RPC])
    parcels = parcels[parcels[A.RPC].isin(sfd)].reset_index(drop=True)
    fp = A.load_footprints(refresh)
    pairs = gpd.sjoin(fp[["geometry"]], parcels[[A.RPC, "geometry"]], predicate="intersects")
    pg = parcels.set_index(A.RPC).geometry
    frames = lot_frontage(refresh).set_index(A.RPC)
    rows = []
    for rpc, grp in pairs.groupby(A.RPC):
        lot = pg[rpc]
        pieces = shapely.intersection(grp.geometry.values, lot)
        pieces = pieces[shapely.area(pieces) > 25]                 # drop slivers along lot lines
        if len(pieces) == 0:
            continue
        merged = shapely.union_all(shapely.buffer(pieces, 0.5))   # close hairline gaps between roof pieces
        parts = shapely.get_parts(merged)
        areas = shapely.area(parts)
        main = parts[int(np.argmax(areas))]
        if rpc in frames.index:                                    # street known: u along it, v into the lot
            fr = frames.loc[rpc]
            u, v = np.array([fr.ux, fr.uy]), np.array([fr.vx, fr.vy])
            pc = np.asarray(lot.exterior.coords) if lot.geom_type == "Polygon" else shapely.get_coordinates(lot)
            ru, rv = pc @ u, pc @ v
            w, dpt = ru.max() - ru.min(), rv.max() - rv.min()
            hc = np.asarray(main.exterior.coords)
            hu, hv = hc @ u, hc @ v
            x0, x1 = hu.min() - ru.min(), hu.max() - ru.min()
            y0, y1 = hv.min() - rv.min(), hv.max() - rv.min()
            frame = "street"
        else:                                                      # fall back to the bounding rectangle
            rect = lot.minimum_rotated_rectangle
            c = np.asarray(rect.exterior.coords)[:4]
            e1, e2 = c[1] - c[0], c[2] - c[1]
            (u, w), (v, dpt) = sorted([(e1, np.linalg.norm(e1)), (e2, np.linalg.norm(e2))], key=lambda t: t[1])
            u, v = u / w, v / dpt
            rc = c - c[0]
            hc = np.asarray(main.exterior.coords) - c[0]
            ru, rv = rc @ u, rc @ v
            hu, hv = hc @ u, hc @ v
            x0, x1 = hu.min() - ru.min(), hu.max() - ru.min()
            y0, y1 = hv.min() - rv.min(), hv.max() - rv.min()
            if dpt - y1 < y0:                                      # house is nearer the far end: flip
                y0, y1 = dpt - y1, dpt - y0
            frame = "rectangle"
        rows.append({A.RPC: rpc, "house_x0": x0, "house_x1": x1, "house_y0": y0, "house_y1": y1,
                     "main_footprint_sqft": float(areas.max()), "accessory_sqft": float(areas.sum() - areas.max()),
                     "rect_width_ft": w, "rect_depth_ft": dpt, "frame": frame})
    out = pd.DataFrame(rows)
    out.to_pickle(path)
    return out


def keep_and_add_capacity(d, min_lot=MIN_LOT_SQFT, min_width=MIN_WIDTH_FT):
    """New cottage lots that fit beside or behind the existing house, keeping it on a legal lot.

    Uses the house's measured position on the lot (house_positions(), from county building
    polygons) where available. Otherwise the house's width and depth come from its DREA
    first-floor area, assumed slightly wider than deep, centered, and set FRONT_SETBACK_FT
    back from the street.
      * beside: retained lot = house width + side yards (>= min_width); the rest of the
        frontage becomes 1-2 new lots, each >= min_width wide and >= min_lot in area
      * behind: a flag lot behind the house, reached by a POLE_WIDTH_FT strip beside it;
        the retained lot keeps the house plus a REAR_YARD_FT yard
    """
    area = d["lot_area"]
    pos = house_positions().set_index(A.RPC)
    pos = pos.reindex(d[A.RPC].values)
    measured = pos["house_x0"].notna().values
    # lot width/depth in the same frame the house was measured in
    front = pd.Series(np.where(measured, pos["rect_width_ft"].values, d["frontage_ft"].values), index=d.index)
    depth = pd.Series(np.where(measured, pos["rect_depth_ft"].values, d["depth_ft"].values), index=d.index)
    # fallback: estimated, centered house
    fp = d["footprint_sqft"].clip(lower=400).values
    est_w = np.clip(np.sqrt(fp * 1.1), 20, None)
    est_d = fp / est_w
    x0 = np.where(measured, pos["house_x0"].values + EAVE_FT, (front.values - est_w) / 2)
    x1 = np.where(measured, pos["house_x1"].values - EAVE_FT, (front.values + est_w) / 2)
    y1 = np.where(measured, pos["house_y1"].values - EAVE_FT, FRONT_SETBACK_FT + est_d)
    gap = np.maximum(x0, front.values - x1)                 # widest open strip beside the house
    share = area.values / (front.values * depth.values)      # parcel area / rectangle area

    # beside: the open strip, less the house's side yard, becomes 1-2 new lots
    spare_w = np.clip(gap - SIDE_SETBACK_FT, 0, None)
    n_side = np.floor(spare_w / min_width).clip(0, MAX_NEW_COTTAGES)
    side_lot = np.where(n_side > 0, spare_w / np.maximum(n_side, 1) * depth.values * share, 0)
    keep_area_side = area.values - n_side * side_lot
    ok_side = (n_side > 0) & (side_lot >= min_lot) & (keep_area_side >= min_lot)
    n_side = np.where(ok_side, n_side, 0)

    # behind (flag lot): the area behind the house's rear yard, reached by a strip beside it
    keep_depth = y1 + REAR_YARD_FT
    rear_depth = depth.values - keep_depth
    rear_lot = rear_depth * front.values * share
    pole_fits = gap - SIDE_SETBACK_FT >= POLE_WIDTH_FT
    keep_area_rear = (keep_depth * front.values - POLE_WIDTH_FT * keep_depth) * share
    ok_rear = pole_fits & (rear_depth >= MIN_COTTAGE_LOT_DEPTH_FT) & (rear_lot >= min_lot) & (keep_area_rear >= min_lot)

    # corner lots: the area behind the house can front the side street instead (no access strip)
    corner = d["corner_lot"].values.astype(bool)
    rear_frontage = rear_depth                                   # along the side street
    keep_area_corner = keep_depth * front.values * share
    ok_corner = corner & (rear_frontage >= min_width) & (rear_lot >= min_lot) & (keep_area_corner >= min_lot)
    ok_rear = ok_rear & ~ok_corner                               # prefer the side-street layout

    # irregular lots (wedges, odd shapes): the frame overstates usable width, so a fit there
    # needs a survey. Flag them and leave them out of the economics.
    regular = d["fill_ratio"].values >= MIN_FILL_RATIO
    fits_irregular = ~regular & ((n_side > 0) | ok_rear | ok_corner)
    n_side = np.where(regular, n_side, 0)
    ok_rear, ok_corner = ok_rear & regular, ok_corner & regular
    use_side = (n_side >= 1) & (n_side >= np.where(ok_rear | ok_corner, 1, 0))
    new_cottages = np.where(use_side, n_side, np.where(ok_rear | ok_corner, 1, 0)).astype(int)
    cottage_lot = np.where(new_cottages == 0, np.nan, np.where(use_side, side_lot, rear_lot))
    kept_lot = np.where(new_cottages == 0, np.nan,
                        np.where(use_side, keep_area_side, np.where(ok_corner, keep_area_corner, keep_area_rear)))
    layout = np.where(new_cottages > 0,
                      np.where(use_side, "beside", np.where(ok_corner, "behind, facing side street", "behind")),
                      np.where(fits_irregular, "irregular lot, needs survey", "doesn't fit"))
    return pd.DataFrame({"keep_new_cottages": new_cottages, "keep_layout": layout,
                         "cottage_lot_sqft": cottage_lot, "kept_lot_sqft": kept_lot,
                         "house_position": np.where(measured, "measured", "estimated")}, index=d.index)


def exclusion_summary(refresh=False):
    d = eligible_parcels(refresh)
    return d["exclusion"].replace("", "eligible").value_counts()


def example_layout(rpc, layout, min_lot=MIN_LOT_SQFT):
    """Geometries for drawing one lot: parcel, buildings, kept lot and new cottage lot(s).

    layout is "beside" or "behind" (as chosen by keep_and_add_capacity). Lot lines are
    drawn in the parcel's rotated-rectangle frame, the same frame used to measure the house.
    """
    import shapely
    from shapely.geometry import Polygon

    lot = A.load_parcels().set_index(A.RPC).geometry[rpc]
    fp = A.load_footprints()
    bldg = fp[fp.intersects(lot)].geometry.intersection(lot)
    pos = house_positions().set_index(A.RPC).loc[rpc]
    frames = lot_frontage().set_index(A.RPC)
    if pos.frame == "street" and rpc in frames.index:
        fr = frames.loc[rpc]
        u, v = np.array([fr.ux, fr.uy]), np.array([fr.vx, fr.vy])
        pc = shapely.get_coordinates(lot)
        origin = np.zeros(2)
        umin, vmin = (pc @ u).min(), (pc @ v).min()
        w, dpt = (pc @ u).max() - umin, (pc @ v).max() - vmin
        flipped = False
    else:
        c = np.asarray(lot.minimum_rotated_rectangle.exterior.coords)[:4]
        e1, e2 = c[1] - c[0], c[2] - c[1]
        (u, w), (v, dpt) = sorted([(e1, np.linalg.norm(e1)), (e2, np.linalg.norm(e2))], key=lambda t: t[1])
        u, v = u / w, v / dpt
        origin = c[0]
        umin, vmin = ((c - c[0]) @ u).min(), ((c - c[0]) @ v).min()
        main = max(shapely.get_parts(shapely.union_all(bldg.values)), key=lambda g: g.area)
        hv = (np.asarray(main.exterior.coords) - c[0]) @ v - vmin
        flipped = (dpt - hv.max()) < hv.min()

    def to_world(x, y):
        y = dpt - y if flipped else y
        return tuple(origin + (umin + x) * u + (vmin + y) * v)

    def box(x0, x1, y0, y1):
        return Polygon([to_world(x0, y0), to_world(x1, y0), to_world(x1, y1), to_world(x0, y1)]).intersection(lot)

    x0, x1, y1 = pos.house_x0 + EAVE_FT, pos.house_x1 - EAVE_FT, pos.house_y1 - EAVE_FT
    right = (w - x1) >= x0
    if layout == "beside":
        a, b = (x1 + SIDE_SETBACK_FT, w) if right else (0, x0 - SIDE_SETBACK_FT)
        new_lots = [box(a, b, 0, dpt)]
    else:
        new_lots = [box(0, w, y1 + REAR_YARD_FT, dpt)]
        pole = box(w - POLE_WIDTH_FT, w, 0, y1 + REAR_YARD_FT) if right else box(0, POLE_WIDTH_FT, 0, y1 + REAR_YARD_FT)
        new_lots = [new_lots[0].union(pole)]
    kept = lot.difference(shapely.union_all(new_lots))
    streets = A.load_streets()
    near = streets[streets.intersects(lot.buffer(90))].geometry.intersection(lot.buffer(90))
    return {"lot": lot, "buildings": bldg, "kept": kept, "new_lots": new_lots, "streets": near}
