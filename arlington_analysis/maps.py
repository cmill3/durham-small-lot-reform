"""
Maps of splittable lots and transit access
==========================================
  * map_splittable()   single-family lots that can physically split under the small-lot
                       rule (capacity.capacity_scenarios, 2,000 sq ft minimum lots), by how
                       many lots they could become
  * map_bungalow_il()  eligible bungalows (houses <= BUNGALOW_SQFT above grade) colored by
                       their 2025 assessed improvement-to-land (I/L) ratio
  * map_bungalow_deficit()  the same lots and I/L bins on a red "deficit" scale, with new
                       houses built since 2010 in blue for contrast
  * il_comparison_chart()  bar chart: median I/L of the bungalows vs. other existing and new houses
  * map_transit()      the splittable lots within METRO_MILES of a Metrorail station or
                       BUS_MILES of a bus stop (straight-line distance)

Transit data
  * Metrorail stations: data/arlington/Metro_Stations.geojson (WMATA, regional, so lots near a
    station across the county line count)
  * Bus stops: WMATA Metrobus stops (data/arlington/Metro_Bus_Stops.geojson) combined with the
    OpenStreetMap stops in data/arlington/arlington_bus_stops.geojson, which add Arlington
    Transit (ART); tour-bus stops are dropped.

Walking distance and frequent buses (WALKING = True, the default)
  * Distances are walking distances along the OpenStreetMap pedestrian network (the
    Arlington walk network cached as data/arlington/arlington_walk_network_osm.json),
    including the walk from each lot / stop / station to the nearest path.
  * Only FREQUENT bus stops count: at least one departure every FREQUENT_HEADWAY_MIN
    minutes on average, weekdays FREQ_START-FREQ_END, all routes combined, on
    SERVICE_DATE. Schedules come from the WMATA Metrobus GTFS (Mobility Database copy,
    data/arlington/GTFS_WMATA_Bus.zip) and Arlington Transit GTFS (data/arlington/GTFS_ART.zip).
    Same-side stops of the two agencies within STOP_MERGE_FT are combined.

`python maps.py` writes PNGs to outputs/maps/ and a lot list with transit flags to
outputs/splittable_lots_transit.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import arlington_data as A
import capacity as cap
import reform_core as core

METRO_MILES = 0.5
BUS_MILES = 0.25
MIN_LOT_SQFT = 1750                 # minimum new lot for these maps
SHARED_DRIVE = True                 # allow lots front-to-back on a shared private drive
SHARED_DRIVE_FT = 12
WALKING = True
FREQUENT_HEADWAY_MIN = 15
FREQ_START, FREQ_END = 7, 19        # hours
SERVICE_DATE = "20261014"           # a Wednesday covered by both feeds
STOP_MERGE_FT = 40
GTFS_FEEDS = {"WMATA Metrobus": A.REPO_DATA / "GTFS_WMATA_Bus.zip", "ART": A.REPO_DATA / "GTFS_ART.zip"}
WALK_CACHE_JSON = A.MCM_DATA / "arlington_walk_network_osm.json"   # cached Overpass response (OSMnx)
M_TO_FT = 3.28084
OUT = Path(__file__).resolve().parent / "outputs" / "maps"
BUS_OSM_FILE = A.MCM_DATA / "arlington_bus_stops.geojson"
BUS_WMATA_FILE = A.REPO_DATA / "Metro_Bus_Stops.geojson"
BUNGALOW_SQFT = 2000                # small existing houses for the I/L maps (1,300 = the reform's small-house size)
IL_BINS = [0, 0.15, 0.25, 0.35, 0.50, np.inf]
IL_LABELS = ["Under 0.15", "0.15–0.25", "0.25–0.35", "0.35–0.50", "0.50 or more"]
LARGE_HOUSE_SQFT = 3000
RED_RAMP = ["#731b1d", "#a82a2b", "#d6403f", "#e86c66", "#f09a93"]   # darkest = deepest deficit (validated, ordinal)
NEW_HOUSE_YEAR = 2010
TOUR_OPERATORS = {"TourMobile", "Old Town Trolley", "Big Bus Tours"}


def load_transit():
    """(stations, bus stops) as GeoDataFrames in EPSG:2283."""
    import geopandas as gpd
    stations = A.load_metro_stations()
    wmata = gpd.read_file(BUS_WMATA_FILE)[["geometry"]].assign(source="WMATA Metrobus")
    osm = gpd.read_file(BUS_OSM_FILE)
    osm = osm[~osm["operator"].isin(TOUR_OPERATORS)][["geometry"]].assign(source="OpenStreetMap (incl. ART)")
    stops = pd.concat([wmata.to_crs(A.CRS_FEET), osm.to_crs(A.CRS_FEET)], ignore_index=True)
    stops = gpd.GeoDataFrame(stops, crs=A.CRS_FEET)
    # keep stops within 2 miles of Arlington
    from shapely.geometry import box
    county = box(*A.load_parcels().total_bounds).buffer(2 * 5280)
    stops = stops[stops.within(county)]
    stations = stations[stations.within(county)]
    return stations, stops


# =============================================================================
# FREQUENT STOPS (GTFS)
# =============================================================================
def _gtfs_table(zf, name, **kw):
    import zipfile
    with zipfile.ZipFile(zf) as z:
        return pd.read_csv(z.open(name), dtype=str, **kw)


def _active_services(zf, date):
    import zipfile
    dow = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"][pd.Timestamp(date).dayofweek]
    active = set()
    with zipfile.ZipFile(zf) as z:
        names = z.namelist()
    if "calendar.txt" in names:
        c = _gtfs_table(zf, "calendar.txt")
        active |= set(c[(c[dow] == "1") & (c["start_date"] <= date) & (c["end_date"] >= date)]["service_id"])
    if "calendar_dates.txt" in names:
        cd = _gtfs_table(zf, "calendar_dates.txt")
        cd = cd[cd["date"] == date]
        active |= set(cd[cd["exception_type"] == "1"]["service_id"])
        active -= set(cd[cd["exception_type"] == "2"]["service_id"])
    return active


def load_stop_frequency(date=SERVICE_DATE, start=FREQ_START, end=FREQ_END):
    """Departures per stop in the window (all routes), both feeds, Arlington area, EPSG:2283."""
    import geopandas as gpd
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    from shapely.geometry import box

    area = box(*A.load_parcels().total_bounds).buffer(1 * 5280)
    frames = []
    for agency, zf in GTFS_FEEDS.items():
        stops = _gtfs_table(zf, "stops.txt", usecols=lambda c: c in {"stop_id", "stop_name", "stop_lat", "stop_lon", "location_type"})
        if "location_type" in stops:
            stops = stops[stops["location_type"].fillna("0").isin(["0", ""])]
        g = gpd.GeoDataFrame(stops, geometry=gpd.points_from_xy(stops["stop_lon"].astype(float),
                                                                stops["stop_lat"].astype(float)), crs=4326).to_crs(A.CRS_FEET)
        g = g[g.within(area)]
        trips = _gtfs_table(zf, "trips.txt", usecols=["trip_id", "service_id", "route_id"])
        trips = trips[trips["service_id"].isin(_active_services(zf, date))]
        st = _gtfs_table(zf, "stop_times.txt", usecols=["trip_id", "stop_id", "departure_time"])
        st = st[st["stop_id"].isin(set(g["stop_id"])) & st["trip_id"].isin(set(trips["trip_id"]))]
        hour = pd.to_numeric(st["departure_time"].str.split(":").str[0], errors="coerce")
        st = st[(hour >= start) & (hour < end)]
        dep = st.groupby("stop_id").size()
        routes = st.merge(trips[["trip_id", "route_id"]], on="trip_id").groupby("stop_id")["route_id"].nunique()
        g = g.assign(agency=agency, departures=g["stop_id"].map(dep).fillna(0).astype(int),
                     routes=g["stop_id"].map(routes).fillna(0).astype(int))
        frames.append(g[["stop_id", "stop_name", "agency", "departures", "routes", "geometry"]])
    allstops = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=A.CRS_FEET)
    allstops = allstops[allstops["departures"] > 0].reset_index(drop=True)
    # merge same-side stops of the two agencies (sum their departures)
    xy = np.c_[allstops.geometry.x, allstops.geometry.y]
    pairs = cKDTree(xy).query_pairs(STOP_MERGE_FT, output_type="ndarray")
    n = len(allstops)
    adj = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else coo_matrix((n, n))
    allstops["cluster"] = connected_components(adj, directed=False)[1]
    cl = allstops.groupby("cluster")
    allstops["cluster_departures"] = cl["departures"].transform("sum")
    window_min = (end - start) * 60
    allstops["avg_headway_min"] = window_min / allstops["cluster_departures"]
    allstops["frequent"] = allstops["avg_headway_min"] <= FREQUENT_HEADWAY_MIN
    return allstops


# =============================================================================
# WALKING DISTANCE (cached OpenStreetMap pedestrian network)
# =============================================================================
def walk_graph():
    """Undirected walk network (largest component) with node x/y in EPSG:2283 feet, edge length in feet."""
    import json
    import networkx as nx
    import osmnx as ox
    from pyproj import Transformer
    G = ox.graph._create_graph([json.load(open(WALK_CACHE_JSON))], bidirectional=True)
    G = ox.distance.add_edge_lengths(G)
    U = nx.Graph()
    for u, v, data in G.edges(data=True):
        w = data["length"] * M_TO_FT
        if not U.has_edge(u, v) or U[u][v]["length"] > w:
            U.add_edge(u, v, length=w)
    U = U.subgraph(max(nx.connected_components(U), key=len)).copy()
    tf = Transformer.from_crs(4326, A.CRS_FEET, always_xy=True)
    ids = np.array(list(U.nodes))
    lon = np.array([G.nodes[i]["x"] for i in ids]); lat = np.array([G.nodes[i]["y"] for i in ids])
    x, y = tf.transform(lon, lat)
    return U, ids, np.c_[x, y]


def walking_distance(points_xy, sources_xy, graph=None, cutoff_ft=1.5 * 5280):
    """Walking distance (feet) from each point to the nearest source, along the network."""
    import networkx as nx
    from scipy.spatial import cKDTree
    U, ids, nxy = graph or walk_graph()
    tree = cKDTree(nxy)
    s_off, s_idx = tree.query(sources_xy)
    H = U.copy()
    H.add_node("_src")
    for off, i in zip(s_off, s_idx):
        node = ids[i]
        if not H.has_edge("_src", node) or H["_src"][node]["length"] > off:
            H.add_edge("_src", node, length=off)
    dist = nx.single_source_dijkstra_path_length(H, "_src", cutoff=cutoff_ft, weight="length")
    p_off, p_idx = tree.query(points_xy)
    net = np.array([dist.get(ids[i], np.inf) for i in p_idx])
    return net + p_off


def splittable_lots(min_lot=MIN_LOT_SQFT, walking=WALKING):
    """Splittable lots (parcel polygons) with lots-possible and transit distances."""
    from scipy.spatial import cKDTree
    d = cap.eligible_parcels()
    d = d[d["exclusion"].eq("")].copy()
    d = d.join(cap.split_capacity(d, min_lot=min_lot, shared_drive=SHARED_DRIVE, drive_ft=SHARED_DRIVE_FT))
    d = d[d["lots"] >= 2]
    parcels = A.load_parcels().merge(d[[A.RPC, "lots", "layout", "lot_area", "sf_zone", "national_register_district"]],
                                     on=A.RPC)
    stations, stops = load_transit()
    pts = parcels.geometry.representative_point()
    xy = np.c_[pts.x, pts.y]
    if walking:
        freq = load_stop_frequency()
        stops = freq[freq["frequent"]].copy()
        g = walk_graph()
        parcels["metro_miles"] = walking_distance(xy, np.c_[stations.geometry.x, stations.geometry.y], g) / 5280
        parcels["bus_miles"] = walking_distance(xy, np.c_[stops.geometry.x, stops.geometry.y], g) / 5280
    else:
        parcels["metro_miles"] = cKDTree(np.c_[stations.geometry.x, stations.geometry.y]).query(xy)[0] / 5280
        parcels["bus_miles"] = cKDTree(np.c_[stops.geometry.x, stops.geometry.y]).query(xy)[0] / 5280
    parcels["near_metro"] = parcels["metro_miles"] <= METRO_MILES
    parcels["near_bus"] = parcels["bus_miles"] <= BUS_MILES
    parcels["transit_served"] = parcels["near_metro"] | parcels["near_bus"]
    parcels["transit_access"] = np.select(
        [parcels["near_metro"], parcels["near_bus"]],
        ["Within 0.5 mi of Metro", "Within 0.25 mi of a bus stop only"], default="Neither")
    return parcels, stations, stops


def _base(ax, all_sfd, P):
    all_sfd.plot(ax=ax, color="#e4e3df", linewidth=0)
    ax.set_axis_off()
    ax.set_aspect("equal")


def _basemap(ax):
    try:
        import contextily as cx
        cx.add_basemap(ax, crs=f"EPSG:{A.CRS_FEET}", source=cx.providers.Esri.WorldGrayCanvas,
                       attribution_size=6, zorder=0, alpha=0.6)
    except Exception:
        pass


def map_splittable(parcels=None, save=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    P = core.apply_style()
    if parcels is None:
        parcels, _, _ = splittable_lots()
    sfd = A.load_parcels()
    sfd = sfd[sfd[A.RPC].isin(A.load_properties().query("class_code == '511'")[A.RPC])]
    fig, ax = plt.subplots(figsize=(10, 11))
    _base(ax, sfd, P)
    colors = {2: P["orange"], 3: P["blue_ramp"][5]}   # distinct hues, not shades of one color
    for k, color in colors.items():
        parcels[parcels["lots"] == k].plot(ax=ax, color=color, linewidth=0)
    _basemap(ax)
    n2, n3 = (parcels["lots"] == 2).sum(), (parcels["lots"] == 3).sum()
    handles = [Patch(color=colors[3], label=f"Could split into 3 lots ({n3:,})"),
               Patch(color=colors[2], label=f"Could split into 2 lots ({n2:,})"),
               Patch(color="#e4e3df", label="Other single-family lots")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 0), ncol=3, fontsize=10)
    ax.set_title("Single-family lots that could physically split into smaller parcels")
    drive = f" or on a {SHARED_DRIVE_FT} ft shared drive" if SHARED_DRIVE else ""
    core.subtitle(ax, f"{len(parcels):,} lots · new lots ≥{MIN_LOT_SQFT:,} sq ft, ≥25 ft of street frontage{drive}, up to 3 per parcel · "
                      "excludes RPAs, historic districts, recent houses")
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "splittable_lots.png", bbox_inches="tight")
    return fig


def map_transit(parcels=None, stations=None, stops=None, save=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    P = core.apply_style()
    if parcels is None:
        parcels, stations, stops = splittable_lots()
    sfd = A.load_parcels()
    sfd = sfd[sfd[A.RPC].isin(A.load_properties().query("class_code == '511'")[A.RPC])]
    fig, ax = plt.subplots(figsize=(10, 11))
    _base(ax, sfd, P)
    parcels[~parcels["transit_served"]].plot(ax=ax, color="#bdbcb6", linewidth=0)
    cols = {"Within 0.25 mi of a bus stop only": P["blue_ramp"][3], "Within 0.5 mi of Metro": P["red"]}
    for k, color in cols.items():
        parcels[parcels["transit_access"] == k].plot(ax=ax, color=color, linewidth=0)
    xmin, ymin, xmax, ymax = sfd.total_bounds
    # only the stations and stops that matter for these lots (drops D.C. clutter)
    lots_area = parcels.geometry.representative_point()
    from scipy.spatial import cKDTree
    tree = cKDTree(np.c_[lots_area.x, lots_area.y])
    st = stations[tree.query(np.c_[stations.geometry.x, stations.geometry.y])[0] <= 1.0 * 5280]
    sp = stops[tree.query(np.c_[stops.geometry.x, stops.geometry.y])[0] <= 0.3 * 5280]
    if not WALKING:
        st.buffer(METRO_MILES * 5280).boundary.plot(ax=ax, color=P["red"], linewidth=0.9, linestyle="--")
    sp.plot(ax=ax, color=P["ink2"], markersize=1.5, alpha=0.55)
    st.plot(ax=ax, color=P["ink"], markersize=45, marker="s", edgecolor=P["surface"], linewidth=0.8, zorder=5)
    ax.set_xlim(xmin - 1500, xmax + 1500); ax.set_ylim(ymin - 1500, ymax + 1500)
    _basemap(ax)
    counts = parcels["transit_access"].value_counts()
    walk = "walk" if WALKING else ""
    handles = [Patch(color=cols["Within 0.5 mi of Metro"], label=f"Within a 0.5 mi {walk} of a Metrorail station ({counts.get('Within 0.5 mi of Metro', 0):,})"),
               Patch(color=cols["Within 0.25 mi of a bus stop only"], label=f"Within a 0.25 mi {walk} of a frequent bus stop only ({counts.get('Within 0.25 mi of a bus stop only', 0):,})"),
               Patch(color="#bdbcb6", label=f"Splittable, farther from transit ({counts.get('Neither', 0):,})"),
               Line2D([], [], ls="none", marker="s", color=P["ink"], ms=7, label="Metrorail station"),
               Line2D([], [], ls="none", marker="o", color=P["ink2"], ms=3,
                      label=f"Frequent bus stop (every {FREQUENT_HEADWAY_MIN} min or better)" if WALKING else "Bus stop (Metrobus or ART)")]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, 0), ncol=2, fontsize=9.5)
    served = parcels["transit_served"].sum()
    ax.set_title("Splittable lots within walking distance of Metro or frequent bus" if WALKING else "Splittable lots near Metro or bus")
    if WALKING:
        core.subtitle(ax, f"{served:,} of {len(parcels):,} splittable lots ({served / len(parcels):.0%}) are a ≤0.5 mi walk from Metrorail "
                          f"or ≤0.25 mi walk from a bus stop served every {FREQUENT_HEADWAY_MIN} min or better (weekdays 7am–7pm)")
    else:
        core.subtitle(ax, f"{served:,} of {len(parcels):,} splittable lots ({served / len(parcels):.0%}) are within 0.5 mi of a "
                          "Metrorail station or 0.25 mi of a bus stop · straight-line distance")
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "splittable_lots_transit.png", bbox_inches="tight")
    return fig


def bungalow_lots():
    """Eligible lots whose house is <= BUNGALOW_SQFT above grade, with the assessed I/L ratio."""
    d = cap.eligible_parcels()
    d = d[d["exclusion"].eq("") & d["above_grade_sqft"].le(BUNGALOW_SQFT) & d["assessed_land"].gt(0)].copy()
    d["il_ratio"] = d["assessed_improvement"] / d["assessed_land"]
    d["land_psf"] = d["assessed_land"] / d["lot_area"]
    d = d.join(cap.split_capacity(d, min_lot=MIN_LOT_SQFT, shared_drive=SHARED_DRIVE, drive_ft=SHARED_DRIVE_FT)[["lots"]])
    return A.load_parcels().merge(d[[A.RPC, "il_ratio", "assessed_land", "assessed_improvement", "land_psf",
                                     "above_grade_sqft", "lot_area", "lots", "neighborhood"]], on=A.RPC)


def map_bungalow_il(b=None, save=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    P = core.apply_style()
    if b is None:
        b = bungalow_lots()
    sfd = A.load_parcels()
    sfd = sfd[sfd[A.RPC].isin(A.load_properties().query("class_code == '511'")[A.RPC])]
    new = A.load_new_houses()
    new = new[new["assessed_improvement"].gt(0) & new["assessed_land"].gt(0)]
    new_il = (new["assessed_improvement"] / new["assessed_land"]).median()
    fig, ax = plt.subplots(figsize=(10, 11))
    _base(ax, sfd, P)
    ramp = P["blue_ramp"]
    colors = [ramp[6], ramp[5], ramp[3], ramp[2], ramp[1]]      # darker = land dwarfs the house
    labels = IL_LABELS
    b["il_bin"] = pd.cut(b["il_ratio"], IL_BINS, labels=labels, right=False)
    handles = []
    for lab, color in zip(labels, colors):
        sub = b[b["il_bin"] == lab]
        sub.plot(ax=ax, color=color, linewidth=0)
        handles.append(Patch(color=color, label=f"{lab} ({len(sub):,})"))
    _basemap(ax)
    handles.append(Patch(color="#e4e3df", label="Other single-family lots"))
    ax.legend(handles=handles, title="Building value ÷ land value (2025 assessment)", loc="upper left",
              bbox_to_anchor=(0, 0), ncol=3, fontsize=9.5, title_fontsize=10)
    med = b["il_ratio"].median()
    ax.set_title(f"Arlington's smaller houses sit on land worth about {1 / med:.0f} times the house")
    core.subtitle(ax, f"{len(b):,} eligible lots with a house ≤{BUNGALOW_SQFT:,} sq ft · median I/L {med:.2f} "
                      f"(land ≈ {1 / med:.0f}× the building) vs. {new_il:.2f} for new houses built since 2010")
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "bungalow_il_ratio.png", bbox_inches="tight")
    return fig


def _new_houses_il():
    """New single-family houses (built since NEW_HOUSE_YEAR) with assessed I/L."""
    n = A.load_new_houses()
    n = n[n["assessed_improvement"].gt(0) & n["assessed_land"].gt(0)].drop_duplicates(A.RPC).copy()
    n["il_ratio"] = n["assessed_improvement"] / n["assessed_land"]
    return n


def map_bungalow_deficit(b=None, save=True):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    P = core.apply_style()
    if b is None:
        b = bungalow_lots()
    sfd = A.load_parcels()
    sfd = sfd[sfd[A.RPC].isin(A.load_properties().query("class_code == '511'")[A.RPC])]
    new = _new_houses_il()
    new_lots = sfd.merge(new[[A.RPC, "il_ratio"]], on=A.RPC)
    new_il = new["il_ratio"].median()
    fig, ax = plt.subplots(figsize=(10, 11))
    _base(ax, sfd, P)
    new_lots.plot(ax=ax, color=P["blue"], linewidth=0)
    b["il_bin"] = pd.cut(b["il_ratio"], IL_BINS, labels=IL_LABELS, right=False)
    handles = []
    for lab, color in zip(IL_LABELS, RED_RAMP):
        sub = b[b["il_bin"] == lab]
        sub.plot(ax=ax, color=color, linewidth=0)
        handles.append(Patch(color=color, label=f"{lab} ({len(sub):,})"))
    _basemap(ax)
    handles += [Patch(color=P["blue"], label=f"New house built {NEW_HOUSE_YEAR}+ (median {new_il:.2f}; {len(new_lots):,})"),
                Patch(color="#e4e3df", label="Other single-family lots")]
    ax.legend(handles=handles, title=f"Houses ≤{BUNGALOW_SQFT:,} sq ft: building value ÷ land value, 2025 assessment",
              loc="upper left", bbox_to_anchor=(0, 0), ncol=3, fontsize=9.5, title_fontsize=10)
    med = b["il_ratio"].median()
    ax.set_title("Small houses use only a sliver of their land's value")
    core.subtitle(ax, f"Darker red = less building per dollar of land · small-house median I/L {med:.2f} is "
                      f"{med / new_il:.0%} of the {new_il:.2f} for new houses (blue)")
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "bungalow_il_deficit.png", bbox_inches="tight")
    return fig


def il_groups(b=None):
    """Median I/L by house group: the bungalows vs. other existing houses vs. new houses."""
    if b is None:
        b = bungalow_lots()
    h = A.load_existing_houses()
    h = h[h["assessed_improvement"].gt(0) & h["assessed_land"].gt(0)].copy()
    h["il_ratio"] = h["assessed_improvement"] / h["assessed_land"]
    built = h["dwelling_year_built"].fillna(h["year_built"])
    new = _new_houses_il()
    old = h[built.lt(2000) & ~h[A.RPC].isin(new[A.RPC]) & ~h[A.RPC].isin(b[A.RPC])]
    groups = {
        f"Older houses, ≤{BUNGALOW_SQFT:,} sq ft\n(the houses on the map)": b["il_ratio"],
        f"Older houses, {BUNGALOW_SQFT:,}–{LARGE_HOUSE_SQFT:,} sq ft": old.loc[old["above_grade_sqft"].between(BUNGALOW_SQFT, LARGE_HOUSE_SQFT, inclusive="right"), "il_ratio"],
        f"Older houses, over {LARGE_HOUSE_SQFT:,} sq ft": old.loc[old["above_grade_sqft"].gt(LARGE_HOUSE_SQFT), "il_ratio"],
        f"New houses built {NEW_HOUSE_YEAR}+": new["il_ratio"],
    }
    return pd.DataFrame({"group": list(groups), "median_il": [g.median() for g in groups.values()],
                         "p25": [g.quantile(.25) for g in groups.values()], "p75": [g.quantile(.75) for g in groups.values()],
                         "houses": [len(g) for g in groups.values()]})


def il_comparison_chart(b=None, save=True):
    """Square column chart (article-friendly): median I/L from older small houses to new houses."""
    import matplotlib.pyplot as plt
    P = core.apply_style()
    g = il_groups(b)                                               # small older houses first, new houses last
    labels = [f"Older houses\n≤{BUNGALOW_SQFT:,} sq ft\n(on the map)",
              f"Older houses\n{BUNGALOW_SQFT:,}–{LARGE_HOUSE_SQFT:,} sq ft",
              f"Older houses\nover {LARGE_HOUSE_SQFT:,} sq ft",
              f"New houses\nbuilt {NEW_HOUSE_YEAR}+"]
    colors = [P["red"]] + [P["light_gray"]] * (len(g) - 2) + [P["blue"]]
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.bar(g.index, g["median_il"], width=0.62, color=colors, zorder=2)
    for i, r in g.iterrows():
        ax.text(i, r.median_il + 0.03, f"{r.median_il:.2f}", ha="center", va="bottom", fontsize=13,
                fontweight="bold", color=P["ink"], zorder=4)
        ax.text(i, r.median_il + 0.115, f"{r.houses:,} houses", ha="center", va="bottom", fontsize=9,
                color=P["ink2"], zorder=4)
    ax.axhline(1, color=P["baseline_gray"], lw=1, ls="--", zorder=1)
    ax.text(-0.38, 1.03, "Building worth as much as the land", fontsize=9, color=P["ink2"], va="bottom")
    ax.set_xticks(g.index, labels, fontsize=10)
    ax.set_ylim(0, max(1.6, g["median_il"].max() * 1.2))
    ax.set_ylabel("Median building value ÷ land value (2025 assessment)")
    b_il, n_il = g["median_il"].iloc[0], g["median_il"].iloc[-1]
    ax.set_title(f"New houses carry about {n_il / b_il:.0f}× more building\nper dollar of land than older small houses", pad=52)
    core.subtitle(ax, "Arlington single-family houses · older = built before 2000\n"
                      "small houses = lots eligible for the small-lot option")
    if save:
        OUT.mkdir(parents=True, exist_ok=True)
        fig.savefig(OUT / "il_ratio_comparison.png", bbox_inches="tight")
    return fig


def main():
    parcels, stations, stops = splittable_lots()
    map_splittable(parcels)
    map_transit(parcels, stations, stops)
    cols = [A.RPC, "lots", "layout", "lot_area", "sf_zone", "national_register_district", "metro_miles", "bus_miles",
            "near_metro", "near_bus", "transit_access"]
    parcels[cols].round(3).to_csv(OUT.parent / "splittable_lots_transit.csv", index=False)
    print(parcels["transit_access"].value_counts().to_string())
    b = bungalow_lots()
    map_bungalow_il(b)
    map_bungalow_deficit(b)
    il_comparison_chart(b)
    il_groups(b).round(3).to_csv(OUT.parent / "il_ratio_groups.csv", index=False)
    b.drop(columns="geometry").round(3).to_csv(OUT.parent / "bungalow_il_ratio.csv", index=False)
    print(f"Wrote {OUT / 'splittable_lots.png'} and {OUT / 'splittable_lots_transit.png'}")


if __name__ == "__main__":
    main()
