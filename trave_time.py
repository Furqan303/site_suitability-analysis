import math
import os
import sys
from pathlib import Path


def configure_geospatial_env():
    """Force PROJ/GDAL/pyproj/pyogrio to use this Conda environment's data dirs."""
    env_root = Path(sys.executable).resolve().parent
    if env_root.name.lower() == "scripts" and (env_root.parent / "Library").exists():
        env_root = env_root.parent

    lib_share = env_root / "Library" / "share"
    proj_dir = lib_share / "proj"
    gdal_dir = lib_share / "gdal"

    if proj_dir.exists():
        for var in ("PROJ_LIB", "PROJ_DATA"):
            os.environ[var] = str(proj_dir)
    if gdal_dir.exists():
        os.environ["GDAL_DATA"] = str(gdal_dir)

    lib_bin = env_root / "Library" / "bin"
    if lib_bin.exists():
        os.environ["PATH"] = f"{lib_bin};{os.environ.get('PATH', '')}"

    if proj_dir.exists():
        import pyproj

        pyproj.datadir.set_data_dir(str(proj_dir))


configure_geospatial_env()

# Safe to import geospatial libraries after configure_geospatial_env()
import geopandas as gpd  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")  # headless backend: we only save PNGs
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import osmnx as ox  # noqa: E402
import pandas as pd  # noqa: E402
import shapely  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from shapely.geometry import LineString, MultiLineString  # noqa: E402


# ==============================================================================
# CONFIGURATION
# ==============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


def resolve_input_file(filename: str) -> Path:
    """Look in data/<filename> first, then project root <filename>."""
    candidates = [DATA_DIR / filename, BASE_DIR / filename]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"Could not find '{filename}'. Checked:\n"
        f"  - {candidates[0]}\n"
        f"  - {candidates[1]}\n"
        f"Move '{filename}' into '{DATA_DIR}' and run again."
    )


POP_SHEET_NAME = "Population_Points"
POP_COL = "Estimated_Population_2023"

METRIC_CRS = "EPSG:32642"  # UTM Zone 42N (meters) for D.G. Khan Division
GEO_CRS = "EPSG:4326"

SPEED_KMH_BY_HIGHWAY = {
    "motorway": 80.0,
    "motorway_link": 65.0,
    "trunk": 80.0,
    "trunk_link": 60.0,
    "primary": 60.0,
    "primary_link": 50.0,
    "secondary": 50.0,
    "secondary_link": 40.0,
    "tertiary": 40.0,
    "tertiary_link": 35.0,
    "residential": 30.0,
    "living_street": 20.0,
    "unclassified": 30.0,
    "service": 20.0,
    "road": 30.0,
}
DEFAULT_SPEED_KMH = 30.0

CUTOFF_MINUTES = [5, 10, 20]
NODE_BUFFER_METERS = 350.0
SNAP_WARN_METERS = 1000.0  # warn when a point is this far from the road network


# ==============================================================================
# STEP 2: LOAD DATA & BUILD TRAVEL-TIME GRAPH FROM drive.geojson
# ==============================================================================
def extract_highway_type(val) -> str:
    """
    Normalize OSM highway values into a single lowercase string.
    Handles lists (['primary', 'secondary']) and the comma-joined strings that
    drive.py writes for merged edges ('residential,unclassified'); the fastest
    class is used so the edge gets the best known speed.
    """
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "unclassified"
    parts = val if isinstance(val, (list, tuple)) else str(val).split(",")
    parts = [str(p).strip().strip("[]'\" ").lower() for p in parts]
    parts = [p for p in parts if p]
    if not parts:
        return "unclassified"
    return max(parts, key=lambda p: SPEED_KMH_BY_HIGHWAY.get(p, DEFAULT_SPEED_KMH))


def explode_line_geometries(geom):
    """Yield individual LineString parts from LineString or MultiLineString."""
    if geom is None or geom.is_empty:
        return
    if isinstance(geom, LineString):
        if len(geom.coords) >= 2:
            yield geom
    elif isinstance(geom, MultiLineString):
        for part in geom.geoms:
            if isinstance(part, LineString) and len(part.coords) >= 2:
                yield part


def round_coord(pt, precision: int = 2):
    """Snap nearby endpoints in metric coordinates (cm precision) to connect segments."""
    return (round(pt[0], precision), round(pt[1], precision))


def parse_oneway(val) -> str:
    """Return 'forward', 'reverse' or 'both' for an OSM/OSMnx oneway value."""
    s = str(val).strip().lower()
    if s in {"yes", "true", "1"}:
        return "forward"
    if s == "-1":
        return "reverse"
    return "both"


def build_road_graph(roads_gdf_metric: gpd.GeoDataFrame) -> nx.MultiDiGraph:
    """
    Build a directed graph in METRIC_CRS with node attributes (x, y)
    and edge attributes (length [m], speed_kmh, travel_time [s], highway).

    drive.geojson (OSMnx export) already holds BOTH directions of two-way roads
    as separate rows, so each directed segment is stored once (keeping the
    fastest one) instead of being duplicated as parallel edges.
    """
    node_id_map = {}
    node_xy = {}
    edges = {}  # (u, v) -> (travel_time, length, speed_kmh, highway)

    def get_or_create_node(xy_tuple):
        key = round_coord(xy_tuple, precision=2)
        nid = node_id_map.get(key)
        if nid is None:
            nid = len(node_id_map) + 1
            node_id_map[key] = nid
            node_xy[nid] = key
        return nid

    def add_directed(u, v, seg_len, speed_kmh, t, hw):
        cur = edges.get((u, v))
        if cur is None or t < cur[0]:
            edges[(u, v)] = (t, seg_len, speed_kmh, hw)

    has_oneway = "oneway" in roads_gdf_metric.columns
    has_hw = "highway" in roads_gdf_metric.columns
    hw_vals = roads_gdf_metric["highway"].to_numpy() if has_hw else [None] * len(roads_gdf_metric)
    ow_vals = roads_gdf_metric["oneway"].to_numpy() if has_oneway else [None] * len(roads_gdf_metric)

    for hw_raw, ow_raw, geom in zip(hw_vals, ow_vals, roads_gdf_metric.geometry.to_numpy()):
        hw = extract_highway_type(hw_raw)
        speed_kmh = SPEED_KMH_BY_HIGHWAY.get(hw, DEFAULT_SPEED_KMH)
        speed_mps = speed_kmh * 1000.0 / 3600.0
        direction = parse_oneway(ow_raw)

        for line in explode_line_geometries(geom):
            coords = list(line.coords)
            for i in range(len(coords) - 1):
                p1 = coords[i]
                p2 = coords[i + 1]
                seg_len = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                if seg_len <= 0.0:
                    continue

                u = get_or_create_node(p1)
                v = get_or_create_node(p2)
                if u == v:
                    continue

                # Real travel time; no artificial 1-second floor per segment
                # (that inflated times on densely-noded urban streets).
                t = seg_len / speed_mps

                if direction in ("forward", "both"):
                    add_directed(u, v, seg_len, speed_kmh, t, hw)
                if direction in ("reverse", "both"):
                    add_directed(v, u, seg_len, speed_kmh, t, hw)

    G = nx.MultiDiGraph(crs=METRIC_CRS)
    G.add_nodes_from((nid, {"x": float(xy[0]), "y": float(xy[1])}) for nid, xy in node_xy.items())
    G.add_edges_from(
        (u, v, {"length": ln, "speed_kmh": sp, "travel_time": t, "highway": hw})
        for (u, v), (t, ln, sp, hw) in edges.items()
    )
    return G


def load_population_points(pop_excel_path: Path) -> gpd.GeoDataFrame:
    """
    Read census population points, dropping the sheet's 'Total' summary row
    (and any other row without coordinates), and check the sum still matches
    the sheet's own total.
    """
    pop_df = pd.read_excel(pop_excel_path, sheet_name=POP_SHEET_NAME)
    pop_df["Latitude"] = pd.to_numeric(pop_df["Latitude"], errors="coerce")
    pop_df["Longitude"] = pd.to_numeric(pop_df["Longitude"], errors="coerce")

    is_total = pop_df["Point_ID"].astype(str).str.strip().str.lower().eq("total")
    sheet_total = pop_df.loc[is_total, POP_COL].sum() if is_total.any() else None

    no_xy = pop_df["Latitude"].isna() | pop_df["Longitude"].isna()
    dropped = pop_df[is_total | no_xy]
    if len(dropped):
        print(
            f"Dropped {len(dropped)} non-point row(s) from '{POP_SHEET_NAME}': "
            f"{dropped['Point_ID'].astype(str).tolist()}"
        )
    pop_df = pop_df[~(is_total | no_xy)].reset_index(drop=True)

    if sheet_total is not None:
        pts_total = pop_df[POP_COL].sum()
        assert np.isclose(pts_total, sheet_total), (
            f"Population points sum ({pts_total:,}) != sheet Total row ({sheet_total:,})"
        )
        print(f"Population points: {len(pop_df)} | sum {pts_total:,} matches sheet Total row")

    return gpd.GeoDataFrame(
        pop_df,
        geometry=gpd.points_from_xy(pop_df["Longitude"], pop_df["Latitude"]),
        crs=GEO_CRS,
    )


def load_inputs():
    """Load roads, hospitals, division boundary, and 2023 census population points."""
    roads_path = resolve_input_file("drive.geojson")
    hospitals_path = resolve_input_file("hospitals.geojson")
    boundary_path = resolve_input_file("DG_khan.geojson")
    pop_excel_path = resolve_input_file(
        "D.G. Khan Division Population Points (PBS Census 2023).xlsx"
    )

    roads = gpd.read_file(roads_path, columns=["highway", "oneway"])
    if roads.crs is None:
        roads = roads.set_crs(GEO_CRS)
    roads_metric = roads.to_crs(METRIC_CRS)

    hospitals = gpd.read_file(hospitals_path)
    if hospitals.crs is None:
        hospitals = hospitals.set_crs(GEO_CRS)
    hospitals = hospitals[hospitals.geometry.notna() & ~hospitals.geometry.is_empty]
    hospitals_metric = hospitals.to_crs(METRIC_CRS)
    # Polygons (building outlines) -> a point inside them, so .x/.y work
    if not (hospitals_metric.geom_type == "Point").all():
        hospitals_metric = hospitals_metric.set_geometry(hospitals_metric.representative_point())
    hospitals_metric = hospitals_metric.reset_index(drop=True)

    boundary = gpd.read_file(boundary_path)
    if boundary.crs is None:
        boundary = boundary.set_crs(GEO_CRS)
    boundary_metric = boundary.to_crs(METRIC_CRS)

    pop_metric = load_population_points(pop_excel_path).to_crs(METRIC_CRS)

    return roads_metric, hospitals_metric, boundary_metric, pop_metric


def verify_graph(G: nx.MultiDiGraph):
    """Step 2 Verification: print node/edge counts and check travel_time values."""
    n_nodes = G.number_of_nodes()
    n_edges = G.number_of_edges()
    times = np.array([d["travel_time"] for _, _, d in G.edges(data=True)], dtype=float)

    print("\n=== STEP 2 VERIFICATION: ROAD NETWORK GRAPH ===")
    print(f"Nodes: {n_nodes:,} | Directed Edges: {n_edges:,}")
    print(
        f"travel_time (sec) -> min: {times.min():.3f}, median: {np.median(times):.2f}, "
        f"mean: {times.mean():.2f}, max: {times.max():.2f}"
    )
    assert n_nodes > 0 and n_edges > 0, "Graph has no nodes or edges!"
    assert np.all(np.isfinite(times)) and np.all(times > 0), "Found invalid travel_time values!"


# ==============================================================================
# STEP 3: SNAP HOSPITALS AND DEMAND POINTS TO NEAREST NODES
# ==============================================================================
def largest_strong_component(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """
    Subgraph view of the largest strongly connected component. drive.py keeps
    small disconnected road fragments (retain_all=True); snapping onto one of
    those would make a point look 'unreachable' even when a main road is close.
    """
    nodes = max(nx.strongly_connected_components(G), key=len)
    return G.subgraph(nodes)


def snap_points_to_graph(G: nx.MultiDiGraph, gdf_metric: gpd.GeoDataFrame):
    """Snap metric-CRS points to nearest graph nodes; returns (node_ids, distances_m)."""
    xs = gdf_metric.geometry.x.to_numpy(dtype=float)
    ys = gdf_metric.geometry.y.to_numpy(dtype=float)
    bad = ~(np.isfinite(xs) & np.isfinite(ys))
    if bad.any():
        raise ValueError(f"{bad.sum()} point(s) have missing/invalid coordinates; clean the input first.")
    snapped, dists = ox.distance.nearest_nodes(G, X=xs, Y=ys, return_dist=True)
    return np.asarray(snapped), np.asarray(dists, dtype=float)


def verify_snapping(hospitals_df: pd.DataFrame, pop_df: pd.DataFrame):
    """Step 3 Verification: check for missing node IDs and print sample snapped records."""
    hosp_nulls = int(pd.isna(hospitals_df["nearest_node"]).sum())
    pop_nulls = int(pd.isna(pop_df["nearest_node"]).sum())

    print("\n=== STEP 3 VERIFICATION: SNAPPED NODES ===")
    print(f"Hospitals snapped: {len(hospitals_df)} (missing node IDs: {hosp_nulls})")
    print(f"Demand points snapped: {len(pop_df)} (missing node IDs: {pop_nulls})")
    assert hosp_nulls == 0 and pop_nulls == 0, "Missing snapped node IDs detected!"

    for label, df in (("Hospitals", hospitals_df), ("Demand points", pop_df)):
        d = df["snap_dist_m"]
        far = int((d > SNAP_WARN_METERS).sum())
        print(
            f"{label} snap distance (m) -> median: {d.median():.0f}, max: {d.max():.0f}, "
            f"> {SNAP_WARN_METERS:.0f} m: {far}"
        )

    far_pop = pop_df[pop_df["snap_dist_m"] > SNAP_WARN_METERS]
    if len(far_pop):
        print("WARNING: demand points far from the drive network (travel time ignores this gap):")
        print(far_pop[["Point_ID", "Settlement_Name", "snap_dist_m"]].round(0).to_string(index=False))

    name_col = "name" if "name" in hospitals_df.columns else hospitals_df.columns[0]
    print("\nSample snapped hospitals:")
    print(hospitals_df[[name_col, "nearest_node", "snap_dist_m"]].head(5).round(1).to_string(index=False))

    print("\nSample snapped demand points:")
    print(
        pop_df[["Point_ID", "Settlement_Name", POP_COL, "nearest_node", "snap_dist_m"]]
        .head(5)
        .round(1)
        .to_string(index=False)
    )


# ==============================================================================
# STEP 4: MULTI-SOURCE DIJKSTRA & POPULATION TIER CLASSIFICATION
# ==============================================================================
TIER_ORDER = ["0-5 min", "5-10 min", "10-20 min", "> 20 min"]


def classify_tier(minutes: float) -> str:
    if np.isnan(minutes) or np.isinf(minutes) or minutes > 20.0:
        return "> 20 min"
    if minutes <= 5.0:
        return "0-5 min"
    if minutes <= 10.0:
        return "5-10 min"
    return "10-20 min"


def compute_travel_times_and_tiers(
    G: nx.MultiDiGraph,
    hospital_nodes: list,
    pop_df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """
    Travel time (seconds) from every node TO its nearest hospital, using edge
    'travel_time'. Dijkstra runs on the reversed graph so one-way streets are
    respected in the patient -> hospital direction. Then map to demand points,
    classify 5-/10-/20-minute tiers, and flag underserved points.
    """
    unique_sources = list(dict.fromkeys(hospital_nodes))
    node_time_sec = nx.multi_source_dijkstra_path_length(
        G.reverse(copy=False), sources=unique_sources, weight="travel_time"
    )

    df = pop_df.copy()
    df["travel_time_sec"] = df["nearest_node"].map(node_time_sec).astype(float)
    df["travel_time_min"] = df["travel_time_sec"] / 60.0
    df["reachable_on_road"] = df["travel_time_sec"].notna()
    df["travel_tier"] = pd.Categorical(
        df["travel_time_min"].apply(classify_tier), categories=TIER_ORDER, ordered=True
    )

    df["underserved_over_15min"] = df["travel_time_min"].isna() | (df["travel_time_min"] > 15.0)
    df["underserved_over_20min"] = df["travel_time_min"].isna() | (df["travel_time_min"] > 20.0)

    summary = (
        df.groupby("travel_tier", observed=False)
        .agg(
            demand_points=("Point_ID", "count"),
            population_2023=(POP_COL, "sum"),
            avg_travel_min=("travel_time_min", "mean"),
            max_travel_min=("travel_time_min", "max"),
        )
        .reindex(TIER_ORDER)
        .fillna({"demand_points": 0, "population_2023": 0})
    )
    summary["demand_points"] = summary["demand_points"].astype(int)
    total_pop = df[POP_COL].sum()
    summary["pop_share_pct"] = (summary["population_2023"] / total_pop) * 100.0

    df["travel_tier"] = df["travel_tier"].astype(str)  # plain text for GPKG/CSV export
    return node_time_sec, df, summary


def verify_tiers(pop_df: pd.DataFrame, summary: pd.DataFrame):
    """Step 4 Verification: check population conservation and print tier summary."""
    input_total = float(pop_df[POP_COL].sum())
    tier_total = float(summary["population_2023"].sum())
    unreachable_count = int((~pop_df["reachable_on_road"]).sum())
    unreachable_pop = float(pop_df.loc[~pop_df["reachable_on_road"], POP_COL].sum())
    u15_pop = float(pop_df.loc[pop_df["underserved_over_15min"], POP_COL].sum())
    u20_pop = float(pop_df.loc[pop_df["underserved_over_20min"], POP_COL].sum())

    print("\n=== STEP 4 VERIFICATION: TRAVEL-TIME TIERS ===")
    print(summary.round(2).to_string())
    print(f"\nInput Population Sum:  {input_total:,.0f}")
    print(f"Tiered Population Sum: {tier_total:,.0f}")
    print(f"Unreachable demand points: {unreachable_count} (pop: {unreachable_pop:,.0f})")
    print(f"Underserved (> 15 min): {u15_pop:,.0f} ({u15_pop / input_total * 100:.2f}%)")
    print(f"Underserved (> 20 min): {u20_pop:,.0f} ({u20_pop / input_total * 100:.2f}%)")
    assert np.isclose(input_total, tier_total, rtol=1e-9, atol=1e-3), (
        f"Population mismatch: input={input_total}, tiered={tier_total}"
    )


# ==============================================================================
# STEP 5: BUILD SERVICE-AREA POLYGONS & EXPORT OUTPUTS
# ==============================================================================
def build_service_area_polygons(
    G: nx.MultiDiGraph,
    node_time_sec: dict,
    boundary_metric: gpd.GeoDataFrame,
    cutoffs_min: list[int] = CUTOFF_MINUTES,
    buffer_m: float = NODE_BUFFER_METERS,
) -> gpd.GeoDataFrame:
    """
    For each cutoff (5, 10, 20 min), collect reachable nodes <= cutoff,
    buffer points in METRIC_CRS, dissolve, clip to D.G. Khan boundary,
    and return a GeoDataFrame sorted from largest to smallest zone.
    """
    boundary_geom = shapely.make_valid(boundary_metric.geometry.union_all())

    reached = np.fromiter(node_time_sec.keys(), dtype=np.int64, count=len(node_time_sec))
    reached_sec = np.fromiter(node_time_sec.values(), dtype=float, count=len(node_time_sec))
    xs = np.array([G.nodes[n]["x"] for n in reached], dtype=float)
    ys = np.array([G.nodes[n]["y"] for n in reached], dtype=float)

    records = []
    for cutoff in cutoffs_min:
        mask = reached_sec <= cutoff * 60.0
        n_pts = int(mask.sum())
        if n_pts == 0:
            continue

        pts = shapely.points(xs[mask], ys[mask])
        buffered = shapely.union_all(shapely.buffer(pts, buffer_m, quad_segs=8))
        clipped = shapely.make_valid(buffered.intersection(boundary_geom))
        if clipped.is_empty:
            continue

        records.append(
            {
                "cutoff_min": int(cutoff),
                "zone_label": f"<= {cutoff} min",
                "reachable_nodes": n_pts,
                "area_km2": float(clipped.area / 1e6),
                "geometry": clipped,
            }
        )

    if not records:
        return gpd.GeoDataFrame(
            columns=["cutoff_min", "zone_label", "reachable_nodes", "area_km2", "geometry"],
            geometry="geometry",
            crs=METRIC_CRS,
        )
    zones_gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=METRIC_CRS)
    return zones_gdf.sort_values("cutoff_min", ascending=False).reset_index(drop=True)


def export_and_plot(
    pop_classified_gdf: gpd.GeoDataFrame,
    hospitals_metric: gpd.GeoDataFrame,
    boundary_metric: gpd.GeoDataFrame,
    zones_gdf: gpd.GeoDataFrame,
    summary_df: pd.DataFrame,
):
    """Save GeoPackages, CSV, summary table, and a preview map PNG to outputs/."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    demand_gpkg = OUTPUT_DIR / "demand_travel_times.gpkg"
    demand_csv = OUTPUT_DIR / "demand_travel_times.csv"
    summary_csv = OUTPUT_DIR / "travel_time_tier_summary.csv"
    zones_gpkg = OUTPUT_DIR / "service_zones_5_10_20min.gpkg"
    map_png = OUTPUT_DIR / "service_zones_preview.png"

    # Overwrite cleanly on re-runs (GPKG would otherwise keep stale layers)
    for f in (demand_gpkg, zones_gpkg):
        if f.exists():
            f.unlink()

    pop_classified_gdf.to_file(demand_gpkg, layer="demand_points", driver="GPKG")
    pop_classified_gdf.drop(columns="geometry").to_csv(demand_csv, index=False, encoding="utf-8-sig")
    summary_df.rename_axis("travel_tier").reset_index().to_csv(summary_csv, index=False)
    zones_gdf.to_file(zones_gpkg, layer="service_zones", driver="GPKG")

    fig, ax = plt.subplots(figsize=(10, 11), dpi=150)
    boundary_metric.plot(ax=ax, facecolor="#f7f7f7", edgecolor="#444444", linewidth=1.2)

    palette = {20: "#fee090", 10: "#91bfdb", 5: "#4575b4"}
    handles = []
    for _, zrow in zones_gdf.iterrows():  # sorted 20 -> 10 -> 5 so smaller zones draw on top
        c = int(zrow["cutoff_min"])
        color = palette.get(c, "#74add1")
        gpd.GeoSeries([zrow.geometry], crs=METRIC_CRS).plot(
            ax=ax, color=color, alpha=0.55, edgecolor="#222222", linewidth=0.6
        )
        handles.append(Patch(facecolor=color, edgecolor="#222222", alpha=0.55, label=f"Drive zone: <= {c} min"))

    pop_classified_gdf.plot(ax=ax, markersize=14, color="#2b2b2b", alpha=0.65)
    hospitals_metric.plot(
        ax=ax, marker="^", markersize=65, color="#d7191c", edgecolor="white", linewidth=0.7
    )
    # Polygon collections don't show in automatic legends -> explicit handles
    handles += [
        Line2D([], [], marker="o", linestyle="", color="#2b2b2b", alpha=0.65, markersize=5,
               label="Population demand points"),
        Line2D([], [], marker="^", linestyle="", color="#d7191c", markeredgecolor="white",
               markersize=9, label="Hospitals"),
    ]

    ax.set_title("D.G. Khan Division Hospital Drive-Time Service Zones", fontsize=13)
    ax.set_xlabel("Easting (m, EPSG:32642)")
    ax.set_ylabel("Northing (m, EPSG:32642)")
    ax.legend(handles=handles, loc="lower left", frameon=True)
    plt.tight_layout()
    plt.savefig(map_png)
    plt.close(fig)

    return [demand_gpkg, demand_csv, summary_csv, zones_gpkg, map_png]


def verify_outputs(files: list[Path], zones_gdf: gpd.GeoDataFrame):
    """Step 5 Verification: confirm exported files exist and geometries are valid."""
    print("\n=== STEP 5 VERIFICATION: OUTPUTS & SERVICE ZONES ===")
    for f in files:
        assert f.exists() and f.stat().st_size > 0, f"Missing or empty output file: {f}"
        print(f"Saved: {f.name} ({f.stat().st_size:,} bytes)")

    assert len(zones_gdf) > 0, "No service-area polygons generated!"
    prev_area = 0.0
    for _, row in zones_gdf.sort_values("cutoff_min").iterrows():
        geom = row.geometry
        assert not geom.is_empty and geom.is_valid and geom.area > 0, (
            f"Invalid/empty geometry for {row['zone_label']}"
        )
        assert row["area_km2"] >= prev_area, "Service zones should grow with the cutoff!"
        prev_area = row["area_km2"]
        print(
            f"Zone {row['zone_label']:<9} | nodes: {row['reachable_nodes']:>7,} | "
            f"area: {row['area_km2']:>9.2f} km2 | valid: {geom.is_valid}"
        )


def main():
    roads_metric, hospitals_metric, boundary_metric, pop_metric = load_inputs()

    G = build_road_graph(roads_metric)
    verify_graph(G)

    # Snap only onto the main connected network (avoids isolated road fragments)
    G_main = largest_strong_component(G)
    print(
        f"Largest strongly connected component: {G_main.number_of_nodes():,} nodes "
        f"({G_main.number_of_nodes() / G.number_of_nodes() * 100:.1f}% of graph)"
    )

    hospitals_metric = hospitals_metric.copy()
    pop_metric = pop_metric.copy()
    hospitals_metric["nearest_node"], hospitals_metric["snap_dist_m"] = snap_points_to_graph(
        G_main, hospitals_metric
    )
    pop_metric["nearest_node"], pop_metric["snap_dist_m"] = snap_points_to_graph(G_main, pop_metric)
    verify_snapping(hospitals_metric, pop_metric)

    node_time_sec, pop_classified, summary_df = compute_travel_times_and_tiers(
        G=G,
        hospital_nodes=hospitals_metric["nearest_node"].tolist(),
        pop_df=pop_metric,
    )
    verify_tiers(pop_classified, summary_df)

    zones_gdf = build_service_area_polygons(
        G=G,
        node_time_sec=node_time_sec,
        boundary_metric=boundary_metric,
        cutoffs_min=CUTOFF_MINUTES,
        buffer_m=NODE_BUFFER_METERS,
    )
    exported_files = export_and_plot(
        pop_classified_gdf=pop_classified,
        hospitals_metric=hospitals_metric,
        boundary_metric=boundary_metric,
        zones_gdf=zones_gdf,
        summary_df=summary_df,
    )
    verify_outputs(exported_files, zones_gdf)
    print("\nCompleted successfully.")


if __name__ == "__main__":
    main()
