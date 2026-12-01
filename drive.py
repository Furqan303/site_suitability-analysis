import os
import sys

# --- 0. Fix PROJ/GDAL data paths BEFORE importing geo libraries -------------
# A system-wide PROJ_LIB/GDAL_DATA (from the PostgreSQL/PostGIS install) points
# to an old proj.db, which breaks every CRS operation in this env.
_prefix = sys.prefix
os.environ["PROJ_DATA"] = os.path.join(_prefix, "Library", "share", "proj")
os.environ["PROJ_LIB"] = os.environ["PROJ_DATA"]
os.environ["GDAL_DATA"] = os.path.join(_prefix, "Library", "share", "gdal")

import geopandas as gpd  # noqa: E402
import osmnx as ox  # noqa: E402

# --- OSMnx settings -----------------------------------------------------------
# The default server (overpass-api.de) is frequently overloaded (502 / timeouts),
# so try mirrors in order.
OVERPASS_ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api",
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
]
ox.settings.requests_timeout = 900
ox.settings.log_console = True
ox.settings.use_cache = True
# The AOI is ~39,500 km2; with the default 2,500 km2 limit OSMnx splits it into
# 29 slow sequential requests. A single drive-network query is far faster.
ox.settings.max_query_area_size = 1e12
# Skip the /status pre-check (it hangs on busy mirrors).
ox.settings.overpass_rate_limit = False

# 1. Read the AOI
aoi_gdf = gpd.read_file("data/DG_khan.geojson")
aoi_gdf = aoi_gdf.set_crs("EPSG:4326") if aoi_gdf.crs is None else aoi_gdf.to_crs("EPSG:4326")
aoi_polygon = aoi_gdf.geometry.union_all()  # unary_union is deprecated

# 2. Download the drive network (graph_from_polygon already clips to the AOI)
G = None
for attempt in range(2):
    for url in OVERPASS_ENDPOINTS:
        ox.settings.overpass_url = url
        try:
            print(f"Querying {url} (attempt {attempt + 1}) ...")
            G = ox.graph_from_polygon(aoi_polygon, network_type="drive", retain_all=True)
            break
        except Exception as e:  # noqa: BLE001
            print(f"  failed: {type(e).__name__}: {str(e)[:200]}")
    if G is not None:
        break
if G is None:
    sys.exit("All Overpass endpoints failed - try again later.")

# 3. Add speeds and travel times
G = ox.add_edge_speeds(G)
G = ox.add_edge_travel_times(G)

# 4. Convert to GeoDataFrames
nodes, edges = ox.graph_to_gdfs(G)

# 5. Save GeoJSON (list-valued OSM attributes -> strings for GeoJSON compatibility)
def _stringify_lists(gdf):
    gdf = gdf.copy()
    for col in gdf.columns:
        if col != gdf.geometry.name and gdf[col].map(lambda v: isinstance(v, list)).any():
            gdf[col] = gdf[col].map(lambda v: ",".join(map(str, v)) if isinstance(v, list) else v)
    return gdf

edges_out = _stringify_lists(edges.reset_index())
edges_out.to_file("data/drive.geojson", driver="GeoJSON")
print(f"Saved data/drive.geojson: {len(edges_out):,} edges, {len(nodes):,} nodes")

# 6. Parquet output (requires pyarrow: `conda install pyarrow`)
try:
    nodes.to_parquet("data/road_nodes.parquet")
    edges.to_parquet("data/road_edges.parquet")
except ImportError:
    print("pyarrow not installed - skipped parquet output")
