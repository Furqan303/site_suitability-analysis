# D.G. Khan Division Hospital Site Suitability & Accessibility Analysis

Geospatial network analysis and location-allocation modeling for evaluating hospital drive-time accessibility and siting new healthcare facilities in **Dera Ghazi Khan (D.G. Khan) Division**, Pakistan.

The pipeline downloads the OpenStreetMap drive road network, computes patient-to-hospital travel times to existing hospitals against 2023 Pakistan Bureau of Statistics (PBS) census population points, generates drive-time service zones, and solves a **Maximal Covering Location Problem (MCLP)** to select optimal sites for new hospitals.

---

## Project Structure

```text
site_suitability/
├── drive.py                     # Step 1: Download OSM drive network for D.G. Khan Division
├── trave_time.py                # Step 2: Road graph construction, travel-time tiers & service zones
├── location_allocation.py       # Step 3: Candidate sampling & MCLP optimization for new hospitals
├── data/
│   ├── DG_khan.geojson          # Division boundary polygon (+ DG_khan.qmd QGIS metadata)
│   ├── hospitals.geojson        # Existing hospital locations (+ hospitals.qmd)
│   ├── clinics.geojson          # Clinic locations (+ clinics.qmd)
│   ├── drive.geojson            # Downloaded OSM drive network edges
│   └── D.G. Khan Division Population Points (PBS Census 2023).xlsx
├── outputs/
│   ├── demand_travel_times.csv          # Baseline travel time & tier per demand point
│   ├── demand_travel_times.gpkg         # Baseline demand points (GeoPackage, layer: demand_points)
│   ├── travel_time_tier_summary.csv     # Baseline population summary by drive-time tier
│   ├── service_zones_5_10_20min.gpkg    # 5-, 10-, and 20-min service polygons (layer: service_zones)
│   ├── service_zones_preview.png        # Map visualization of baseline service zones
│   ├── selected_hospitals.geojson       # Optimal new hospital candidate sites (EPSG:4326)
│   ├── demand_allocation_after.csv      # Updated demand travel times after adding new hospitals
│   └── mclp_before_after_summary.csv    # Coverage comparison before vs. after MCLP siting
└── env/                         # Local Python 3.11 Conda environment
```

---

## Methodology & Workflow

### 1. Road Network Acquisition (`drive.py`)
- Reads the study area boundary from `data/DG_khan.geojson` (`EPSG:4326`).
- Queries OpenStreetMap Overpass API mirrors (`maps.mail.ru`, `overpass-api.de`, `overpass.kumi.systems`) using `osmnx.graph_from_polygon(..., network_type="drive", retain_all=True)` with `max_query_area_size = 1e12`.
- Computes edge speeds and travel times via OSMnx, flattens list-valued OSM attributes to comma-separated strings, and exports `data/drive.geojson` (and optionally `data/road_nodes.parquet` / `data/road_edges.parquet` when `pyarrow` is installed).

### 2. Baseline Travel-Time & Service-Zone Analysis (`trave_time.py`)
- **CRS & Graph Construction**: Projects roads, hospitals (using `representative_point()` for polygon footprints), boundary, and population points to **`EPSG:32642`** (WGS 84 / UTM Zone 42N). Builds a directed `networkx.MultiDiGraph` from `drive.geojson` with highway-specific speeds (`SPEED_KMH_BY_HIGHWAY`, default `30.0 km/h`) and OSM `oneway` rules (`forward`, `reverse`, `both`).
- **Network Snapping**: Extracts the largest strongly connected component (`largest_strong_component`) before snapping hospitals and demand points with `osmnx.distance.nearest_nodes` so points are not stranded on disconnected road fragments.
- **Population Validation**: Loads sheet `Population_Points` from `D.G. Khan Division Population Points (PBS Census 2023).xlsx`, removes the `Total` summary row (and any rows missing coordinates), and verifies that the remaining points sum to the sheet's total (`12,892,465`).
- **Patient-to-Hospital Routing**: Runs `nx.multi_source_dijkstra_path_length` on the **reversed** graph (`G.reverse(copy=False)`) so one-way streets are traversed in the patient-to-hospital direction.
- **Tier Classification & Service Polygons**: Classifies demand points into `0-5 min`, `5-10 min`, `10-20 min`, and `> 20 min` tiers, flags underserved points (`> 15 min` and `> 20 min`), buffers reachable road nodes by `350.0 m` (`NODE_BUFFER_METERS`), dissolves and clips polygons to the division boundary for `5`, `10`, and `20` minute cutoffs, and exports GeoPackages, CSVs, and `outputs/service_zones_preview.png`.

### 3. Optimal Site Selection via MCLP (`location_allocation.py`)
- Imports graph construction, snapping, and travel-time utilities directly from `trave_time.py`.
- **Candidate Sampling (`sample_candidate_sites`)**: Filters road nodes in the main connected component that are:
  - Currently outside the target drive time (`> 15.0 min` from existing hospitals),
  - Inside the D.G. Khan Division boundary,
  - At least `3000.0 m` (`MIN_DIST_FROM_EXISTING_HOSP_M`) from existing hospitals, and
  - Outside any optional `restricted_path` exclusion layer.
  - Thins candidates spatially onto a `4000.0 m` (`CANDIDATE_GRID_SPACING_M`) regular grid by keeping the node closest to each cell center.
- **Coverage Sets (`build_coverage_sets`)**: Runs cutoff-limited forward Dijkstra (`15.0 min`) from each uncovered demand node to determine which candidate sites can serve each uncovered settlement.
- **Optimization (`solve_mclp_pulp` & `solve_mclp_greedy`)**: Solves the Maximal Covering Location Problem to choose `K_NEW_HOSPITALS = 2` new sites maximizing covered 2023 population within `TARGET_MINUTES = 15.0`:
  - Exact MILP formulation solved with **PuLP / CBC** (`timeLimit=300` s), exported to `outputs/selected_hospitals.geojson`.
  - Greedy heuristic (`solve_mclp_greedy`) logged for comparison.
- **Post-Siting Verification**: Re-runs `compute_travel_times_and_tiers` with existing + selected hospitals combined, exports `outputs/demand_allocation_after.csv` and `outputs/mclp_before_after_summary.csv`, and asserts that realized population coverage gain matches the MCLP prediction.

---

## Key Configuration Parameters

| File | Parameter | Default | Description |
| :--- | :--- | :--- | :--- |
| `trave_time.py` | `METRIC_CRS` | `EPSG:32642` | Projected CRS (meters) for network distances and buffers |
| `trave_time.py` | `DEFAULT_SPEED_KMH` | `30.0` | Fallback road speed when `highway` class is unmapped |
| `trave_time.py` | `CUTOFF_MINUTES` | `[5, 10, 20]` | Drive-time cutoffs (min) for service-area polygons |
| `trave_time.py` | `NODE_BUFFER_METERS` | `350.0` | Buffer radius (m) around reachable nodes for service zones |
| `trave_time.py` | `SNAP_WARN_METERS` | `1000.0` | Threshold (m) for warning on distant point-to-road snaps |
| `location_allocation.py` | `TARGET_MINUTES` | `15.0` | Target hospital drive-time coverage threshold (min) |
| `location_allocation.py` | `K_NEW_HOSPITALS` | `2` | Number of new hospital facilities to site |
| `location_allocation.py` | `CANDIDATE_GRID_SPACING_M` | `4000.0` | Grid spacing (m) for thinning candidate road nodes |
| `location_allocation.py` | `MIN_DIST_FROM_EXISTING_HOSP_M` | `3000.0` | Minimum separation (m) from existing hospitals |

---

## Setup & Usage

### Environment
The workspace includes a Python `3.11.18` Conda environment in `env/`. Core libraries used across the scripts:
- `geopandas`, `shapely`, `pyproj`
- `osmnx`, `networkx`
- `pandas`, `numpy` (plus an Excel reader such as `openpyxl` for `.xlsx` input)
- `matplotlib`
- `pulp` (with CBC solver)

> **Note on PROJ/GDAL Paths**: Both `drive.py` and `trave_time.py` explicitly set `PROJ_DATA`, `PROJ_LIB`, and `GDAL_DATA` to the active environment's `Library/share/*` directories before importing `geopandas`/`pyproj` to prevent conflicts with system-wide PostgreSQL/PostGIS installations. `location_allocation.py` imports `trave_time` first to preserve this initialization order.

### Running the Pipeline
Run the scripts from the project root using the Conda environment interpreter:

```powershell
# 1. (Optional if data/drive.geojson is already present) Download OSM drive network
.\env\python.exe drive.py

# 2. Compute baseline hospital travel times, tiers, and service-area polygons
.\env\python.exe trave_time.py

# 3. Solve MCLP to select optimal sites for new hospitals
.\env\python.exe location_allocation.py
```

---

## Current Results Summary

### Baseline Drive-Time Accessibility (`outputs/travel_time_tier_summary.csv`)

| Travel-Time Tier | Demand Points | 2023 Population | Avg Travel (min) | Max Travel (min) | Population Share |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `0-5 min` | 6 | 1,222,037 | 1.04 | 1.98 | 9.48% |
| `5-10 min` | 4 | 667,891 | 7.90 | 8.76 | 5.18% |
| `10-20 min` | 22 | 2,656,114 | 16.20 | 19.89 | 20.60% |
| `> 20 min` | 97 | 8,346,423 | 60.14 | 118.01 | 64.74% |

### MCLP Impact (`outputs/mclp_before_after_summary.csv`, `outputs/selected_hospitals.geojson`)
With `TARGET_MINUTES = 15.0` and `K_NEW_HOSPITALS = 2`, the PuLP/CBC solver selected:
- `CAND-11362` (node `11362`, lon/lat: `70.837156, 29.511349`)
- `CAND-290808` (node `290808`, lon/lat: `70.650045, 30.704678`)

| Stage | Target (min) | New Hospitals | Covered Population | Uncovered Population | Covered (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Before` | 15.0 | 0 | 2,800,252 | 10,092,213 | 21.72% |
| `After (MCLP)` | 15.0 | 2 | 3,977,673 | 8,914,792 | 30.85% |
