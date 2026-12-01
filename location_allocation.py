import time
from pathlib import Path

# trave_time must be imported FIRST: on import it points PROJ/GDAL at this
# Conda env's data dirs, which has to happen before geopandas/pyproj load.
from trave_time import (
    GEO_CRS,
    METRIC_CRS,
    OUTPUT_DIR,
    POP_COL,
    build_road_graph,
    compute_travel_times_and_tiers,
    largest_strong_component,
    load_inputs,
    snap_points_to_graph,
)

import geopandas as gpd  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pulp  # noqa: E402
import shapely  # noqa: E402

TARGET_MINUTES = 15.0
K_NEW_HOSPITALS = 2
CANDIDATE_GRID_SPACING_M = 4000.0
MIN_DIST_FROM_EXISTING_HOSP_M = 3000.0


def sample_candidate_sites(
    G_main: nx.MultiDiGraph,
    node_time_sec: dict,
    boundary_metric: gpd.GeoDataFrame,
    hospitals_metric: gpd.GeoDataFrame,
    target_minutes: float,
    spacing_m: float = CANDIDATE_GRID_SPACING_M,
    restricted_metric: gpd.GeoDataFrame | None = None,
) -> gpd.GeoDataFrame:
    boundary_geom = shapely.make_valid(boundary_metric.geometry.union_all())
    hosp_union = shapely.union_all(hospitals_metric.geometry)
    restricted_geom = (
        shapely.make_valid(restricted_metric.geometry.union_all())
        if restricted_metric is not None and len(restricted_metric) > 0
        else None
    )

    cutoff_sec = target_minutes * 60.0

    # Vectorized filtering of all ~316k road nodes (a per-node Python loop with
    # unprepared polygon tests was very slow).
    node_ids = np.fromiter(G_main.nodes, dtype=np.int64, count=G_main.number_of_nodes())
    xs = np.array([G_main.nodes[n]["x"] for n in node_ids], dtype=float)
    ys = np.array([G_main.nodes[n]["y"] for n in node_ids], dtype=float)
    t_sec = np.array([node_time_sec.get(n, np.inf) for n in node_ids], dtype=float)
    pts = shapely.points(xs, ys)

    shapely.prepare(boundary_geom)
    keep = ~(t_sec <= cutoff_sec)  # not yet within target drive time
    keep &= shapely.contains(boundary_geom, pts)
    keep &= shapely.distance(pts, hosp_union) >= MIN_DIST_FROM_EXISTING_HOSP_M
    if restricted_geom is not None:
        shapely.prepare(restricted_geom)
        keep &= ~shapely.intersects(restricted_geom, pts)

    if not keep.any():
        return gpd.GeoDataFrame(
            columns=["candidate_id", "node_id", "geometry"], geometry="geometry", crs=METRIC_CRS
        )

    # Spatial thinning on a regular grid: keep the node closest to the centre of
    # each spacing_m x spacing_m cell. O(n) — the previous buffer + STRtree +
    # list-membership loop was ~quadratic over ~250k candidate nodes (hours).
    cx, cy = xs[keep], ys[keep]
    gx = np.floor(cx / spacing_m)
    gy = np.floor(cy / spacing_m)
    d_centre = np.hypot(cx - (gx + 0.5) * spacing_m, cy - (gy + 0.5) * spacing_m)
    df = pd.DataFrame({"node_id": node_ids[keep], "x": cx, "y": cy, "gx": gx, "gy": gy, "d": d_centre})
    df = df.sort_values("d").drop_duplicates(["gx", "gy"]).sort_values(["gy", "gx"])

    return gpd.GeoDataFrame(
        {"candidate_id": "CAND-" + df["node_id"].astype(str), "node_id": df["node_id"].to_numpy()},
        geometry=gpd.points_from_xy(df["x"], df["y"]),
        crs=METRIC_CRS,
    ).reset_index(drop=True)


def build_coverage_sets(
    G_main: nx.MultiDiGraph,
    uncovered_df: pd.DataFrame,
    candidates_gdf: gpd.GeoDataFrame,
    target_minutes: float,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """
    Returns:
      cov_by_demand: {Point_ID: [candidate_id, ...]}
      cov_by_cand:   {candidate_id: [Point_ID, ...]}

    One cutoff-limited Dijkstra per *demand node* on the forward graph gives the
    patient -> candidate travel time to every candidate at once. There are only
    ~100 uncovered demand nodes vs ~1-2k candidates, so this is far cheaper than
    one Dijkstra per candidate on the reversed graph (same result).
    """
    cutoff_sec = target_minutes * 60.0
    cid_by_node: dict[int, list[str]] = {}
    for cid, cnode in zip(candidates_gdf["candidate_id"].astype(str), candidates_gdf["node_id"].astype(int)):
        cid_by_node.setdefault(int(cnode), []).append(cid)

    demand_by_node: dict[int, list[str]] = {}
    for pid, dnode in zip(uncovered_df["Point_ID"].astype(str), uncovered_df["nearest_node"].astype(int)):
        demand_by_node.setdefault(int(dnode), []).append(pid)

    cov_by_demand: dict[str, list[str]] = {pid: [] for pid in uncovered_df["Point_ID"].astype(str)}
    cov_by_cand: dict[str, list[str]] = {}

    for dnode, pids in demand_by_node.items():
        lengths = nx.single_source_dijkstra_path_length(
            G_main, source=dnode, cutoff=cutoff_sec, weight="travel_time"
        )
        reached_cids = [cid for unode in lengths if unode in cid_by_node for cid in cid_by_node[unode]]
        for pid in pids:
            cov_by_demand[pid].extend(reached_cids)
            for cid in reached_cids:
                cov_by_cand.setdefault(cid, []).append(pid)

    return cov_by_demand, cov_by_cand


def solve_mclp_pulp(
    uncovered_df: pd.DataFrame,
    active_cands: list[str],
    cov_by_demand: dict[str, list[str]],
    k: int,
) -> list[str]:
    prob = pulp.LpProblem("Hospital_MCLP", pulp.LpMaximize)
    y = pulp.LpVariable.dicts("y", active_cands, cat="Binary")
    z = pulp.LpVariable.dicts("z", uncovered_df["Point_ID"].astype(str).tolist(), cat="Binary")

    weights = dict(
        zip(uncovered_df["Point_ID"].astype(str), uncovered_df[POP_COL].astype(float))
    )
    prob += pulp.lpSum(weights[pid] * z[pid] for pid in weights)

    for pid in weights:
        cands_covering_i = [c for c in cov_by_demand.get(pid, []) if c in y]
        if cands_covering_i:
            prob += z[pid] <= pulp.lpSum(y[c] for c in cands_covering_i)
        else:
            prob += z[pid] == 0

    prob += pulp.lpSum(y[c] for c in active_cands) == min(k, len(active_cands))
    status = prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=300))
    status_txt = pulp.LpStatus[status]
    print(f"PuLP/CBC status: {status_txt}")
    if status_txt != "Optimal":
        raise RuntimeError(f"MCLP solver did not reach an optimal solution (status: {status_txt})")

    return [c for c in active_cands if pulp.value(y[c]) is not None and pulp.value(y[c]) > 0.5]


def solve_mclp_greedy(
    uncovered_df: pd.DataFrame,
    cov_by_cand: dict[str, list[str]],
    k: int,
) -> list[str]:
    weights = dict(
        zip(uncovered_df["Point_ID"].astype(str), uncovered_df[POP_COL].astype(float))
    )
    already_covered = set()
    chosen = []

    for _ in range(min(k, len(cov_by_cand))):
        best_c = None
        best_gain = -1.0
        for cid, pids in cov_by_cand.items():
            if cid in chosen:
                continue
            gain = sum(weights[p] for p in set(pids) if p not in already_covered)
            if gain > best_gain:
                best_gain = gain
                best_c = cid
        if best_c is None or best_gain <= 0:
            break
        chosen.append(best_c)
        already_covered.update(cov_by_cand[best_c])

    return chosen


def run_location_allocation(
    target_minutes: float = TARGET_MINUTES,
    k_new: int = K_NEW_HOSPITALS,
    restricted_path: Path | None = None,
):
    t0 = time.perf_counter()

    def step(msg: str):
        print(f"[{time.perf_counter() - t0:6.1f}s] {msg}", flush=True)

    roads_metric, hospitals_metric, boundary_metric, pop_metric = load_inputs()
    step("Inputs loaded")

    G = build_road_graph(roads_metric)
    G_main = largest_strong_component(G)
    step(f"Road graph built: {G_main.number_of_nodes():,} nodes in main component")

    hospitals_metric = hospitals_metric.copy()
    pop_metric = pop_metric.copy()
    hospitals_metric["nearest_node"], hospitals_metric["snap_dist_m"] = snap_points_to_graph(
        G_main, hospitals_metric
    )
    pop_metric["nearest_node"], pop_metric["snap_dist_m"] = snap_points_to_graph(G_main, pop_metric)

    node_time_sec, pop_before, _ = compute_travel_times_and_tiers(
        G=G_main,
        hospital_nodes=hospitals_metric["nearest_node"].tolist(),
        pop_df=pop_metric,
    )
    step("Baseline travel times computed")

    restricted_metric = None
    if restricted_path is not None and restricted_path.exists():
        restricted_metric = gpd.read_file(restricted_path).to_crs(METRIC_CRS)

    candidates_gdf = sample_candidate_sites(
        G_main=G_main,
        node_time_sec=node_time_sec,
        boundary_metric=boundary_metric,
        hospitals_metric=hospitals_metric,
        target_minutes=target_minutes,
        restricted_metric=restricted_metric,
    )
    step(f"Candidate sites sampled: {len(candidates_gdf):,}")

    cov_mask_before = pop_before["reachable_on_road"] & (pop_before["travel_time_min"] <= target_minutes)
    uncovered_df = pop_before[~cov_mask_before].copy()

    cov_by_demand, cov_by_cand = build_coverage_sets(G_main, uncovered_df, candidates_gdf, target_minutes)
    active_cands = list(cov_by_cand.keys())
    step(f"Coverage sets built for {len(uncovered_df)} uncovered demand points")

    selected_opt = solve_mclp_pulp(uncovered_df, active_cands, cov_by_demand, k_new)
    selected_greedy = solve_mclp_greedy(uncovered_df, cov_by_cand, k_new)
    step("MCLP solved")

    selected_gdf = candidates_gdf[candidates_gdf["candidate_id"].isin(selected_opt)].copy()
    all_hosp_nodes = (
        hospitals_metric["nearest_node"].tolist() + selected_gdf["node_id"].astype(int).tolist()
    )

    _, pop_after, _ = compute_travel_times_and_tiers(
        G=G_main,
        hospital_nodes=all_hosp_nodes,
        pop_df=pop_metric,
    )

    total_pop = float(pop_before[POP_COL].sum())
    before_pop = float(pop_before.loc[cov_mask_before, POP_COL].sum())
    cov_mask_after = pop_after["reachable_on_road"] & (pop_after["travel_time_min"] <= target_minutes)
    after_pop = float(pop_after.loc[cov_mask_after, POP_COL].sum())

    summary_rows = [
        {
            "stage": "Before",
            "target_minutes": target_minutes,
            "k_new_hospitals": 0,
            "covered_pop": before_pop,
            "uncovered_pop": total_pop - before_pop,
            "covered_pct": (before_pop / total_pop) * 100.0,
        },
        {
            "stage": "After (MCLP)",
            "target_minutes": target_minutes,
            "k_new_hospitals": len(selected_gdf),
            "covered_pop": after_pop,
            "uncovered_pop": total_pop - after_pop,
            "covered_pct": (after_pop / total_pop) * 100.0,
        },
    ]
    mclp_summary = pd.DataFrame(summary_rows)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    selected_gdf.to_crs(GEO_CRS).to_file(OUTPUT_DIR / "selected_hospitals.geojson", driver="GeoJSON")
    pop_after.drop(columns="geometry").to_csv(
        OUTPUT_DIR / "demand_allocation_after.csv", index=False, encoding="utf-8-sig"
    )
    mclp_summary.to_csv(OUTPUT_DIR / "mclp_before_after_summary.csv", index=False)

    print(f"Candidates evaluated: {len(candidates_gdf)} | Active covering candidates: {len(active_cands)}")
    print(f"PuLP selected:   {selected_opt}")
    print(f"Greedy selected: {selected_greedy}")
    print("\nBefore vs. After Coverage:")
    print(mclp_summary.to_string(index=False))
    print(f"Net population gained (<= {target_minutes} min): +{after_pop - before_pop:,.0f}")

    # Consistency check: gain predicted by the MCLP coverage sets should match the
    # gain measured by re-running Dijkstra with the new hospitals added.
    weights = dict(zip(uncovered_df["Point_ID"].astype(str), uncovered_df[POP_COL].astype(float)))
    predicted = sum(weights[p] for p in {p for c in selected_opt for p in cov_by_cand.get(c, [])})
    print(f"MCLP-predicted gain: +{predicted:,.0f}")
    assert after_pop - before_pop >= predicted - 1e-6, "Realized gain is below MCLP prediction!"


if __name__ == "__main__":
    run_location_allocation()