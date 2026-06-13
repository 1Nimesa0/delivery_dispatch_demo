# -*- coding: utf-8 -*-
"""OSMnx road graph, distance matrix, and dynamic edge weights."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from .config import (
    ALPHA_TRAFFIC,
    BETA_WEATHER,
    CACHE_DIR,
    FLOOD_ZONES,
    GRAPH_CACHE,
    HUB,
    MAP_BBOX,
    TRAFFIC_ROAD_TYPES,
)

CACHE_DIR.mkdir(parents=True, exist_ok=True)


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _in_flood_zone(lat: float, lon: float, buffer_m: float = 0.0) -> bool:
    for zone in FLOOD_ZONES:
        if _haversine_m(lat, lon, zone["lat"], zone["lon"]) <= zone["radius_m"] + buffer_m:
            return True
    return False


def load_road_graph() -> nx.MultiDiGraph:
    if GRAPH_CACHE.exists():
        return ox.load_graphml(GRAPH_CACHE)

    try:
        g = ox.graph_from_bbox(
            bbox=(MAP_BBOX["west"], MAP_BBOX["south"], MAP_BBOX["east"], MAP_BBOX["north"]),
            network_type="drive",
            simplify=True,
        )
        g = ox.add_edge_speeds(g)
        g = ox.add_edge_travel_times(g)
        ox.save_graphml(g, GRAPH_CACHE)
        return g
    except Exception:
        return _build_fallback_graph()


def _build_fallback_graph() -> nx.MultiDiGraph:
    g = nx.MultiDiGraph()
    step = 0.003
    lat = MAP_BBOX["south"]
    node_id = 0
    grid: dict[tuple[float, float], int] = {}

    while lat <= MAP_BBOX["north"]:
        lon = MAP_BBOX["west"]
        while lon <= MAP_BBOX["east"]:
            grid[(round(lat, 4), round(lon, 4))] = node_id
            g.add_node(node_id, y=lat, x=lon)
            node_id += 1
            lon += step
        lat += step

    arterial_lats = {21.018, 21.015, 21.012, 21.009, 21.006}
    arterial_lons = {105.823, 105.826, 105.829, 105.832, 105.835}

    def _edge_highway(la: float, lo: float, nla: float, nlo: float) -> str:
        on_lat = any(abs(la - line) < step * 0.6 and abs(nla - line) < step * 0.6 for line in arterial_lats)
        on_lon = any(abs(lo - line) < step * 0.6 and abs(nlo - line) < step * 0.6 for line in arterial_lons)
        return "primary" if (on_lat or on_lon) else "residential"

    for (la, lo), nid in grid.items():
        for dla, dlo in [(step, 0), (0, step), (-step, 0), (0, -step)]:
            nb = (round(la + dla, 4), round(lo + dlo, 4))
            if nb in grid:
                dist = _haversine_m(la, lo, nb[0], nb[1])
                speed = 40 if _edge_highway(la, lo, nb[0], nb[1]) == "primary" else 30
                g.add_edge(
                    nid, grid[nb],
                    length=dist,
                    speed_kph=speed,
                    travel_time=dist / (speed * 1000 / 3600),
                    highway=_edge_highway(la, lo, nb[0], nb[1]),
                )

    g.graph["crs"] = "EPSG:4326"
    return g


def nearest_node(graph: nx.MultiDiGraph, lat: float, lon: float) -> int:
    try:
        return ox.distance.nearest_nodes(graph, lon, lat)
    except Exception:
        best, best_d = None, float("inf")
        for n, data in graph.nodes(data=True):
            d = _haversine_m(lat, lon, data.get("y", 0), data.get("x", 0))
            if d < best_d:
                best_d, best = d, n
        return best


def node_coords(graph: nx.MultiDiGraph, node: int) -> tuple[float, float]:
    d = graph.nodes[node]
    return d.get("y", HUB["lat"]), d.get("x", HUB["lon"])


def build_distance_matrix(
    graph: nx.MultiDiGraph,
    points: list[tuple[float, float]],
) -> tuple[np.ndarray, list[int]]:
    nodes = [nearest_node(graph, lat, lon) for lat, lon in points]
    n = len(nodes)
    matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            try:
                path = nx.shortest_path(graph, nodes[i], nodes[j], weight="travel_time")
                t = sum(
                    graph[path[k]][path[k + 1]][0].get("travel_time", 60)
                    for k in range(len(path) - 1)
                )
                matrix[i, j] = t
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                la1, lo1 = node_coords(graph, nodes[i])
                la2, lo2 = node_coords(graph, nodes[j])
                dist = _haversine_m(la1, lo1, la2, lo2)
                matrix[i, j] = dist / (25 * 1000 / 3600)

    return matrix, nodes


def apply_dynamic_weights(
    graph: nx.MultiDiGraph,
    peak_hour: bool,
    heavy_rain: bool,
) -> nx.MultiDiGraph:
    g = graph.copy()
    for u, v, k, data in g.edges(keys=True, data=True):
        t_base = data.get("travel_time", data.get("length", 100) / (30 * 1000 / 3600))
        highway = data.get("highway", "residential")
        if isinstance(highway, list):
            highway = highway[0]

        alpha = ALPHA_TRAFFIC if (peak_hour and highway in TRAFFIC_ROAD_TYPES) else 1.0

        u_lat, u_lon = node_coords(g, u)
        v_lat, v_lon = node_coords(g, v)
        in_flood = _in_flood_zone(u_lat, u_lon, buffer_m=350) or _in_flood_zone(
            v_lat, v_lon, buffer_m=350
        )
        if heavy_rain and in_flood:
            beta = BETA_WEATHER**3
        else:
            beta = 1.0

        data["travel_time_base"] = t_base
        data["travel_time_dynamic"] = t_base * alpha * beta
        data["alpha_traffic"] = alpha
        data["beta_weather"] = beta

    return g


def _edge_travel(graph: nx.MultiDiGraph, u: int, v: int, weight: str) -> tuple[float, dict]:
    """Lay canh nhe nhat giua hai nut (MultiDiGraph co the co nhieu canh song song)."""
    data = graph.get_edge_data(u, v)
    if not data:
        return 60.0, {}
    best_key = min(
        data.keys(),
        key=lambda k: data[k].get(weight, data[k].get("travel_time", 999999)),
    )
    edge = data[best_key]
    t = edge.get(weight, edge.get("travel_time", 60))
    return t, edge


def shortest_path_time(
    graph: nx.MultiDiGraph,
    origin: tuple[float, float],
    dest: tuple[float, float],
    weight: str = "travel_time",
) -> tuple[float, list[int]]:
    o_node = nearest_node(graph, origin[0], origin[1])
    d_node = nearest_node(graph, dest[0], dest[1])

    if o_node == d_node:
        return 0.0, [o_node]

    try:
        path = nx.shortest_path(graph, o_node, d_node, weight=weight, method="dijkstra")
        total = 0.0
        for k in range(len(path) - 1):
            t, _ = _edge_travel(graph, path[k], path[k + 1], weight)
            total += t
        return total, path
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        dist = _haversine_m(origin[0], origin[1], dest[0], dest[1])
        return dist / (25 * 1000 / 3600), [o_node, d_node]


def path_to_latlon(graph: nx.MultiDiGraph, path: list[int]) -> list[tuple[float, float]]:
    """Toa do theo nut - du phong khi khong co geometry."""
    return [node_coords(graph, n) for n in path]


def path_to_route_coords(
    graph: nx.MultiDiGraph,
    path: list[int],
    weight: str = "travel_time",
) -> list[tuple[float, float]]:
    """
    Toa do doc theo geometry duong thuc te (OSMnx).
    Neu khong co geometry thi noi cac nut bang duong thang ngan.
    """
    if not path:
        return []
    if len(path) == 1:
        return [node_coords(graph, path[0])]

    try:
        gdf = ox.utils_graph.route_to_gdf(graph, path, weight=weight)
        coords: list[tuple[float, float]] = []
        for geom in gdf.geometry:
            if geom is None:
                continue
            segment = [(float(y), float(x)) for x, y in geom.coords]
            if coords and segment and segment[0] == coords[-1]:
                segment = segment[1:]
            coords.extend(segment)
        if coords:
            return coords
    except Exception:
        pass

    coords = []
    for i in range(len(path) - 1):
        u, v = path[i], path[i + 1]
        _, edge = _edge_travel(graph, u, v, weight)
        geom = edge.get("geometry")
        if geom is not None:
            segment = [(float(y), float(x)) for x, y in geom.coords]
            if coords and segment and segment[0] == coords[-1]:
                segment = segment[1:]
            coords.extend(segment)
        else:
            pt = node_coords(graph, u)
            if not coords or coords[-1] != pt:
                coords.append(pt)
    last = node_coords(graph, path[-1])
    if not coords or coords[-1] != last:
        coords.append(last)
    return coords


def orders_to_points(orders: pd.DataFrame) -> list[tuple[float, float]]:
    return list(zip(orders["lat"], orders["lon"]))
