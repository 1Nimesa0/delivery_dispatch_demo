# -*- coding: utf-8 -*-
"""Folium map helpers for the demo."""

from __future__ import annotations

import math

import folium
from folium import plugins
import pandas as pd

from .config import (
    COLOR_ROUTE_BASE,
    COLOR_ROUTE_DYNAMIC,
    COLOR_ROUTE_TO_HUB,
    FLOOD_ZONES,
    HUB,
    PROJECT_ROOT,
)
from . import config as _config
from .travel_time import hub_coords

HUB_PICKUP_SEC = getattr(_config, "HUB_PICKUP_SEC", 120.0)
from .graph_utils import node_coords
from .osrm_routing import (
    osrm_fetch_routes,
    osrm_route_coords,
    osrm_route_through,
    routes_are_same,
)


def create_base_map(center_lat: float | None = None, center_lon: float | None = None) -> folium.Map:
    lat = center_lat or HUB["lat"]
    lon = center_lon or HUB["lon"]
    return folium.Map(location=[lat, lon], zoom_start=14, tiles="OpenStreetMap")


def add_hub(m: folium.Map) -> None:
    folium.Marker(
        [HUB["lat"], HUB["lon"]],
        popup=HUB["name"],
        tooltip="Kho trung tam",
        icon=folium.Icon(color="black", icon="home", prefix="fa"),
    ).add_to(m)


def add_medoids(m: folium.Map, medoids: pd.DataFrame, chosen_shipper: int | None = None) -> None:
    for i, row in medoids.iterrows():
        is_active = chosen_shipper is not None and i == chosen_shipper
        folium.Marker(
            [row["lat"], row["lon"]],
            popup=f"Shipper {i} - diem tuc truc",
            tooltip=f"Shipper {i}" + (" (dang giao)" if is_active else ""),
            icon=folium.Icon(
                color="orange" if is_active else "red",
                icon="motorcycle",
                prefix="fa",
            ),
        ).add_to(m)


def add_flood_zones(m: folium.Map, visible: bool = True) -> None:
    if not visible:
        return
    for zone in FLOOD_ZONES:
        folium.Circle(
            [zone["lat"], zone["lon"]],
            radius=zone["radius_m"],
            color="#3498db",
            fill=True,
            fill_color="#3498db",
            fill_opacity=0.18,
            popup=f"Vung ngap: {zone['name']}",
        ).add_to(m)


def _path_length_m(coords: list[list[float]]) -> float:
    total = 0.0
    for i in range(len(coords) - 1):
        lat0 = coords[i][0]
        m_lat = 111_320.0
        m_lon = 111_320.0 * math.cos(math.radians(lat0))
        dlat = (coords[i + 1][0] - coords[i][0]) * m_lat
        dlon = (coords[i + 1][1] - coords[i][1]) * m_lon
        total += math.hypot(dlat, dlon)
    return total


def _osrm_primary(
    origin: tuple[float, float],
    dest: tuple[float, float],
) -> list[list[float]]:
    o = (float(origin[0]), float(origin[1]))
    d = (float(dest[0]), float(dest[1]))
    try:
        return osrm_route_coords(o, d, request_alternatives=False)
    except RuntimeError:
        return [[o[0], o[1]], [d[0], d[1]]]


def _route_overlap_fraction(
    route: list[list[float]],
    reference: list[list[float]],
    tol: float = 0.00012,
) -> float:
    """Ty le diem tren route gan reference (0 = khac hoan toan, 1 = trung)."""
    if not route:
        return 1.0
    near = 0
    for pt in route:
        for ref in reference:
            if abs(pt[0] - ref[0]) < tol and abs(pt[1] - ref[1]) < tol:
                near += 1
                break
    return near / len(route)


def _waypoints_from_graph_path(
    origin: tuple[float, float],
    dest: tuple[float, float],
    path_red: list[int],
    path_green: list[int],
    graph,
    max_waypoints: int = 8,
) -> list[tuple[float, float]]:
    """Lay nhieu diem doc lo trinh graph de OSRM bam dung hanh lang toi uu."""
    if graph is None or len(path_green) < 2:
        return [origin, dest]

    red_set = set(path_red)
    interior = list(path_green[1:-1])
    preferred = [n for n in interior if n not in red_set]
    if not preferred:
        preferred = interior
    if not preferred:
        return [origin, dest]

    if len(preferred) > max_waypoints:
        step = (len(preferred) - 1) / (max_waypoints - 1)
        picked = [preferred[int(round(i * step))] for i in range(max_waypoints)]
    else:
        picked = preferred

    return [origin, *[node_coords(graph, n) for n in picked], dest]


def _osrm_through_waypoints(
    waypoints: list[tuple[float, float]],
) -> list[list[float]] | None:
    """Noi cac doan OSRM; khong ve doan thang chim bay khi OSRM loi."""
    if len(waypoints) < 2:
        return None

    if len(waypoints) > 2:
        try:
            merged = osrm_route_through(waypoints)
            if len(merged) >= 2:
                return merged
        except RuntimeError:
            pass

    merged: list[list[float]] = []
    for i in range(len(waypoints) - 1):
        a, b = waypoints[i], waypoints[i + 1]
        try:
            segment = osrm_route_coords(a, b, request_alternatives=False)
        except RuntimeError:
            return None
        if len(segment) < 2:
            return None
        if merged and segment:
            if (
                abs(merged[-1][0] - segment[0][0]) < 1e-5
                and abs(merged[-1][1] - segment[0][1]) < 1e-5
            ):
                merged.extend(segment[1:])
            else:
                merged.extend(segment)
        else:
            merged.extend(segment)

    return merged if len(merged) >= 2 else None


def _osrm_snap_graph_path(
    origin: tuple[float, float],
    dest: tuple[float, float],
    path_nodes: list[int],
    graph,
    path_nodes_red: list[int] | None = None,
) -> list[list[float]]:
    """Snap lo trinh graph len duong OSRM qua diem re nhanh."""
    primary = _osrm_primary(origin, dest)
    if graph is None or len(path_nodes) < 2:
        return primary

    primary_len = _path_length_m(primary)
    best: list[list[float]] | None = None
    best_overlap = 1.0

    for max_wps in (8, 6, 4, 2):
        waypoints = _waypoints_from_graph_path(
            origin,
            dest,
            path_nodes_red or [],
            path_nodes,
            graph,
            max_waypoints=max_wps,
        )
        merged = _osrm_through_waypoints(waypoints)
        if not merged or len(merged) < 2:
            continue

        overlap = _route_overlap_fraction(merged, primary)
        ratio = _path_length_m(merged) / max(primary_len, 1.0)
        if overlap < 0.82 and ratio <= 4.5:
            return merged
        if overlap < best_overlap:
            best_overlap = overlap
            best = merged

    if best is not None and best_overlap < 0.95:
        return best
    return primary


def _osrm_avoid_flood_route(
    origin: tuple[float, float],
    dest: tuple[float, float],
) -> list[list[float]] | None:
    """Tuyen OSRM tranh vung ngap (khi graph cung lo trinh nhung thoi gian khac)."""
    mid_lat = (origin[0] + dest[0]) / 2.0
    mid_lon = (origin[1] + dest[1]) / 2.0
    detours: list[tuple[float, float]] = []
    for zone in FLOOD_ZONES:
        dlat = mid_lat - zone["lat"]
        dlon = (mid_lon - zone["lon"]) * math.cos(math.radians(mid_lat))
        dist_m = math.hypot(dlat * 111_320.0, dlon * 111_320.0)
        if dist_m < zone["radius_m"] + 250:
            detours.append((zone["lat"], zone["lon"] - 0.0045))
    if not detours:
        return None
    waypoints = [origin, detours[0], dest]
    return _osrm_through_waypoints(waypoints)


def _pick_best_green_route(
    coords_red: list[list[float]],
    candidates: list[tuple[str, list[list[float]]]],
) -> tuple[list[list[float]], str]:
    """Chon tuyen xanh it trung voi do nhat."""
    best_coords = coords_red
    best_name = "osrm_same_overlap"
    best_overlap = 1.0
    for name, coords in candidates:
        if routes_are_same(coords_red, coords) or len(coords) < 2:
            continue
        overlap = _route_overlap_fraction(coords, coords_red)
        if overlap < best_overlap:
            best_overlap = overlap
            best_coords = coords
            best_name = name
    if best_overlap >= 0.82:
        return coords_red, "osrm_same_overlap"
    return best_coords, best_name


def _resolve_osrm_pair(
    origin: tuple[float, float],
    dest: tuple[float, float],
    use_alternative: bool,
) -> tuple[list[list[float]], list[list[float]]]:
    o = (float(origin[0]), float(origin[1]))
    d = (float(dest[0]), float(dest[1]))
    try:
        routes = osrm_fetch_routes(o, d, request_alternatives=True)
    except Exception:
        straight = [[o[0], o[1]], [d[0], d[1]]]
        return straight, straight

    coords_red = routes[0].coords
    coords_green = routes[0].coords
    if use_alternative and len(routes) > 1:
        for alt in routes[1:]:
            if not routes_are_same(coords_red, alt.coords):
                coords_green = alt.coords
                break
    return coords_red, coords_green


def _leg_to_hub_coords(
    shipper: tuple[float, float],
    hub: tuple[float, float],
) -> list[list[float]]:
    merged = _osrm_through_waypoints([shipper, hub])
    return merged if merged else _osrm_primary(shipper, hub)


def _leg_deliver_coords(
    hub: tuple[float, float],
    dest: tuple[float, float],
    deliver_interior: list[tuple[float, float]] | None = None,
) -> list[list[float]]:
    waypoints = [hub]
    if deliver_interior:
        waypoints.extend(deliver_interior)
    waypoints.append(dest)
    merged = _osrm_through_waypoints(waypoints)
    return merged if merged else _osrm_primary(hub, dest)


def add_routes(
    m: folium.Map,
    route_normal: dict,
    route_optimized: dict,
    graph_base=None,
    graph_dynamic=None,
    use_alternative: bool = False,
    is_peak: bool = False,
    is_rain: bool = False,
    graph=None,
    show_leg_to_hub: bool = True,
    show_leg_usual: bool = True,
    show_leg_optimized: bool = True,
) -> None:
    """Ve tung chang: tim den kho, do giao thuong, xanh giao toi uu."""
    del graph, graph_base
    shipper = route_normal.get("shipper") or route_normal.get("origin")
    hub = route_normal.get("hub") or route_optimized.get("hub") or hub_coords()
    dest = route_normal.get("dest") or route_optimized.get("dest")
    if not shipper or not dest:
        return

    path_nodes_red = route_normal.get("path_nodes") or []
    path_nodes_green = route_optimized.get("path_nodes") or []
    deliver_wps = route_optimized.get("deliver_waypoints") or []
    graph_paths_differ = path_nodes_red != path_nodes_green

    coords_to_hub = _leg_to_hub_coords(shipper, hub)
    coords_deliver_usual = _leg_deliver_coords(hub, dest)
    green_candidates: list[tuple[str, list[list[float]]]] = []

    if deliver_wps or graph_paths_differ:
        green_candidates.append(
            ("osrm_graph_snap", _leg_deliver_coords(hub, dest, deliver_wps or None))
        )
    if graph_paths_differ and graph_dynamic is not None:
        hub_dest_snap = _osrm_snap_graph_path(
            hub,
            dest,
            path_nodes_green,
            graph_dynamic,
            path_nodes_red=path_nodes_red,
        )
        if not routes_are_same(_osrm_primary(hub, dest), hub_dest_snap):
            green_candidates.append(
                ("osrm_hub_snap", _leg_deliver_coords(hub, dest, deliver_wps or None))
            )
    if is_peak or is_rain or use_alternative:
        flood_leg = _osrm_avoid_flood_route(hub, dest)
        if flood_leg:
            green_candidates.append(("osrm_flood_avoid", flood_leg))

    if green_candidates:
        coords_deliver_opt, _geom_source = _pick_best_green_route(
            coords_deliver_usual, green_candidates
        )
    else:
        coords_deliver_opt = coords_deliver_usual

    t_to_hub = route_normal.get("time_to_hub_sec", 0)
    t_deliver_usual = route_normal.get("time_deliver_sec", 0)
    t_deliver_opt = route_optimized.get("time_deliver_sec", 0)
    t_normal = route_normal.get("time_sec", 0)
    t_opt = route_optimized.get("time_sec", 0)
    pickup_min = route_normal.get("time_pickup_sec", HUB_PICKUP_SEC) / 60.0
    saved = max(0, t_normal - t_opt)
    saved_txt = f", nhanh hon ~{saved / 60:.0f} phut" if saved > 60 else ""

    all_pts: list[list[float]] = []
    if show_leg_to_hub:
        all_pts.extend(coords_to_hub)
    if show_leg_usual:
        all_pts.extend(coords_deliver_usual)
    if show_leg_optimized:
        all_pts.extend(coords_deliver_opt)

    fg_hub = folium.FeatureGroup(name="Den kho (tim)", show=show_leg_to_hub)
    fg_usual = folium.FeatureGroup(name="Giao hang - thuong (do)", show=show_leg_usual)
    fg_opt = folium.FeatureGroup(name="Giao hang - toi uu (xanh)", show=show_leg_optimized)

    folium.PolyLine(
        locations=coords_to_hub,
        color=COLOR_ROUTE_TO_HUB,
        weight=7,
        opacity=0.9,
        tooltip=f"Den kho lay hang: ~{t_to_hub / 60:.0f} phut (+{pickup_min:.0f} phut cho tai kho)",
    ).add_to(fg_hub)

    folium.PolyLine(
        locations=coords_deliver_usual,
        color=COLOR_ROUTE_BASE,
        weight=10,
        opacity=0.92,
        tooltip=(
            f"Giao hang (thuong, ket/ngap): ~{t_deliver_usual / 60:.0f} phut "
            f"| tong ~{t_normal / 60:.0f} phut"
        ),
    ).add_to(fg_usual)

    folium.PolyLine(
        locations=coords_deliver_opt,
        color=COLOR_ROUTE_DYNAMIC,
        weight=4,
        opacity=1.0,
        tooltip=(
            f"Giao hang (toi uu): ~{t_deliver_opt / 60:.0f} phut "
            f"| tong ~{t_opt / 60:.0f} phut{saved_txt}"
        ),
    ).add_to(fg_opt)

    fg_hub.add_to(m)
    fg_usual.add_to(m)
    fg_opt.add_to(m)
    folium.LayerControl(collapsed=False).add_to(m)

    if all_pts:
        m.fit_bounds(all_pts, padding=(30, 30))

    folium.Marker(
        [dest[0], dest[1]],
        popup="Dia chi giao hang",
        tooltip="Don hang moi",
        icon=folium.Icon(color="green", icon="map-marker", prefix="fa"),
    ).add_to(m)

    folium.CircleMarker(
        location=[shipper[0], shipper[1]],
        radius=9,
        color="#f39c12",
        fill=True,
        fill_color="#f39c12",
        fill_opacity=0.85,
        popup="Shipper (di lay hang)",
        tooltip="Shipper",
    ).add_to(m)

    folium.CircleMarker(
        location=[hub[0], hub[1]],
        radius=7,
        color="#2c3e50",
        fill=True,
        fill_color="#34495e",
        fill_opacity=0.9,
        popup=HUB["name"],
        tooltip="Kho - lay hang",
    ).add_to(m)


def build_full_map(
    medoids: pd.DataFrame,
    route_normal: dict | None = None,
    route_optimized: dict | None = None,
    route_base: dict | None = None,
    route_dynamic: dict | None = None,
    show_flood: bool = False,
    chosen_shipper: int | None = None,
    focus_lat: float | None = None,
    focus_lon: float | None = None,
    use_alternative_route: bool = False,
    graph=None,
    graph_base=None,
    graph_dynamic=None,
    is_peak: bool = False,
    is_rain: bool = False,
    show_leg_to_hub: bool = True,
    show_leg_usual: bool = True,
    show_leg_optimized: bool = True,
    inliers=None,
    outliers=None,
) -> folium.Map:
    normal = route_normal or route_base
    optimized = route_optimized or route_dynamic

    center_lat = focus_lat or HUB["lat"]
    center_lon = focus_lon or HUB["lon"]
    m = create_base_map(center_lat, center_lon)
    add_hub(m)
    add_medoids(m, medoids, chosen_shipper=chosen_shipper)
    add_flood_zones(m, visible=show_flood)

    if normal and optimized:
        add_routes(
            m,
            normal,
            optimized,
            graph_base=graph_base or graph,
            graph_dynamic=graph_dynamic or graph,
            use_alternative=use_alternative_route,
            is_peak=is_peak,
            is_rain=is_rain,
            show_leg_to_hub=show_leg_to_hub,
            show_leg_usual=show_leg_usual,
            show_leg_optimized=show_leg_optimized,
        )

    plugins.Fullscreen().add_to(m)
    return m
