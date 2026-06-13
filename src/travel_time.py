# -*- coding: utf-8 -*-
"""Thoi gian di chuyen: do = duong thuong bi ket/ngap; xanh = toi uu."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from . import config

BETA_WEATHER = config.BETA_WEATHER
FLOOD_ZONES = config.FLOOD_ZONES
HUB = config.HUB
HUB_PICKUP_SEC = getattr(config, "HUB_PICKUP_SEC", 120.0)
PEAK_DURATION_FACTOR = getattr(config, "PEAK_DURATION_FACTOR", 1.35)
USUAL_STUCK_FACTOR = getattr(config, "USUAL_STUCK_FACTOR", 4.0)
OPT_ROUTE_FACTOR = getattr(config, "OPT_ROUTE_FACTOR", 1.05)
from .graph_utils import _edge_travel, shortest_path_time
from . import osrm_routing as _osrm_routing

OsrmTrip = getattr(_osrm_routing, "OsrmTrip", None)
osrm_trip = getattr(_osrm_routing, "osrm_trip", None)
if OsrmTrip is None or osrm_trip is None:
    import importlib

    importlib.reload(_osrm_routing)
    OsrmTrip = _osrm_routing.OsrmTrip
    osrm_trip = _osrm_routing.osrm_trip


def hub_coords() -> tuple[float, float]:
    return (HUB["lat"], HUB["lon"])


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371_000
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _coords_flood_fraction(coords: list[list[float]]) -> float:
    if not coords:
        return 0.0
    in_flood = 0
    for lat, lon in coords:
        for zone in FLOOD_ZONES:
            if _haversine_m(lat, lon, zone["lat"], zone["lon"]) <= zone["radius_m"]:
                in_flood += 1
                break
    return in_flood / len(coords)


def apply_conditions(
    duration_sec: float,
    coords: list[list[float]],
    is_peak: bool,
    is_rain: bool,
) -> float:
    """He so cham tren tuyen thuong (duong quen thuoc van bi ket/ngap)."""
    mult = 1.0
    if is_peak:
        mult *= PEAK_DURATION_FACTOR
    if is_rain:
        flood_frac = _coords_flood_fraction(coords)
        mult *= 1.0 + flood_frac * (BETA_WEATHER - 1.0)
    return duration_sec * mult


def graph_path_seconds(
    graph,
    path_nodes: list[int],
    weight: str = "travel_time",
) -> float:
    if not path_nodes or len(path_nodes) < 2:
        return 60.0
    total = 0.0
    for k in range(len(path_nodes) - 1):
        t, _ = _edge_travel(graph, path_nodes[k], path_nodes[k + 1], weight)
        total += t
    return total


@dataclass
class LegTimes:
    to_hub_sec: float
    pickup_sec: float
    deliver_sec: float
    total_sec: float
    trip: OsrmTrip | None = None


def _trip_or_fallback(waypoints: list[tuple[float, float]]) -> OsrmTrip:
    try:
        return osrm_trip(waypoints)
    except RuntimeError:
        dist = 0.0
        for i in range(len(waypoints) - 1):
            a, b = waypoints[i], waypoints[i + 1]
            dist += _haversine_m(a[0], a[1], b[0], b[1])
        duration = dist / (28 * 1000 / 3600)
        coords = [[wp[0], wp[1]] for wp in waypoints]
        return OsrmTrip(coords=coords, duration_sec=duration, distance_m=dist)


def _deliver_waypoints_from_graph(
    hub: tuple[float, float],
    dest: tuple[float, float],
    path_usual: list[int],
    path_opt: list[int],
    graph,
) -> list[tuple[float, float]]:
    if path_usual == path_opt:
        return []
    from .map_utils import _waypoints_from_graph_path

    full = _waypoints_from_graph_path(hub, dest, path_usual, path_opt, graph)
    if len(full) <= 2:
        return []
    return list(full[1:-1])


def _delivery_times(
    hub: tuple[float, float],
    dest: tuple[float, float],
    path_usual: list[int],
    path_opt: list[int],
    graph_dynamic,
    is_peak: bool,
    is_rain: bool,
) -> tuple[float, float]:
    """
    Do: tuyen quen thuoc - ngan tren ban do nhung ket/ngap lam cham that su.
    Xanh: tuyen he thong chon - tranh doan xau, luu thong tot hon.
    """
    direct = _trip_or_fallback([hub, dest])
    deliver_wps = _deliver_waypoints_from_graph(hub, dest, path_usual, path_opt, graph_dynamic)

    if not is_peak and not is_rain:
        return direct.duration_sec, direct.duration_sec

    usual_sec = apply_conditions(direct.duration_sec, direct.coords, is_peak, is_rain)
    usual_sec *= USUAL_STUCK_FACTOR

    if deliver_wps:
        detour = _trip_or_fallback([hub, *deliver_wps, dest])
        opt_sec = detour.duration_sec * OPT_ROUTE_FACTOR
        if is_rain:
            flood_frac = _coords_flood_fraction(detour.coords)
            opt_sec *= 1.0 + flood_frac * 0.2
    else:
        opt_sec = apply_conditions(direct.duration_sec, direct.coords, is_peak, is_rain)

    if path_usual != path_opt and opt_sec >= usual_sec:
        usual_sec = opt_sec * 1.3

    return usual_sec, opt_sec


def compute_hub_delivery(
    shipper: tuple[float, float],
    dest: tuple[float, float],
    path_usual: list[int],
    path_opt: list[int],
    graph_base,
    graph_dynamic,
    is_peak: bool = False,
    is_rain: bool = False,
) -> tuple[LegTimes, LegTimes]:
    """Tra (leg_thuong, leg_toi_uu): shipper -> kho -> khach."""
    hub = hub_coords()
    leg_to_hub = _trip_or_fallback([shipper, hub])
    to_hub_usual = apply_conditions(leg_to_hub.duration_sec, leg_to_hub.coords, is_peak, is_rain)
    to_hub_opt = to_hub_usual

    deliver_usual, deliver_opt = _delivery_times(
        hub, dest, path_usual, path_opt, graph_dynamic, is_peak, is_rain
    )

    usual = LegTimes(
        to_hub_sec=to_hub_usual,
        pickup_sec=HUB_PICKUP_SEC,
        deliver_sec=deliver_usual,
        total_sec=to_hub_usual + HUB_PICKUP_SEC + deliver_usual,
    )
    optimized = LegTimes(
        to_hub_sec=to_hub_opt,
        pickup_sec=HUB_PICKUP_SEC,
        deliver_sec=deliver_opt,
        total_sec=to_hub_opt + HUB_PICKUP_SEC + deliver_opt,
    )
    return usual, optimized


def build_route_pair(
    shipper: tuple[float, float],
    dest: tuple[float, float],
    graph_base,
    graph_dynamic,
    is_peak: bool = False,
    is_rain: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    route_normal (do): duong quen thuoc, cham khi ket/ngap.
    route_optimized (xanh): duong he thong chon de tiet kiem thoi gian/chi phi.
    """
    hub = hub_coords()
    _, path_usual = shortest_path_time(graph_base, hub, dest, weight="travel_time")
    _, path_opt = shortest_path_time(graph_dynamic, hub, dest, weight="travel_time_dynamic")
    deliver_wps = _deliver_waypoints_from_graph(hub, dest, path_usual, path_opt, graph_dynamic)

    usual_times, opt_times = compute_hub_delivery(
        shipper,
        dest,
        path_usual,
        path_opt,
        graph_base,
        graph_dynamic,
        is_peak,
        is_rain,
    )

    shared = {
        "shipper": shipper,
        "hub": hub,
        "dest": dest,
        "origin": shipper,
        "via_hub": True,
    }
    route_normal = {
        **shared,
        "time_sec": usual_times.total_sec,
        "time_to_hub_sec": usual_times.to_hub_sec,
        "time_pickup_sec": usual_times.pickup_sec,
        "time_deliver_sec": usual_times.deliver_sec,
        "path_nodes": path_usual,
        "deliver_waypoints": [],
    }
    route_optimized = {
        **shared,
        "time_sec": opt_times.total_sec,
        "time_to_hub_sec": opt_times.to_hub_sec,
        "time_pickup_sec": opt_times.pickup_sec,
        "time_deliver_sec": opt_times.deliver_sec,
        "path_nodes": path_opt,
        "deliver_waypoints": deliver_wps,
    }
    return route_normal, route_optimized


def estimate_dispatch_travel(
    shipper: tuple[float, float],
    dest: tuple[float, float],
    graph_base,
    graph_dynamic,
    is_peak: bool,
    is_rain: bool,
) -> float:
    """Thoi gian dieu phoi theo tuyen toi uu (xanh)."""
    _, route_opt = build_route_pair(
        shipper, dest, graph_base, graph_dynamic, is_peak, is_rain
    )
    return route_opt["time_sec"]
