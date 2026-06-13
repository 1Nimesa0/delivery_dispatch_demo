# -*- coding: utf-8 -*-
"""Lay geometry lo trinh doc theo duong thuc te qua OSRM (OpenStreetMap)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

OSRM_SERVERS = (
    "https://router.project-osrm.org/route/v1/driving",
    "https://routing.openstreetmap.de/routed-car/route/v1/driving",
)


@dataclass
class OsrmTrip:
    coords: list[list[float]]
    duration_sec: float
    distance_m: float


def _coords_from_route(route: dict) -> list[list[float]]:
    coordinates = route["geometry"]["coordinates"]
    return [[float(pt[1]), float(pt[0])] for pt in coordinates]


def _trip_from_route(route: dict) -> OsrmTrip:
    return OsrmTrip(
        coords=_coords_from_route(route),
        duration_sec=float(route.get("duration", 0)),
        distance_m=float(route.get("distance", 0)),
    )


def _waypoint_path(waypoints: list[tuple[float, float]]) -> str:
    return ";".join(f"{float(lon)},{float(lat)}" for lat, lon in waypoints)


def osrm_fetch_routes(
    origin: tuple[float, float],
    dest: tuple[float, float],
    request_alternatives: bool = True,
    timeout: int = 20,
    via: list[tuple[float, float]] | None = None,
) -> list[OsrmTrip]:
    """Tra ve danh sach tuyen OSRM (geometry + duration + distance)."""
    lat1, lon1 = float(origin[0]), float(origin[1])
    lat2, lon2 = float(dest[0]), float(dest[1])
    if via:
        path = _waypoint_path([(lat1, lon1), *via, (lat2, lon2)])
    else:
        path = f"{lon1},{lat1};{lon2},{lat2}"
    params = "overview=full&geometries=geojson&steps=false"
    if request_alternatives:
        params += "&alternatives=3"

    last_error: Exception | None = None
    for base in OSRM_SERVERS:
        url = f"{base}/{path}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "delivery_dispatch_demo/2.1"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            routes = data.get("routes", [])
            result = []
            for route in routes:
                trip = _trip_from_route(route)
                if len(trip.coords) >= 2:
                    result.append(trip)
            if result:
                return result
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, OSError) as exc:
            last_error = exc
            continue

    raise RuntimeError("Khong lay duoc lo trinh tu OSRM (can ket noi internet)") from last_error


def osrm_route_coords(
    origin: tuple[float, float],
    dest: tuple[float, float],
    alternative_index: int = 0,
    request_alternatives: bool = False,
    timeout: int = 20,
) -> list[list[float]]:
    routes = osrm_fetch_routes(origin, dest, request_alternatives, timeout)
    idx = min(max(0, alternative_index), len(routes) - 1)
    return routes[idx].coords


def osrm_trip(
    waypoints: list[tuple[float, float]],
    timeout: int = 20,
) -> OsrmTrip:
    """Mot tuyen qua day du waypoint, kem thoi gian OSRM."""
    if len(waypoints) < 2:
        return OsrmTrip(coords=[], duration_sec=0.0, distance_m=0.0)
    if len(waypoints) == 2:
        trips = osrm_fetch_routes(waypoints[0], waypoints[1], request_alternatives=False, timeout=timeout)
        return trips[0]
    trips = osrm_fetch_routes(
        waypoints[0],
        waypoints[-1],
        request_alternatives=False,
        timeout=timeout,
        via=waypoints[1:-1],
    )
    return trips[0]


def routes_are_same(a: list[list[float]], b: list[list[float]], tol: float = 1e-5) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(a[i][0] - b[i][0]) < tol and abs(a[i][1] - b[i][1]) < tol for i in range(len(a)))


def osrm_route_through(
    waypoints: list[tuple[float, float]],
    timeout: int = 20,
) -> list[list[float]]:
    """Mot tuyen OSRM di qua tat ca waypoint theo thu tu."""
    return osrm_trip(waypoints, timeout=timeout).coords
