# -*- coding: utf-8 -*-
"""ETA dispatch, FIFO queues, and Dijkstra route comparison."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from .config import HUB, NUM_SHIPPERS
from .travel_time import build_route_pair, estimate_dispatch_travel


@dataclass
class ShipperState:
    shipper_id: int
    medoid_lat: float
    medoid_lon: float
    cluster_id: int
    queue_time: float = 0.0
    assigned_orders: list[dict] = field(default_factory=list)
    current_lat: float = 0.0
    current_lon: float = 0.0

    def __post_init__(self) -> None:
        if not self.current_lat:
            self.current_lat = self.medoid_lat
        if not self.current_lon:
            self.current_lon = self.medoid_lon


@dataclass
class DispatchResult:
    order_id: str
    order_lat: float
    order_lon: float
    order_address: str
    chosen_shipper: int
    cost: float
    t_queue: float
    t_travel: float
    penalty: float
    all_costs: list[dict]
    route_base: dict[str, Any]
    route_dynamic: dict[str, Any]


def init_shippers(medoids: pd.DataFrame) -> list[ShipperState]:
    shippers = []
    for i, row in medoids.iterrows():
        shippers.append(
            ShipperState(
                shipper_id=i,
                medoid_lat=row["lat"],
                medoid_lon=row["lon"],
                cluster_id=i,
            )
        )
    while len(shippers) < NUM_SHIPPERS:
        shippers.append(
            ShipperState(
                shipper_id=len(shippers),
                medoid_lat=HUB["lat"],
                medoid_lon=HUB["lon"],
                cluster_id=len(shippers),
            )
        )
    return shippers[:NUM_SHIPPERS]


def _zone_penalty(
    order_lat: float,
    order_lon: float,
    shipper: ShipperState,
    cluster_labels: np.ndarray | None,
    inlier_index: int | None,
) -> float:
    if cluster_labels is None or inlier_index is None:
        return 0.0
    order_cluster = cluster_labels[inlier_index] if inlier_index < len(cluster_labels) else -1
    if order_cluster == shipper.cluster_id:
        return 0.0
    return 120.0


def dispatch_order(
    order_id: str,
    order_lat: float,
    order_lon: float,
    shippers: list[ShipperState],
    graph_base: nx.MultiDiGraph,
    graph_dynamic: nx.MultiDiGraph,
    order_address: str = "",
    service_time: float = 180.0,
    cluster_labels: np.ndarray | None = None,
    inlier_index: int | None = None,
    is_peak: bool = False,
    is_rain: bool = False,
) -> DispatchResult:
    dest = (order_lat, order_lon)
    all_costs = []

    for s in shippers:
        origin = (s.current_lat, s.current_lon)
        t_travel = estimate_dispatch_travel(
            origin,
            dest,
            graph_base,
            graph_dynamic,
            is_peak,
            is_rain,
        )
        penalty = _zone_penalty(order_lat, order_lon, s, cluster_labels, inlier_index)
        cost = s.queue_time + t_travel + penalty
        all_costs.append({
            "shipper_id": s.shipper_id,
            "t_queue": s.queue_time,
            "t_travel": t_travel,
            "penalty": penalty,
            "cost": cost,
        })

    best = min(all_costs, key=lambda x: x["cost"])
    chosen = shippers[best["shipper_id"]]

    origin = (chosen.current_lat, chosen.current_lon)
    route_base, route_dynamic = build_route_pair(
        origin,
        dest,
        graph_base,
        graph_dynamic,
        is_peak=is_peak,
        is_rain=is_rain,
    )
    t_dyn = route_dynamic["time_sec"]

    chosen.queue_time += t_dyn + service_time
    chosen.current_lat = order_lat
    chosen.current_lon = order_lon
    chosen.assigned_orders.append({
        "order_id": order_id,
        "lat": order_lat,
        "lon": order_lon,
        "travel_time": t_dyn,
    })

    return DispatchResult(
        order_id=order_id,
        order_lat=order_lat,
        order_lon=order_lon,
        order_address=order_address,
        chosen_shipper=best["shipper_id"],
        cost=best["cost"],
        t_queue=best["t_queue"],
        t_travel=best["t_travel"],
        penalty=best["penalty"],
        all_costs=all_costs,
        route_base=route_base,
        route_dynamic=route_dynamic,
    )
