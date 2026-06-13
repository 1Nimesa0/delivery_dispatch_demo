# -*- coding: utf-8 -*-
"""Wrapper - route display dung OSRM truc tiep."""

from __future__ import annotations

from .osrm_routing import osrm_route_coords


def build_display_coords(
    graph,
    path,
    origin: tuple[float, float],
    dest: tuple[float, float],
    weight: str = "travel_time",
    use_alternative: bool = False,
) -> list[list[float]]:
    """Giữ tuong thich API cu - chi dung OSRM, bo qua graph local."""
    del graph, path, weight
    return osrm_route_coords(
        (float(origin[0]), float(origin[1])),
        (float(dest[0]), float(dest[1])),
        alternative_index=1 if use_alternative else 0,
        request_alternatives=use_alternative,
    )
