# -*- coding: utf-8 -*-
"""Giai thich quyet dinh bang ngon ngu de hieu (khong can biet lap trinh)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from .config import (
    ALPHA_TRAFFIC,
    BETA_WEATHER,
    FLOOD_ZONES,
    HUB,
    TRAFFIC_ROAD_TYPES,
)
from . import config as _config

HUB_PICKUP_SEC = getattr(_config, "HUB_PICKUP_SEC", 120.0)
from .graph_utils import _in_flood_zone
from .routing import DispatchResult
from .travel_time import build_route_pair


def _fmt_minutes(seconds: float) -> str:
    m = int(round(seconds / 60))
    if m < 1:
        return "duoi 1 phut"
    return f"{m} phut"


def _analyze_route_edges(graph, path_nodes: list[int]) -> dict[str, Any]:
    flood_segments = []
    main_road_segments = 0
    total_segments = 0

    for i in range(len(path_nodes) - 1):
        u, v = path_nodes[i], path_nodes[i + 1]
        data = graph.get_edge_data(u, v)
        if not data:
            continue
        edge = data[min(data.keys(), key=lambda k: data[k].get("travel_time", 999))]
        total_segments += 1

        u_lat = graph.nodes[u].get("y", 0)
        u_lon = graph.nodes[u].get("x", 0)
        v_lat = graph.nodes[v].get("y", 0)
        v_lon = graph.nodes[v].get("x", 0)

        if _in_flood_zone(u_lat, u_lon) or _in_flood_zone(v_lat, v_lon):
            for zone in FLOOD_ZONES:
                if _in_flood_zone(u_lat, u_lon) or _in_flood_zone(v_lat, v_lon):
                    if zone["name"] not in flood_segments:
                        flood_segments.append(zone["name"])

        highway = edge.get("highway", "residential")
        if isinstance(highway, list):
            highway = highway[0]
        if highway in TRAFFIC_ROAD_TYPES:
            main_road_segments += 1

    return {
        "flood_zones": flood_segments,
        "main_road_ratio": main_road_segments / max(total_segments, 1),
    }


def _paths_differ(path_a: list[int], path_b: list[int]) -> bool:
    if len(path_a) != len(path_b):
        return True
    return sum(1 for a, b in zip(path_a, path_b) if a != b) > max(2, len(path_a) * 0.1)


def explain_dispatch(
    result: DispatchResult,
    graph,
    graph_dynamic,
    peak_hour: bool,
    heavy_rain: bool,
    address_display: str = "",
) -> dict[str, Any]:
    shipper = result.route_base.get("shipper") or result.route_base.get("origin")
    dest = (result.order_lat, result.order_lon)
    if shipper:
        route_normal, route_opt = build_route_pair(
            shipper,
            dest,
            graph,
            graph_dynamic,
            is_peak=peak_hour,
            is_rain=heavy_rain,
        )
        t_normal = route_normal["time_sec"]
        t_opt = route_opt["time_sec"]
        path_normal = route_normal.get("path_nodes", [])
        path_opt = route_opt.get("path_nodes", [])
        t_to_hub = route_opt.get("time_to_hub_sec", 0)
        t_pickup = route_opt.get("time_pickup_sec", HUB_PICKUP_SEC)
        t_deliver_usual = route_normal.get("time_deliver_sec", 0)
        t_deliver_opt = route_opt.get("time_deliver_sec", 0)
    else:
        t_normal = result.route_base["time_sec"]
        t_opt = result.route_dynamic["time_sec"]
        path_normal = result.route_base.get("path_nodes", [])
        path_opt = result.route_dynamic.get("path_nodes", [])
        t_to_hub = t_pickup = t_deliver_usual = t_deliver_opt = 0

    saved_sec = t_normal - t_opt
    routes_differ = _paths_differ(path_normal, path_opt)

    normal_info = _analyze_route_edges(graph_dynamic, path_normal)
    opt_info = _analyze_route_edges(graph_dynamic, path_opt)

    others = [r for r in result.all_costs if r["shipper_id"] != result.chosen_shipper]
    shipper_reasons = []

    if result.t_queue < 30:
        shipper_reasons.append("shipper nay dang ranh, khong phai cho don truoc")
    elif result.t_queue > 0:
        shipper_reasons.append(
            f"du sa phai cho khoang {_fmt_minutes(result.t_queue)}, "
            "nhung van la lua chon tot nhat luc nay"
        )

    if result.t_travel > 0:
        shipper_reasons.append(
            f"neu di tuyen toi uu (xanh), tong thoi gian shipper -> {HUB['name']} -> khach "
            f"khoang {_fmt_minutes(result.t_travel)}"
        )

    if others:
        best_other = min(others, key=lambda x: x["cost"])
        gap = best_other["cost"] - result.cost
        if gap > 30:
            shipper_reasons.append(
                f"nhanh hon cac shipper khac khoang {_fmt_minutes(gap)}"
            )

    shipper_story = (
        f"He thong da chon **Shipper {result.chosen_shipper}** de giao don hang"
        + (f" den **{address_display}**" if address_display else "")
        + ".\n\n"
        + "**Ly do:** " + "; ".join(shipper_reasons) + "."
    )

    route_story_parts = []

    route_story_parts.append(
        f"**Quy trinh:** shipper den **{HUB['name']}** lay hang "
        f"(~{_fmt_minutes(t_to_hub)}), cho tai kho ~{_fmt_minutes(t_pickup)}, "
        f"roi giao den khach."
    )

    if not peak_hour and not heavy_rain:
        route_story_parts.append(
            "Troi dep, khong ket xe: **duong do va xanh gan nhu giong nhau**, "
            f"thoi gian khoang **{_fmt_minutes(t_opt)}**."
        )
    else:
        route_story_parts.append(
            "He thong so sanh **hai cach di** sau khi lay hang tai kho:"
        )
        route_story_parts.append(
            f"- **Duong do (day):** di theo tuyen **quen thuoc** - thuong la duong ngan "
            f"nhung de **ket xe va ngap** luc nay (~{_fmt_minutes(t_normal)} tong cong, "
            f"rieng doan giao ~{_fmt_minutes(t_deliver_usual)})."
        )
        route_story_parts.append(
            f"- **Duong xanh (mong):** tuyen **toi uu** tranh doan xau, "
            f"tiet kiem thoi gian va chi phi (~{_fmt_minutes(t_opt)} tong cong, "
            f"rieng doan giao ~{_fmt_minutes(t_deliver_opt)})."
        )

        reasons = []
        if peak_hour:
            reasons.append(
                f"**gio cao diem** - duong lon ket manh (he so x{ALPHA_TRAFFIC:.1f} tren tuyen thuong)"
            )
        if heavy_rain:
            flood_names = ", ".join(z["name"] for z in FLOOD_ZONES)
            reasons.append(
                f"**mua ngap** - vung nhu {flood_names} lam cham dang ke (x{BETA_WEATHER:.1f})"
            )
        if reasons:
            route_story_parts.append(
                "**Vi sao duong do cham hon?** " + "; ".join(reasons) + "."
            )

        if saved_sec > 60:
            route_story_parts.append(
                f"**Ket luan:** duong xanh **nhanh hon khoang {_fmt_minutes(saved_sec)}** "
                "so voi di theo thoi quen - dong thoi giam rui ro ngap va tieu hao nhien lieu."
            )
        elif saved_sec > 0:
            route_story_parts.append(
                f"Duong xanh **nhanh hon mot chut** (~{_fmt_minutes(saved_sec)}) va an toan hon "
                "trong dieu kien thoi tiet xau."
            )
        elif routes_differ:
            route_story_parts.append(
                "Hai tuyen khac nhau tren ban do; duong xanh **tranh doan nguy hiem** "
                "du thoi gian tuong duong."
            )
        else:
            route_story_parts.append(
                "Khong co loi re tot hon ro rang; hai tuyen trung nhau tren ban do."
            )

        if normal_info["flood_zones"] and not opt_info["flood_zones"]:
            route_story_parts.append(
                f"Duong do di qua vung ngap ({', '.join(normal_info['flood_zones'])}); "
                "duong xanh di vong de tranh."
            )
        elif normal_info["flood_zones"] and opt_info["flood_zones"]:
            avoided = set(normal_info["flood_zones"]) - set(opt_info["flood_zones"])
            if avoided:
                route_story_parts.append(
                    f"Duong xanh tranh: {', '.join(avoided)}."
                )

    route_story = "\n\n".join(route_story_parts)

    compare_df = pd.DataFrame([
        {
            "Loai duong": "Thuong (do, day)",
            "Thoi gian": _fmt_minutes(t_normal),
            "Mo ta": (
                "Tuyen quen thuoc, bi ket xe/ngap khi troi xau"
                if (peak_hour or heavy_rain)
                else "Tuyen ngan nhat khi troi dep"
            ),
        },
        {
            "Loai duong": "Toi uu (xanh, mong)",
            "Thoi gian": _fmt_minutes(t_opt),
            "Mo ta": (
                "He thong chon duong tot hon, tiet kiem thoi gian/chi phi"
                if (peak_hour or heavy_rain)
                else "Giong duong thuong khi khong co ket/ngap"
            ),
        },
    ])

    if peak_hour or heavy_rain:
        if saved_sec > 30:
            headline = (
                f"Shipper {result.chosen_shipper} nen di **duong xanh** - "
                f"tiet kiem ~{_fmt_minutes(saved_sec)} so voi duong thuong (do) "
                "vi ket xe va mua ngap."
            )
        elif routes_differ:
            headline = (
                f"Shipper {result.chosen_shipper} di **duong xanh** de tranh ket/ngap; "
                "an toan va tiet kiem hon duong thuong."
            )
        else:
            headline = (
                f"Shipper {result.chosen_shipper}: hai tuyen tuong duong "
                f"(~{_fmt_minutes(t_opt)}), khong co loi re tot hon ro rang."
            )
    else:
        headline = (
            f"Shipper {result.chosen_shipper} di tuyen ngan nhat "
            f"(~{_fmt_minutes(t_opt)}) vi troi dep, khong ket xe."
        )

    return {
        "headline": headline,
        "shipper_story": shipper_story,
        "route_story": route_story,
        "compare_table": compare_df,
        "routes_differ": routes_differ,
        "time_saved_min": round(saved_sec / 60, 1),
    }
