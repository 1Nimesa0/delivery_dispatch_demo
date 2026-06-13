# -*- coding: utf-8 -*-
"""
Demo: He thong dieu phoi va toi uu lo trinh giao hang dong (XAI)
Quan Dong Da, Ha Noi - Streamlit + Folium + Geopy
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import importlib

import src.config as _config_mod
importlib.reload(_config_mod)

import src.osrm_routing as _osrm_mod
importlib.reload(_osrm_mod)

import src.travel_time as _travel_time_mod
import src.map_utils as _map_utils_mod
import src.routing as _routing_mod
import src.xai as _xai_mod

for _mod in (
    _travel_time_mod,
    _map_utils_mod,
    _routing_mod,
    _xai_mod,
    _config_mod,
    _osrm_mod,
):
    importlib.reload(_mod)

from src.config import ORDERS_CSV
from src.geocoding import geocode_address
from src.graph_utils import (
    apply_dynamic_weights,
    build_distance_matrix,
    load_road_graph,
    orders_to_points,
)
from src.map_utils import build_full_map
from src.preprocessing import get_medoid_orders, run_dbscan, run_kmedoids
from src.routing import dispatch_order, init_shippers
from src.travel_time import build_route_pair
from src.xai import explain_dispatch

def _live_routes(
    last,
    graph_base,
    graph_dynamic,
    is_peak: bool,
    is_rain: bool,
) -> tuple[dict, dict]:
    """Tinh lai 2 tuyen (shipper -> kho -> khach) theo dieu kien hien tai."""
    shipper = last.route_base.get("shipper") or last.route_base["origin"]
    dest = (last.order_lat, last.order_lon)
    return build_route_pair(
        shipper,
        dest,
        graph_base,
        graph_dynamic,
        is_peak=is_peak,
        is_rain=is_rain,
    )

st.set_page_config(
    page_title="Dieu phoi Giao hang Dong + XAI",
    page_icon=":truck:",
    layout="wide",
)

st.title("He thong Dieu phoi & Toi uu Lo trinh Giao hang")
st.caption("Quan Dong Da | Nhap dia chi -> he thong tu tim toa do va goi y lo trinh tot nhat")


@st.cache_data(show_spinner="Dang tai du lieu lich su (chi dung de phan vung)...")
def load_orders() -> pd.DataFrame:
    if not ORDERS_CSV.exists():
        raise FileNotFoundError(f"Thieu {ORDERS_CSV}. Chay: python scripts/generate_orders.py")
    return pd.read_csv(ORDERS_CSV)


@st.cache_resource(show_spinner="Dang tai ban do duong bo...")
def get_graph():
    return load_road_graph()


@st.cache_data(show_spinner="Dang phan tich vung giao hang (DBSCAN + K-Medoids)...")
def run_clustering_pipeline(_orders_hash: str, orders: pd.DataFrame):
    inliers, _, _ = run_dbscan(orders)
    points = orders_to_points(inliers)
    if len(points) == 0:
        return pd.DataFrame(columns=["order_id", "lat", "lon"]), np.array([])

    graph = get_graph()
    dist_matrix, _ = build_distance_matrix(graph, points)
    medoid_idx, cluster_labels, _ = run_kmedoids(inliers, dist_matrix)
    medoids = get_medoid_orders(inliers, medoid_idx)
    return medoids, cluster_labels


def main() -> None:
    with st.sidebar:
        st.header("Dieu kien thuc te")
        peak_hour = st.radio(
            "Gio giao thong",
            options=["Thap diem", "Cao diem"],
            help="Cao diem: duong lon de ket xe hon",
        )
        weather = st.radio(
            "Thoi tiet",
            options=["Troi quang", "Mua lon ngap lut"],
            help="Mua lon: mot so khu vuc bi ngap",
        )
        is_peak = peak_hour == "Cao diem"
        is_rain = weather == "Mua lon ngap lut"

        st.divider()
        st.header("Hien thi tuyen")
        show_leg_to_hub = st.checkbox("Den kho (tim)", value=True)
        show_leg_usual = st.checkbox("Giao hang - thuong (do)", value=True)
        show_leg_optimized = st.checkbox("Giao hang - toi uu (xanh)", value=True)

        st.divider()
        st.header("Don hang moi")
        address = st.text_input(
            "Dia chi giao hang",
            placeholder="VD: 45 Xa Dan, Dong Da, Ha Noi",
            help="He thong tu chuyen dia chi thanh toa do GPS",
        )
        order_id = st.text_input("Ma don (tuy chon)", value="DON-001")
        dispatch_btn = st.button("Tim duong & Dieu phoi", type="primary", use_container_width=True)

        st.divider()
        if st.button("Dat lai"):
            for key in ("shippers", "last_dispatch", "geocoded"):
                st.session_state.pop(key, None)
            st.rerun()


    orders = load_orders()
    medoids, cluster_labels = run_clustering_pipeline(orders.to_csv(index=False), orders)

    graph_base = get_graph()
    graph_dynamic = apply_dynamic_weights(graph_base, is_peak, is_rain)

    if "shippers" not in st.session_state:
        st.session_state.shippers = init_shippers(medoids)

    if dispatch_btn:
        if not address.strip():
            st.error("Vui long nhap dia chi giao hang.")
        else:
            try:
                with st.spinner("Dang tim toa do tu dia chi..."):
                    geo = geocode_address(address)
                with st.spinner("Dang tinh toan lo trinh va chon shipper..."):
                    result = dispatch_order(
                        order_id=order_id,
                        order_lat=geo.lat,
                        order_lon=geo.lon,
                        order_address=geo.display_name,
                        shippers=st.session_state.shippers,
                        graph_base=graph_base,
                        graph_dynamic=graph_dynamic,
                        cluster_labels=cluster_labels,
                        is_peak=is_peak,
                        is_rain=is_rain,
                    )
                st.session_state.last_dispatch = result
                st.session_state.geocoded = geo
                st.rerun()
            except (ValueError, TypeError, RuntimeError) as exc:
                st.error(str(exc))

    last = st.session_state.get("last_dispatch")
    geo = st.session_state.get("geocoded")

    col_map, col_side = st.columns([2, 1])

    with col_side:
        st.subheader("Doi shipper")
        for s in st.session_state.shippers:
            active = last and s.shipper_id == last.chosen_shipper
            label = f"Shipper {s.shipper_id}"
            if active:
                label += " (dang giao)"
            st.write(f"**{label}** - dang cho: {int(s.queue_time // 60)} phut")

        if geo:
            st.divider()
            st.subheader("Dia chi nhan da dien")
            st.write(geo.display_name)
            st.caption(f"GPS: {geo.lat:.5f}, {geo.lon:.5f}")

    route_normal = None
    route_optimized = None
    if last:
        route_normal, route_optimized = _live_routes(
            last, graph_base, graph_dynamic, is_peak, is_rain
        )

    with col_map:
        m = build_full_map(
            medoids,
            route_normal=route_normal,
            route_optimized=route_optimized,
            show_flood=is_rain,
            chosen_shipper=last.chosen_shipper if last else None,
            focus_lat=last.order_lat if last else None,
            focus_lon=last.order_lon if last else None,
            graph_base=graph_base,
            graph_dynamic=graph_dynamic,
            is_peak=is_peak,
            is_rain=is_rain,
            show_leg_to_hub=show_leg_to_hub,
            show_leg_usual=show_leg_usual,
            show_leg_optimized=show_leg_optimized,
        )
        _map_html = m._repr_html_()
        components.html(_map_html, height=560, scrolling=False)

        st.markdown(
            "**Chu thich:** "
            "<span style='color:#8e44ad'>[tim]</span> Den kho &nbsp;|&nbsp; "
            "<span style='color:#e74c3c'>[do day]</span> Giao hang thuong &nbsp;|&nbsp; "
            "<span style='color:#27ae60'>[xanh mong]</span> Giao hang toi uu &nbsp;|&nbsp; "
            "Bat/tat tung tuyen o sidebar hoac lop ban do (goc phai tren) &nbsp;|&nbsp; "
            "Xe cam = shipper | Nha den = kho",
            unsafe_allow_html=True,
        )

        if not last:
            st.info("Nhap dia chi ben trai va bam **Tim duong & Dieu phoi** de xem 2 lo trinh.")

    if last:
        st.divider()
        st.header("Giai thich cua he thong")

        explanation = explain_dispatch(
            last,
            graph_base,
            graph_dynamic,
            is_peak,
            is_rain,
            address_display=last.order_address or (geo.display_name if geo else ""),
        )

        st.success(explanation["headline"])

        tab1, tab2 = st.tabs(["Tai sao chon shipper?", "Tai sao chon duong nay?"])

        with tab1:
            st.markdown(explanation["shipper_story"])

        with tab2:
            st.markdown(explanation["route_story"])
            st.dataframe(explanation["compare_table"], use_container_width=True, hide_index=True)

            if explanation["time_saved_min"] > 0.5:
                st.metric(
                    "Thoi gian tiet kiem (xanh vs do)",
                    f"~{explanation['time_saved_min']} phut",
                )


if __name__ == "__main__":
    main()
