# -*- coding: utf-8 -*-
"""
Giai thich nang cao bang SHAP (dieu phoi shipper) va LIME (thoi gian giao hang).

SHAP: phan ra dong gop Shapley cua t_queue, t_travel, penalty vao chi phi dieu phoi.
LIME: mo hinh cuc bo xung quanh diem hien tai de giai thich thoi gian tuyen thuong.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from .config import (
    BETA_WEATHER,
    FLOOD_ZONES,
    HUB,
    HUB_PICKUP_SEC,
    ORDERS_CSV,
    PEAK_DURATION_FACTOR,
    USUAL_STUCK_FACTOR,
)
from .graph_utils import _in_flood_zone
from .routing import DispatchResult

try:
    import shap

    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False

try:
    from lime.lime_tabular import LimeTabularExplainer

    _HAS_LIME = True
except ImportError:
    _HAS_LIME = False


SHIPPER_FEATURE_NAMES = [
    "Thoi gian cho shipper (phut)",
    "Thoi gian di chuyen (phut)",
    "Phat lech vung phuc vu (phut)",
]

ROUTE_FEATURE_NAMES = [
    "Gio cao diem (0/1)",
    "Mua ngap (0/1)",
    "Khoang cach hub-khach (km)",
    "Ty le doan di qua vung ngap",
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6_371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _flood_fraction_at(lat: float, lon: float) -> float:
    if _in_flood_zone(lat, lon):
        return 1.0
    min_dist = min(
        _haversine_km(lat, lon, z["lat"], z["lon"]) * 1000 / z["radius_m"]
        for z in FLOOD_ZONES
    )
    return max(0.0, 1.0 - min_dist)


def _fmt_signed_minutes(value: float) -> str:
    m = int(round(abs(value)))
    if m < 1:
        m = 1
    return f"+{m} phut" if value >= 0 else f"-{m} phut"


def _dispatch_cost_minutes(x: np.ndarray) -> np.ndarray:
    """Mo hinh chi phi dieu phoi: cost = queue + travel + penalty (phut)."""
    return x[:, 0] + x[:, 1] + x[:, 2]


def _shipper_matrix(result: DispatchResult) -> tuple[np.ndarray, list[int]]:
    rows = []
    ids = []
    for row in result.all_costs:
        rows.append([
            row["t_queue"] / 60.0,
            row["t_travel"] / 60.0,
            row["penalty"] / 60.0,
        ])
        ids.append(row["shipper_id"])
    return np.array(rows, dtype=float), ids


def explain_dispatch_shap(result: DispatchResult) -> dict[str, Any]:
    """
    SHAP: phan ra dong gop tung thanh phan vao chi phi shipper duoc chon.
    Dung mo hinh tuyen tinh cost = queue + travel + penalty (Shapley chinh xac).
    """
    if not _HAS_SHAP:
        return {
            "available": False,
            "message": "Chua cai dat thu vien shap. Chay: pip install shap",
        }

    matrix, shipper_ids = _shipper_matrix(result)
    if matrix.size == 0:
        return {"available": False, "message": "Khong co du lieu shipper de giai thich."}

    chosen_idx = shipper_ids.index(result.chosen_shipper)
    background = matrix if len(matrix) >= 3 else np.array([
        [0.0, 5.0, 0.0],
        [10.0, 12.0, 2.0],
        [3.0, 8.0, 0.0],
        [15.0, 6.0, 2.0],
    ])

    explainer = shap.Explainer(_dispatch_cost_minutes, background)
    shap_values = explainer(matrix)

    chosen_sv = shap_values[chosen_idx]
    contributions = {
        name: float(val)
        for name, val in zip(SHIPPER_FEATURE_NAMES, chosen_sv.values, strict=True)
    }
    predicted = float(chosen_sv.values.sum() + chosen_sv.base_values)
    chosen_row = result.all_costs[chosen_idx]

    parts = []
    for name, val in contributions.items():
        if abs(val) < 0.05:
            continue
        direction = "tang" if val > 0 else "giam"
        parts.append(f"**{name}** {direction} chi phi {_fmt_signed_minutes(val)}")

    narrative = (
        f"**SHAP** phan tich chi phi dieu phoi **Shipper {result.chosen_shipper}** "
        f"(tong ~{int(round(predicted))} phut).\n\n"
        + ("; ".join(parts) + "." if parts else "Cac yeu to dong gop can bang.")
    )

    if len(result.all_costs) > 1:
        others = [r for r in result.all_costs if r["shipper_id"] != result.chosen_shipper]
        runner = min(others, key=lambda r: r["cost"])
        gap = (runner["cost"] - result.cost) / 60.0
        if gap > 0.5:
            narrative += (
                f"\n\nSo voi shipper gan nhat (Shipper {runner['shipper_id']}), "
                f"lua chon nay **tiet kiem ~{int(round(gap))} phut** tong chi phi."
            )

    compare_rows = []
    for i, sid in enumerate(shipper_ids):
        sv = shap_values[i]
        compare_rows.append({
            "Shipper": sid,
            "Chi phi (phut)": round(float(matrix[i].sum()), 1),
            "Cho (SHAP)": round(float(sv.values[0]), 2),
            "Di chuyen (SHAP)": round(float(sv.values[1]), 2),
            "Phat vung (SHAP)": round(float(sv.values[2]), 2),
            "Duoc chon": sid == result.chosen_shipper,
        })

    fig = None
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 3.5))
        shap.plots.bar(chosen_sv, show=False)
        fig = plt.gcf()
        plt.tight_layout()
    except Exception:
        fig = None

    return {
        "available": True,
        "method": "SHAP (Linear Explainer)",
        "contributions": contributions,
        "base_value_min": float(chosen_sv.base_values),
        "prediction_min": predicted,
        "narrative": narrative,
        "compare_table": pd.DataFrame(compare_rows),
        "figure": fig,
        "chosen": chosen_row,
    }


def _usual_delivery_minutes(
    dist_km: float,
    is_peak: float,
    is_rain: float,
    flood_frac: float,
) -> float:
    """Ham den (black-box) cho LIME: uoc luong thoi gian tuyen thuong (phut)."""
    base_sec = (dist_km / 28.0) * 3600.0
    mult = 1.0
    if is_peak >= 0.5:
        mult *= PEAK_DURATION_FACTOR
    if is_rain >= 0.5:
        mult *= 1.0 + flood_frac * (BETA_WEATHER - 1.0)
    if is_peak >= 0.5 or is_rain >= 0.5:
        mult *= USUAL_STUCK_FACTOR
    return (base_sec * mult) / 60.0


def _route_training_data() -> np.ndarray:
    """Du lieu nen cho LIME (tu orders.csv + dieu kien giao thong)."""
    if ORDERS_CSV.exists():
        orders = pd.read_csv(ORDERS_CSV)
    else:
        orders = pd.DataFrame({
            "lat": [HUB["lat"]],
            "lon": [HUB["lon"]],
        })

    hub = (HUB["lat"], HUB["lon"])
    rows = []
    for _, order in orders.sample(min(60, len(orders)), random_state=42).iterrows():
        dist = _haversine_km(hub[0], hub[1], order["lat"], order["lon"])
        flood = _flood_fraction_at(order["lat"], order["lon"])
        for peak in (0.0, 1.0):
            for rain in (0.0, 1.0):
                rows.append([peak, rain, dist, flood])
    return np.array(rows, dtype=float)


def explain_route_lime(
    result: DispatchResult,
    is_peak: bool,
    is_rain: bool,
) -> dict[str, Any]:
    """
    LIME: giai thich cuc bo tai sao tuyen thuong co thoi gian giao nhu hien tai.
    """
    if not _HAS_LIME:
        return {
            "available": False,
            "message": "Chua cai dat thu vien lime. Chay: pip install lime",
        }

    hub = (HUB["lat"], HUB["lon"])
    dest = (result.order_lat, result.order_lon)
    dist_km = _haversine_km(hub[0], hub[1], dest[0], dest[1])
    flood_frac = _flood_fraction_at(dest[0], dest[1])

    instance = np.array([[
        1.0 if is_peak else 0.0,
        1.0 if is_rain else 0.0,
        dist_km,
        flood_frac,
    ]], dtype=float)

    training = _route_training_data()
    explainer = LimeTabularExplainer(
        training,
        feature_names=ROUTE_FEATURE_NAMES,
        mode="regression",
        discretize_continuous=True,
        random_state=42,
    )

    def predict_fn(x: np.ndarray) -> np.ndarray:
        return np.array([
            _usual_delivery_minutes(row[2], row[0], row[1], row[3])
            for row in x
        ])

    explanation = explainer.explain_instance(
        instance[0],
        predict_fn,
        num_features=len(ROUTE_FEATURE_NAMES),
    )

    lime_items = []
    for feat, weight in explanation.as_list():
        lime_items.append({
            "Yeu to": feat,
            "Anh huong (phut)": round(weight, 2),
        })

    actual_deliver_min = result.route_base.get("time_deliver_sec", 0) / 60.0
    predicted_local = float(predict_fn(instance)[0])

    parts = []
    for item in sorted(lime_items, key=lambda x: abs(x["Anh huong (phut)"]), reverse=True):
        w = item["Anh huong (phut)"]
        if abs(w) < 0.1:
            continue
        parts.append(
            f"**{item['Yeu to']}** lam thoi gian "
            f"{'tang' if w > 0 else 'giam'} ~{abs(w):.1f} phut (xung quanh diem hien tai)"
        )

    narrative = (
        "**LIME** xay dung mo hinh thay the cuc bo (linear local) quanh don hang nay "
        f"de giai thich tuyen **thuong (do)** (~{actual_deliver_min:.0f} phut tren he thong).\n\n"
        + ("; ".join(parts) + "." if parts else "Khong co yeu to noi bat.")
    )
    if is_peak or is_rain:
        narrative += (
            "\n\nTrong dieu kien dang chon, **gio cao diem** va/hoac **mua ngap** "
            "la yeu to chinh lam tuyen thuong cham hon tuyen toi uu (xanh)."
        )

    fig = None
    try:
        import matplotlib.pyplot as plt

        labels = [i["Yeu to"][:28] for i in lime_items]
        weights = [i["Anh huong (phut)"] for i in lime_items]
        colors = ["#e74c3c" if w > 0 else "#27ae60" for w in weights]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.barh(labels, weights, color=colors)
        ax.axvline(0, color="#333", linewidth=0.8)
        ax.set_xlabel("Anh huong len thoi gian (phut)")
        ax.set_title("LIME - Giai thich tuyen thuong (do)")
        plt.tight_layout()
    except Exception:
        fig = None

    return {
        "available": True,
        "method": "LIME (Tabular Explainer)",
        "lime_table": pd.DataFrame(lime_items),
        "predicted_local_min": predicted_local,
        "actual_deliver_min": actual_deliver_min,
        "narrative": narrative,
        "figure": fig,
        "instance": {
            "dist_km": round(dist_km, 2),
            "flood_frac": round(flood_frac, 2),
            "is_peak": is_peak,
            "is_rain": is_rain,
        },
    }
