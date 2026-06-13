# -*- coding: utf-8 -*-
"""Configuration for Dong Da last-mile delivery demo."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = PROJECT_ROOT / "cache"
ORDERS_CSV = DATA_DIR / "orders.csv"
GRAPH_CACHE = CACHE_DIR / "dong_da_graph.graphml"

# Hub: 120 Yen Lang
HUB = {"name": "Hub 120 Yen Lang", "lat": 21.0127, "lon": 105.8199}
HUB_PICKUP_SEC = 120.0

NUM_SHIPPERS = 5

PEAK_DURATION_FACTOR = 1.35
USUAL_STUCK_FACTOR = 4.0
OPT_ROUTE_FACTOR = 1.05

ALPHA_TRAFFIC = 2.2
BETA_WEATHER = 2.5

DBSCAN_EPS = 0.008
DBSCAN_MIN_SAMPLES = 3

K_MEDOIDS = 5

# Bounding box phuong Dong Da moi (mo rong doc Duong Lang, O Cho Dua, Thai Thinh)
MAP_BBOX = {
    "north": 21.030,
    "south": 20.998,
    "east": 105.848,
    "west": 105.795,
}

# Dia chi thuong goi ten ngan - map sang dia chi day du de geocode chinh xac
# (key ASCII khong dau; geocoding chuan hoa input truoc khi tra cuu)
ADDRESS_ALIASES = {
    "benh vien noi tiet trung uong": "Benh vien noi tiet trung uong, Ha Noi",
    "bv noi tiet trung uong": "Benh vien noi tiet trung uong, Ha Noi",
}

# Dia diem noi tieng co toa do co dinh (fallback khi Nominatim tra ve sai co so)
KNOWN_POIS = {
    "benh vien noi tiet trung uong": {
        "lat": 21.01231,
        "lon": 105.81508,
        "display_name": "Benh vien Noi tiet Trung uong, 80 Pho Thai Thinh, Phuong Dong Da, Ha Noi",
    },
}

# Tu khoa phuong/xa trong vung phuc vu (ASCII khong dau, khop sau chuan hoa)
SERVICE_AREA_KEYWORDS = (
    "dong da",
    "thinh quang",
    "o cho dua",
    "lang thuong",
    "lang ha",
    "lang",
)

FLOOD_ZONES = [
    {"name": "Nguyen Luong Bang", "lat": 21.0182, "lon": 105.8235, "radius_m": 350},
    {"name": "Xa Dan", "lat": 21.0145, "lon": 105.8310, "radius_m": 280},
    {"name": "Kim Lien", "lat": 21.0088, "lon": 105.8352, "radius_m": 300},
]

TRAFFIC_ROAD_TYPES = {"primary", "secondary", "primary_link", "secondary_link"}

COLOR_HUB = "#1a1a2e"
COLOR_MEDOID = "#e94560"
COLOR_OUTLIER = "#888888"
COLOR_ORDER = "#0f3460"
COLOR_ROUTE_TO_HUB = "#8e44ad"
COLOR_ROUTE_BASE = "#e74c3c"
COLOR_ROUTE_DYNAMIC = "#27ae60"
