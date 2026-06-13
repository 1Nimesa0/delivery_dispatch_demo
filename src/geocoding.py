# -*- coding: utf-8 -*-
"""Chuyen dia chi thanh toa do bang geopy (Nominatim / OpenStreetMap)."""

from __future__ import annotations

import re
import time
import unicodedata
from dataclasses import dataclass

from geopy.exc import GeocoderRateLimited, GeocoderServiceError, GeocoderTimedOut
from geopy.geocoders import Nominatim
from geopy.location import Location

from .config import ADDRESS_ALIASES, KNOWN_POIS, MAP_BBOX, SERVICE_AREA_KEYWORDS


@dataclass
class GeocodeResult:
    lat: float
    lon: float
    display_name: str
    raw_address: str


def _normalize_key(text: str) -> str:
    text = text.strip().lower()
    text = unicodedata.normalize("NFD", text)
    text = "".join(ch for ch in text if unicodedata.category(ch) != "Mn")
    text = re.sub(r"\s+", " ", text)
    return text


def _viewbox() -> tuple[tuple[float, float], tuple[float, float]]:
    return (
        (MAP_BBOX["south"], MAP_BBOX["west"]),
        (MAP_BBOX["north"], MAP_BBOX["east"]),
    )


def _in_bbox(lat: float, lon: float) -> bool:
    return (
        MAP_BBOX["south"] <= lat <= MAP_BBOX["north"]
        and MAP_BBOX["west"] <= lon <= MAP_BBOX["east"]
    )


def _area_score(location: Location) -> int:
    """Diem uu tien: trong bbox, gan trung tam, co ten phuong trong vung."""
    lat, lon = location.latitude, location.longitude
    score = 0
    if _in_bbox(lat, lon):
        score += 100
    addr = _normalize_key(location.address)
    for kw in SERVICE_AREA_KEYWORDS:
        if kw in addr:
            score += 20
            break
    center_lat = (MAP_BBOX["north"] + MAP_BBOX["south"]) / 2
    center_lon = (MAP_BBOX["east"] + MAP_BBOX["west"]) / 2
    dist = abs(lat - center_lat) + abs(lon - center_lon)
    score += max(0, 30 - int(dist * 1000))
    return score


def _resolve_alias(address: str) -> str:
    key = _normalize_key(address)
    return ADDRESS_ALIASES.get(key, address)


def _known_poi(address: str) -> GeocodeResult | None:
    poi = KNOWN_POIS.get(_normalize_key(address))
    if poi is None:
        return None
    return GeocodeResult(
        lat=poi["lat"],
        lon=poi["lon"],
        display_name=poi["display_name"],
        raw_address=address,
    )


def _collect_results(
    geolocator: Nominatim,
    query: str,
    timeout: int,
    viewbox: tuple[tuple[float, float], tuple[float, float]] | None,
    seen: set[tuple[float, float]],
    candidates: list[Location],
) -> None:
    try:
        kwargs: dict = {
            "timeout": timeout,
            "exactly_one": False,
            "limit": 5,
        }
        if viewbox is not None:
            kwargs["viewbox"] = viewbox
        results = geolocator.geocode(query, **kwargs)
    except GeocoderRateLimited:
        raise
    except (GeocoderTimedOut, GeocoderServiceError):
        return
    if not results:
        return
    for loc in results:
        key = (round(loc.latitude, 5), round(loc.longitude, 5))
        if key in seen:
            continue
        seen.add(key)
        candidates.append(loc)


def _quick_lookup(
    geolocator: Nominatim,
    address: str,
    timeout: int,
) -> Location | None:
    for suffix in ("Phuong Dong Da, Ha Noi, Vietnam", "Ha Noi, Vietnam"):
        try:
            loc = geolocator.geocode(
                f"{address}, {suffix}",
                timeout=timeout,
                exactly_one=True,
                viewbox=_viewbox(),
            )
        except GeocoderRateLimited:
            raise
        except (GeocoderTimedOut, GeocoderServiceError):
            loc = None
        if loc is not None:
            return loc
        time.sleep(1.1)
    return None


def _search_candidates(
    geolocator: Nominatim,
    address: str,
    timeout: int,
) -> list[Location]:
    quick = _quick_lookup(geolocator, address, timeout)
    if quick is not None:
        return [quick]

    queries = [
        f"{address}, Phuong Dong Da, Ha Noi, Vietnam",
        f"{address}, Ha Noi, Vietnam",
    ]
    seen: set[tuple[float, float]] = set()
    candidates: list[Location] = []
    viewbox = _viewbox()

    for query in queries:
        _collect_results(geolocator, query, timeout, viewbox, seen, candidates)
        time.sleep(1.1)
        if candidates:
            break

    if not candidates:
        for query in queries:
            _collect_results(geolocator, query, timeout, None, seen, candidates)
            time.sleep(1.1)
            if candidates:
                break

    return candidates


def geocode_address(address: str, timeout: int = 10) -> GeocodeResult:
    """
    Tra cuu dia chi tai Ha Noi (uu tien phuong Dong Da).

    Raises:
        ValueError: khong tim thay dia chi hoac nam ngoai vung ho tro.
    """
    address = address.strip()
    if not address:
        raise ValueError("Vui long nhap dia chi giao hang.")

    known = _known_poi(address)
    if known is not None and _in_bbox(known.lat, known.lon):
        return known

    resolved = _resolve_alias(address)
    geolocator = Nominatim(user_agent="delivery_dispatch_demo_v2")

    try:
        candidates = _search_candidates(geolocator, resolved, timeout)
    except GeocoderRateLimited as exc:
        if known is not None:
            return known
        raise ValueError(
            "Dich vu ban do dang qua tai. Vui long cho 10-20 giay roi thu lai."
        ) from exc
    except (GeocoderTimedOut, GeocoderServiceError) as exc:
        if known is not None:
            return known
        raise ValueError(
            "Khong ket noi duoc dich vu ban do. Vui long thu lai sau vai giay."
        ) from exc

    if not candidates:
        if known is not None:
            return known
        raise ValueError(
            f'Khong tim thay dia chi: "{address}". '
            "Thu them so nha, ten duong hoac phuong (vd: 80 Thai Thinh, Dong Da)."
        )

    in_bbox = [loc for loc in candidates if _in_bbox(loc.latitude, loc.longitude)]
    pool = in_bbox if in_bbox else candidates
    best = max(pool, key=_area_score)

    lat, lon = best.latitude, best.longitude
    if not _in_bbox(lat, lon):
        raise ValueError(
            f'Dia chi nam ngoai vung ho tro (phuong Dong Da). '
            f'Nominatim tra ve: "{best.address}" ({lat:.5f}, {lon:.5f}). '
            "Thu them so nha/ten duong cu the hon."
        )

    return GeocodeResult(
        lat=lat,
        lon=lon,
        display_name=best.address,
        raw_address=address,
    )
