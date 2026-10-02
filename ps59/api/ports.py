"""A small, hand-curated reference list of real Antarctic/sub-Antarctic research
stations with a landing/resupply point, for demo context only (e.g. "how far is
the nearest safe-haven from this route"). Coordinates are widely published
approximate station locations, not survey-grade or operational waypoints —
labelled as such everywhere they are served.
"""
from __future__ import annotations

PORTS: list[dict] = [
    {"id": "mcmurdo", "name": "McMurdo Station (USA)", "lat": -77.8419, "lon": 166.6863},
    {"id": "rothera", "name": "Rothera Research Station (UK)", "lat": -67.5667, "lon": -68.1271},
    {"id": "casey", "name": "Casey Station (Australia)", "lat": -66.2833, "lon": 110.5333},
    {"id": "dumont_durville", "name": "Dumont d'Urville Station (France)", "lat": -66.6631, "lon": 140.0014},
    {"id": "vernadsky", "name": "Vernadsky Station (Ukraine)", "lat": -65.2458, "lon": -64.2593},
    {"id": "palmer", "name": "Palmer Station (USA)", "lat": -64.7742, "lon": -64.0531},
    {"id": "marambio", "name": "Marambio Base (Argentina)", "lat": -64.2333, "lon": -56.6167},
    {"id": "esperanza", "name": "Esperanza Base (Argentina)", "lat": -63.3988, "lon": -56.9985},
    {"id": "bellingshausen", "name": "Bellingshausen Station (Russia)", "lat": -62.1992, "lon": -58.9586},
    {"id": "frei", "name": "Villa Las Estrellas / Frei Station (Chile)", "lat": -62.2042, "lon": -58.9622},
    {"id": "signy", "name": "Signy Research Station (UK)", "lat": -60.7206, "lon": -45.6042},
]

DISCLAIMER = ("Approximate, publicly published research-station coordinates shown for "
              "demo geographic context only (e.g. nearest safe-haven distance) — not "
              "survey-grade, not a port directory, and not for navigation.")


def nearest_port(lat: float, lon: float) -> dict | None:
    from ps59.geo import geodesic_km
    if not PORTS:
        return None
    best = min(PORTS, key=lambda p: geodesic_km(lat, lon, p["lat"], p["lon"]))
    return {**best, "distance_km": round(geodesic_km(lat, lon, best["lat"], best["lon"]), 1)}
