"""Curated Antarctic/Southern Ocean location list for autocomplete.

Loads locations from config/locations.yaml and provides search functionality.
All locations are offline-capable with no external API calls.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import yaml

REPO = Path(__file__).resolve().parents[2]
LOCATIONS_FILE = REPO / "config" / "locations.yaml"


class Location:
    """A named location in the Antarctic/Southern Ocean region."""

    def __init__(self, data: dict):
        self.id = data["id"]
        self.name = data["name"]
        self.region = data["region"]
        self.type = data["type"]
        self.lat = float(data["lat"])
        self.lon = float(data["lon"])
        self.uncertain = data.get("uncertain", False)
        self.notes = data.get("notes", "")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "region": self.region,
            "type": self.type,
            "lat": self.lat,
            "lon": self.lon,
            "uncertain": self.uncertain,
            "notes": self.notes,
        }


# Cache locations in memory
_locations_cache: Optional[List[Location]] = None


def load_locations() -> List[Location]:
    """Load all locations from config/locations.yaml."""
    global _locations_cache
    if _locations_cache is not None:
        return _locations_cache

    if not LOCATIONS_FILE.exists():
        return []

    with open(LOCATIONS_FILE, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    _locations_cache = [Location(loc) for loc in data.get("locations", [])]
    return _locations_cache


def search_locations(query: str, limit: int = 10) -> List[dict]:
    """Search locations by name, region, or ID.

    Args:
        query: Search string (case-insensitive)
        limit: Maximum number of results to return

    Returns:
        List of location dicts matching the query
    """
    locations = load_locations()
    if not query:
        return [loc.to_dict() for loc in locations[:limit]]

    query_lower = query.lower()
    results = []

    for loc in locations:
        # Search in name, region, and ID
        if (query_lower in loc.name.lower() or
            query_lower in loc.region.lower() or
            query_lower in loc.id.lower()):
            results.append(loc.to_dict())
            if len(results) >= limit:
                break

    return results


def get_location_by_id(loc_id: str) -> Optional[dict]:
    """Get a location by its ID.

    Args:
        loc_id: Location identifier

    Returns:
        Location dict or None if not found
    """
    locations = load_locations()
    for loc in locations:
        if loc.id == loc_id:
            return loc.to_dict()
    return None


def get_locations_by_type(loc_type: str) -> List[dict]:
    """Get all locations of a specific type.

    Args:
        loc_type: Location type (station, port, waypoint, ice_edge)

    Returns:
        List of location dicts
    """
    locations = load_locations()
    return [loc.to_dict() for loc in locations if loc.type == loc_type]


def get_locations_by_region(region: str) -> List[dict]:
    """Get all locations in a specific region.

    Args:
        region: Region name (case-insensitive)

    Returns:
        List of location dicts
    """
    locations = load_locations()
    region_lower = region.lower()
    return [loc.to_dict() for loc in locations if loc.region.lower() == region_lower]
