"""Test the curated locations API."""
from __future__ import annotations

import pytest

from ps59.api import locations


def test_load_locations():
    """Test that locations can be loaded from config."""
    locs = locations.load_locations()
    assert len(locs) > 0
    assert all(isinstance(loc, locations.Location) for loc in locs)


def test_search_locations_empty_query():
    """Test that empty query returns all locations (with limit)."""
    results = locations.search_locations("", limit=5)
    assert len(results) <= 5
    assert len(results) > 0


def test_search_locations_by_name():
    """Test searching by location name."""
    results = locations.search_locations("mcmurdo")
    assert len(results) > 0
    assert any("mcmurdo" in r["name"].lower() for r in results)


def test_search_locations_by_region():
    """Test searching by region."""
    results = locations.search_locations("weddell")
    assert len(results) > 0
    assert all("weddell" in r["region"].lower() for r in results)


def test_search_locations_case_insensitive():
    """Test that search is case-insensitive."""
    results1 = locations.search_locations("MCMURDO")
    results2 = locations.search_locations("mcmurdo")
    assert len(results1) == len(results2)


def test_get_location_by_id():
    """Test getting a location by ID."""
    loc = locations.get_location_by_id("mcmurdo")
    assert loc is not None
    assert loc["id"] == "mcmurdo"
    assert loc["name"] == "McMurdo Station (US)"


def test_get_location_by_id_not_found():
    """Test that non-existent ID returns None."""
    loc = locations.get_location_by_id("nonexistent")
    assert loc is None


def test_get_locations_by_type():
    """Test filtering by type."""
    station_locs = locations.get_locations_by_type("station")
    assert len(station_locs) > 0
    assert all(loc["type"] == "station" for loc in station_locs)


def test_get_locations_by_region():
    """Test filtering by region."""
    peninsula_locs = locations.get_locations_by_region("Antarctic Peninsula")
    assert len(peninsula_locs) > 0
    assert all(loc["region"] == "Antarctic Peninsula" for loc in peninsula_locs)


def test_location_coordinates_valid():
    """Test that all location coordinates are within valid ranges."""
    locs = locations.load_locations()
    for loc in locs:
        assert -90 <= loc.lat <= 90, f"{loc.id}: latitude {loc.lat} out of range"
        assert -180 <= loc.lon <= 180, f"{loc.id}: longitude {loc.lon} out of range"


def test_all_locations_inside_modelled_grid():
    """Cleanup rule: no entry may lie north of 60°S (outside the routable grid)."""
    for loc in locations.load_locations():
        assert loc.lat <= -60.0, f"{loc.id}: lat {loc.lat} is outside the grid"


def test_no_location_flagged_uncertain():
    """Cleanup rule: entries whose coordinates could not be justified were
    removed; every remaining entry is coordinate-justified, so no `uncertain`
    flags remain."""
    for loc in locations.load_locations():
        assert not loc.uncertain, f"{loc.id}: still flagged uncertain"


def test_location_has_required_fields():
    """Test that all locations have required fields."""
    locs = locations.load_locations()
    for loc in locs:
        assert loc.id, f"{loc}: missing id"
        assert loc.name, f"{loc}: missing name"
        assert loc.region, f"{loc}: missing region"
        assert loc.type, f"{loc}: missing type"
        assert isinstance(loc.lat, float), f"{loc}: lat not float"
        assert isinstance(loc.lon, float), f"{loc}: lon not float"
